import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { HugeiconsIcon, type IconSvgElement } from '@hugeicons/react'
import {
  AnchorIcon,
  BatteryCharging01Icon,
  Camera01Icon,
  Cancel01Icon,
  CircleIcon,
  CpuIcon,
  CubeIcon,
  Fan01Icon,
  FastWindIcon,
  FileImportIcon,
  GitBranchIcon,
  Radar01Icon,
  RotateLeft01Icon,
  RunningShoesIcon,
  SlidersHorizontalIcon,
} from '@hugeicons/core-free-icons'
import { RangeSlider } from '@/components/liquid-glass/controls/RangeSlider'
import { Switch } from '@/components/liquid-glass/controls/Switch'
import { api } from '@/lib/api'
import { useDroneLabStore } from '@/store/useDroneLabStore'
import type {
  ActuatorSpec,
  ComponentOverrideMap,
  RobotComponentDescriptor,
  RobotComponentParamSpec,
  RobotSpec,
  RobotStructureProfile,
} from '@/types/dronelab'

const G0 = 9.80665
const INCH_TO_M = 0.0254

const COMPONENT_ICONS: Record<string, IconSvgElement> = {
  frame: CubeIcon,
  fuselage: CubeIcon,
  hull: CubeIcon,
  chassis: CubeIcon,
  torso: CubeIcon,
  arms: GitBranchIcon,
  wings: FastWindIcon,
  wheels: CircleIcon,
  legs: RunningShoesIcon,
  motors: CpuIcon,
  thrusters: CpuIcon,
  propellers: Fan01Icon,
  battery: BatteryCharging01Icon,
  payload_gimbal: Camera01Icon,
  sensors: Radar01Icon,
  landing_gear: AnchorIcon,
}

const SHORT_LABELS: Record<string, string> = {
  frame: 'Frame',
  fuselage: 'Fuselage',
  hull: 'Hull',
  chassis: 'Chassis',
  torso: 'Torso',
  arms: 'Arms',
  wings: 'Wings',
  wheels: 'Wheels',
  legs: 'Legs',
  motors: 'Motors',
  thrusters: 'Thrusters',
  propellers: 'Props',
  battery: 'Battery',
  payload_gimbal: 'Payload',
  sensors: 'Sensors',
  landing_gear: 'Gear',
}

function getMergedOverrides(robot: RobotSpec): ComponentOverrideMap {
  const out: ComponentOverrideMap = {}
  const sp = robot.structure_profile
  const spOv =
    sp && typeof sp === 'object'
      ? (sp.component_overrides as ComponentOverrideMap | undefined)
      : undefined
  if (spOv && typeof spOv === 'object') {
    for (const [k, v] of Object.entries(spOv)) {
      if (v && typeof v === 'object') out[k] = { ...v }
    }
  }
  if (robot.component_overrides && typeof robot.component_overrides === 'object') {
    for (const [k, v] of Object.entries(robot.component_overrides)) {
      if (v && typeof v === 'object') out[k] = { ...(out[k] ?? {}), ...v }
    }
  }
  return out
}

function robotSignature(robot: RobotSpec): string {
  const ov = getMergedOverrides(robot)
  return JSON.stringify({
    id: robot.id,
    cat: robot.category,
    m: Number(robot.mass_kg.toFixed(4)),
    p: Number(robot.payload_kg.toFixed(4)),
    d: robot.dimensions_m.map((v) => Number(v.toFixed(4))),
    wb: Number(robot.wheelbase_m.toFixed(4)),
    pg: Boolean(robot.structure_profile?.prop_guard),
    b: [robot.battery.cells_s, robot.battery.capacity_mah, robot.battery.c_rating],
    s: [robot.sensors.lidar_enabled, robot.sensors.lidar_rays, robot.sensors.camera_enabled],
    a: robot.actuators.map((a) => [
      a.id,
      Number(a.prop_diameter_m.toFixed(4)),
      a.blade_count,
      Number(a.kv_rpm_per_v.toFixed(1)),
      Number(a.max_rpm.toFixed(0)),
    ]),
    ov,
  })
}

function getMatchingActuators(robot: RobotSpec, componentId: string): ActuatorSpec[] {
  if (componentId === 'propellers') {
    return robot.actuators.filter((a) => a.type === 'rotor' || a.type === 'thruster')
  }
  if (componentId === 'thrusters' || (robot.category === 'auv_underwater' || robot.category === 'usv_surface')) {
    return robot.actuators.filter((a) => a.type === 'thruster')
  }
  if (robot.category === 'ugv_rover') {
    return robot.actuators.filter((a) => a.type === 'wheel')
  }
  if (robot.category === 'quadruped' || robot.category === 'humanoid') {
    return robot.actuators.filter((a) => a.type === 'joint')
  }
  const rot = robot.actuators.filter((a) => a.type === 'rotor' || a.type === 'thruster')
  return rot.length ? rot : robot.actuators
}

function getBodyComponentId(category: RobotSpec['category']): string {
  if (category === 'fixed_wing' || category === 'vtol_tiltrotor') return 'fuselage'
  if ((category === 'auv_underwater' || category === 'usv_surface')) return 'hull'
  if (category === 'ugv_rover') return 'chassis'
  if (category === 'quadruped' || category === 'humanoid') return 'torso'
  return 'frame'
}

/**
 * Offline fallback descriptor builder mirroring backend/catalog/customizer.py
 * so the dock stays responsive even if the backend is offline or starting up.
 */
function buildFallbackDescriptors(robot: RobotSpec): RobotComponentDescriptor[] {
  const cat = robot.category
  const ov = getMergedOverrides(robot)
  const sp = robot.structure_profile ?? {}
  const dims = robot.dimensions_m
  const dm = robot.derived_metrics
  const num = (
    key: string,
    label: string,
    value: number,
    min: number,
    max: number,
    step: number,
    unit: string,
  ): RobotComponentParamSpec => ({ key, label, value, min, max, step, unit, kind: 'number' })
  const bool = (key: string, label: string, value: boolean): RobotComponentParamSpec => ({
    key,
    label,
    value,
    kind: 'boolean',
  })
  const choice = (
    key: string,
    label: string,
    value: string,
    values: string[],
    unit: string,
  ): RobotComponentParamSpec => ({
    key,
    label,
    value,
    unit,
    kind: 'choice',
    choices: values.map((v) => ({ value: v, label: v })),
  })

  const bodyId = getBodyComponentId(cat)
  const groupIds =
    cat === 'fixed_wing' || cat === 'vtol_tiltrotor'
      ? ['fuselage', 'wings', 'motors', 'propellers', 'battery', 'payload_gimbal', 'sensors']
      : (cat === 'auv_underwater' || cat === 'usv_surface')
        ? ['hull', 'thrusters', 'propellers', 'battery', 'payload_gimbal', 'sensors']
        : cat === 'ugv_rover'
          ? ['chassis', 'wheels', 'motors', 'battery', 'payload_gimbal', 'sensors']
          : cat === 'quadruped' || cat === 'humanoid'
            ? ['torso', 'legs', 'motors', 'battery', 'payload_gimbal', 'sensors']
            : sp.landing_gear === 'none'
              ? ['frame', 'arms', 'motors', 'propellers', 'battery', 'payload_gimbal', 'sensors']
              : ['frame', 'arms', 'motors', 'propellers', 'battery', 'payload_gimbal', 'sensors', 'landing_gear']

  return groupIds.map((cid) => {
    const cov = ov[cid] ?? {}
    if (cid === bodyId) {
      const params: RobotComponentParamSpec[] = [
        num('length_m', 'Length', dims[0], 0.05, 8.0, 0.001, 'm'),
        num('width_m', 'Width', dims[1], 0.05, 8.0, 0.001, 'm'),
        num('height_m', 'Height', dims[2], 0.02, 4.0, 0.001, 'm'),
        num('mass_kg', 'Airframe / Body Mass', robot.mass_kg, 0.02, 500.0, 0.05, 'kg'),
      ]
      if (cid === 'hull') {
        params.push(num('buoyancy_volume_m3', 'Buoyancy Volume', robot.buoyancy_volume_m3, 0.0005, 2.0, 0.0005, 'm³'))
      }
      return {
        id: cid,
        label: SHORT_LABELS[cid] ?? cid,
        summary: `${dims[0].toFixed(2)}×${dims[1].toFixed(2)}×${dims[2].toFixed(2)} m`,
        supports_per_actuator: false,
        params,
      }
    }
    if (cid === 'arms') {
      const rotors = robot.actuators.filter((a) => a.type === 'rotor' || a.type === 'thruster')
      const radii = rotors.map((a) => Math.hypot(a.position[0], a.position[1])).filter((r) => r > 1e-4)
      const armLen = radii.length ? Math.max(...radii) : Math.max(0.03, robot.wheelbase_m * 0.5)
      const armZ = rotors.length ? rotors.reduce((acc, a) => acc + a.position[2], 0) / rotors.length : 0
      return {
        id: cid,
        label: 'Arms & Guards',
        summary: `Arm ${armLen.toFixed(3)} m`,
        supports_per_actuator: false,
        params: [
          num('arm_length_m', 'Arm Length', armLen, 0.03, 3.0, 0.005, 'm'),
          num('arm_thickness_mm', 'Arm Thickness', Number(cov.arm_thickness_mm ?? Math.max(4, Math.min(60, armLen * 64))), 2.0, 120.0, 0.5, 'mm'),
          num('arm_z_offset_m', 'Arm Z Offset', Number(cov.arm_z_offset_m ?? armZ), -0.5, 0.5, 0.005, 'm'),
          bool('prop_guard', 'Propeller Guards', Boolean(sp.prop_guard)),
        ],
      }
    }
    if (cid === 'wings') {
      const span = typeof sp.wing_span_m === 'number' ? sp.wing_span_m : Math.max(0.3, dims[1])
      return {
        id: cid,
        label: 'Wings & Spar',
        summary: `Wingspan ${span.toFixed(2)} m`,
        supports_per_actuator: false,
        params: [
          num('wingspan_m', 'Wingspan', span, 0.3, 12.0, 0.05, 'm'),
          num('arm_thickness_mm', 'Spar Thickness', Number(cov.arm_thickness_mm ?? Math.max(8, Math.min(120, span * 16))), 4.0, 150.0, 1.0, 'mm'),
          num('arm_z_offset_m', 'Wing Z Offset', Number(cov.arm_z_offset_m ?? 0), -0.5, 0.5, 0.01, 'm'),
          bool('prop_guard', 'Prop Guards / Shrouds', Boolean(sp.prop_guard)),
        ],
      }
    }
    if (cid === 'motors' || cid === 'thrusters') {
      const acts = getMatchingActuators(robot, cid)
      const ref = acts[0]
      return {
        id: cid,
        label: cid === 'thrusters' ? 'Thrusters' : 'Motors',
        summary: ref ? `${acts.length}× ${ref.kv_rpm_per_v.toFixed(0)} KV` : 'Actuators',
        supports_per_actuator: true,
        params: [
          num('bell_scale', 'Bell / Housing Scale', Number(cov.bell_scale ?? 1.0), 0.5, 2.5, 0.05, '×'),
          num('kv_rpm_per_v', 'KV Rating', ref?.kv_rpm_per_v ?? 920, 20.0, 30000.0, 10.0, 'KV'),
          num('max_rpm', 'Max RPM', ref?.max_rpm ?? 10000, 100.0, 60000.0, 100.0, 'RPM'),
          num('max_current_a', 'Max Current', ref?.max_current_a ?? 25, 0.1, 2000.0, 0.5, 'A'),
          num('motor_time_constant_s', 'Time Constant', ref?.motor_time_constant_s ?? 0.03, 0.001, 2.0, 0.002, 's'),
          num('winding_resistance_ohm', 'Winding Resistance', ref?.winding_resistance_ohm ?? 0.12, 0.005, 10.0, 0.005, 'Ω'),
        ],
      }
    }
    if (cid === 'propellers') {
      const acts = getMatchingActuators(robot, cid)
      const ref = acts[0]
      return {
        id: cid,
        label: 'Propellers',
        summary: ref ? `${(ref.prop_diameter_m / INCH_TO_M).toFixed(1)}" ${ref.blade_count}-blade` : 'Propellers',
        supports_per_actuator: true,
        params: [
          num('prop_diameter_m', 'Diameter', ref?.prop_diameter_m ?? 0.254, 0.02, 3.0, 0.005, 'm'),
          num('prop_pitch_m', 'Pitch', ref?.prop_pitch_m ?? 0.114, 0.005, 2.0, 0.005, 'm'),
          choice('blade_count', 'Blade Count', String(ref?.blade_count ?? 2), ['2', '3', '4'], 'blades'),
          num('thrust_to_weight', 'Thrust-to-Weight', dm?.hover_twr ?? 2.2, 1.05, 10.0, 0.05, ':1'),
        ],
      }
    }
    if (cid === 'battery') {
      return {
        id: cid,
        label: 'Battery Pack',
        summary: `${robot.battery.cells_s}S ${Math.round(robot.battery.capacity_mah)} mAh`,
        supports_per_actuator: false,
        params: [
          num('pack_scale', 'Pack Scale', Number(cov.pack_scale ?? 1.0), 0.5, 2.5, 0.05, '×'),
          num('mount_z_offset_m', 'Mount Z Offset', Number(cov.mount_z_offset_m ?? 0), -0.5, 0.5, 0.005, 'm'),
          num('cells_s', 'Series Cells', robot.battery.cells_s, 1, 24, 1, 'S'),
          num('capacity_mah', 'Capacity', robot.battery.capacity_mah, 50.0, 500000.0, 100.0, 'mAh'),
          num('c_rating', 'C-Rating', robot.battery.c_rating, 1.0, 300.0, 5.0, 'C'),
        ],
      }
    }
    if (cid === 'payload_gimbal') {
      return {
        id: cid,
        label: 'Payload & Gimbal',
        summary: `${robot.payload_kg.toFixed(2)} kg`,
        supports_per_actuator: false,
        params: [
          num('payload_kg', 'Payload Mass', robot.payload_kg, 0.0, 200.0, 0.05, 'kg'),
          num('gimbal_scale', 'Gimbal Scale', Number(cov.gimbal_scale ?? 1.0), 0.4, 2.5, 0.05, '×'),
          num('mount_x_offset_m', 'Mount X Offset', Number(cov.mount_x_offset_m ?? 0), -1.5, 1.5, 0.005, 'm'),
          num('mount_z_offset_m', 'Mount Z Offset', Number(cov.mount_z_offset_m ?? 0), -1.0, 1.0, 0.005, 'm'),
          num('camera_fov_deg', 'Camera FOV', robot.sensors.camera_fov_deg, 20.0, 180.0, 1.0, '°'),
        ],
      }
    }
    if (cid === 'sensors') {
      return {
        id: cid,
        label: 'Sensors',
        summary: `LiDAR ${robot.sensors.lidar_enabled ? 'on' : 'off'}`,
        supports_per_actuator: false,
        params: [
          bool('lidar_enabled', 'LiDAR Enabled', robot.sensors.lidar_enabled),
          bool('camera_enabled', 'Camera Enabled', robot.sensors.camera_enabled),
          num('mast_height_m', 'Sensor Mast Height', Number(cov.mast_height_m ?? 0), 0.0, 0.8, 0.01, 'm'),
          num('lidar_rays', 'LiDAR Rays', robot.sensors.lidar_rays, 4, 360, 4, 'rays'),
          num('lidar_max_range_m', 'LiDAR Range', robot.sensors.lidar_max_range_m, 1.0, 500.0, 1.0, 'm'),
        ],
      }
    }
    if (cid === 'landing_gear') {
      return {
        id: cid,
        label: 'Landing Gear',
        summary: 'Skid geometry',
        supports_per_actuator: false,
        params: [
          num('skid_height_m', 'Skid Height', Number(cov.skid_height_m ?? Math.max(0.04, dims[2] * 0.55)), 0.02, 1.0, 0.01, 'm'),
          num('skid_width_m', 'Skid Width', Number(cov.skid_width_m ?? Math.max(0.08, dims[1] * 0.5)), 0.05, 2.0, 0.01, 'm'),
          num('skid_length_m', 'Skid Length', Number(cov.skid_length_m ?? Math.max(0.1, dims[0] * 0.6)), 0.05, 2.5, 0.01, 'm'),
        ],
      }
    }
    if (cid === 'wheels') {
      const wr = typeof sp.wheel_radius_m === 'number' ? sp.wheel_radius_m : 0.1
      const tw = typeof sp.track_width_m === 'number' ? sp.track_width_m : Math.max(0.1, dims[1] * 0.85)
      return {
        id: cid,
        label: 'Wheels & Suspension',
        summary: `r=${wr.toFixed(3)} m`,
        supports_per_actuator: false,
        params: [
          num('wheel_radius_m', 'Wheel Radius', wr, 0.03, 1.0, 0.005, 'm'),
          num('wheel_width_m', 'Wheel Width', Number(cov.wheel_width_m ?? wr * 0.65), 0.01, 0.6, 0.005, 'm'),
          num('wheelbase_m', 'Wheelbase', robot.wheelbase_m, 0.1, 5.0, 0.01, 'm'),
          num('track_width_m', 'Track Width', tw, 0.1, 4.0, 0.01, 'm'),
          num('ground_friction', 'Ground Friction', robot.ground_friction, 0.1, 2.0, 0.05, ''),
        ],
      }
    }
    const factor = cat === 'humanoid' ? 0.55 : 0.72
    const lh = Number(cov.leg_height_m ?? Math.max(0.15, dims[2] * factor))
    const sw = typeof sp.track_width_m === 'number' ? sp.track_width_m : Math.max(0.1, dims[1] * 0.85)
    return {
      id: cid,
      label: 'Legs & Feet',
      summary: `${lh.toFixed(2)} m legs`,
      supports_per_actuator: false,
      params: [
        num('leg_height_m', 'Leg Height', lh, 0.15, 2.5, 0.01, 'm'),
        num('stance_width_m', 'Stance Width', sw, 0.08, 1.5, 0.01, 'm'),
        num('foot_length_m', 'Foot Length', Number(cov.foot_length_m ?? (cat === 'humanoid' ? 0.22 : 0.06)), 0.03, 0.6, 0.005, 'm'),
      ],
    }
  })
}

function estimateDerivedMetrics(prevRobot: RobotSpec, nextRobot: RobotSpec) {
  const prevMass = Math.max(0.01, prevRobot.mass_kg + prevRobot.payload_kg)
  const totalMass = Math.max(0.01, nextRobot.mass_kg + nextRobot.payload_kg)
  const weightN = totalMass * G0
  const maxThrust = nextRobot.actuators
    .filter((a) => a.type === 'rotor' || a.type === 'thruster')
    .reduce((acc, a) => {
      const omega = (a.max_rpm * 2 * Math.PI) / 60
      return acc + a.thrust_coeff_kt * omega * omega
    }, 0)
  const hoverTwr = maxThrust > 0 ? maxThrust / weightN : (prevRobot.derived_metrics?.hover_twr ?? 0)
  const prevWh = Math.max(
    0.1,
    (prevRobot.battery.capacity_mah / 1000) * Math.max(1, prevRobot.battery.nominal_voltage_v),
  )
  const nextWh = Math.max(
    0.1,
    (nextRobot.battery.capacity_mah / 1000) * Math.max(1, nextRobot.battery.nominal_voltage_v),
  )
  const baseEst = prevRobot.derived_metrics?.est_endurance_min ?? 18
  const massFactor = Math.min(2.5, Math.max(0.25, (prevMass / totalMass) ** 1.35))
  const hoverEstMin = baseEst > 0 ? baseEst * (nextWh / prevWh) * massFactor : Math.max(1, nextWh * 0.4)
  return {
    hoverTwr,
    estEnduranceMin: Number.isFinite(hoverEstMin) ? hoverEstMin : baseEst,
  }
}

function applyOptimisticEdit(
  robot: RobotSpec,
  componentId: string,
  key: string,
  rawVal: number | boolean | string,
  targetActuatorId: string | null,
): RobotSpec {
  const ov = getMergedOverrides(robot)
  const compOv: Record<string, unknown> = { ...(ov[componentId] ?? {}) }
  const val = key === 'blade_count' ? Number(rawVal) : rawVal

  if (targetActuatorId) {
    const perMap = { ...((compOv.per_actuator as Record<string, Record<string, unknown>>) ?? {}) }
    perMap[targetActuatorId] = { ...(perMap[targetActuatorId] ?? {}), [key]: val }
    compOv.per_actuator = perMap
  } else {
    compOv[key] = val
  }
  ov[componentId] = compOv

  const sp: RobotStructureProfile = { ...(robot.structure_profile ?? {}), component_overrides: ov }
  const dims: [number, number, number] = [...robot.dimensions_m] as [number, number, number]
  let massKg = robot.mass_kg
  let payloadKg = robot.payload_kg
  let wheelbaseM = robot.wheelbase_m
  let buoyancy = robot.buoyancy_volume_m3
  let groundFriction = robot.ground_friction
  let battery = { ...robot.battery }
  let sensors = { ...robot.sensors }
  let actuators = robot.actuators

  if (typeof val === 'number') {
    if (key === 'length_m') dims[0] = val
    if (key === 'width_m') dims[1] = val
    if (key === 'height_m') dims[2] = val
    if (key === 'mass_kg') massKg = val
    if (key === 'buoyancy_volume_m3') buoyancy = val
    if (key === 'payload_kg') payloadKg = val
    if (key === 'wheelbase_m') wheelbaseM = val
    if (key === 'wingspan_m') {
      dims[1] = val
      wheelbaseM = val
      sp.wing_span_m = val
    }
    if (key === 'track_width_m' || key === 'stance_width_m') {
      sp.track_width_m = val
    }
    if (key === 'wheel_radius_m') sp.wheel_radius_m = val
    if (key === 'ground_friction') groundFriction = val
    if (key === 'arm_length_m') {
      wheelbaseM = val * 2
      sp.wheelbase_m = val * 2
    }
    if (key === 'cells_s') {
      const cells = Math.max(1, Math.round(val))
      battery = {
        ...battery,
        cells_s: cells,
        nominal_voltage_v: Number((cells * 3.7).toFixed(2)),
        max_voltage_v: Number((cells * 4.2).toFixed(2)),
        cutoff_voltage_v: Number((cells * 3.3).toFixed(2)),
      }
    }
    if (key === 'capacity_mah') battery = { ...battery, capacity_mah: val }
    if (key === 'c_rating') battery = { ...battery, c_rating: val }
    if (key === 'camera_fov_deg') sensors = { ...sensors, camera_fov_deg: val }
    if (key === 'lidar_rays') sensors = { ...sensors, lidar_rays: Math.round(val) }
    if (key === 'lidar_max_range_m') sensors = { ...sensors, lidar_max_range_m: val }
    if (key === 'lidar_fov_deg') sensors = { ...sensors, lidar_fov_deg: val }

    const actIds = targetActuatorId
      ? new Set([targetActuatorId])
      : new Set(getMatchingActuators(robot, componentId).map((a) => a.id))

    if (
      key === 'prop_diameter_m' ||
      key === 'prop_pitch_m' ||
      key === 'blade_count' ||
      key === 'kv_rpm_per_v' ||
      key === 'max_rpm' ||
      key === 'max_current_a' ||
      key === 'motor_time_constant_s' ||
      key === 'winding_resistance_ohm' ||
      key === 'thrust_to_weight'
    ) {
      const totalMass = Math.max(0.01, massKg + payloadKg)
      const count = Math.max(1, actIds.size)
      actuators = robot.actuators.map((a) => {
        if (!actIds.has(a.id)) return a
        const next = { ...a }
        if (key === 'prop_diameter_m') {
          const ratio = val / Math.max(0.02, a.prop_diameter_m)
          next.prop_diameter_m = val
          next.thrust_coeff_kt = a.thrust_coeff_kt * ratio ** 4
          next.torque_coeff_kq = a.torque_coeff_kq * ratio ** 5
        } else if (key === 'prop_pitch_m') {
          next.prop_pitch_m = val
        } else if (key === 'blade_count') {
          const bRatio = val / Math.max(2, a.blade_count)
          next.blade_count = Math.round(val)
          next.thrust_coeff_kt = a.thrust_coeff_kt * bRatio ** 0.55
        } else if (key === 'kv_rpm_per_v') {
          next.kv_rpm_per_v = val
        } else if (key === 'max_rpm') {
          next.max_rpm = val
        } else if (key === 'max_current_a') {
          next.max_current_a = val
        } else if (key === 'motor_time_constant_s') {
          next.motor_time_constant_s = val
        } else if (key === 'winding_resistance_ohm') {
          next.winding_resistance_ohm = val
        } else if (key === 'thrust_to_weight') {
          const omegaMax = Math.max(1, (a.max_rpm * 2 * Math.PI) / 60)
          next.thrust_coeff_kt = (totalMass * G0 * val) / count / (omegaMax * omegaMax)
        }
        return next
      })
    }
  } else if (typeof val === 'boolean') {
    if (key === 'prop_guard') sp.prop_guard = val
    if (key === 'lidar_enabled') sensors = { ...sensors, lidar_enabled: val }
    if (key === 'camera_enabled') sensors = { ...sensors, camera_enabled: val }
  }

  const nextRobot: RobotSpec = {
    ...robot,
    mass_kg: massKg,
    payload_kg: payloadKg,
    dimensions_m: dims,
    wheelbase_m: wheelbaseM,
    buoyancy_volume_m3: buoyancy,
    ground_friction: groundFriction,
    battery,
    sensors,
    actuators,
    component_overrides: ov,
    structure_profile: sp,
  }
  const est = estimateDerivedMetrics(robot, nextRobot)
  if (robot.derived_metrics) {
    nextRobot.derived_metrics = {
      ...robot.derived_metrics,
      hover_twr: est.hoverTwr,
      est_endurance_min: est.estEnduranceMin,
    }
  }
  return nextRobot
}

function formatParamValue(val: number, step?: number): string {
  if (!Number.isFinite(val)) return '0'
  if (step && step >= 1) return String(Math.round(val))
  if (step && step >= 0.1) return val.toFixed(1)
  if (step && step >= 0.01) return val.toFixed(2)
  if (step && step >= 0.005) return val.toFixed(3)
  return val.toFixed(3).replace(/\.?0+$/, '')
}

const DIMENSION_KEYS = ['length_m', 'width_m', 'height_m']

function ParameterInput({
  id, value, min, max, step, onCommit,
}: {
  id: string
  value: number
  min: number
  max: number
  step: number
  onCommit: (next: number) => void
}) {
  const [draft, setDraft] = useState<string | null>(null)
  const cancelled = useRef(false)
  return (
    <input
      id={id}
      type="number"
      inputMode="decimal"
      min={min}
      max={max}
      step={step}
      value={draft ?? formatParamValue(value, step)}
      onChange={(e) => setDraft(e.currentTarget.value)}
      onBlur={(e) => {
        const next = e.currentTarget.valueAsNumber
        if (draft !== null && !cancelled.current && Number.isFinite(next) && next !== value) {
          onCommit(next)
        }
        cancelled.current = false
        setDraft(null)
      }}
      onKeyDown={(e) => {
        if (e.key === 'Enter') e.currentTarget.blur()
        if (e.key === 'Escape') {
          e.stopPropagation()
          cancelled.current = true
          e.currentTarget.blur()
        }
      }}
      className="studio-input w-[75px] px-2 py-1 text-right font-mono text-xs tabular-nums"
    />
  )
}

function formatCompact(val: number, unit: string): string {
  if (!Number.isFinite(val)) return '—'
  if (unit === 'mAh' || unit === 'RPM' || unit === 'KV') return Math.round(val).toString()
  if (val >= 100) return val.toFixed(0)
  if (val >= 10) return val.toFixed(1)
  return val.toFixed(2)
}

export interface DeviceStageCustomizerProps {
  studioOpen?: boolean
  selectedComponentId: string | null
  onSelectComponent: (id: string | null) => void
  forceParametric: boolean
  onToggleForceParametric: (next: boolean) => void
}

export function DeviceStageCustomizer({
  studioOpen = true,
  selectedComponentId,
  onSelectComponent,
  forceParametric,
  onToggleForceParametric,
}: DeviceStageCustomizerProps) {
  const robot = useDroneLabStore((s) => s.robot)
  const [descriptors, setDescriptors] = useState<RobotComponentDescriptor[]>(() =>
    buildFallbackDescriptors(robot),
  )
  const [customized, setCustomized] = useState<boolean>(() =>
    Object.keys(getMergedOverrides(robot)).length > 0,
  )
  const [overrideKeys, setOverrideKeys] = useState<Set<string>>(
    () => new Set(Object.keys(getMergedOverrides(robot))),
  )
  const [selectedActuatorId, setSelectedActuatorId] = useState<string | null>(null)
  const [syncing, setSyncing] = useState(false)
  const [lockProportions, setLockProportions] = useState(false)
  const [resetting, setResetting] = useState(false)
  const [uploading, setUploading] = useState(false)
  const [uploadNotice, setUploadNotice] = useState<{ kind: 'success' | 'error'; text: string } | null>(null)
  const [errorMsg, setErrorMsg] = useState<string | null>(null)
  const uploadInputRef = useRef<HTMLInputElement>(null)

  const latestRobotIdRef = useRef(robot.id)
  latestRobotIdRef.current = robot.id
  const lastAppliedSigRef = useRef<string>('')
  const editSeqRef = useRef(0)
  const debounceTimerRef = useRef<number | null>(null)
  const editQueueRef = useRef(Promise.resolve())
  const pendingPatchRef = useRef<{
    robotId: string
    componentId: string
    actuatorId: string | null
    params: Record<string, number | boolean | string>
    sequence: number
  } | null>(null)

  const sig = useMemo(() => robotSignature(robot), [robot])

  const refreshFromBackend = useCallback(async (targetRobot: RobotSpec) => {
    const reqRobotId = targetRobot.id
    const sequence = editSeqRef.current
    try {
      const res = await api.getRobotComponents()
      if (latestRobotIdRef.current !== reqRobotId || editSeqRef.current !== sequence) return
      if (res.components.length > 0) {
        setDescriptors(res.components)
      } else {
        setDescriptors(buildFallbackDescriptors(targetRobot))
      }
      setCustomized(Boolean(res.customized))
      const ovKeys = Object.keys(res.component_overrides ?? {})
      setOverrideKeys(new Set(ovKeys))
      setErrorMsg(null)
    } catch {
      if (latestRobotIdRef.current !== reqRobotId || editSeqRef.current !== sequence) return
      setDescriptors(buildFallbackDescriptors(targetRobot))
      const ovKeys = Object.keys(getMergedOverrides(targetRobot))
      setCustomized(ovKeys.length > 0)
      setOverrideKeys(new Set(ovKeys))
    }
  }, [])

  // Fetch component descriptors whenever active robot changes externally (including Lucia edits)
  useEffect(() => {
    if (sig === lastAppliedSigRef.current) return
    lastAppliedSigRef.current = sig
    void refreshFromBackend(robot)
  }, [sig, robot, refreshFromBackend])

  // Clear per-actuator target when switching component or robot
  useEffect(() => {
    setSelectedActuatorId(null)
    setErrorMsg(null)
  }, [selectedComponentId, robot.id])

  // Escape key closes the inspector cleanly
  useEffect(() => {
    if (!selectedComponentId) return
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        onSelectComponent(null)
      }
    }
    window.addEventListener('keydown', onKeyDown)
    return () => window.removeEventListener('keydown', onKeyDown)
  }, [selectedComponentId, onSelectComponent])

  const flushPatch = useCallback(() => {
    const pending = pendingPatchRef.current
    if (debounceTimerRef.current !== null) {
      window.clearTimeout(debounceTimerRef.current)
      debounceTimerRef.current = null
    }
    if (!pending) return editQueueRef.current
    pendingPatchRef.current = null
    const stillEditing = () =>
      useDroneLabStore.getState().robot.id === pending.robotId && editSeqRef.current === pending.sequence

    editQueueRef.current = editQueueRef.current.then(async () => {
      if (useDroneLabStore.getState().robot.id !== pending.robotId) {
        if (editSeqRef.current === pending.sequence) setSyncing(false)
        return
      }
      try {
        const res = await api.patchRobotComponent(pending.componentId, {
          params: pending.params,
          expected_robot_id: pending.robotId,
          ...(pending.actuatorId ? { actuator_ids: [pending.actuatorId] } : {}),
        })
        if (!stillEditing()) return
        lastAppliedSigRef.current = robotSignature(res.robot)
        useDroneLabStore.getState().setRobot(res.robot)
        setDescriptors(res.components.length > 0 ? res.components : buildFallbackDescriptors(res.robot))
        const keys = Object.keys(getMergedOverrides(res.robot))
        setCustomized(keys.length > 0)
        setOverrideKeys(new Set(keys))
      } catch (err) {
        if (!stillEditing()) return
        const saved = await api.getActiveRobot().catch(() => null)
        if (!stillEditing()) return
        if (saved?.id === pending.robotId) {
          lastAppliedSigRef.current = robotSignature(saved)
          useDroneLabStore.getState().setRobot(saved)
          setDescriptors(buildFallbackDescriptors(saved))
          const keys = Object.keys(getMergedOverrides(saved))
          setCustomized(keys.length > 0)
          setOverrideKeys(new Set(keys))
        }
        setErrorMsg(err instanceof Error ? err.message : 'Failed to save component change')
      } finally {
        if (editSeqRef.current === pending.sequence) setSyncing(false)
      }
    })
    return editQueueRef.current
  }, [])

  useEffect(() => () => { void flushPatch() }, [flushPatch])

  const handleParamChange = useCallback(
    (componentId: string, param: RobotComponentParamSpec, nextRaw: number | boolean | string) => {
      const numeric = Number(nextRaw)
      const normalized =
        param.kind === 'boolean'
          ? Boolean(nextRaw)
          : param.kind === 'choice'
            ? Number.isFinite(numeric) ? numeric : nextRaw
            : Math.min(param.max ?? Infinity, Math.max(param.min ?? -Infinity, numeric))
      if (typeof normalized === 'number' && !Number.isFinite(normalized)) return

      const currentRobot = useDroneLabStore.getState().robot
      let changes: Record<string, number | boolean | string> = { [param.key]: normalized }
      const axis = DIMENSION_KEYS.indexOf(param.key)
      if (lockProportions && axis !== -1 && typeof normalized === 'number') {
        const dimensions = currentRobot.dimensions_m
        const specs = descriptors.find((d) => d.id === componentId)?.params ?? []
        if (dimensions.every((size) => size > 0)) {
          const limits = DIMENSION_KEYS.map((key) => specs.find((spec) => spec.key === key))
          const minScale = Math.max(...dimensions.map((size, i) => (limits[i]?.min ?? 0) / size))
          const maxScale = Math.min(...dimensions.map((size, i) => (limits[i]?.max ?? Infinity) / size))
          const scale = Math.max(minScale, Math.min(maxScale, normalized / dimensions[axis]))
          changes = Object.fromEntries(DIMENSION_KEYS.map((key, i) => [key, Number((dimensions[i] * scale).toFixed(4))]))
        }
      }

      const existing = pendingPatchRef.current
      if (existing && (
        existing.robotId !== currentRobot.id ||
        existing.componentId !== componentId ||
        existing.actuatorId !== selectedActuatorId
      )) void flushPatch()

      const sequence = ++editSeqRef.current
      const optimistic = Object.entries(changes).reduce(
        (next, [key, value]) => applyOptimisticEdit(next, componentId, key, value, selectedActuatorId),
        currentRobot,
      )
      lastAppliedSigRef.current = robotSignature(optimistic)
      useDroneLabStore.getState().setRobot(optimistic)

      setCustomized(true)
      setSyncing(true)
      setErrorMsg(null)
      setOverrideKeys((prev) => new Set([...prev, componentId]))
      setDescriptors((prev) =>
        prev.map((d) =>
          d.id !== componentId ? d : {
            ...d,
            params: d.params.map((p) => p.key in changes ? { ...p, value: changes[p.key] } : p),
          },
        ),
      )
      pendingPatchRef.current = {
        robotId: currentRobot.id,
        componentId,
        actuatorId: selectedActuatorId,
        params: { ...pendingPatchRef.current?.params, ...changes },
        sequence,
      }
      if (debounceTimerRef.current !== null) window.clearTimeout(debounceTimerRef.current)
      debounceTimerRef.current = window.setTimeout(() => { void flushPatch() }, 180)
    },
    [descriptors, lockProportions, selectedActuatorId, flushPatch],
  )

  const handleReset = useCallback(async () => {
    if (debounceTimerRef.current !== null) {
      window.clearTimeout(debounceTimerRef.current)
      debounceTimerRef.current = null
    }
    pendingPatchRef.current = null
    setResetting(true)
    setErrorMsg(null)
    try {
      await editQueueRef.current
      const res = await api.resetRobotCustomization()
      editSeqRef.current += 1
      lastAppliedSigRef.current = robotSignature(res.robot)
      useDroneLabStore.getState().setRobot(res.robot)
      if (res.components.length > 0) setDescriptors(res.components)
      else setDescriptors(buildFallbackDescriptors(res.robot))
      setCustomized(false)
      setOverrideKeys(new Set())
      setSelectedActuatorId(null)
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : 'Unable to reset customization')
    } finally {
      setResetting(false)
    }
  }, [])

  useEffect(() => {
    if (!uploadNotice || uploadNotice.kind === 'error') return
    const timer = window.setTimeout(() => setUploadNotice(null), 5000)
    return () => window.clearTimeout(timer)
  }, [uploadNotice])

  const handleUploadDesign = useCallback(async (file: File) => {
    setUploading(true)
    setUploadNotice(null)
    setErrorMsg(null)
    try {
      await flushPatch()
      const res = await api.uploadRobotCad(file)
      const nextRobot = 'robot' in res ? res.robot : res
      editSeqRef.current += 1
      lastAppliedSigRef.current = ''
      useDroneLabStore.getState().setRobot(nextRobot)
      useDroneLabStore.getState().validateHardwareRealism().catch(() => {})
      setUploadNotice({
        kind: 'success',
        text: `Design loaded · ${nextRobot.name || file.name}`,
      })
    } catch (err) {
      setUploadNotice({
        kind: 'error',
        text: `Upload failed: ${err instanceof Error ? err.message : String(err)}`,
      })
    } finally {
      setUploading(false)
    }
  }, [flushPatch])

  const selectedDescriptor = useMemo(
    () => (selectedComponentId ? descriptors.find((d) => d.id === selectedComponentId) ?? null : null),
    [descriptors, selectedComponentId],
  )

  const matchingActuators = useMemo(
    () =>
      selectedDescriptor?.supports_per_actuator
        ? getMatchingActuators(robot, selectedDescriptor.id)
        : [],
    [robot, selectedDescriptor],
  )

  // Resolve displayed param value for either "All" or a specific actuator
  const resolveParamValue = useCallback(
    (descriptor: RobotComponentDescriptor, param: RobotComponentParamSpec): number | boolean | string => {
      if (!selectedActuatorId || !descriptor.supports_per_actuator) return param.value
      const ov = getMergedOverrides(robot)
      const comp = ov[descriptor.id]
      const perMap = comp?.per_actuator as Record<string, Record<string, unknown>> | undefined
      const actOv = perMap?.[selectedActuatorId]
      if (actOv && param.key in actOv && actOv[param.key] !== undefined) {
        return actOv[param.key] as number | boolean | string
      }
      const act = robot.actuators.find((a) => a.id === selectedActuatorId)
      if (act) {
        if (param.key === 'kv_rpm_per_v') return act.kv_rpm_per_v
        if (param.key === 'max_rpm') return act.max_rpm
        if (param.key === 'max_current_a') return act.max_current_a
        if (param.key === 'motor_time_constant_s') return act.motor_time_constant_s
        if (param.key === 'winding_resistance_ohm') return act.winding_resistance_ohm
        if (param.key === 'prop_diameter_m') return act.prop_diameter_m
        if (param.key === 'prop_pitch_m') return act.prop_pitch_m
        if (param.key === 'blade_count') return act.blade_count
      }
      return param.value
    },
    [robot, selectedActuatorId],
  )

  const hasGlbMesh = Boolean(robot.model_asset_url)
  const totalMassKg = robot.mass_kg + robot.payload_kg
  const liveTwr = robot.derived_metrics?.hover_twr ?? 0
  const liveEnduranceMin = robot.derived_metrics?.est_endurance_min ?? 0
  const SelectedIcon = selectedDescriptor ? COMPONENT_ICONS[selectedDescriptor.id] ?? CubeIcon : CubeIcon

  if (!studioOpen && !selectedComponentId) return null

  return (
    <>
      <input
        ref={uploadInputRef}
        type="file"
        className="hidden"
        accept=".urdf,.sdf,.mjcf,.xml,.stl,.obj,.glb,.gltf,.step,.stp,.ply,.3mf,.dae"
        aria-label="Upload custom robot design file"
        onChange={(e) => {
          const file = e.target.files?.[0]
          if (file) void handleUploadDesign(file)
          e.target.value = ''
        }}
      />

      {/* Selected Component Floating Glass Inspector Card (right-bottom, never overlaps top-left) */}
      {selectedDescriptor && (
        <aside
          aria-label={`${selectedDescriptor.label} inspector`}
          className="studio-glass pointer-events-auto absolute right-3 bottom-16 z-20 flex max-h-[72%] w-[min(305px,calc(100%-24px))] flex-col overflow-hidden rounded-2xl border border-white/[0.12] shadow-2xl"
          style={{
            boxShadow:
              'inset 0 1px 0 color-mix(in srgb, var(--color-white) 10%, transparent), 0 20px 44px -18px rgba(0, 0, 0, 0.72)',
          }}
        >
          {/* Header */}
          <div className="flex items-start justify-between gap-2 border-b border-white/[0.08] px-3.5 pt-3 pb-2.5">
            <div className="flex min-w-0 items-center gap-2">
              <span className="flex size-7 shrink-0 items-center justify-center rounded-lg border border-sky-400/25 bg-sky-500/12 text-sky-300">
                <HugeiconsIcon icon={SelectedIcon} className="size-3.5" />
              </span>
              <div className="min-w-0">
                <div className="flex items-center gap-1.5">
                  <h3 className="truncate text-[12.5px] font-semibold leading-tight text-ink">
                    {selectedDescriptor.label}
                  </h3>
                  {syncing && (
                    <span
                      className="size-1.5 shrink-0 animate-pulse rounded-full bg-sky-400"
                      title="Syncing to physics engine"
                    />
                  )}
                </div>
                <p className="mt-0.5 text-[10px] leading-none text-faint">
                  Click 3D part or dock
                </p>
              </div>
            </div>

            <div className="flex shrink-0 items-center gap-1">
              {customized && (
                <button
                  type="button"
                  onClick={handleReset}
                  disabled={resetting}
                  title="Reset robot customization"
                  aria-label="Reset customization"
                  className="flex size-6 cursor-pointer items-center justify-center rounded-full border border-white/[0.1] bg-white/[0.04] text-muted transition-colors duration-150 hover:bg-white/[0.1] hover:text-ink disabled:opacity-45"
                >
                  <HugeiconsIcon icon={RotateLeft01Icon} className="size-3" />
                </button>
              )}
              <button
                type="button"
                onClick={() => onSelectComponent(null)}
                aria-label="Close component inspector"
                className="flex size-6 cursor-pointer items-center justify-center rounded-full border border-white/[0.1] bg-white/[0.04] text-muted transition-colors duration-150 hover:bg-white/[0.1] hover:text-ink"
              >
                <HugeiconsIcon icon={Cancel01Icon} className="size-3" />
              </button>
            </div>
          </div>

          {/* Body */}
          <div className="flex flex-1 flex-col gap-3 overflow-y-auto p-3.5">
            {/* Optional per-actuator selector */}
            {selectedDescriptor.supports_per_actuator && matchingActuators.length >= 2 && (
              <div className="flex flex-wrap items-center gap-1 rounded-xl border border-white/[0.08] bg-white/[0.03] p-1">
                <button
                  type="button"
                  onClick={() => setSelectedActuatorId(null)}
                  className={`cursor-pointer rounded-lg px-2 py-1 text-[10px] font-semibold transition-colors duration-150 ${
                    selectedActuatorId === null
                      ? 'bg-ink text-canvas shadow-xs'
                      : 'text-muted hover:bg-white/[0.07] hover:text-ink'
                  }`}
                >
                  All
                </button>
                {matchingActuators.map((act, idx) => {
                  const active = selectedActuatorId === act.id
                  const prefix = act.type === 'thruster' ? 'T' : 'M'
                  const label = /^m\d+$/i.test(act.id) || /^t\d+$/i.test(act.id)
                    ? act.id.toUpperCase()
                    : `${prefix}${idx + 1}`
                  return (
                    <button
                      key={act.id}
                      type="button"
                      onClick={() => setSelectedActuatorId(act.id)}
                      className={`cursor-pointer rounded-lg px-2 py-1 font-mono text-[10px] font-semibold transition-colors duration-150 ${
                        active
                          ? 'bg-sky-500/85 text-white shadow-xs'
                          : 'text-muted hover:bg-white/[0.07] hover:text-ink'
                      }`}
                    >
                      {label}
                    </button>
                  )
                })}
              </div>
            )}

            {selectedDescriptor.params.some((param) => DIMENSION_KEYS.includes(param.key)) && (
              <label className="flex items-center gap-2 text-xs font-medium text-ink">
                <input
                  type="checkbox"
                  checked={lockProportions}
                  onChange={(e) => setLockProportions(e.currentTarget.checked)}
                  className="accent-[var(--color-accent)]"
                />
                Lock proportions
              </label>
            )}
            {selectedDescriptor.params.map((param) => {
              const currentVal = resolveParamValue(selectedDescriptor, param)
              if (param.kind === 'boolean') {
                return (
                  <div
                    key={param.key}
                    className="rounded-xl border border-white/[0.07] bg-white/[0.025] px-2.5 py-2 [&>div]:w-full [&>div]:justify-between [&>div>label>span]:text-[11.5px] [&>div>label>span]:text-ink"
                  >
                    <Switch
                      size="sm"
                      label={param.label}
                      labelSide="left"
                      name={param.key}
                      checked={Boolean(currentVal)}
                      onChange={(checked) => handleParamChange(selectedDescriptor.id, param, checked)}
                    />
                  </div>
                )
              }

              if (param.kind === 'choice' && param.choices && param.choices.length > 0) {
                const strVal = String(currentVal)
                return (
                  <div key={param.key} className="flex flex-col gap-1.5">
                    <div className="flex items-center justify-between px-0.5">
                      <span className="text-[11px] font-medium text-muted">{param.label}</span>
                      {param.unit && (
                        <span className="text-[10px] text-faint">{param.unit}</span>
                      )}
                    </div>
                    <div className="grid gap-1 rounded-xl border border-white/[0.08] bg-white/[0.03] p-1" style={{ gridTemplateColumns: `repeat(${param.choices.length}, minmax(0, 1fr))` }}>
                      {param.choices.map((ch) => {
                        const active = String(ch.value) === strVal
                        return (
                          <button
                            key={ch.value}
                            type="button"
                            onClick={() => handleParamChange(selectedDescriptor.id, param, ch.value)}
                            className={`cursor-pointer rounded-lg py-1 font-mono text-[11px] font-semibold transition-colors duration-150 ${
                              active
                                ? 'bg-ink text-canvas shadow-xs'
                                : 'text-muted hover:bg-white/[0.07] hover:text-ink'
                            }`}
                          >
                            {ch.label}
                          </button>
                        )
                      })}
                    </div>
                  </div>
                )
              }

              const numVal = typeof currentVal === 'number' && Number.isFinite(currentVal) ? currentVal : Number(param.value) || 0
              const min = param.min ?? 0
              const max = param.max ?? 100
              const step = param.step ?? 0.01

              return (
                <div key={param.key} className="flex flex-col gap-1">
                  <div className="flex items-center justify-between gap-2 px-0.5">
                    <label
                      htmlFor={`customizer-${selectedDescriptor.id}-${param.key}`}
                      className="truncate text-[11px] font-medium text-ink/90"
                    >
                      {param.label}
                    </label>
                    <div className="flex shrink-0 items-center gap-1">
                      <ParameterInput
                        id={`customizer-${selectedDescriptor.id}-${param.key}`}
                        min={min}
                        max={max}
                        step={step}
                        value={numVal}
                        onCommit={(next) => handleParamChange(selectedDescriptor.id, param, next)}
                      />
                      {param.unit && (
                        <span className="min-w-[20px] font-mono text-[10px] text-faint">
                          {param.unit}
                        </span>
                      )}
                    </div>
                  </div>
                  <RangeSlider
                    label=""
                    size="sm"
                    lensScale={0.62}
                    showValue={false}
                    color="#38bdf8"
                    min={min}
                    max={max}
                    step={step}
                    value={Math.min(max, Math.max(min, numVal))}
                    onChange={(next) => handleParamChange(selectedDescriptor.id, param, next)}
                  />
                </div>
              )
            })}

            {errorMsg && (
              <div
                role="alert"
                className="rounded-lg border border-rose-500/35 bg-rose-500/10 px-2.5 py-1.5 text-[10.5px] leading-snug text-rose-200"
              >
                {errorMsg}
              </div>
            )}
          </div>

          {/* Live 3-Stat Footer Strip */}
          <div className="grid grid-cols-3 divide-x divide-white/[0.08] border-t border-white/[0.08] bg-white/[0.02] px-1 py-2">
            <div className="flex flex-col items-center px-1.5">
              <span className="text-[9px] font-medium tracking-wider text-faint uppercase">Mass</span>
              <span className="font-mono text-[11.5px] font-semibold text-ink tabular-nums">
                {formatCompact(totalMassKg, 'kg')} kg
              </span>
            </div>
            <div className="flex flex-col items-center px-1.5">
              <span className="text-[9px] font-medium tracking-wider text-faint uppercase">TWR</span>
              <span
                className={`font-mono text-[11.5px] font-semibold tabular-nums ${
                  liveTwr > 0 && liveTwr < 1.3 ? 'text-amber-300' : 'text-emerald-300'
                }`}
              >
                {liveTwr > 0 ? `${liveTwr.toFixed(2)}:1` : '—'}
              </span>
            </div>
            <div className="flex flex-col items-center px-1.5">
              <span className="text-[9px] font-medium tracking-wider text-faint uppercase">Endurance</span>
              <span className="font-mono text-[11.5px] font-semibold text-sky-300 tabular-nums">
                {liveEnduranceMin > 0 ? `${liveEnduranceMin.toFixed(1)}m` : '—'}
              </span>
            </div>
          </div>
        </aside>
      )}

      {/* Inline upload status feedback just above the Studio dock */}
      {uploadNotice && (
        <div
          role={uploadNotice.kind === 'error' ? 'alert' : 'status'}
          className={`pointer-events-auto absolute bottom-[54px] left-1/2 z-30 flex max-w-[calc(100%-32px)] -translate-x-1/2 items-center gap-2 rounded-full border px-3 py-1 text-[11px] font-medium shadow-lg backdrop-blur-xl ${
            uploadNotice.kind === 'error'
              ? 'border-rose-400/50 bg-rose-950/90 text-rose-100'
              : 'border-emerald-400/50 bg-emerald-950/90 text-emerald-100'
          }`}
        >
          <span className="min-w-0 break-words">{uploadNotice.text}</span>
          <button
            type="button"
            onClick={() => setUploadNotice(null)}
            aria-label="Dismiss upload message"
            className="cursor-pointer rounded-full px-1 text-[10px] opacity-75 transition-opacity hover:opacity-100"
          >
            ✕
          </button>
        </div>
      )}

      {/* Resting Single-Row Translucent Bottom Component Dock */}
      <nav
        aria-label="Robot component customizer"
        className="studio-hud-glass pointer-events-auto absolute bottom-3 left-1/2 z-20 flex max-w-[calc(100%-20px)] -translate-x-1/2 items-center gap-px overflow-x-auto rounded-full border border-white/[0.12] px-1 py-1"
        style={{
          boxShadow:
            'inset 0 1px 0 color-mix(in srgb, var(--color-white) 10%, transparent), 0 14px 36px -14px rgba(0, 0, 0, 0.72)',
        }}
      >
        <button
          type="button"
          disabled={uploading}
          onClick={() => uploadInputRef.current?.click()}
          title="Upload your own robot/drone design (URDF, SDF, MJCF, STL, OBJ, GLB, STEP, PLY, 3MF, DAE)"
          aria-label="Upload Design"
          className="flex h-7 shrink-0 cursor-pointer items-center gap-1 rounded-full bg-sky-500/20 px-2.5 text-[10.5px] font-semibold whitespace-nowrap text-sky-200 ring-1 ring-sky-400/40 transition-colors duration-150 hover:bg-sky-500/30 hover:text-white disabled:cursor-wait disabled:opacity-65"
        >
          {uploading ? (
            <span
              aria-hidden
              className="size-3 shrink-0 animate-spin rounded-full border-2 border-sky-300/35 border-t-sky-100"
            />
          ) : (
            <HugeiconsIcon icon={FileImportIcon} className="size-3 shrink-0" />
          )}
          <span>{uploading ? 'Uploading…' : 'Upload Design'}</span>
        </button>
        <div className="mx-0.5 h-3.5 w-px shrink-0 bg-white/[0.12]" aria-hidden />

        {descriptors.map((comp) => {
          const IconComp = COMPONENT_ICONS[comp.id] ?? CubeIcon
          const active = selectedComponentId === comp.id
          const modified = overrideKeys.has(comp.id)
          const label = SHORT_LABELS[comp.id] ?? comp.label
          return (
            <button
              key={comp.id}
              type="button"
              onClick={() => onSelectComponent(active ? null : comp.id)}
              title={comp.summary || comp.label}
              aria-pressed={active}
              className={`relative flex h-7 shrink-0 cursor-pointer items-center gap-1 rounded-full px-2 text-[10.5px] font-medium whitespace-nowrap transition-colors duration-150 ${
                active
                  ? 'bg-ink text-canvas shadow-xs'
                  : 'text-white/75 hover:bg-white/[0.08] hover:text-white'
              }`}
            >
              <HugeiconsIcon icon={IconComp} className="size-3 shrink-0" />
              <span>{label}</span>
              {modified && (
                <span
                  aria-label="Modified"
                  className={`size-1.5 rounded-full ${active ? 'bg-sky-500' : 'bg-sky-400'}`}
                />
              )}
            </button>
          )
        })}

        {hasGlbMesh && (
          <>
            <div className="mx-0.5 h-3.5 w-px shrink-0 bg-white/[0.12]" aria-hidden />
            <button
              type="button"
              onClick={() => onToggleForceParametric(!forceParametric)}
              aria-pressed={forceParametric || selectedComponentId !== null}
              aria-label="Toggle interactive parametric rig"
              title="Toggle interactive parametric rig for baked 3D mesh"
              className={`flex h-7 shrink-0 cursor-pointer items-center gap-1 rounded-full px-2 text-[10px] font-semibold whitespace-nowrap transition-colors duration-150 ${
                forceParametric || selectedComponentId !== null
                  ? 'bg-sky-500/20 text-sky-300 ring-1 ring-sky-400/35'
                  : 'text-white/60 hover:bg-white/[0.08] hover:text-white'
              }`}
            >
              <HugeiconsIcon icon={SlidersHorizontalIcon} className="size-3 shrink-0" />
              <span>Param</span>
            </button>
          </>
        )}

        {customized && (
          <>
            <div className="mx-0.5 h-3.5 w-px shrink-0 bg-white/[0.12]" aria-hidden />
            <button
              type="button"
              onClick={handleReset}
              disabled={resetting}
              title="Reset robot to stock catalog dimensions and components"
              className="flex h-7 shrink-0 cursor-pointer items-center gap-1 rounded-full px-1.5 text-[10px] font-semibold whitespace-nowrap text-white/70 transition-colors duration-150 hover:bg-white/[0.08] hover:text-white disabled:opacity-45"
            >
              <HugeiconsIcon icon={RotateLeft01Icon} className="size-3 shrink-0" />
              <span>{resetting ? '…' : 'Reset'}</span>
            </button>
          </>
        )}
      </nav>
    </>
  )
}
