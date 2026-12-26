"""Physics-based multi-node lumped RC thermal network for DroneLab (Req #9).

Nodes:
1. Motor Windings + ESC node: copper I^2*R(T) + core/switching losses; forced convection from
   rotor propwash + airspeed + air density; winding temp limit -> torque/thrust derating & burnout.
2. Battery Pack node: I^2*R_int(T) joule heating + entropic term; convective/conductive cooling;
   cold derating (<10C) & hot current-limit / thermal-runaway protection (55-65C+).
3. Onboard Computation Unit (NPU/GPU/SoC) node: modeled from ALL inputs (AI model param count,
   FLOPs, quantization, inference rate, chip TOPS/TDP/efficiency, camera/LiDAR/sensor fusion load,
   heatsink/fan/propwash cooling); junction temp Tj & case temp Tc; realistic thermal throttling
   reducing effective TOPS and injecting inference latency into control loop & RL.
4. Radiative solar heating (solar irradiance + surface albedo) & air-density convective scaling.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from backend.physics.battery import CHEMISTRY_PROFILES
from backend.physics.constants import (
    COPPER_TEMP_COEFF_PER_C,
    RHO_STD,
    STEFAN_BOLTZMANN,
    T_KELVIN_OFFSET,
)
from backend.schemas.battery_thermal import (
    BatteryChemistry,
    EarthThermalConditions,
    OnboardComputeThermalInput,
    ThermalConfig,
    ThermalFailsafeState,
    ThermalTelemetry,
)
from backend.schemas.models import EnvironmentSpec, RobotSpec


_QUANT_TOPS_MULT: Dict[str, float] = {
    "fp32": 0.50,
    "fp16": 1.00,
    "bf16": 1.00,
    "int8": 1.85,
    "int4": 2.60,
}


def compute_input_from_robot(robot: RobotSpec) -> OnboardComputeThermalInput:
    """Derive realistic OnboardComputeThermalInput defaults from RobotSpec."""
    edge = robot.edge_target
    tops = max(0.5, float(edge.tops))
    # Estimate realistic TDP from edge chip TOPS class
    if tops >= 150.0:
        tdp_w, idle_w = 45.0, 9.0
    elif tops >= 70.0:
        tdp_w, idle_w = 25.0, 5.5
    elif tops >= 25.0:
        tdp_w, idle_w = 15.0, 3.2
    elif tops >= 5.0:
        tdp_w, idle_w = 8.0, 2.0
    else:
        tdp_w, idle_w = 4.0, 1.0
    if robot.battery.compute_power_w > 0.5:
        tdp_w = max(tdp_w, float(robot.battery.compute_power_w))
    configured_tdp = (robot.thermal.compute_tdp_w if robot.thermal else None) or edge.tdp_w
    if configured_tdp is not None:
        tdp_w = float(np.clip(configured_tdp, 1.0, 200.0))
    cam_res = robot.sensors.camera_resolution or [640, 480]
    cam_px = int(max(1, cam_res[0]) * max(1, cam_res[1])) if len(cam_res) >= 2 else 640 * 480
    prec = str(edge.precision or "fp16")
    if prec not in _QUANT_TOPS_MULT:
        prec = "fp16"

    return OnboardComputeThermalInput(
        device_name=str(edge.device_name or "Jetson Orin Nano"),
        peak_tops=tops,
        tdp_w=tdp_w,
        idle_power_w=min(idle_w, tdp_w * 0.4),
        efficiency_tops_per_w=round(tops / max(1.0, tdp_w), 3),
        model_name="edge_mlp",
        model_param_count=50_000,
        model_flops_per_inference=2.0e5,
        quantization=prec,  # type: ignore[arg-type]
        inference_hz=float(max(10, min(200, edge.target_hz))),
        base_inference_latency_ms=round(max(0.5, 1000.0 / max(10.0, float(edge.target_hz)) * 0.12), 2),
        camera_enabled=bool(robot.sensors.camera_enabled),
        camera_fps=30.0 if robot.sensors.camera_enabled else 0.0,
        camera_pixels=cam_px,
        lidar_enabled=bool(robot.sensors.lidar_enabled),
        lidar_rays=int(robot.sensors.lidar_rays),
        sensor_fusion_load=0.18 if robot.sensors.optical_flow else 0.12,
    )


def thermal_config_from_robot_and_env(robot: RobotSpec, env: EnvironmentSpec) -> ThermalConfig:
    """Build a platform- & environment-scaled ThermalConfig."""
    amb = float(env.physics.temperature_c)
    et = env.earth_thermal.model_dump() if env.earth_thermal else env.source_metadata.get("earth_thermal")
    solar = float(et.get("solar_irradiance_wm2", 450.0)) if isinstance(et, dict) else (
        0.0 if env.weather == "night" else (180.0 if env.weather in ("overcast", "fog", "rain") else 550.0)
    )
    albedo = float(et.get("albedo", 0.20)) if isinstance(et, dict) else 0.20

    mass = max(0.05, float(robot.mass_kg) + float(robot.payload_kg))
    motor_c = float(np.clip(22.0 + 14.0 * math.sqrt(mass), 12.0, 260.0))
    batt_wh = max(2.0, float(robot.battery.nominal_voltage_v) * (float(robot.battery.capacity_mah) / 1000.0))
    batt_mass_est = max(0.04, (batt_wh / 165.0) * 1.12)
    batt_c = float(np.clip(batt_mass_est * 950.0, 40.0, 15000.0))
    exposed_area = float(np.clip(robot.dimensions_m[0] * robot.dimensions_m[1] * 0.35, 0.01, 2.5))

    settings = robot.thermal
    kwargs: Dict[str, Any] = {}
    cooling = (settings.cooling_profile if settings else None) or robot.edge_target.cooling_profile
    if cooling:
        kwargs["compute_cooling_mode"] = {
            "passive": "passive_heatsink", "heatsink": "passive_heatsink",
            "propwash": "propwash_ducted", "active_fan": "active_fan",
        }[cooling]
    if settings:
        motor_max = float(np.clip(settings.motor_max_temp_c or 140.0, 80.0, 220.0))
        motor_start = float(np.clip(settings.motor_derate_start_c or 105.0, 60.0, motor_max - 1.0))
        battery_hot = float(np.clip(settings.battery_max_temp_c or 55.0, 35.0, 80.0))
        start = float(np.clip(settings.compute_throttle_temp_c or 82.0, 50.0, 110.0))
        shutdown = float(np.clip(settings.compute_shutdown_temp_c or 105.0, start + 2.0, 135.0))
        kwargs.update(
            motor_max_temp_c=motor_max,
            motor_derate_start_c=motor_start,
            motor_burnout_temp_c=max(160.0, motor_max + 20.0),
            battery_hot_derate_c=battery_hot,
            battery_runaway_c=max(65.0, battery_hot + 10.0),
            battery_cold_derate_c=float(np.clip(settings.battery_min_temp_c, -20.0, 25.0))
            if settings.battery_min_temp_c is not None else 10.0,
            compute_throttle_start_c=start,
            compute_throttle_max_c=min(shutdown - 1.0, max(65.0, start + 16.0)),
            compute_shutdown_c=shutdown,
            compute_throttling_enabled=settings.thermal_throttling_enabled is not False,
            solar_heating_enabled=settings.solar_heating_enabled is not False,
        )
    return ThermalConfig(
        enabled=True,
        ambient_temp_c=amb,
        solar_irradiance_wm2=solar,
        surface_albedo=albedo,
        drone_exposed_area_m2=exposed_area,
        motor_thermal_capacitance_j_per_k=round(motor_c, 2),
        battery_thermal_capacitance_j_per_k=round(batt_c, 2),
        compute_input=compute_input_from_robot(robot),
        **kwargs,
    )


class ThermalModel:
    """Coupled 3-node lumped RC thermal network (Motor/ESC, Battery, Compute NPU/GPU/SoC)."""

    def __init__(
        self,
        config: Optional[ThermalConfig] = None,
        num_motors: int = 4,
    ) -> None:
        self.config: ThermalConfig = config or ThermalConfig()
        self.num_motors: int = max(1, int(num_motors))

        amb = float(self.config.ambient_temp_c)
        self.motor_temps_c: np.ndarray = np.full(self.num_motors, amb, dtype=np.float64)
        self.esc_temp_c: float = amb
        self.battery_temp_c: float = amb
        self.compute_case_temp_c: float = amb + 2.0
        self.compute_junction_temp_c: float = amb + 5.0
        self.burned_out_motors: List[int] = []
        self.motor_derating_factors: np.ndarray = np.ones(self.num_motors, dtype=np.float64)

        self.compute_throttle_factor: float = 1.0
        self.compute_power_w: float = float(self.config.compute_input.idle_power_w)
        self.compute_utilization: float = float(self.config.compute_input.sensor_fusion_load)
        self.added_latency_ms: float = 0.0
        self._last_telemetry: ThermalTelemetry = self._build_telemetry(
            air_density=RHO_STD,
            propwash_mps=0.0,
            airspeed_mps=0.0,
            solar_gain_w=0.0,
            motor_heat_w=0.0,
            copper_w=0.0,
            core_esc_w=0.0,
            motor_cool_w=0.0,
            batt_joule_w=0.0,
            batt_entropic_w=0.0,
            batt_cool_w=0.0,
            comp_cool_w=0.0,
        )

    @classmethod
    def from_robot_and_env(cls, robot: RobotSpec, env: EnvironmentSpec) -> "ThermalModel":
        cfg = thermal_config_from_robot_and_env(robot, env)
        return cls(config=cfg, num_motors=max(1, len(robot.actuators)))

    def reset(
        self,
        ambient_temp_c: Optional[float] = None,
        num_motors: Optional[int] = None,
        battery_init_temp_c: Optional[float] = None,
    ) -> None:
        if num_motors is not None:
            self.num_motors = max(1, int(num_motors))
        if ambient_temp_c is not None and math.isfinite(ambient_temp_c):
            self.config.ambient_temp_c = float(ambient_temp_c)
        amb = float(self.config.ambient_temp_c)
        self.motor_temps_c = np.full(self.num_motors, amb, dtype=np.float64)
        self.esc_temp_c = amb
        self.battery_temp_c = float(battery_init_temp_c if battery_init_temp_c is not None else amb)
        self.compute_case_temp_c = amb + 2.0
        self.compute_junction_temp_c = amb + 5.0
        self.burned_out_motors = []
        self.motor_derating_factors = np.ones(self.num_motors, dtype=np.float64)
        self.compute_throttle_factor = 1.0
        self.compute_power_w = float(self.config.compute_input.idle_power_w)
        self.compute_utilization = float(self.config.compute_input.sensor_fusion_load)
        self.added_latency_ms = 0.0
        self._last_telemetry = self._build_telemetry(
            air_density=RHO_STD,
            propwash_mps=0.0,
            airspeed_mps=0.0,
            solar_gain_w=0.0,
            motor_heat_w=0.0,
            copper_w=0.0,
            core_esc_w=0.0,
            motor_cool_w=0.0,
            batt_joule_w=0.0,
            batt_entropic_w=0.0,
            batt_cool_w=0.0,
            comp_cool_w=0.0,
        )

    def apply_earth_thermal(self, cond: EarthThermalConditions) -> None:
        self.config.ambient_temp_c = float(cond.ambient_temp_c)
        self.config.solar_irradiance_wm2 = float(cond.solar_irradiance_wm2)
        self.config.surface_albedo = float(cond.albedo)

    def set_config(self, config: ThermalConfig) -> None:
        self.config = config
        self._update_derating_and_throttle()

    def set_compute_input(self, compute_input: OnboardComputeThermalInput) -> None:
        self.config.compute_input = compute_input
        self._update_derating_and_throttle()

    def winding_resistance_factor(self, motor_index: int) -> float:
        """Copper resistance temperature multiplier 1 + alpha_Cu * (T_m - 20C)."""
        if motor_index < 0 or motor_index >= self.motor_temps_c.size:
            return 1.0
        t_m = float(self.motor_temps_c[motor_index])
        return float(max(0.75, 1.0 + COPPER_TEMP_COEFF_PER_C * (t_m - 20.0)))

    def compute_workload_power(self, throttle_factor: float, tj_c: float) -> tuple[float, float]:
        """Compute total NPU/GPU/SoC power draw (W) and demand utilization (0..1) from all inputs."""
        ci = self.config.compute_input
        flops = float(ci.model_flops_per_inference)
        if flops <= 0.0:
            flops = 2.0 * float(ci.model_param_count)

        q_mult = _QUANT_TOPS_MULT.get(ci.quantization, 1.0)
        # Required TOPS for neural policy / LLM inference at inference_hz
        model_tops_req = (flops * float(ci.inference_hz)) / (1e12 * q_mult)

        # Sensor processing load (camera ISP/encode + LiDAR ray/pointcloud + VIO/SLAM fusion)
        cam_load_w = 0.0
        cam_tops = 0.0
        if ci.camera_enabled and ci.camera_fps > 0.0 and ci.camera_pixels > 0:
            px_rate_norm = (float(ci.camera_pixels) * float(ci.camera_fps)) / (640.0 * 480.0 * 30.0)
            cam_load_w = min(4.5, 1.1 * (px_rate_norm ** 0.75))
            cam_tops = min(6.0, 0.85 * px_rate_norm)

        lidar_load_w = min(1.8, 0.015 * float(ci.lidar_rays)) if ci.lidar_enabled else 0.0
        lidar_tops = min(2.0, 0.008 * float(ci.lidar_rays)) if ci.lidar_enabled else 0.0
        fusion_w = 1.6 * float(ci.sensor_fusion_load)

        if ci.active_utilization is not None:
            util = float(np.clip(ci.active_utilization, 0.0, 1.0))
        else:
            raw_util = (model_tops_req + cam_tops + lidar_tops) / max(0.05, float(ci.peak_tops))
            util = float(np.clip(raw_util + 0.25 * float(ci.sensor_fusion_load), 0.05, 1.0))

        # Dynamic power scales with utilization and DVFS voltage/frequency^1.35 + silicon leakage(Tj)
        dyn_span = max(0.2, float(ci.tdp_w) - float(ci.idle_power_w))
        p_dyn = dyn_span * util * (max(0.10, throttle_factor) ** 1.35)
        p_leak = 0.05 * float(ci.tdp_w) * math.exp(float(np.clip((tj_c - 45.0) / 35.0, -1.5, 2.2)))
        p_total = float(ci.idle_power_w) + p_dyn + p_leak + 0.55 * (cam_load_w + lidar_load_w + fusion_w)
        p_total = float(np.clip(p_total, float(ci.idle_power_w), float(ci.tdp_w) * 1.25))
        return p_total, util

    def _update_derating_and_throttle(self) -> None:
        cfg = self.config
        # 1. Per-motor thermal derating and burnout detection
        for i in range(self.num_motors):
            tm = float(self.motor_temps_c[i])
            if tm >= cfg.motor_burnout_temp_c or i in self.burned_out_motors:
                if i not in self.burned_out_motors:
                    self.burned_out_motors.append(i)
                self.motor_derating_factors[i] = 0.0
            elif tm <= cfg.motor_derate_start_c:
                self.motor_derating_factors[i] = 1.0
            elif tm <= cfg.motor_max_temp_c:
                frac = (tm - cfg.motor_derate_start_c) / max(1.0, cfg.motor_max_temp_c - cfg.motor_derate_start_c)
                self.motor_derating_factors[i] = float(1.0 - 0.45 * frac)
            else:
                frac = (tm - cfg.motor_max_temp_c) / max(1.0, cfg.motor_burnout_temp_c - cfg.motor_max_temp_c)
                self.motor_derating_factors[i] = float(max(0.15, 0.55 - 0.40 * frac))

        # 2. Compute junction thermal throttling curve -> TOPS drop & latency increase
        tj = float(self.compute_junction_temp_c)
        if not cfg.compute_throttling_enabled or tj <= cfg.compute_throttle_start_c:
            tf = 1.0
        elif tj < cfg.compute_throttle_max_c:
            frac = (tj - cfg.compute_throttle_start_c) / max(1.0, cfg.compute_throttle_max_c - cfg.compute_throttle_start_c)
            tf = 1.0 - (1.0 - float(cfg.compute_min_throttle_factor)) * frac
        elif tj < cfg.compute_shutdown_c:
            tf = float(cfg.compute_min_throttle_factor)
        else:
            tf = 0.10
        self.compute_throttle_factor = float(np.clip(tf, 0.10, 1.0))

        base_lat = float(cfg.compute_input.base_inference_latency_ms)
        eff_lat = base_lat / max(0.10, self.compute_throttle_factor)
        self.added_latency_ms = float(max(0.0, eff_lat - base_lat)) if self.compute_throttle_factor < 0.999 else 0.0

    def step(
        self,
        dt: float,
        *,
        motor_copper_losses_w: Sequence[float],
        motor_core_losses_w: Sequence[float],
        esc_loss_w: float,
        motor_propwash_mps: Sequence[float],
        battery_current_a: float,
        battery_r_int_ohm: float,
        battery_chemistry: BatteryChemistry = "LiPo",
        airspeed_mps: float = 0.0,
        air_density_kgm3: float = RHO_STD,
        ambient_temp_c: Optional[float] = None,
        solar_irradiance_wm2: Optional[float] = None,
        surface_albedo: Optional[float] = None,
    ) -> ThermalTelemetry:
        """Advance the 3-node coupled lumped RC thermal network by dt seconds."""
        dt = max(1e-5, float(dt))
        cfg = self.config
        if ambient_temp_c is not None and math.isfinite(ambient_temp_c):
            cfg.ambient_temp_c = float(ambient_temp_c)
        if solar_irradiance_wm2 is not None and math.isfinite(solar_irradiance_wm2):
            cfg.solar_irradiance_wm2 = max(0.0, float(solar_irradiance_wm2))
        if surface_albedo is not None and math.isfinite(surface_albedo):
            cfg.surface_albedo = float(np.clip(surface_albedo, 0.0, 0.98))

        t_amb = float(cfg.ambient_temp_c)
        rho_ratio = float(np.clip(air_density_kgm3 / RHO_STD, 0.25, 1.5))
        rho_conv = rho_ratio ** 0.70
        v_air = max(0.0, float(airspeed_mps))

        if not cfg.enabled:
            self.motor_temps_c[:] = t_amb
            self.esc_temp_c = t_amb
            self.battery_temp_c = t_amb
            self.compute_case_temp_c = t_amb + 2.0
            self.compute_junction_temp_c = t_amb + 5.0
            self._update_derating_and_throttle()
            self._last_telemetry = self._build_telemetry(
                air_density=air_density_kgm3,
                propwash_mps=0.0,
                airspeed_mps=v_air,
                solar_gain_w=0.0,
                motor_heat_w=0.0,
                copper_w=0.0,
                core_esc_w=0.0,
                motor_cool_w=0.0,
                batt_joule_w=0.0,
                batt_entropic_w=0.0,
                batt_cool_w=0.0,
                comp_cool_w=0.0,
            )
            return self._last_telemetry

        # Solar radiative heating (direct + ground-reflected albedo)
        eff_solar_wm2 = (
            float(cfg.solar_irradiance_wm2) * (1.0 + 0.30 * float(cfg.surface_albedo))
            if cfg.solar_heating_enabled else 0.0
        )
        total_solar_w = float(cfg.drone_solar_absorptivity) * eff_solar_wm2 * float(cfg.drone_exposed_area_m2)
        q_solar_motor_each = (0.25 * total_solar_w) / max(1, self.num_motors)
        q_solar_batt = 0.45 * total_solar_w
        q_solar_comp = 0.30 * total_solar_w

        # --- Node 1: Motor Windings + ESC ---
        n_m = self.num_motors
        cu_arr = np.zeros(n_m, dtype=np.float64)
        core_arr = np.zeros(n_m, dtype=np.float64)
        wash_arr = np.zeros(n_m, dtype=np.float64)
        for i in range(n_m):
            if i < len(motor_copper_losses_w):
                cu_arr[i] = max(0.0, float(motor_copper_losses_w[i]))
            if i < len(motor_core_losses_w):
                core_arr[i] = max(0.0, float(motor_core_losses_w[i]))
            if i < len(motor_propwash_mps):
                wash_arr[i] = max(0.0, float(motor_propwash_mps[i]))

        mean_wash = float(np.mean(wash_arr)) if n_m > 0 else 0.0
        esc_each = max(0.0, float(esc_loss_w)) / max(1, n_m)
        c_m = max(2.0, float(cfg.motor_thermal_capacitance_j_per_k))
        g_m_base = 1.0 / max(0.1, float(cfg.motor_r_th_ambient_k_per_w))

        total_motor_cool_w = 0.0
        for i in range(n_m):
            tm = float(self.motor_temps_c[i])
            q_in = cu_arr[i] + core_arr[i] + float(cfg.esc_thermal_share) * esc_each + q_solar_motor_each
            g_conv = g_m_base * rho_conv * (
                1.0
                + float(cfg.motor_propwash_cooling_gain) * (wash_arr[i] ** 0.75)
                + float(cfg.motor_airspeed_cooling_gain) * (v_air ** 0.75)
            )
            # Linearized radiative conductance around current temp
            tm_k = max(200.0, tm + T_KELVIN_OFFSET)
            tamb_k = max(200.0, t_amb + T_KELVIN_OFFSET)
            q_rad = 0.80 * STEFAN_BOLTZMANN * 0.0045 * (tm_k ** 4 - tamb_k ** 4)
            # Unconditionally stable exponential relaxation step
            t_eq = t_amb + (q_in - q_rad) / max(1e-4, g_conv)
            alpha_m = 1.0 - math.exp(-(g_conv / c_m) * dt)
            tm_new = tm + alpha_m * (t_eq - tm)
            self.motor_temps_c[i] = float(np.clip(tm_new, -70.0, 260.0))
            total_motor_cool_w += max(0.0, g_conv * (tm - t_amb) + q_rad)

        # ESC temperature lump (tracks ESC loss + motor ambient airflow)
        g_esc = (1.0 / 3.5) * rho_conv * (1.0 + 0.35 * (mean_wash ** 0.75) + 0.15 * (v_air ** 0.75))
        t_esc_eq = t_amb + (max(0.0, float(esc_loss_w)) * (1.0 - float(cfg.esc_thermal_share)) + 0.10 * total_solar_w) / max(1e-4, g_esc)
        alpha_esc = 1.0 - math.exp(-(g_esc / 25.0) * dt)
        self.esc_temp_c = float(np.clip(self.esc_temp_c + alpha_esc * (t_esc_eq - self.esc_temp_c), -70.0, 180.0))

        # --- Node 2: Battery Pack ---
        prof = CHEMISTRY_PROFILES[battery_chemistry]
        i_batt = max(0.0, float(battery_current_a))
        q_joule = i_batt * i_batt * max(1e-4, float(battery_r_int_ohm))
        tb_k = max(200.0, self.battery_temp_c + T_KELVIN_OFFSET)
        q_entropic = -i_batt * tb_k * prof.entropic_dv_dt  # positive exothermic when dU/dT < 0
        g_b_base = 1.0 / max(0.2, float(cfg.battery_r_th_ambient_k_per_w))
        v_eff_b = v_air + 0.40 * mean_wash
        g_b_amb = g_b_base * rho_conv * (1.0 + float(cfg.battery_airflow_cooling_gain) * (v_eff_b ** 0.75))
        g_cond = float(cfg.battery_cond_to_chassis_w_per_k)
        c_b = max(10.0, float(cfg.battery_thermal_capacitance_j_per_k))

        q_b_net_src = q_joule + q_entropic + q_solar_batt + g_cond * (self.compute_case_temp_c - t_amb)
        g_b_tot = g_b_amb + g_cond
        t_b_eq = t_amb + q_b_net_src / max(1e-4, g_b_tot)
        alpha_b = 1.0 - math.exp(-(g_b_tot / c_b) * dt)
        batt_cool_w = max(0.0, g_b_amb * (self.battery_temp_c - t_amb))
        self.battery_temp_c = float(np.clip(self.battery_temp_c + alpha_b * (t_b_eq - self.battery_temp_c), -65.0, 140.0))

        # --- Node 3: Onboard Computation Unit (NPU/GPU/SoC) ---
        self._update_derating_and_throttle()
        p_comp, util = self.compute_workload_power(self.compute_throttle_factor, self.compute_junction_temp_c)
        self.compute_power_w = p_comp
        self.compute_utilization = util

        # Cooling mode conductance multiplier for heatsink-to-ambient
        mode = cfg.compute_cooling_mode
        if mode == "active_fan":
            mode_mult = float(cfg.compute_fan_cooling_multiplier)
        elif mode == "propwash_ducted":
            mode_mult = 1.15 + 0.55 * (mean_wash ** 0.75)
        elif mode == "liquid_coldplate":
            mode_mult = 2.80
        else:
            mode_mult = 1.0

        g_ca_base = (1.0 / max(0.15, float(cfg.compute_r_th_ca_k_per_w))) * mode_mult
        g_ca = g_ca_base * rho_conv * (
            1.0
            + float(cfg.compute_propwash_coupling) * (mean_wash ** 0.75)
            + 0.14 * (v_air ** 0.75)
        )
        g_jc = 1.0 / max(0.05, float(cfg.compute_r_th_jc_k_per_w))
        c_comp = max(2.0, float(cfg.compute_thermal_capacitance_j_per_k))
        c_j = 0.22 * c_comp
        c_c = 0.78 * c_comp

        # Coupled 2-stage RC update (case first, then die junction)
        q_jc_flow = g_jc * (self.compute_junction_temp_c - self.compute_case_temp_c)
        g_c_tot = g_ca + g_cond
        t_c_eq = (g_ca * t_amb + g_cond * self.battery_temp_c + q_jc_flow + q_solar_comp) / max(1e-4, g_c_tot)
        alpha_c = 1.0 - math.exp(-(g_c_tot / c_c) * dt)
        comp_cool_w = max(0.0, g_ca * (self.compute_case_temp_c - t_amb))
        self.compute_case_temp_c = float(
            np.clip(self.compute_case_temp_c + alpha_c * (t_c_eq - self.compute_case_temp_c), -65.0, 145.0)
        )

        t_j_eq = self.compute_case_temp_c + p_comp / max(1e-4, g_jc)
        alpha_j = 1.0 - math.exp(-(g_jc / c_j) * dt)
        self.compute_junction_temp_c = float(
            np.clip(self.compute_junction_temp_c + alpha_j * (t_j_eq - self.compute_junction_temp_c), -65.0, 155.0)
        )

        # Recompute derating & thermal throttling from updated temperatures
        self._update_derating_and_throttle()

        self._last_telemetry = self._build_telemetry(
            air_density=air_density_kgm3,
            propwash_mps=mean_wash,
            airspeed_mps=v_air,
            solar_gain_w=total_solar_w,
            motor_heat_w=float(np.sum(cu_arr + core_arr) + float(cfg.esc_thermal_share) * float(esc_loss_w)),
            copper_w=float(np.sum(cu_arr)),
            core_esc_w=float(np.sum(core_arr) + float(esc_loss_w)),
            motor_cool_w=total_motor_cool_w,
            batt_joule_w=q_joule,
            batt_entropic_w=q_entropic,
            batt_cool_w=batt_cool_w,
            comp_cool_w=comp_cool_w,
        )
        return self._last_telemetry

    def _build_telemetry(
        self,
        *,
        air_density: float,
        propwash_mps: float,
        airspeed_mps: float,
        solar_gain_w: float,
        motor_heat_w: float,
        copper_w: float,
        core_esc_w: float,
        motor_cool_w: float,
        batt_joule_w: float,
        batt_entropic_w: float,
        batt_cool_w: float,
        comp_cool_w: float,
    ) -> ThermalTelemetry:
        cfg = self.config
        ci = cfg.compute_input
        max_m_temp = float(np.max(self.motor_temps_c)) if self.motor_temps_c.size > 0 else cfg.ambient_temp_c
        min_m_derate = float(np.min(self.motor_derating_factors)) if self.motor_derating_factors.size > 0 else 1.0

        burnout_risk = float(
            np.clip((max_m_temp - cfg.motor_derate_start_c) / max(1.0, cfg.motor_burnout_temp_c - cfg.motor_derate_start_c), 0.0, 1.0)
        )
        # Battery cold/hot derating indicators
        if self.battery_temp_c >= cfg.battery_cold_derate_c + 5.0:
            batt_cold = 1.0
        else:
            dt_c = (cfg.battery_cold_derate_c + 5.0) - self.battery_temp_c
            batt_cold = float(np.clip(math.exp(-0.0145 * dt_c - 0.00018 * dt_c * dt_c), 0.35, 1.0))

        if self.battery_temp_c <= cfg.battery_hot_derate_c:
            batt_hot = 1.0
        else:
            frac_h = (self.battery_temp_c - cfg.battery_hot_derate_c) / max(1.0, cfg.battery_runaway_c - cfg.battery_hot_derate_c)
            batt_hot = float(np.clip(1.0 - 0.85 * frac_h, 0.15, 1.0))

        runaway_risk = float(
            np.clip((self.battery_temp_c - cfg.battery_hot_derate_c) / max(1.0, cfg.battery_runaway_c - cfg.battery_hot_derate_c), 0.0, 1.0)
        )

        eff_tops = float(ci.peak_tops) * self.compute_throttle_factor
        base_lat = float(ci.base_inference_latency_ms)
        eff_lat = base_lat / max(0.10, self.compute_throttle_factor)
        throttled = self.compute_throttle_factor < 0.999

        warnings: List[str] = []
        state: ThermalFailsafeState = "nominal"
        if self.compute_junction_temp_c >= cfg.compute_shutdown_c or self.battery_temp_c >= cfg.battery_runaway_c or self.burned_out_motors:
            state = "critical_shutdown"
            if self.compute_junction_temp_c >= cfg.compute_shutdown_c:
                warnings.append(f"compute_thermal_shutdown ({self.compute_junction_temp_c:.1f}C)")
            if self.battery_temp_c >= cfg.battery_runaway_c:
                warnings.append(f"battery_thermal_runaway_risk ({self.battery_temp_c:.1f}C)")
            if self.burned_out_motors:
                warnings.append(f"motor_burnout ({self.burned_out_motors})")
        elif min_m_derate < 0.999 or batt_hot < 0.999:
            state = "derating"
            if min_m_derate < 0.999:
                warnings.append(f"motor_thermal_derating ({max_m_temp:.1f}C)")
            if batt_hot < 0.999:
                warnings.append(f"battery_hot_derating ({self.battery_temp_c:.1f}C)")
        elif throttled:
            state = "throttling"
            warnings.append(f"compute_thermal_throttling ({self.compute_junction_temp_c:.1f}C, {self.compute_throttle_factor*100:.0f}% TOPS)")
        elif (
            max_m_temp >= cfg.motor_derate_start_c - 15.0
            or self.compute_junction_temp_c >= cfg.compute_throttle_start_c - 10.0
            or self.battery_temp_c >= cfg.battery_hot_derate_c - 8.0
        ):
            state = "warm"

        if self.battery_temp_c < cfg.battery_cold_derate_c:
            warnings.append(f"battery_cold_derating ({self.battery_temp_c:.1f}C)")

        return ThermalTelemetry(
            ambient_temp_c=round(cfg.ambient_temp_c, 2),
            air_density_kgm3=round(air_density, 4),
            solar_irradiance_wm2=round(cfg.solar_irradiance_wm2, 1),
            solar_heat_gain_w=round(solar_gain_w, 2),
            propwash_mps=round(propwash_mps, 2),
            airspeed_mps=round(airspeed_mps, 2),
            motor_temp_c=round(max_m_temp, 2),
            motor_temps_c=[round(float(t), 2) for t in self.motor_temps_c.tolist()],
            esc_temp_c=round(self.esc_temp_c, 2),
            motor_heat_w=round(motor_heat_w, 2),
            motor_copper_loss_w=round(copper_w, 2),
            motor_core_esc_loss_w=round(core_esc_w, 2),
            motor_cooling_w=round(motor_cool_w, 2),
            motor_derating_factor=round(min_m_derate, 4),
            motor_burnout_risk=round(burnout_risk, 4),
            burned_out_motors=list(self.burned_out_motors),
            battery_temp_c=round(self.battery_temp_c, 2),
            battery_joule_heat_w=round(batt_joule_w, 2),
            battery_entropic_heat_w=round(batt_entropic_w, 2),
            battery_cooling_w=round(batt_cool_w, 2),
            battery_cold_derating=round(batt_cold, 4),
            battery_hot_derating=round(batt_hot, 4),
            battery_thermal_runaway_risk=round(runaway_risk, 4),
            compute_junction_temp_c=round(self.compute_junction_temp_c, 2),
            compute_case_temp_c=round(self.compute_case_temp_c, 2),
            compute_power_w=round(self.compute_power_w, 2),
            compute_utilization=round(self.compute_utilization, 4),
            compute_cooling_w=round(comp_cool_w, 2),
            compute_throttled=throttled,
            compute_throttle_factor=round(self.compute_throttle_factor, 4),
            effective_tops=round(eff_tops, 2),
            base_inference_latency_ms=round(base_lat, 3),
            effective_inference_latency_ms=round(eff_lat, 3),
            added_latency_ms=round(self.added_latency_ms, 3),
            thermal_state=state,
            thermal_warnings=warnings,
        )

    def get_telemetry(self) -> ThermalTelemetry:
        return self._last_telemetry

    def to_dict(self) -> Dict[str, Any]:
        return self._last_telemetry.model_dump()


__all__ = [
    "ThermalModel",
    "compute_input_from_robot",
    "thermal_config_from_robot_and_env",
]
