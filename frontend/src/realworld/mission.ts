import type { EnvironmentSpec, MissionPoint, RobotSpec } from '@/types/dronelab'

export function isGroundRobot(robot: RobotSpec): boolean {
  return ['ugv_rover', 'quadruped', 'humanoid'].includes(robot.category)
}

export function defaultMissionClearance(robot: RobotSpec): number {
  if (isGroundRobot(robot) || robot.category === 'usv_surface') return 0
  const span = Math.max(...robot.dimensions_m.map(Math.abs))
  return robot.category === 'auv_underwater' ? Math.max(2.5, span) : Math.max(3, 2 * span)
}

export function missionPointFromSurface(
  robot: RobotSpec, env: EnvironmentSpec, east: number, north: number, ground: number, clearance: number,
): MissionPoint {
  const datum = env.physics.water_level_m
  const offset = clearance || defaultMissionClearance(robot)
  const marine = (env.source_metadata?.bathymetry as { has_marine?: boolean } | undefined)?.has_marine
  let up = ground + offset
  if (robot.category === 'auv_underwater' && env.physics.water_enabled) {
    const rating = Number(robot.structure_profile?.depth_rating_m) || 100
    up = Math.max(up, datum - rating + Math.min(20, 0.1 * rating))
    up = Math.min(up, datum - robot.dimensions_m[2] * 0.5 - 0.15)
  } else if (!isGroundRobot(robot) && robot.category !== 'usv_surface' && marine) {
    up = Math.max(ground, datum) + offset
  }
  return [east, north, up].map((value) => Number(value.toFixed(2))) as MissionPoint
}
