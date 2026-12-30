"""6-DoF RK4 multi-domain PhysicsEngine for aerial, ground, legged, and underwater robots.

Coordinate Convention (ENU right-handed):
- +X: East / Forward (at identity quaternion [1, 0, 0, 0])
- +Y: North / Left
- +Z: Up
- Quaternion: scalar-first [w, x, y, z]
- Terrain heightfield: row-major grid_size x grid_size over x,y in [-size_m/2, +size_m/2],
  index = row * grid_size + col, col -> x, row -> y.
  (Frontend Three.js maps physics [x, y, z] -> Three.js [x, z, -y].)
"""

from __future__ import annotations

import logging
import math
from collections import deque
from typing import TYPE_CHECKING, Any, Deque, Dict, List, Optional, Tuple

import numpy as np

from backend.physics.collision_bounds import CONTACT_EPS_M, OrientedBox, sweep_sphere
from backend.physics.collision_mesh import MeshCollider
from backend.physics.constants import (
    DRYDEN_TAU_S,
    FIXED_CONTROL_DT,
    G0,
    MAX_ANG_VEL_RADS,
    MAX_LIN_VEL_MPS,
    MIN_MOTOR_TAU_S,
    MIN_ROBOT_MASS_KG,
    RHO_STD,
)
from backend.physics.control_mixer import (
    ControlMixer,
    _quat_to_euler,
    _quat_to_rotmat,
    compute_derived_metrics,
)
from backend.physics.battery import BatteryManagementSystem
from backend.physics.incidents import IncidentManager
from backend.physics.marine import MarineCraft, MarineNavigationSensors, WaterSample, water_optics
from backend.physics.navigation import plan_leg
from backend.physics.propulsion import motor_target_speed
from backend.physics.sensors import SensorSuite, range_ray_count, range_ray_directions
from backend.physics.thermal import ThermalModel
from backend.schemas.battery_thermal import (
    BatteryConfig,
    EarthThermalConditions,
    OnboardComputeThermalInput,
    ThermalConfig,
)
from backend.schemas.models import EnvironmentSpec, RobotSpec, SimFrame, SimStateSnapshot

if TYPE_CHECKING:
    from backend.gis.realworld.collision import RealWorldCollisionWorld
    from backend.gis.realworld.terrain import TerrainSampler

logger = logging.getLogger("dronelab.physics.engine")


def _quat_normalize(q: np.ndarray) -> np.ndarray:
    if not np.all(np.isfinite(q)):
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    n = float(np.linalg.norm(q))
    if n < 1e-12:
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    return q / n


def _quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ],
        dtype=np.float64,
    )


def _quat_derivative(q: np.ndarray, omega_body: np.ndarray) -> np.ndarray:
    omega_q = np.array([0.0, omega_body[0], omega_body[1], omega_body[2]], dtype=np.float64)
    return 0.5 * _quat_mul(q, omega_q)


def compute_air_density(temp_c: float, pressure_hpa: float, humidity_pct: float) -> float:
    """Compute moist air density (kg/m^3) via ISA/Buck saturation vapor pressure."""
    T_k = max(200.0, temp_c + 273.15)
    p_pa = max(1000.0, pressure_hpa * 100.0)
    rh = float(np.clip(humidity_pct, 0.0, 100.0)) / 100.0
    # Tetens equation for saturation vapor pressure (Pa)
    p_sat = 610.78 * math.exp((17.27 * temp_c) / max(1.0, temp_c + 237.3))
    p_v = rh * p_sat
    p_d = max(100.0, p_pa - p_v)
    return float(p_d / (287.058 * T_k) + p_v / (461.495 * T_k))


def _ensure_pd_inertia(matrix_like: List[List[float]], mass_kg: float, dims: List[float]) -> np.ndarray:
    """Keep valid measured inertias and use the box estimate for a singular or invalid tensor."""
    try:
        mat = np.array(matrix_like, dtype=np.float64)
        if mat.shape == (3, 3) and np.all(np.isfinite(mat)):
            mat = 0.5 * mat + 0.5 * mat.T
            eigvals = np.linalg.eigvalsh(mat)
            if eigvals[0] >= max(1e-10, eigvals[-1] * 1e-6):
                return mat
    except (TypeError, ValueError, np.linalg.LinAlgError):
        pass

    dx, dy, dz = np.maximum(dims[:3], 0.01)
    inertia = mass_kg / 12.0 * np.array([dy * dy + dz * dz, dx * dx + dz * dz, dx * dx + dy * dy])
    return np.diag(np.maximum(inertia, 1e-10))


class PhysicsEngine:
    """Real-time 6-DoF RK4 multi-domain simulator coupled tightly to RobotSpec & EnvironmentSpec."""

    def __init__(self, robot: RobotSpec, env: EnvironmentSpec) -> None:
        self.robot: RobotSpec = robot
        self.env: EnvironmentSpec = env
        self._rng = np.random.default_rng(42)

        # Derived state cached on robot update
        self._I = np.eye(3, dtype=np.float64)
        self._I_inv = np.eye(3, dtype=np.float64)
        self.mixer = ControlMixer(robot)
        self.incidents = IncidentManager(env.incidents, num_motors=max(1, len(robot.actuators)))
        self.sensors = SensorSuite(robot.sensors, seed=42)

        # Terrain & collision caches (synthetic heightfield, real-world GIS, custom 3D mesh)
        self._heights: np.ndarray = np.zeros((2, 2), dtype=np.float64)
        self._grid_size: int = 2
        self._terrain_size: float = 200.0
        self._half_size: float = 100.0
        self._half_w: float = 100.0
        self._half_h: float = 100.0
        self._cell_m: float = 200.0
        self._rw_scene: Optional[Dict[str, Any]] = None
        self._rw_sampler: Optional[TerrainSampler] = None
        self._rw_collision: Optional[RealWorldCollisionWorld] = None
        self._mesh_collider: Optional[MeshCollider] = None
        self._marine: Optional[MarineCraft] = None
        self._marine_navigation = MarineNavigationSensors()
        self._marine_sensors: Dict[str, Any] = {}
        self.marine_randomization: Dict[str, Any] = {}
        self._marine_surge = np.zeros(3)

        # Dynamic state
        self.t: float = 0.0
        self.pos = np.zeros(3, dtype=np.float64)
        self.vel = np.zeros(3, dtype=np.float64)
        self.quat = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
        self.omega = np.zeros(3, dtype=np.float64)
        self.motor_omegas = np.zeros(max(1, len(robot.actuators)), dtype=np.float64)
        self.actuator_outputs = np.zeros(max(1, len(robot.actuators)), dtype=np.float64)
        self.prev_action = np.zeros(self.action_dim, dtype=np.float64)
        self.prev_prev_action = np.zeros(self.action_dim, dtype=np.float64)
        self.last_jerk: float = 0.0
        self.last_action_accel: float = 0.0
        self._last_acc_world = np.zeros(3, dtype=np.float64)
        self.contact_count: int = 0
        self.contact_impulse_n_s: float = 0.0

        # Sim2Real overrides and transport latency
        self._hide_wind_in_obs: bool = False
        self._action_delay_ms_override: Optional[float] = None
        self._obs_delay_ms_override: Optional[float] = None
        self._sensor_noise_scale: float = 1.0
        self._action_queue: Deque[Tuple[float, np.ndarray]] = deque()
        self._applied_action = np.zeros(self.action_dim, dtype=np.float64)
        self._obs_queue: Deque[Tuple[float, np.ndarray]] = deque()
        self._latest_obs: np.ndarray = np.zeros(self.obs_dim, dtype=np.float32)
        self._delayed_obs: np.ndarray = np.zeros(self.obs_dim, dtype=np.float32)
        self.last_action_delay_ms: float = 0.0
        self.last_obs_delay_ms: float = 0.0

        # Power / Battery Management System & Multi-Node Thermal Model
        self.bms: BatteryManagementSystem = BatteryManagementSystem.from_robot(
            robot, ambient_temp_c=float(env.physics.temperature_c)
        )
        self.thermal: ThermalModel = ThermalModel.from_robot_and_env(robot, env)
        self._earth_thermal: Optional[EarthThermalConditions] = None
        self._include_thermo_obs: bool = False
        self._last_battery_failsafe: str = "nominal"
        self._last_thermal_state: str = "nominal"
        n_act_init = max(1, len(robot.actuators))
        self._motor_copper_losses: np.ndarray = np.zeros(n_act_init, dtype=np.float64)
        self._motor_core_losses: np.ndarray = np.zeros(n_act_init, dtype=np.float64)
        self._motor_propwash_mps: np.ndarray = np.zeros(n_act_init, dtype=np.float64)
        self._last_propulsion_power_w: float = 0.0
        self.power_w: float = float(self.bms.power_w)

        # Wind turbulence (Dryden 1st-order colored noise state)
        self._turb_state = np.zeros(3, dtype=np.float64)
        self.current_wind = np.array(env.physics.wind_mps[:3], dtype=np.float64)

        # Navigation & status
        self.goal_index: int = 0
        self.task_completed: bool = False
        self.waypoints_completed: int = 0
        self.total_waypoints: int = 0
        self._mission_cache = None
        self._mission_cursor: int = 0
        self.crashed: bool = False
        self.crash_reason: str = ""
        self.in_water: bool = False
        self.grounded: bool = False
        self.gps_jammed: bool = False
        self.failed_motors: List[int] = []
        self.min_incident_dist: float = 999.0

        # LiDAR cache
        self.lidar_ranges: np.ndarray = np.full(self._lidar_ray_count(), self._lidar_max_range(), dtype=np.float64)
        self.lidar_rays_world: List[List[float]] = []

        # Trajectory ring buffer
        self.trajectory: List[List[float]] = []
        self._last_events: List[Dict[str, Any]] = []
        self._effective_rho: float = RHO_STD

        self._rebuild_robot_cache()
        self._rebuild_env_cache()
        self.reset(seed=42)

    def _lidar_ray_count(self) -> int:
        return range_ray_count(self.robot.sensors)

    def _lidar_max_range(self) -> float:
        return float(max(2.0, self.robot.sensors.lidar_max_range_m))

    @property
    def battery_soc(self) -> float:
        return float(self.bms.soc)

    @battery_soc.setter
    def battery_soc(self, value: float) -> None:
        self.bms.soc = float(np.clip(value, 0.0, 1.0))
        self.bms.ocv_v = self.bms.compute_ocv_v(self.bms.soc)
        self.bms._evaluate_failsafe()
        self.bms._last_telemetry = self.bms._build_telemetry()

    @property
    def battery_voltage_v(self) -> float:
        return float(self.bms.terminal_voltage_v)

    @battery_voltage_v.setter
    def battery_voltage_v(self, value: float) -> None:
        self.bms.terminal_voltage_v = float(max(0.5, value))
        self.bms._evaluate_failsafe()
        self.bms._last_telemetry = self.bms._build_telemetry()

    @property
    def total_mass(self) -> float:
        delta = self.bms.mass_delta_kg if hasattr(self, "bms") else 0.0
        return max(MIN_ROBOT_MASS_KG, float(self.robot.mass_kg) + float(self.robot.payload_kg) + float(delta))

    @property
    def body_radius(self) -> float:
        dims = self.robot.dimensions_m
        return float(max(0.12, 0.42 * max(dims[0], dims[1], dims[2])))

    @property
    def body_half_height(self) -> float:
        return float(max(0.08, 0.5 * self.robot.dimensions_m[2]))

    @property
    def obstacle_radius_m(self) -> float:
        """Conservative radius around the center of mass for civilian obstacle contacts."""
        return self._obstacle_radius_m

    @property
    def action_dim(self) -> int:
        return self.mixer.action_dim()

    @property
    def obs_dim(self) -> int:
        # 3 (rel goal) + 3 (vel) + 3 (rot rpy) + 3 (omega) + 3 (wind) + 1 (batt) + 1 (alt_agl) + 1 (in_water) + lidar_rays
        # (+ 8 normalized battery/thermal features when include_thermo_obs is enabled)
        extra = 8 if getattr(self, "_include_thermo_obs", False) else 0
        return 18 + self._lidar_ray_count() + extra

    def _rebuild_robot_cache(self) -> None:
        self._mission_cache = None
        if self.robot.derived_metrics is None:
            self.robot = self.robot.model_copy(
                update={"derived_metrics": compute_derived_metrics(self.robot)}
            )
        self._I = _ensure_pd_inertia(
            self.robot.inertia_matrix,
            self.total_mass,
            self.robot.dimensions_m,
        )
        self._I_inv = np.linalg.inv(self._I)
        self._obstacle_radius_m = self.body_radius
        self._max_rotor_diameter_m = max((act.prop_diameter_m for act in self.robot.actuators if act.type == "rotor"), default=0.0)
        if self._is_aerial_robot():
            com = np.array(self.robot.com_offset_m[:3])
            body_extent = 0.5 * np.abs(self.robot.dimensions_m[:3]) + np.abs(com)
            self._obstacle_radius_m = max(0.015, float(np.linalg.norm(body_extent)))
            for rotor in self.robot.actuators:
                if rotor.type == "rotor":
                    hub = np.array(rotor.position[:3]) - com
                    rim = float(np.linalg.norm(hub)) + 0.5 * max(0.0, rotor.prop_diameter_m)
                    self._obstacle_radius_m = max(self._obstacle_radius_m, rim)
        self.mixer = ControlMixer(self.robot)
        self.sensors = SensorSuite(self.robot.sensors, seed=42)
        self._marine = MarineCraft(self.robot) if self.robot.category in ("auv_underwater", "usv_surface") else None
        self.marine_randomization = {}
        n_act = max(1, len(self.robot.actuators))
        self.motor_omegas = np.zeros(n_act, dtype=np.float64)
        self.actuator_outputs = np.zeros(n_act, dtype=np.float64)
        self.prev_action = np.zeros(self.action_dim, dtype=np.float64)
        self.prev_prev_action = np.zeros(self.action_dim, dtype=np.float64)
        self.incidents.num_motors = n_act
        self.bms = BatteryManagementSystem.from_robot(
            self.robot, ambient_temp_c=float(self.env.physics.temperature_c)
        )
        self.thermal = ThermalModel.from_robot_and_env(self.robot, self.env)
        self._motor_copper_losses = np.zeros(n_act, dtype=np.float64)
        self._motor_core_losses = np.zeros(n_act, dtype=np.float64)
        self._motor_propwash_mps = np.zeros(n_act, dtype=np.float64)
        self._build_lidar_directions()
        self._latest_obs = np.zeros(self.obs_dim, dtype=np.float32)
        self._delayed_obs = np.zeros(self.obs_dim, dtype=np.float32)

    def _rebuild_env_cache(self) -> None:
        self._mission_cache = None
        obstacles = [*self.env.buildings, *self.env.marine_obstacles]
        self._building_boxes = [OrientedBox.from_building(obstacle) for obstacle in obstacles]
        self._building_lower = np.array([box.lower for box in self._building_boxes]).reshape(-1, 3)
        self._building_upper = np.array([box.upper for box in self._building_boxes]).reshape(-1, 3)
        if self.env.real_world_scene_id:
            from backend.gis.realworld.builder import load_realworld_sampler_and_collision

            scene, sampler, collision = load_realworld_sampler_and_collision(self.env.real_world_scene_id)
            self._rw_scene = scene
            self._rw_sampler = sampler
            self._rw_collision = collision
            self._grid_size = max(sampler.rows, sampler.cols)
            self._terrain_size = max(sampler.width_m, sampler.height_m)
            self._half_w = sampler.half_w
            self._half_h = sampler.half_h
            self._half_size = max(sampler.half_w, sampler.half_h)
            self._cell_m = min(sampler.dx, sampler.dy)
            self._heights = np.zeros((2, 2), dtype=np.float64)
        else:
            self._rw_scene = None
            self._rw_sampler = None
            self._rw_collision = None
            ter = self.env.terrain
            g = max(2, int(ter.grid_size))
            self._grid_size = g
            self._terrain_size = max(10.0, float(ter.size_m))
            self._half_size = 0.5 * self._terrain_size
            self._half_w = self._half_size
            self._half_h = self._half_size
            self._cell_m = self._terrain_size / float(g - 1)
            if len(ter.heights) == g * g:
                self._heights = np.array(ter.heights, dtype=np.float64).reshape((g, g))
            else:
                self._heights = np.zeros((g, g), dtype=np.float64)

        p = self.env.physics
        self._effective_rho = (
            float(p.air_density_kgm3)
            if abs(p.air_density_kgm3 - RHO_STD) > 0.02
            else compute_air_density(p.temperature_c, p.pressure_hpa, p.humidity_pct)
        )
        self._earth_thermal = self.env.earth_thermal
        meta = self.env.source_metadata if isinstance(self.env.source_metadata, dict) else {}
        if self._earth_thermal is None and isinstance(meta.get("earth_thermal"), dict):
            try:
                self._earth_thermal = EarthThermalConditions(**meta["earth_thermal"])
            except ValueError:
                self._earth_thermal = None
        if self._earth_thermal is not None:
            self.thermal.apply_earth_thermal(self._earth_thermal)
        else:
            self.thermal.config.ambient_temp_c = float(p.temperature_c)
            self.thermal.config.solar_irradiance_wm2 = {
                "night": 0.0, "overcast": 180.0, "fog": 180.0, "rain": 180.0,
            }.get(self.env.weather, 550.0)
        self.incidents.set_incidents(
            self.env.incidents, num_motors=max(1, len(self.robot.actuators))
        )
        self._mesh_collider = None
        if self.env.world_asset_url:
            try:
                self._mesh_collider = MeshCollider.from_asset_url(self.env.world_asset_url)
            except Exception as exc:
                logger.warning(
                    "Unable to build MeshCollider for world_asset_url=%r: %s",
                    self.env.world_asset_url,
                    exc,
                )

    def _build_lidar_directions(self) -> None:
        self._lidar_dirs_body = range_ray_directions(self.robot.sensors)

    def set_robot(self, robot: RobotSpec) -> None:
        self.robot = robot
        self._rebuild_robot_cache()
        self.reset()

    def set_environment(self, env: EnvironmentSpec) -> None:
        self.env = env
        self._rebuild_env_cache()
        self.reset()

    def set_battery_config(self, cfg: BatteryConfig) -> None:
        self.bms.set_config(cfg, ambient_temp_c=float(self.thermal.config.ambient_temp_c))
        self._I = _ensure_pd_inertia(
            self.robot.inertia_matrix,
            self.total_mass,
            self.robot.dimensions_m,
        )
        self._I_inv = np.linalg.inv(self._I)
        self._sync_flight_allocator()

    def set_thermal_config(self, cfg: ThermalConfig) -> None:
        self.thermal.set_config(cfg)

    def set_compute_thermal_input(self, compute_input: OnboardComputeThermalInput) -> None:
        self.thermal.set_compute_input(compute_input)

    def set_earth_thermal(self, cond: EarthThermalConditions) -> None:
        self._earth_thermal = cond
        self.env.earth_thermal = cond
        self.thermal.apply_earth_thermal(cond)
        self._effective_rho = float(cond.air_density_kgm3)
        self.env.physics.temperature_c = float(cond.ambient_temp_c)
        self.env.physics.pressure_hpa = float(cond.pressure_hpa)
        self.env.physics.humidity_pct = float(cond.humidity_pct)
        self.env.physics.air_density_kgm3 = float(cond.air_density_kgm3)
        self.env.physics.wind_mps = list(cond.wind_mps)
        self._sync_flight_allocator()

    def _rotor_density_scale(self) -> float:
        return max(0.05, self._effective_rho / RHO_STD) if self.env.physics.air_density_thrust_scaling else 1.0

    def _sync_flight_allocator(self) -> None:
        self.mixer.set_flight_environment(
            self.total_mass * self.env.physics.gravity_mps2, self._rotor_density_scale(),
            inertia_diagonal_kgm2=np.diag(self._I),
        )

    def set_include_thermo_obs(self, enabled: bool) -> None:
        self._include_thermo_obs = bool(enabled)
        self._latest_obs = np.zeros(self.obs_dim, dtype=np.float32)
        self._delayed_obs = np.zeros(self.obs_dim, dtype=np.float32)
        self._obs_queue.clear()

    def get_battery_telemetry(self) -> Dict[str, Any]:
        return self.bms.to_dict()

    def get_thermal_telemetry(self) -> Dict[str, Any]:
        return self.thermal.to_dict()

    def get_earth_thermal(self) -> Optional[Dict[str, Any]]:
        return self._earth_thermal.model_dump() if self._earth_thermal is not None else None

    def get_battery_thermal_obs(self) -> np.ndarray:
        """Return 8 normalized battery + multi-node thermal features for RL/control."""
        bt = self.bms.get_telemetry()
        tt = self.thermal.get_telemetry()
        fs_map = {"nominal": 0.0, "low_warning": 0.25, "critical_rtl": 0.5, "forced_land": 0.75, "cutoff": 1.0}
        v_norm = float(np.clip(bt.terminal_voltage_v / max(1.0, bt.nominal_voltage_v), 0.0, 1.5))
        c_norm = float(np.clip(bt.c_rate / max(1.0, self.bms.config.c_rating), 0.0, 2.0))
        tb_norm = float(np.clip((tt.battery_temp_c - 20.0) / 60.0, -1.5, 2.0))
        tm_norm = float(np.clip((tt.motor_temp_c - 20.0) / 140.0, -1.0, 2.0))
        tc_norm = float(np.clip((tt.compute_junction_temp_c - 20.0) / 90.0, -1.0, 2.0))
        return np.array(
            [
                v_norm,
                c_norm,
                tb_norm,
                tm_norm,
                tc_norm,
                float(tt.compute_throttle_factor),
                float(tt.motor_derating_factor),
                float(fs_map.get(bt.failsafe_state, 0.0)),
            ],
            dtype=np.float32,
        )

    def terrain_height(self, x: float, y: float) -> float:
        """Height on the same triangle as the renderer."""
        if self._rw_sampler is not None:
            return self._rw_sampler.height_at(x, y)
        u = (x + self._half_size) / self._cell_m
        v = (y + self._half_size) / self._cell_m
        g = self._grid_size
        u = float(np.clip(u, 0.0, g - 1.0001))
        v = float(np.clip(v, 0.0, g - 1.0001))
        c0 = int(math.floor(u))
        r0 = int(math.floor(v))
        c1 = min(g - 1, c0 + 1)
        r1 = min(g - 1, r0 + 1)
        fu = u - c0
        fv = v - r0
        h00 = self._heights[r0, c0]
        h10 = self._heights[r0, c1]
        h01 = self._heights[r1, c0]
        h11 = self._heights[r1, c1]
        if fu >= fv:
            return float(h00 + fu * (h10 - h00) + fv * (h11 - h10))
        return float(h00 + fu * (h11 - h01) + fv * (h01 - h00))

    def heights_at(self, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
        """Vectorized heightfield triangle sampling."""
        if self._rw_sampler is not None:
            return self._rw_sampler.heights_at(xs, ys)
        xs_a = np.asarray(xs, dtype=np.float64)
        ys_a = np.asarray(ys, dtype=np.float64)
        g = self._grid_size
        u = np.clip((xs_a + self._half_size) / self._cell_m, 0.0, float(g - 1.0001))
        v = np.clip((ys_a + self._half_size) / self._cell_m, 0.0, float(g - 1.0001))
        c0 = np.floor(u).astype(np.int64)
        r0 = np.floor(v).astype(np.int64)
        c1 = np.minimum(g - 1, c0 + 1)
        r1 = np.minimum(g - 1, r0 + 1)
        fu = u - c0
        fv = v - r0
        h00 = self._heights[r0, c0]
        h10 = self._heights[r0, c1]
        h01 = self._heights[r1, c0]
        h11 = self._heights[r1, c1]
        return h00 + np.where(fu >= fv, fu * (h10 - h00) + fv * (h11 - h10),
                               fu * (h11 - h01) + fv * (h01 - h00))

    def terrain_normal(self, x: float, y: float) -> np.ndarray:
        """Unit surface normal from central finite differences on H(x, y), or TerrainSampler."""
        if self._rw_sampler is not None:
            return self._rw_sampler.normal_at(x, y)
        eps = max(0.25, self._cell_m * 0.5)
        dhdx = (self.terrain_height(x + eps, y) - self.terrain_height(x - eps, y)) / (2.0 * eps)
        dhdy = (self.terrain_height(x, y + eps) - self.terrain_height(x, y - eps)) / (2.0 * eps)
        n = np.array([-dhdx, -dhdy, 1.0], dtype=np.float64)
        return n / max(1e-9, float(np.linalg.norm(n)))

    def _surface_height_at(self, x: float, y: float, current_z: Optional[float] = None) -> float:
        """Return traversable surface height (bridge deck if available, else terrain height)."""
        if self._rw_collision is not None and hasattr(self._rw_collision, "surface_height_at"):
            try:
                val = (
                    self._rw_collision.surface_height_at(x, y)
                    if current_z is None
                    else self._rw_collision.surface_height_at(x, y, current_z)
                )
            except TypeError:
                val = self._rw_collision.surface_height_at(x, y)
            if val is not None and math.isfinite(float(val)):
                return float(val)
        return self.terrain_height(x, y)

    def _is_amphibious(self) -> bool:
        sp = self.robot.structure_profile if isinstance(self.robot.structure_profile, dict) else {}
        return bool(sp.get("amphibious")) or ("amphibious" in str(self.robot.name or "").lower())

    def _is_aerial_robot(self) -> bool:
        return self.robot.category not in ("ugv_rover", "quadruped", "humanoid", "auv_underwater", "usv_surface")

    def _body_tilt_rad(self) -> float:
        qx, qy = float(self.quat[1]), float(self.quat[2])
        return math.acos(float(np.clip(1.0 - 2.0 * (qx * qx + qy * qy), -1.0, 1.0)))

    def _compute_domain_context(self) -> Dict[str, Any]:
        """Compute multi-domain marine/urban/surface telemetry without changing obs_dim."""
        cat = self.robot.category
        if cat in ("auv_underwater", "usv_surface"):
            robot_domain = "marine"
        elif cat == "humanoid":
            robot_domain = "humanoid"
        elif cat == "quadruped":
            robot_domain = "quadruped"
        elif cat == "ugv_rover":
            robot_domain = "av_ground"
        else:
            robot_domain = "aerial"

        px, py, pz = float(self.pos[0]), float(self.pos[1]), float(self.pos[2])
        th = self.terrain_height(px, py)
        over_w, w_lvl, _ = self.water_level_at(px, py)
        rho_w = float(self.env.physics.water_density_kgm3)
        g_mps2 = float(self.env.physics.gravity_mps2)
        if over_w and pz < w_lvl:
            depth_m = max(0.0, w_lvl - pz)
            hydrostatic_pressure_bar = 1.01325 + (rho_w * g_mps2 * depth_m) / 1e5
            altitude_above_seabed_m = max(0.0, pz - th)
        else:
            depth_m = 0.0
            hydrostatic_pressure_bar = 1.01325
            altitude_above_seabed_m = max(0.0, pz - th)

        on_road = False
        on_sidewalk = False
        on_bridge = False
        road_offset_m = 0.0
        road_class = ""
        env_domain = ""

        if self._rw_collision is not None and hasattr(self._rw_collision, "road_context_at"):
            try:
                rctx = self._rw_collision.road_context_at(px, py)
            except Exception:
                rctx = None
            if isinstance(rctx, dict):
                on_road = bool(rctx.get("on_road", False))
                on_sidewalk = bool(rctx.get("on_sidewalk", False))
                on_bridge = bool(rctx.get("on_bridge", False))
                road_offset_m = float(rctx.get("road_offset_m", 0.0) or 0.0)
                road_class = str(rctx.get("road_class", "") or "")
                if not env_domain and rctx.get("env_domain"):
                    env_domain = str(rctx["env_domain"])

        if self._rw_collision is not None and hasattr(self._rw_collision, "marine_context_at"):
            try:
                mctx = self._rw_collision.marine_context_at(px, py, pz)
            except TypeError:
                try:
                    mctx = self._rw_collision.marine_context_at(px, py)
                except Exception:
                    mctx = None
            except Exception:
                mctx = None
            if isinstance(mctx, dict):
                if mctx.get("env_domain"):
                    env_domain = str(mctx["env_domain"])
                elif mctx.get("domain"):
                    env_domain = str(mctx["domain"])

        if not env_domain:
            meta = self.env.source_metadata if isinstance(self.env.source_metadata, dict) else {}
            rw_bathy = (self._rw_scene or {}).get("bathymetry") if isinstance(self._rw_scene, dict) else None
            rw_urban = (self._rw_scene or {}).get("urban_profile") if isinstance(self._rw_scene, dict) else None
            meta_domain = str(meta.get("domain", "") or "").strip()
            if meta_domain:
                env_domain = meta_domain
            elif isinstance(rw_bathy, dict) and (rw_bathy.get("has_marine") or float(rw_bathy.get("ocean_fraction", 0.0) or 0.0) >= 0.5):
                env_domain = "marine"
            elif isinstance(rw_urban, dict) and int(rw_urban.get("building_count", 0) or 0) >= 8:
                env_domain = "urban"
            elif self.env.physics.water_enabled or any(str(wz.kind).lower() in ("ocean", "sea", "marine", "trench") for wz in self.env.water_zones):
                env_domain = "marine"
            elif len(self.env.buildings) >= 8 or on_road or on_sidewalk:
                env_domain = "urban"
            else:
                env_domain = "terrain"

        if on_bridge:
            eps = 0.5
            dhdx = (self._surface_height_at(px + eps, py, pz) - self._surface_height_at(px - eps, py, pz)) / (2.0 * eps)
            dhdy = (self._surface_height_at(px, py + eps, pz) - self._surface_height_at(px, py - eps, pz)) / (2.0 * eps)
            n_surf = np.array([-dhdx, -dhdy, 1.0], dtype=np.float64)
            n_surf /= max(1e-9, float(np.linalg.norm(n_surf)))
            surface_slope_deg = math.degrees(math.acos(float(np.clip(n_surf[2], -1.0, 1.0))))
        else:
            n_ter = self.terrain_normal(px, py)
            surface_slope_deg = math.degrees(math.acos(float(np.clip(n_ter[2], -1.0, 1.0))))

        ctx = {
            "robot_domain": robot_domain,
            "env_domain": env_domain,
            "depth_m": round(depth_m, 3),
            "altitude_above_seabed_m": round(altitude_above_seabed_m, 3),
            "hydrostatic_pressure_bar": round(hydrostatic_pressure_bar, 4),
            "surface_slope_deg": round(surface_slope_deg, 2),
            "on_road": on_road,
            "on_sidewalk": on_sidewalk,
            "on_bridge": on_bridge,
            "road_offset_m": round(road_offset_m, 3),
            "road_class": road_class,
        }
        if self._marine is not None:
            water = self._marine_water(self.pos, _quat_to_rotmat(self.quat))
            ctx.update(
                depth_m=round(water.depth, 3),
                surface_craft=self._marine.surface,
                hull_height_m=self.robot.dimensions_m[2],
                water_temperature_c=round(water.temperature_c, 2),
                wave_height_m=self.env.physics.wave_height_m,
                water_level_z=round(water.level, 3) if water.wet else None,
                water_density_kgm3=round(water.density, 3),
                water_current_mps=np.round(water.current if water.fraction > 0 else np.zeros(3), 3).tolist(),
                hull_submerged_fraction=round(water.fraction, 4),
                depth_rating_m=self._marine.depth_rating_m,
                depth_rating_fraction=round(water.depth / max(1.0, self._marine.depth_rating_m), 4) if not self._marine.surface else None,
                marine_route=[np.round(point, 3).tolist() for point in self._mission_waypoints],
                optical_visibility_m=self._marine_sensors.get("optical_visibility_m"),
                sonar_clutter_fraction=self._marine_sensors.get("sonar_clutter_fraction"),
                hydrostatic_pressure_bar=round(1.01325 + water.density * g_mps2 * water.depth / 1e5, 4),
            )
        return ctx

    def water_level_at(self, x: float, y: float) -> Tuple[bool, float, np.ndarray]:
        """Return (is_over_water, water_level_z, flow_mps) at world (x, y)."""
        p = self.env.physics
        if self._rw_collision is not None:
            in_w, w_lvl = self._rw_collision.water_level_at(x, y)
            if in_w:
                return True, float(w_lvl), np.array(p.water_current_mps[:3], dtype=np.float64)
        for wz in self.env.water_zones:
            cx, cy = wz.center[0], wz.center[1]
            hx, hy = wz.size[0] * 0.5, wz.size[1] * 0.5
            if abs(x - cx) <= hx and abs(y - cy) <= hy:
                flow = np.array(wz.flow_mps[:3], dtype=np.float64) if len(wz.flow_mps) >= 3 else np.zeros(3)
                return True, float(wz.level_m), flow
        if p.water_enabled and self._rw_collision is None:
            return True, float(p.water_level_m), np.array(p.water_current_mps[:3], dtype=np.float64)
        return False, -1e6, np.zeros(3, dtype=np.float64)

    def _marine_water(self, pos: np.ndarray, rotation: np.ndarray) -> WaterSample:
        assert self._marine is not None
        wet, level, current = self.water_level_at(float(pos[0]), float(pos[1]))
        return self._marine.sample_water(
            pos, rotation, wet, level, current + self._marine_surge,
            float(self.env.physics.water_density_kgm3), float(self.env.physics.gravity_mps2),
            self.t, self.marine_randomization, self.env.physics,
        )

    def _is_ground_robot(self) -> bool:
        return self.robot.category in ("ugv_rover", "quadruped", "humanoid")

    def _ground_grade_limit(self) -> float:
        default = {"ugv_rover": 23.0, "quadruped": 36.0, "humanoid": 27.0}
        authored = self.robot.structure_profile.get("max_slope_deg", default.get(self.robot.category, 25.0))
        try:
            return math.tan(math.radians(float(np.clip(float(authored), 5.0, 55.0))))
        except (TypeError, ValueError):
            return math.tan(math.radians(default.get(self.robot.category, 25.0)))

    def _ground_water_at(self, x: float, y: float, z: float) -> bool:
        wet, level, _ = self.water_level_at(x, y)
        if not wet:
            return False
        if self._rw_collision is not None:
            deck = self._rw_collision.bridge_deck_at(x, y, z)
            return deck is None or deck <= level + 0.04 or z - self.body_half_height < deck - 0.15
        return self.terrain_height(x, y) < level + 0.04

    def _ground_encroaches_water(self, point: np.ndarray) -> bool:
        if not self.env.physics.water_enabled and not self.env.water_zones:
            return False
        x, y, z = point
        r = self.body_radius
        return any(self._ground_water_at(x + dx, y + dy, z) for dx, dy in
                   ((0.0, 0.0), (r, 0.0), (-r, 0.0), (0.0, r), (0.0, -r)))

    def _navigation_extent(self) -> tuple[float, float]:
        return (
            min(float(self.env.bounds_m[0]) / 2, self._half_w),
            min(float(self.env.bounds_m[1]) / 2, self._half_h),
        )

    def _navigation_project(self, x: float, y: float, z: float, automatic: bool = False) -> np.ndarray:
        floor = self.terrain_height(x, y)
        wet, level, _ = self.water_level_at(x, y)
        if self._is_ground_robot():
            deck_reference = None if automatic else z
            z = self._surface_height_at(x, y, deck_reference) + self.body_half_height
        elif self._marine is not None and self._marine.surface:
            z = level + self._marine.waterline_offset(self.env.physics.water_density_kgm3) if wet else floor
        elif self._marine is not None and automatic and wet:
            bottom_margin = max(0.8, self.body_half_height + 0.45)
            rating = self._marine.depth_rating_m
            safe_bottom = max(floor + bottom_margin, level - rating + min(20.0, 0.10 * rating))
            safe_top = level - max(0.5, self.body_half_height + 0.2)
            z = float(np.clip(z, safe_bottom, safe_top))
        elif self._is_aerial_robot() and automatic:
            surface = max(floor, level) if wet else floor
            z = max(z, surface + max(0.7, self.body_half_height + 0.35))
        return np.array([x, y, z], dtype=np.float64)

    def _navigation_point_is_clear(self, point: np.ndarray) -> bool:
        x, y, z = map(float, point)
        half_x, half_y = self._navigation_extent()
        footprint = self.body_radius
        if abs(x) + footprint > half_x or abs(y) + footprint > half_y:
            return False
        ground = self._is_ground_robot()
        floor = self.terrain_height(x, y)
        wet, level, _ = self.water_level_at(x, y)
        if ground:
            support = self._surface_height_at(x, y, z)
            if abs(z - support - self.body_half_height) > 0.15:
                return False
            if not self._is_amphibious() and self._ground_encroaches_water(point):
                return False
        elif self._marine is not None:
            if not wet or z - floor < self.body_half_height + 0.10:
                return False
            if self._marine.surface:
                if abs(z - level - self._marine.waterline_offset(self.env.physics.water_density_kgm3)) > 0.3:
                    return False
            elif not self.body_half_height + 0.10 <= level - z <= self._marine.depth_rating_m - self.body_half_height:
                return False
        elif (z < max(floor, level if wet else floor) + self.body_half_height + 0.10
              or z > float(self.env.bounds_m[2])):
            return False

        radius = self.obstacle_radius_m
        if self._building_boxes:
            candidates = np.flatnonzero(np.all(
                (self._building_lower <= point + radius) & (self._building_upper >= point - radius), axis=1,
            ))
            if any(self._building_boxes[idx].closest(point)[0] < radius for idx in candidates):
                return False
        if self._rw_collision is not None:
            resolved, _, _ = self._rw_collision.resolve_sphere_contacts(point, np.zeros(3), radius)
            if math.dist(resolved, point) > 1e-5:
                return False
        if self._mesh_collider is not None and self._mesh_collider.sweep_sphere_contact(
            point + np.array([0., 0., radius]), point, radius,
        ) is not None:
            return False
        return True

    def _mission_edge_is_clear(self, start: np.ndarray, end: np.ndarray) -> bool:
        if not self._navigation_point_is_clear(start) or not self._navigation_point_is_clear(end):
            return False
        ground = self._is_ground_robot()
        distance = math.dist(start[:2], end[:2]) if ground else math.dist(start, end)
        if distance < 1e-6:
            return abs(float(end[2] - start[2])) < 0.15
        spacing = min(0.85, max(0.25, self.body_radius * 0.8))
        samples = max(1, math.ceil(distance / spacing))
        # Long vertical legs through open water/air still test every surface height,
        # with exact obstacle sweeps below.
        samples = min(samples, 6000)
        previous = start
        grade = self._ground_grade_limit() if ground else 0.0
        if ground and abs(float(end[2] - start[2])) > (grade + 0.16) * distance + 0.12:
            return False
        radius = self.obstacle_radius_m
        for fraction in np.linspace(0.0, 1.0, samples + 1)[1:]:
            point = start + fraction * (end - start)
            if ground and fraction < 1:
                point = self._navigation_project(*point)
            if ground and abs(float(point[2] - previous[2])) > grade * math.dist(point[:2], previous[:2]) + 0.05:
                return False
            if fraction < 1 and not self._navigation_point_is_clear(point):
                return False
            if self._building_boxes:
                lo = np.minimum(previous, point) - radius
                hi = np.maximum(previous, point) + radius
                for idx in np.flatnonzero(np.all((self._building_lower <= hi) & (self._building_upper >= lo), axis=1)):
                    if sweep_sphere(previous, point, radius, self._building_boxes[idx].closest) is not None:
                        return False
            if self._rw_collision is not None and self._rw_collision.sweep_flat_buildings(previous, point, radius):
                return False
            if self._mesh_collider is not None and self._mesh_collider.sweep_sphere_contact(previous, point, radius):
                return False
            previous = point
        return True

    def _resolve_spawn(self) -> np.ndarray:
        x, y, z = self.env.spawn_position
        automatic = not self.env.spawn_user_defined
        def at(east: float, north: float) -> np.ndarray:
            desired_z = z
            if automatic and self._marine is not None and not self._marine.surface:
                wet, level, _ = self.water_level_at(east, north)
                if wet and (self._rw_sampler is not None or z >= level):
                    desired_z = self.terrain_height(east, north) + max(2.5, self.body_half_height + 0.8)
            return self._navigation_project(east, north, desired_z, automatic)

        spawn = at(x, y)
        self.spawn_issue = None
        if self._navigation_point_is_clear(spawn):
            return spawn
        if automatic:
            half_x, half_y = self._navigation_extent()
            offsets = (0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0, 128.0, 256.0)
            for offset in offsets:
                for direction in range(8):
                    angle = direction * math.pi / 4
                    px, py = x + math.cos(angle) * offset, y + math.sin(angle) * offset
                    if abs(px) < half_x and abs(py) < half_y:
                        candidate = at(px, py)
                        if self._navigation_point_is_clear(candidate):
                            return candidate
        if self._is_ground_robot():
            self.spawn_issue = "Choose a start on traversable dry ground or on a bridge deck."
        elif self._marine is not None:
            self.spawn_issue = "Choose a start in water with adequate seabed clearance and a depth within the vehicle rating."
        else:
            self.spawn_issue = "Choose a start above the terrain, clear of obstacles and inside the world."
        return spawn

    def _prepare_mission(self, spawn: np.ndarray) -> None:
        self._mission_nodes = []
        self._mission_arrivals = []
        self._mission_waypoints = []
        self.mission_error = None
        if self.spawn_issue:
            self.mission_error = self.spawn_issue
            return
        # Resets in the same environment can reuse the planned geometry.
        key = (tuple(spawn), tuple(tuple(point) for point in self.env.waypoints))
        if self._mission_cache is not None and self._mission_cache[0] == key:
            _, self._mission_nodes, self._mission_arrivals, self._mission_waypoints, self.mission_error = self._mission_cache
            return
        start = spawn
        for idx, waypoint in enumerate(self.env.waypoints):
            finish = self._navigation_project(*waypoint)
            if not self._navigation_point_is_clear(finish):
                self.mission_error = f"Waypoint {idx + 1} is outside the vehicle's traversable space."
                break
            path = plan_leg(
                start, finish, self._navigation_extent(),
                lambda x, y, z: self._navigation_project(x, y, z, automatic=True),
                self._mission_edge_is_clear, max(0.65, self.body_radius * 1.5),
            )
            if path is None:
                self.mission_error = f"No traversable route to waypoint {idx + 1} from the previous stop."
                break
            self._mission_nodes.extend(path)
            self._mission_arrivals.extend([None] * (len(path) - 1) + [idx])
            self._mission_waypoints.append(finish)
            start = finish
        if self.mission_error:
            self._mission_nodes.clear()
            self._mission_arrivals.clear()
            self._mission_waypoints.clear()
        self._mission_cache = key, self._mission_nodes, self._mission_arrivals, self._mission_waypoints, self.mission_error

    def mission_plan(self) -> Dict[str, Any]:
        return {
            "spawn_position": self._resolved_spawn.tolist(),
            "waypoints": [point.tolist() for point in self._mission_waypoints],
            "path": [self._resolved_spawn.tolist(), *[point.tolist() for point in self._mission_nodes]] if self._mission_nodes else [],
            "error": self.mission_error,
        }

    def training_issue(self, task: str) -> Optional[str]:
        if self.mission_error:
            return self.mission_error
        if task == "waypoint_nav" and not self._mission_waypoints:
            return "Add an explicit finish waypoint in World before starting waypoint navigation."
        return None

    def reset(self, seed: Optional[int] = None) -> np.ndarray:
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        self.t = 0.0
        self._marine_surge[:] = 0.0
        self._resolved_spawn = self._resolve_spawn()
        self._prepare_mission(self._resolved_spawn)
        self.pos = self._resolved_spawn.copy()
        if self._marine is not None and self._marine.surface and not self.spawn_issue:
            water = self._marine_water(self.pos, np.eye(3))
            self.pos[2] += water.level - self.water_level_at(*self.pos[:2])[1]
        self.vel = np.zeros(3, dtype=np.float64)
        self.quat = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
        if self._marine is not None:
            half_yaw = 0.5 * self.marine_randomization.get("start_yaw_rad", 0.0)
            self.quat[:] = [math.cos(half_yaw), 0.0, 0.0, math.sin(half_yaw)]
        self.omega = np.zeros(3, dtype=np.float64)

        # Initialize multirotors near hover RPM so episodes start cleanly airborne
        self._sync_flight_allocator()
        self.mixer.reset()
        n_act = max(1, len(self.robot.actuators))
        self.motor_omegas = np.zeros(n_act, dtype=np.float64)
        self.actuator_outputs = np.zeros(n_act, dtype=np.float64)
        if self.robot.category in ("quadrotor_x", "quadrotor_plus", "hexarotor", "octorotor", "coaxial", "vtol_tiltrotor"):
            hover_cmds = self.mixer._hover_cmd_vector()
            for i, act in enumerate(self.robot.actuators):
                if act.type == "rotor":
                    omega_max = act.max_rpm * (2.0 * math.pi / 60.0)
                    self.motor_omegas[i] = float(hover_cmds[i]) * omega_max
                    self.actuator_outputs[i] = float(hover_cmds[i])

        self.prev_action = np.zeros(self.action_dim, dtype=np.float64)
        self.prev_prev_action = np.zeros(self.action_dim, dtype=np.float64)
        self.last_jerk = 0.0
        self.last_action_accel = 0.0
        self._action_queue.clear()
        self._applied_action = np.zeros(self.action_dim, dtype=np.float64)
        self._obs_queue.clear()
        self.last_action_delay_ms = self._effective_action_delay_ms()
        self.last_obs_delay_ms = self._effective_obs_delay_ms()
        self._last_acc_world = np.zeros(3, dtype=np.float64)
        self.contact_count = 0
        self.contact_impulse_n_s = 0.0
        amb_temp = float(self.thermal.config.ambient_temp_c)
        self.bms.reset(ambient_temp_c=amb_temp)
        self.thermal.reset(
            ambient_temp_c=amb_temp,
            num_motors=n_act,
            battery_init_temp_c=self.bms.temp_c,
        )
        self._motor_copper_losses = np.zeros(n_act, dtype=np.float64)
        self._motor_core_losses = np.zeros(n_act, dtype=np.float64)
        self._motor_propwash_mps = np.zeros(n_act, dtype=np.float64)
        self._last_propulsion_power_w = 0.0
        self._last_battery_failsafe = self.bms.failsafe_state
        self._last_thermal_state = self.thermal.get_telemetry().thermal_state
        self.power_w = float(self.bms.power_w)
        self._turb_state[:] = 0.0
        self.current_wind = np.array(self.env.physics.wind_mps[:3], dtype=np.float64)

        self.goal_index = 0
        self.total_waypoints = len(self.env.waypoints)
        self.waypoints_completed = 0
        self.task_completed = False
        self._mission_cursor = 0
        self.crashed = False
        self.crash_reason = ""
        wet, level, _ = self.water_level_at(float(self.pos[0]), float(self.pos[1]))
        self.in_water = bool(self._marine is not None and wet and (self._marine.surface or self.pos[2] < level))
        self.grounded = False
        self.gps_jammed = False
        self.failed_motors = []
        self.min_incident_dist = 999.0
        self._last_events = []
        self.trajectory = [[round(float(x), 3) for x in self.pos]]

        self.incidents.reset(seed=seed)
        self.sensors.reset(seed=seed)
        if self._marine is not None:
            self._marine_navigation.reset(seed if seed is not None else int(self._rng.integers(2**32)), self.pos)
        self._marine_sensors = {}
        self._update_lidar()
        self._update_sensors(render_vision=False)
        use_noisy = self._use_noisy_obs()
        self._latest_obs = self._build_obs_now(use_noisy=use_noisy)
        self._delayed_obs = self._latest_obs.copy()
        return self.get_obs()

    def _effective_action_delay_ms(self) -> float:
        base_ms = (
            max(0.0, float(self._action_delay_ms_override))
            if self._action_delay_ms_override is not None
            else max(0.0, float(getattr(self.env.physics, "action_delay_ms", 0.0)))
        )
        # Inject extra control-loop latency when onboard compute (NPU/GPU) is thermally throttling
        thermal_added_ms = float(getattr(self.thermal, "added_latency_ms", 0.0))
        return base_ms + max(0.0, thermal_added_ms) + self.marine_randomization.get("action_delay_ms", 0.0)

    def _effective_obs_delay_ms(self) -> float:
        base_ms = self._obs_delay_ms_override
        if base_ms is None:
            base_ms = float(self.env.physics.obs_delay_ms)
        return max(0.0, base_ms) + self.marine_randomization.get("obs_delay_ms", 0.0)

    def _use_noisy_obs(self) -> bool:
        p = self.env.physics
        return bool(getattr(p, "sim2real_enabled", False) or getattr(p, "use_noisy_obs", False))

    def current_goal(self) -> np.ndarray:
        if not self._mission_nodes or self.task_completed:
            return self.pos.copy()
        return self._mission_nodes[self._mission_cursor].copy()

    def _destination_reached(self, prev_pos: np.ndarray, pos: np.ndarray, goal: np.ndarray, authored: bool = True) -> bool:
        """Continuous swept segment-to-gate destination capture aligned with visual 1.45 m torus ring."""
        capture_xy = float(np.clip(self.body_radius * (1.8 if authored else 0.85), 0.60 if authored else 0.35, 2.35))
        capture_z = float(np.clip(self.body_half_height * (1.8 if authored else 0.85), 0.30, 2.35))
        if self.robot.category in ("ugv_rover", "quadruped", "humanoid"):
            p0 = prev_pos[:2] - goal[:2]
            p1 = pos[:2] - goal[:2]
            dp = p1 - p0
            denom = float(np.dot(dp, dp))
            t = float(np.clip(-np.dot(p0, dp) / denom, 0.0, 1.0)) if denom >= 1e-12 else 0.0
            closest = p0 + t * dp
            z_at_closest = float(prev_pos[2] + t * (pos[2] - prev_pos[2]))
            return abs(z_at_closest - goal[2]) <= capture_z and float(closest @ closest) <= capture_xy ** 2

        inv_r = np.array([1.0 / capture_xy, 1.0 / capture_xy, 1.0 / capture_z], dtype=np.float64)
        u0 = (prev_pos - goal) * inv_r
        u1 = (pos - goal) * inv_r
        du = u1 - u0
        denom = float(np.dot(du, du))
        t = float(np.clip(-np.dot(u0, du) / denom, 0.0, 1.0)) if denom >= 1e-12 else 0.0
        closest = u0 + t * du
        return float(np.dot(closest, closest)) <= 1.0

    def _compute_forces_and_torques(
        self,
        pos: np.ndarray,
        vel: np.ndarray,
        quat: np.ndarray,
        omega: np.ndarray,
        motor_omegas: np.ndarray,
        wind_world: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, float]:
        """Compute total world-frame force (N), body-frame torque (N*m), and electrical power (W)."""
        if self._marine is not None:
            rotation = _quat_to_rotmat(quat)
            water = self._marine_water(pos, rotation)
            force, torque, power, _ = self._marine_loads(pos, rotation, vel, omega, motor_omegas, water)
            return rotation @ force, torque, power
        p = self.env.physics
        R = _quat_to_rotmat(quat)  # body -> world
        R_T = R.T
        mass = self.total_mass
        rho = self._effective_rho
        rotor_density_scale = self._rotor_density_scale()
        com = np.array(self.robot.com_offset_m[:3], dtype=np.float64)

        # Gravity
        F_world = np.array([0.0, 0.0, -mass * p.gravity_mps2], dtype=np.float64)
        tau_body = np.zeros(3, dtype=np.float64)
        prop_power_w = 0.0
        n_act = max(1, len(self.robot.actuators))
        if self._motor_copper_losses.size != n_act:
            self._motor_copper_losses = np.zeros(n_act, dtype=np.float64)
            self._motor_core_losses = np.zeros(n_act, dtype=np.float64)
            self._motor_propwash_mps = np.zeros(n_act, dtype=np.float64)
        else:
            self._motor_copper_losses[:] = 0.0
            self._motor_core_losses[:] = 0.0
            self._motor_propwash_mps[:] = 0.0

        th = self.terrain_height(float(pos[0]), float(pos[1]))
        agl = max(0.05, float(pos[2]) - th)
        nearby_roofs = ()
        if p.ground_effect_enabled and self._building_boxes and self._max_rotor_diameter_m > 0.0:
            radius = self.obstacle_radius_m
            close_xy = np.all((self._building_lower[:, :2] <= pos[:2] + radius)
                              & (self._building_upper[:, :2] >= pos[:2] - radius), axis=1)
            roofs = self._building_upper[:, 2]
            nearby_roofs = np.flatnonzero(close_xy & (roofs <= pos[2] + radius)
                                           & (roofs >= pos[2] - radius - 4.0 * self._max_rotor_diameter_m))
        v_air_world = vel - wind_world
        v_air_body = R_T @ v_air_world
        moment_coeffs = self.robot.rotor_flapping_moment_s
        flapping_moment = None if moment_coeffs is None else np.array([*moment_coeffs, 0.0], dtype=np.float64)

        # Actuator forces / torques
        for i, act in enumerate(self.robot.actuators):
            if i in self.failed_motors or i in self.thermal.burned_out_motors:
                continue
            w_m = float(motor_omegas[i]) if i < len(motor_omegas) else 0.0
            axis = np.array(act.axis[:3], dtype=np.float64)
            an = float(np.linalg.norm(axis))
            axis = axis / an if an > 1e-9 else np.array([0.0, 0.0, 1.0])
            r_arm = np.array(act.position[:3], dtype=np.float64) - com

            if act.type in ("rotor", "thruster"):
                # Thrust & drag torque quadratic in rotor speed
                sign_w = 1.0 if w_m >= 0.0 else -1.0
                thrust = sign_w * float(act.thrust_coeff_kt) * (w_m * w_m)
                drag_q = sign_w * float(act.torque_coeff_kq) * (w_m * w_m)

                # Air-density thrust & torque scaling (exact 1.0 at sea-level rho == RHO_STD)
                if act.type == "rotor":
                    thrust *= rotor_density_scale
                    drag_q *= rotor_density_scale

                # Coaxial interference efficiency (e.g., 0.84 on lower stacked rotors)
                if act.type == "rotor":
                    coax_eff = float(np.clip(getattr(act, "coaxial_efficiency", 1.0), 0.3, 1.2))
                    thrust *= coax_eff

                # Approximate the partial ground effect under each rotor disk separately.
                if (act.type == "rotor" and thrust > 0.0 and p.ground_effect_enabled and act.prop_diameter_m > 0.0
                        and (agl < 4.0 * act.prop_diameter_m + self.obstacle_radius_m or len(nearby_roofs))):
                    up = float(R[2] @ axis)
                    if up > 0.4:
                        hub = pos + R @ r_arm
                        surface_z = self.terrain_height(float(hub[0]), float(hub[1]))
                        for j in nearby_roofs:
                            box = self._building_boxes[j]
                            local = box.rotation.T @ (hub - box.center)
                            roof_z = box.upper[2]
                            if abs(local[0]) <= box.half_extent[0] and abs(local[1]) <= box.half_extent[1] and hub[2] > roof_z:
                                surface_z = max(surface_z, roof_z)
                        height = float(hub[2]) - surface_z
                        if 0.0 < height < 4.0 * act.prop_diameter_m:
                            radius = 0.5 * act.prop_diameter_m
                            ratio = radius / max(1.15 * radius, 4.0 * height)
                            gain = min(1.45, 1.0 / max(0.65, 1.0 - ratio * ratio)) - 1.0
                            thrust *= 1.0 + gain * up * up

                # Vortex ring state (VRS) damping when descending steeply into own wake
                if act.type == "rotor" and p.vortex_ring_enabled and vel[2] < -1.5 and abs(vel[0]) < 3.0 and abs(vel[1]) < 3.0:
                    v_i = math.sqrt(max(0.5, abs(thrust) / max(0.05, 2.0 * rho * math.pi * (0.5 * act.prop_diameter_m) ** 2)))
                    ratio = -vel[2] / max(0.5, v_i)
                    if 0.4 < ratio < 1.8:
                        vrs_loss = 0.22 * math.sin(math.pi * (ratio - 0.4) / 1.4)
                        thrust *= (1.0 - vrs_loss)

                # Thrusters require water immersion for full thrust
                if act.type == "thruster":
                    over_w, w_lvl, _ = self.water_level_at(float(pos[0]), float(pos[1]))
                    submerged = over_w and (pos[2] - self.body_half_height < w_lvl)
                    if not submerged:
                        thrust *= 0.05

                f_b = thrust * axis
                F_world += R @ f_b
                if act.type == "rotor":
                    # Rotor advance-ratio / blade-flapping translational drag & pitch-up/roll moment
                    k_flapping = float(np.clip(getattr(act, "blade_flapping_coeff", 0.015), 0.0, 0.5))
                    f_inflow_b = np.array(
                        [
                            -k_flapping * abs(thrust) * float(v_air_body[0]),
                            -k_flapping * abs(thrust) * float(v_air_body[1]),
                            0.0,
                        ],
                        dtype=np.float64,
                    )
                    f_inflow_b = np.clip(f_inflow_b, -50.0, 50.0)
                    if np.all(np.isfinite(f_inflow_b)):
                        F_world += R @ f_inflow_b

                    d_prop = max(0.05, float(act.prop_diameter_m))
                    v_h = np.array([float(v_air_body[0]), float(v_air_body[1]), 0.0], dtype=np.float64)
                    # ENU right-handed: cross([vx, vy, 0], [0, 0, 1]) = [vy, -vx, 0] -> nose pitch-up (-tau_y) for +vx
                    moment_gain = (0.08 * k_flapping * abs(thrust) * d_prop if flapping_moment is None
                                   else flapping_moment * abs(thrust))
                    tau_flap_b = moment_gain * np.cross(v_h, axis)
                    tau_flap_b = np.clip(tau_flap_b, -15.0, 15.0)
                    if np.all(np.isfinite(tau_flap_b)):
                        tau_body += tau_flap_b

                    # Rotor gyroscopic precession torque: -omega x (J_r * spin_dir * w_m * axis)
                    if bool(getattr(p, "rotor_gyro_enabled", True)):
                        j_r = max(0.0, float(act.rotor_inertia_kgm2))
                        if j_r > 0.0 and float(act.spin_direction) != 0.0:
                            h_rotor = j_r * float(act.spin_direction) * w_m * axis
                            tau_gyro = np.clip(-np.cross(omega, h_rotor), -20.0, 20.0)
                            if np.all(np.isfinite(tau_gyro)):
                                tau_body += tau_gyro
                tau_body += np.cross(r_arm, f_b) + act.drag_torque_sign * drag_q * axis

                # Electrical motor power: mechanical + temperature-dependent copper loss + core loss
                mech_p = abs(drag_q * w_m)
                rpm = abs(w_m) * (60.0 / (2.0 * math.pi))
                bemf = rpm / max(50.0, float(act.kv_rpm_per_v))
                cur = min(float(act.max_current_a), abs(thrust) * 0.45 + float(act.no_load_current_a))
                r_w_eff = float(act.winding_resistance_ohm) * self.thermal.winding_resistance_factor(i)
                cu_loss = cur * cur * r_w_eff
                core_loss = 0.15 * mech_p + 0.08 * bemf * cur
                prop_power_w += mech_p + cu_loss + core_loss
                if i < self._motor_copper_losses.size:
                    self._motor_copper_losses[i] = cu_loss
                    self._motor_core_losses[i] = core_loss
                    if act.type == "rotor":
                        disk_a = max(1e-3, math.pi * (0.5 * max(0.04, float(act.prop_diameter_m))) ** 2)
                        self._motor_propwash_mps[i] = math.sqrt(max(0.0, abs(thrust)) / max(1e-3, 2.0 * rho * disk_a))

            elif act.type == "wheel" and self.grounded:
                f_max = max(10.0, float(act.max_current_a) * 1.8)
                cmd_norm = float(self.actuator_outputs[i]) if i < len(self.actuator_outputs) else 0.0
                f_b = cmd_norm * f_max * axis
                F_world += R @ f_b
                tau_body += np.cross(r_arm, f_b) * 0.35
                w_pwr = abs(cmd_norm) * float(act.max_current_a) * 2.5
                prop_power_w += w_pwr
                if i < self._motor_copper_losses.size:
                    self._motor_copper_losses[i] = 0.25 * w_pwr
                    self._motor_core_losses[i] = 0.10 * w_pwr

            elif act.type == "steering" and self.grounded:
                cmd_norm = float(self.actuator_outputs[i]) if i < len(self.actuator_outputs) else 0.0
                v_fwd = float((R_T @ vel)[0])
                tau_body[2] += cmd_norm * np.sign(v_fwd if abs(v_fwd) > 0.1 else 1.0) * min(12.0, abs(v_fwd) * 2.8) * max(0.5, mass * 0.08)

            elif act.type == "control_surface":
                v_air_body = R_T @ (vel - wind_world)
                airspeed = float(np.linalg.norm(v_air_body))
                cmd_norm = float(self.actuator_outputs[i]) if i < len(self.actuator_outputs) else 0.0
                dyn_p = 0.5 * rho * airspeed * airspeed
                tau_body += axis * (cmd_norm * dyn_p * 0.015 * max(0.2, self.robot.wheelbase_m))

            elif act.type == "joint":
                cmd_norm = float(self.actuator_outputs[i]) if i < len(self.actuator_outputs) else 0.0
                if self.grounded:
                    # Quadruped / humanoid torque-speed droop & terrain slope factor
                    v_fwd_leg = float((R_T @ vel)[0])
                    sp_leg = self.robot.structure_profile if isinstance(self.robot.structure_profile, dict) else {}
                    v_max_leg = max(0.5, float(sp_leg.get("max_speed_mps", 3.5)))
                    droop = max(0.25, 1.0 - abs(v_fwd_leg) / v_max_leg)
                    n_ter = self.terrain_normal(float(pos[0]), float(pos[1]))
                    slope_factor = max(0.4, float(n_ter[2]))
                    f_b = cmd_norm * min(60.0, mass * 1.4) * droop * slope_factor * axis
                    F_world += R @ f_b
                    tau_body += np.cross(r_arm, f_b) * 0.15
                j_pwr = abs(cmd_norm) * 8.0
                prop_power_w += j_pwr
                if i < self._motor_copper_losses.size:
                    self._motor_copper_losses[i] = 0.30 * j_pwr

        # Aerodynamic drag (anisotropic in body frame)
        v_air_world = vel - wind_world
        v_air_body = R_T @ v_air_world
        cd = np.array(self.robot.drag_coeffs[:3], dtype=np.float64)
        area = np.array(self.robot.frontal_areas_m2[:3], dtype=np.float64)
        f_drag_body = -0.5 * rho * cd * area * np.abs(v_air_body) * v_air_body
        if self.robot.linear_drag_n_per_mps is not None:
            f_drag_body -= np.asarray(self.robot.linear_drag_n_per_mps) * v_air_body
        F_world += R @ f_drag_body

        # Angular damping (rotational aero drag)
        if self.robot.angular_drag_nm_per_radps is not None:
            tau_body -= np.asarray(self.robot.angular_drag_nm_per_radps) * omega
        else:
            tau_body -= (0.04 + 0.02 * self.body_radius) * self.mass_scale() * omega * (1.0 + np.abs(omega))

        # Fixed-wing / VTOL aerodynamic lift-drag polar
        if self.robot.category in ("fixed_wing", "vtol_tiltrotor"):
            vx = float(v_air_body[0])
            vz = float(v_air_body[2])
            speed = math.sqrt(vx * vx + vz * vz + 1e-6)
            if speed > 3.0:
                alpha = math.atan2(-vz, max(0.5, vx))
                # Smooth stall around ~16 deg
                cl_lin = 0.25 + 4.8 * alpha
                stall = 1.0 / (1.0 + math.exp(10.0 * (abs(alpha) - 0.28)))
                cl = float(np.clip(cl_lin * stall + 0.8 * math.sin(2.0 * alpha) * (1.0 - stall), -1.2, 1.45))
                wing_area = max(0.18, float(self.robot.dimensions_m[0] * self.robot.dimensions_m[1]) * 0.35)
                lift_mag = 0.5 * rho * speed * speed * wing_area * cl
                cd_ind = (cl * cl) / (math.pi * 6.5 * 0.82)
                drag_ind = 0.5 * rho * speed * speed * wing_area * cd_ind
                # Lift perpendicular to airflow in body X-Z plane
                l_dir = np.array([vz / speed, 0.0, vx / speed], dtype=np.float64)
                d_dir = np.array([-vx / speed, 0.0, -vz / speed], dtype=np.float64)
                F_world += R @ (lift_mag * l_dir + drag_ind * d_dir)
                # Static pitch weathervane stability
                tau_body[1] += -0.6 * alpha * min(10.0, 0.5 * rho * speed * speed * wing_area) * 0.12

                # Aerodynamic rate damping (C_lp, C_mq, C_nr) & sideslip weathervane yaw moment
                v_air_mag = float(np.linalg.norm(v_air_body))
                q_bar = 0.5 * rho * v_air_mag * v_air_mag
                sp_fw = self.robot.structure_profile if isinstance(self.robot.structure_profile, dict) else {}
                wingspan = max(0.5, float(sp_fw.get("wing_span_m", self.robot.dimensions_m[1])))
                chord = max(0.12, wing_area / wingspan)
                p_hat = float(omega[0]) * wingspan / (2.0 * max(1.0, v_air_mag))
                q_hat = float(omega[1]) * chord / (2.0 * max(1.0, v_air_mag))
                r_hat = float(omega[2]) * wingspan / (2.0 * max(1.0, v_air_mag))
                tau_body[0] += float(np.clip(-0.45 * p_hat * q_bar * wing_area * wingspan, -25.0, 25.0))
                tau_body[1] += float(np.clip(-12.0 * q_hat * q_bar * wing_area * chord, -25.0, 25.0))
                tau_body[2] += float(np.clip(-0.25 * r_hat * q_bar * wing_area * wingspan, -25.0, 25.0))
                # Incoming wind sideslip beta in ENU (positive when relative wind arrives from starboard/-Y)
                # yields weathervane restoring torque -c_nbeta * beta * q_bar * S * b turning nose into wind.
                beta = math.asin(float(np.clip(-v_air_body[1] / max(0.5, v_air_mag), -1.0, 1.0)))
                c_nbeta = 0.12
                tau_body[2] += float(np.clip(-c_nbeta * beta * q_bar * wing_area * wingspan, -25.0, 25.0))

        # Water buoyancy, hydrodynamic drag, added-mass damping, and CB-CG righting moment
        over_water, water_lvl, water_flow = self.water_level_at(float(pos[0]), float(pos[1]))
        if over_water:
            h_body = max(0.1, self.robot.dimensions_m[2])
            depth = (water_lvl - (float(pos[2]) - 0.5 * h_body))
            sub_frac = float(np.clip(depth / h_body, 0.0, 1.0))
            if sub_frac > 0.0:
                rho_w = float(p.water_density_kgm3)
                vol = max(1e-4, float(self.robot.buoyancy_volume_m3))
                buoy_n = rho_w * (vol * sub_frac) * p.gravity_mps2
                F_world[2] += buoy_n
                v_rel_w = vel - water_flow
                v_rel_w_b = R_T @ v_rel_w
                # Strong quadratic + linear hydrodynamic damping
                f_hdrag_b = -0.5 * rho_w * np.maximum(0.4, cd * 1.4) * area * sub_frac * (
                    np.abs(v_rel_w_b) * v_rel_w_b + 0.6 * v_rel_w_b
                )
                F_world += R @ f_hdrag_b
                # Anisotropic added-mass damping from structure_profile
                sp_auv = self.robot.structure_profile if isinstance(self.robot.structure_profile, dict) else {}
                am_raw = sp_auv.get("added_mass_ratio", [0.25, 0.55, 0.75])
                if isinstance(am_raw, (list, tuple)) and len(am_raw) >= 3:
                    am_ratio = np.clip(
                        np.array([float(am_raw[0]), float(am_raw[1]), float(am_raw[2])], dtype=np.float64),
                        0.0,
                        3.0,
                    )
                else:
                    am_ratio = np.array([0.25, 0.55, 0.75], dtype=np.float64)
                f_am_b = -sub_frac * am_ratio * (
                    0.5 * rho_w * area * np.abs(v_rel_w_b) * v_rel_w_b + 1.2 * mass * v_rel_w_b
                )
                F_world += R @ np.clip(f_am_b, -500.0, 500.0)
                # Explicit (r_cb - r_com) x F_buoy hydrostatic righting moment
                cb_raw = sp_auv.get("cb_offset_m", [0.0, 0.0, 0.03])
                if isinstance(cb_raw, (list, tuple)) and len(cb_raw) >= 3:
                    r_cb = np.array([float(cb_raw[0]), float(cb_raw[1]), float(cb_raw[2])], dtype=np.float64)
                else:
                    r_cb = np.array([0.0, 0.0, 0.03], dtype=np.float64)
                F_buoy_body = R_T @ np.array([0.0, 0.0, buoy_n], dtype=np.float64)
                tau_body += np.clip(np.cross(r_cb - com, F_buoy_body), -50.0, 50.0)
                # Restoring metacentric righting torque & rotational drag underwater
                roll, pitch, _ = _quat_to_euler(quat)
                tau_body[0] += -1.8 * sub_frac * mass * roll - 0.6 * sub_frac * omega[0]
                tau_body[1] += -1.8 * sub_frac * mass * pitch - 0.6 * sub_frac * omega[1]
                tau_body[2] += -0.8 * sub_frac * omega[2]

        # Legged robot virtual spring-damper attitude stabilization on ground
        if self.robot.category in ("quadruped", "humanoid"):
            roll, pitch, _ = _quat_to_euler(quat)
            tau_body[0] += (-22.0 * roll - 6.0 * omega[0]) * self.mass_scale()
            tau_body[1] += (-22.0 * pitch - 6.0 * omega[1]) * self.mass_scale()

        # Grounded rover upright stabilization, lateral tire cornering grip, & Ackermann yaw coupling
        if self.robot.category == "ugv_rover" and self.grounded:
            roll, pitch, _ = _quat_to_euler(quat)
            tau_body[0] += (-28.0 * roll - 8.0 * omega[0]) * self.mass_scale()
            tau_body[1] += (-20.0 * pitch - 6.0 * omega[1]) * self.mass_scale()
            v_rover_b = R_T @ vel
            v_fwd_r = float(v_rover_b[0])
            v_lat_r = float(v_rover_b[1])
            mu_s = max(0.1, float(p.ground_friction_static))
            c_alpha = 6.0 * mass
            if abs(v_lat_r) > 1e-4:
                f_lat = -min(mu_s * mass * p.gravity_mps2, c_alpha * abs(v_lat_r)) * math.copysign(1.0, v_lat_r)
                F_world += R @ np.array([0.0, f_lat, 0.0], dtype=np.float64)
            steer_cmds = [
                float(self.actuator_outputs[i])
                for i, act_r in enumerate(self.robot.actuators)
                if act_r.type == "steering" and i < len(self.actuator_outputs)
            ]
            if steer_cmds:
                sp_rv = self.robot.structure_profile if isinstance(self.robot.structure_profile, dict) else {}
                max_steer_rad = float(np.clip(sp_rv.get("max_steer_rad", 0.45), 0.1, 0.9))
                delta = float(np.clip(np.mean(steer_cmds), -1.0, 1.0)) * max_steer_rad
                L_wb = max(0.15, float(self.robot.wheelbase_m))
                r_des = (v_fwd_r * math.tan(delta)) / L_wb
                tau_body[2] += float(self._I[2, 2]) * 8.0 * (r_des - float(omega[2]))

        # Battery voltage sag & cutoff clamp
        if (self.battery_soc <= 0.01 or self.bms.failsafe_state == "cutoff") and self.robot.category not in ("ugv_rover", "auv_underwater", "usv_surface"):
            prop_power_w = 0.0

        self._last_propulsion_power_w = prop_power_w
        elec_power_w = prop_power_w + float(self.bms.config.avionics_power_w) + float(self.thermal.compute_power_w)
        return F_world, tau_body, elec_power_w

    def mass_scale(self) -> float:
        return max(0.05, float(self.total_mass) / 1.5)

    def _marine_loads(
        self, pos: np.ndarray, rotation: np.ndarray, vel: np.ndarray, omega: np.ndarray,
        speeds: np.ndarray, water: WaterSample,
    ) -> Tuple[np.ndarray, np.ndarray, float, np.ndarray]:
        craft = self._marine
        assert craft is not None
        force, torque, relative = craft.passive_loads(
            rotation, vel, omega, water, float(self.env.physics.gravity_mps2), self.marine_randomization,
        )
        prop_power = craft.control_loads(speeds, relative, water, self.env.physics.gravity_mps2,
                                          rotation, force, torque)
        if craft.surface:
            air = rotation.T @ (self.current_wind - vel)
            force[:2] += .5 * self._effective_rho * (1 - water.fraction) * craft.drag_area[:2] * air[:2] * np.abs(air[:2])
        self._motor_copper_losses.fill(0.0)
        self._motor_core_losses.fill(0.0)
        self._motor_propwash_mps.fill(0.0)
        thrust_scale = self.marine_randomization.get("thrust_scale", 1.0)
        for i, act in enumerate(self.robot.actuators):
            if act.type != "thruster" or i in self.failed_motors or i in self.thermal.burned_out_motors:
                continue
            arm = craft.arms[i]
            axis = craft.axes[i]
            speed = float(speeds[i])
            radius = max(0.02, float(act.prop_diameter_m) * 0.5)
            hub_z = pos[2] + rotation[2] @ arm
            disc_vertical_radius = max(0.01, radius * math.sqrt(max(0.0, 1.0 - (rotation[2] @ axis) ** 2)))
            immersed = min(1.0, max(0.0, 0.5 + 0.5 * (water.level - hub_z) / disc_vertical_radius)) if water.wet else 0.0
            rpm_flow = max(0.2, abs(speed) * radius / math.pi)
            axial_inflow = float(axis @ (relative + np.cross(omega, arm))) * math.copysign(1.0, speed)
            advance = min(1.25, max(0.15, 1.0 - 0.55 * axial_inflow / rpm_flow))
            reverse = 0.80 if speed < 0 else 1.0
            load = (water.density / 1025.0) * (0.02 + 0.98 * immersed) * speed * abs(speed)
            thrust = act.thrust_coeff_kt * load * advance * thrust_scale * reverse
            reaction = act.torque_coeff_kq * load
            thrust_vector = thrust * axis
            force += thrust_vector
            torque += np.cross(arm, thrust_vector) + act.drag_torque_sign * reaction * axis
            mechanical = abs(reaction * speed)
            current_a = min(float(act.max_current_a), mechanical / max(1.0, self.battery_voltage_v) + act.no_load_current_a)
            copper = current_a ** 2 * act.winding_resistance_ohm * self.thermal.winding_resistance_factor(i)
            core = 0.12 * mechanical
            self._motor_copper_losses[i] = copper if abs(speed) > 1.0 else 0.0
            self._motor_core_losses[i] = core
            prop_power += mechanical + self._motor_copper_losses[i] + core
        self._last_propulsion_power_w = prop_power
        power = prop_power + float(self.bms.config.avionics_power_w) + float(self.thermal.compute_power_w)
        return force, torque, power, relative

    def _rk4_substep(self, dt: float, wind_world: np.ndarray, motor_cmds: np.ndarray) -> float:
        """Advance rigid body + motor lag by one RK4 substep."""
        # Evaluate the exact first-order motor response at the RK4 stage times.
        # Using the end speed for all four forces applies thrust too early on spin-up.
        start_speeds = self.motor_omegas.copy()
        mid_speeds = start_speeds.copy()
        voltage_v = self.battery_voltage_v
        nominal_voltage_v = self.bms.nominal_voltage_v
        full_voltage_v = self.bms.max_voltage_v
        batt_cutoff = self.battery_soc <= 0.005 or self.bms.failsafe_state == "cutoff"
        batt_hot_lim = self.bms.hot_current_limit_factor(self.thermal.battery_temp_c)
        for i, act in enumerate(self.robot.actuators):
            if i in self.failed_motors or i in self.thermal.burned_out_motors or batt_cutoff:
                target_w = 0.0
            else:
                m_derate = float(self.thermal.motor_derating_factors[i]) if i < self.thermal.motor_derating_factors.size else 1.0
                # Thrust ~ omega^2, so torque/thrust derating scales peak omega by sqrt(derate)
                thermal_omega_cap = math.sqrt(max(0.0, min(1.0, m_derate * batt_hot_lim)))
                target_w = motor_target_speed(
                    act, float(motor_cmds[i]), voltage_v, nominal_voltage_v, full_voltage_v,
                    thermal_speed_limit=thermal_omega_cap,
                )
            tau_up = max(MIN_MOTOR_TAU_S, float(act.motor_time_constant_s))
            if bool(getattr(self.env.physics, "asymmetric_motor_lag", True)) and abs(target_w) < abs(self.motor_omegas[i]):
                tau_down_raw = getattr(act, "motor_tau_down_s", None)
                tau_m = max(
                    MIN_MOTOR_TAU_S,
                    float(tau_down_raw) if (tau_down_raw is not None and float(tau_down_raw) > 0.0) else (1.45 * tau_up),
                )
            else:
                tau_m = tau_up
            half_alpha = -math.expm1(-0.5 * dt / tau_m)
            mid_speeds[i] += half_alpha * (target_w - start_speeds[i])
            self.motor_omegas[i] = mid_speeds[i] + half_alpha * (target_w - mid_speeds[i])

        return self._integrate_rigid_body(dt, wind_world, start_speeds, mid_speeds)

    def _integrate_rigid_body(
        self, dt: float, wind_world: np.ndarray,
        start_speeds: Optional[np.ndarray] = None, mid_speeds: Optional[np.ndarray] = None,
    ) -> float:
        """Advance the rigid body with either staged or externally supplied rotor speeds."""
        mass = self.total_mass
        I = self._I
        I_inv = self._I_inv

        def deriv(pos: np.ndarray, vel: np.ndarray, quat: np.ndarray, omega: np.ndarray, speeds: np.ndarray):
            if self._marine is not None:
                rotation = _quat_to_rotmat(quat)
                water = self._marine_water(pos, rotation)
                force, torque, pwr, relative = self._marine_loads(pos, rotation, vel, omega, speeds, water)
                acc_w, alpha_b = self._marine.acceleration(
                    rotation, force, torque, relative, omega, I, water, self.marine_randomization,
                )
            else:
                F_w, tau_b, pwr = self._compute_forces_and_torques(pos, vel, quat, omega, speeds, wind_world)
                acc_w = F_w / mass
                gyro = np.cross(omega, I @ omega)
                alpha_b = I_inv @ (tau_b - gyro)
            dq = _quat_derivative(quat, omega)
            return vel, acc_w, dq, alpha_b, pwr, self._last_propulsion_power_w

        p0, v0, q0, w0 = self.pos, self.vel, self.quat, self.omega
        start = self.motor_omegas if start_speeds is None else start_speeds
        mid = self.motor_omegas if mid_speeds is None else mid_speeds
        k1p, k1v, k1q, k1w, power1, prop1 = deriv(p0, v0, q0, w0, start)
        k2p, k2v, k2q, k2w, power2, prop2 = deriv(
            p0 + 0.5 * dt * k1p,
            v0 + 0.5 * dt * k1v,
            _quat_normalize(q0 + 0.5 * dt * k1q),
            w0 + 0.5 * dt * k1w,
            mid,
        )
        k3p, k3v, k3q, k3w, power3, prop3 = deriv(
            p0 + 0.5 * dt * k2p,
            v0 + 0.5 * dt * k2v,
            _quat_normalize(q0 + 0.5 * dt * k2q),
            w0 + 0.5 * dt * k2w,
            mid,
        )
        k4p, k4v, k4q, k4w, power4, prop4 = deriv(
            p0 + dt * k3p,
            v0 + dt * k3v,
            _quat_normalize(q0 + dt * k3q),
            w0 + dt * k3w,
            self.motor_omegas,
        )

        self.pos = p0 + (dt / 6.0) * (k1p + 2.0 * k2p + 2.0 * k3p + k4p)
        self.vel = v0 + (dt / 6.0) * (k1v + 2.0 * k2v + 2.0 * k3v + k4v)
        self.quat = _quat_normalize(q0 + (dt / 6.0) * (k1q + 2.0 * k2q + 2.0 * k3q + k4q))
        self.omega = np.clip(
            w0 + (dt / 6.0) * (k1w + 2.0 * k2w + 2.0 * k3w + k4w),
            -MAX_ANG_VEL_RADS,
            MAX_ANG_VEL_RADS,
        )
        # Safety clamp against numerical blowup on extreme custom CAD specs
        self.vel = np.clip(self.vel, -MAX_LIN_VEL_MPS, MAX_LIN_VEL_MPS)
        if (
            not np.all(np.isfinite(self.pos))
            or not np.all(np.isfinite(self.vel))
            or not np.all(np.isfinite(self.quat))
            or not np.all(np.isfinite(self.omega))
            or not np.all(np.isfinite(self.motor_omegas))
        ):
            self.pos = np.array([0.0, 0.0, 2.5], dtype=np.float64)
            self.vel[:] = 0.0
            self.quat = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
            self.omega[:] = 0.0
            self.motor_omegas[:] = 0.0
            self.crashed = True
            self.crash_reason = "numerical_instability"
        self._last_propulsion_power_w = (prop1 + 2.0 * prop2 + 2.0 * prop3 + prop4) / 6.0
        return (power1 + 2.0 * power2 + 2.0 * power3 + power4) / 6.0

    def _resolve_contacts(self, dt: float, prev_pos: Optional[np.ndarray] = None) -> None:
        p = self.env.physics
        events = self._last_events

        def _apply_sphere_impulse(n: np.ndarray, vn: float, rest: float) -> None:
            if vn >= 0.0:
                return
            if abs(vn) < 0.08:
                dv_n = -vn * n
            else:
                dv_n = -(1.0 + rest) * vn * n
            dv_norm = float(np.linalg.norm(dv_n))
            if dv_norm > 35.0:
                dv_n = dv_n * (35.0 / dv_norm)
            self.vel += dv_n
            self.contact_count += 1
            self.contact_impulse_n_s += float(np.linalg.norm(dv_n)) * self.total_mass

        # Stop a dry-land vehicle at the shoreline before integrating a fall into the lake.
        if (self._is_ground_robot() and not self._is_amphibious()
                and (p.water_enabled or self.env.water_zones) and not self.crashed):
            if prev_pos is None:
                shore_hit = self._ground_encroaches_water(self.pos)
                last_dry = self.pos
            else:
                last_dry = prev_pos
                shore_hit = False
                count = max(1, math.ceil(math.dist(prev_pos[:2], self.pos[:2]) / 0.35))
                for i in range(1, count + 1):
                    point = prev_pos + (i / count) * (self.pos - prev_pos)
                    if self._ground_encroaches_water(point):
                        shore_hit = True
                        break
                    last_dry = point
            if shore_hit:
                self.pos = last_dry.copy()
                self.vel[:] = 0.0
                self.crashed = True
                self.crash_reason = "water_entry"
                events.append({"kind": "crash", "reason": self.crash_reason})

        # 1. Terrain / bridge deck contact with Coulomb static/dynamic friction
        is_aerial = self._is_aerial_robot()
        px, py, pz = float(self.pos[0]), float(self.pos[1]), float(self.pos[2])
        raw_th = self.terrain_height(px, py)
        th = self._surface_height_at(px, py, pz) if self._marine is None else raw_th
        hull_clearance = self.body_half_height
        contact_x, contact_y = px, py
        if self._marine is not None:
            orientation = _quat_to_rotmat(self.quat)
            axes = orientation * self._marine.half_axes
            hull_clearance = float(np.linalg.norm(axes[2]))
            offsets = 0.72 * np.stack((axes[:, 0], -axes[:, 0], axes[:, 1], -axes[:, 1]))
            xs, ys = px + offsets[:, 0], py + offsets[:, 1]
            support = self.heights_at(xs, ys) - offsets[:, 2] + hull_clearance * math.sqrt(1 - 0.72 ** 2)
            index = int(np.argmax(support))
            if support[index] > th + hull_clearance:
                th = float(support[index] - hull_clearance)
                contact_x, contact_y = float(xs[index]), float(ys[index])
        min_z = th + hull_clearance
        if self.pos[2] <= min_z:
            if self._marine is None and abs(th - raw_th) > 0.25:
                eps = 0.5
                dhdx = (self._surface_height_at(px + eps, py, pz) - self._surface_height_at(px - eps, py, pz)) / (2.0 * eps)
                dhdy = (self._surface_height_at(px, py + eps, pz) - self._surface_height_at(px, py - eps, pz)) / (2.0 * eps)
                n = np.array([-dhdx, -dhdy, 1.0], dtype=np.float64)
                n /= max(1e-9, float(np.linalg.norm(n)))
            else:
                n = self.terrain_normal(contact_x, contact_y)
            vn = float(np.dot(self.vel, n))
            impact_speed = max(0.0, -vn)
            v_t = self.vel - np.dot(self.vel, n) * n
            vt_mag = float(np.linalg.norm(v_t))
            tilt_rad = self._body_tilt_rad()
            self.pos[2] = min_z
            self.grounded = True
            if self._marine is not None and impact_speed > 0.75 and not self.crashed:
                self.crashed = True
                self.crash_reason = "hard_seabed_contact"
                events.append({"kind": "crash", "reason": self.crash_reason})
            if is_aerial and not self.crashed:
                if impact_speed >= 2.8:
                    self.crashed = True
                    self.crash_reason = f"hard_terrain_impact ({impact_speed:.1f} m/s)"
                    events.append({"kind": "crash", "reason": self.crash_reason})
                elif tilt_rad > math.radians(38.0):
                    self.crashed = True
                    self.crash_reason = f"terrain_prop_strike ({math.degrees(tilt_rad):.1f} deg)"
                    events.append({"kind": "crash", "reason": self.crash_reason})
                elif vt_mag >= 3.5:
                    self.crashed = True
                    self.crash_reason = f"terrain_skid_crash ({vt_mag:.1f} m/s)"
                    events.append({"kind": "crash", "reason": self.crash_reason})
            if vn < 0.0:
                if self.crashed or (is_aerial and impact_speed >= 1.0):
                    # Eliminate rubber-ball bouncing for fallen / hard-landing aerial robots
                    dv_n = -vn * n
                    self.vel += dv_n
                    self.contact_count += 1
                    self.contact_impulse_n_s += float(np.linalg.norm(dv_n)) * self.total_mass
                    self.vel *= 0.2
                    self.omega *= 0.2
                else:
                    # Landing gear on an aircraft absorbs a gentle touchdown.
                    e = 0.0 if is_aerial else float(np.clip(self.robot.restitution, 0.0, 0.6))
                    _apply_sphere_impulse(n, vn, e)
            elif self.crashed and is_aerial:
                self.vel *= 0.2
                self.omega *= 0.2
            if vn <= 0.05:
                # Tangent velocity friction (Coulomb)
                v_t = self.vel - np.dot(self.vel, n) * n
                vt_mag = float(np.linalg.norm(v_t))
                mu_s = float(p.ground_friction_static)
                mu_d = float(p.ground_friction_dynamic)
                if vt_mag < 0.15 * mu_s:
                    self.vel -= v_t * min(1.0, dt * 25.0)
                elif vt_mag > 1e-5:
                    dv_f = min(vt_mag, mu_d * p.gravity_mps2 * dt)
                    self.vel -= (v_t / vt_mag) * dv_f
                self.omega *= max(0.0, 1.0 - 6.0 * dt)
        else:
            self.grounded = False

        # 2. Water immersion flag & non-amphibious ground/aerial water crash hazard
        over_w, w_lvl, _ = self.water_level_at(float(self.pos[0]), float(self.pos[1]))
        if self._marine is not None:
            sample = self._marine_water(self.pos, _quat_to_rotmat(self.quat))
            self.in_water = bool(sample.fraction > 0 if self._marine.surface else sample.depth > 0)
            w_lvl = sample.level
            if self._marine.surface and sample.depth > 2*self.body_half_height and not self.crashed:
                self.crashed = True
                self.crash_reason = "foundering"
                events.append({"kind": "crash", "reason": self.crash_reason})
        else:
            self.in_water = bool(over_w and self.pos[2] < w_lvl)
        if self._marine is not None and not self._marine.surface and self.in_water and w_lvl - self.pos[2] > self._marine.depth_rating_m and not self.crashed:
            self.crashed = True
            self.crash_reason = "hull_depth_limit"
            events.append({"kind": "crash", "reason": self.crash_reason})
        if (self._marine is not None and prev_pos is not None and not over_w and not self.crashed
                and self.water_level_at(*prev_pos[:2])[0]):
            self.pos = prev_pos.copy()
            self.vel[:] = 0.0
            self.crashed = True
            self.crash_reason = "shoreline_grounding"
            events.append({"kind": "crash", "reason": self.crash_reason})
        if self.in_water and not self._is_amphibious() and not self.crashed:
            if self.robot.category in ("ugv_rover", "quadruped", "humanoid"):
                sub_depth = float(w_lvl - self.pos[2])
                if sub_depth > 0.55 * max(0.1, float(self.robot.dimensions_m[2])):
                    self.crashed = True
                    self.crash_reason = "water_submersion"
                    events.append({"kind": "crash", "reason": self.crash_reason})
            elif is_aerial:
                self.crashed = True
                self.crash_reason = "water_impact"
                events.append({"kind": "crash", "reason": self.crash_reason})

        # 3 & 4. Additive evaluation: Real-world GIS collision + synthetic buildings/trees + custom 3D mesh
        rad = self.obstacle_radius_m
        start = self.pos.copy() if prev_pos is None else prev_pos
        end = self.pos.copy()
        if self._building_boxes:
            lo = np.minimum(start, end) - rad
            hi = np.maximum(start, end) + rad
            candidates = np.flatnonzero(np.all((self._building_lower <= hi) & (self._building_upper >= lo), axis=1))
        else:
            candidates = ()

        def building_response(box: OrientedBox, normal: np.ndarray) -> None:
            vn = float(self.vel @ normal)
            was_crashed = self.crashed
            seabed_obstacle = box.id.startswith("seabed_")
            if not was_crashed and (seabed_obstacle or vn < (-1.0 if is_aerial else -2.2)
                                    or (is_aerial and np.linalg.norm(self.vel) >= 1.5)):
                self.crashed = True
                self.crash_reason = f"{'seabed_obstacle_contact' if seabed_obstacle else 'building_collision'} ({box.id})"
                events.append({"kind": "crash", "reason": self.crash_reason})
            _apply_sphere_impulse(normal, vn, 0.0 if was_crashed else 0.25)
            if was_crashed and is_aerial:
                self.vel *= 0.2
                self.omega *= 0.2

        has_gis_sweep = hasattr(self._rw_collision, "sweep_flat_buildings")
        if prev_pos is not None and (len(candidates) or self._mesh_collider is not None or has_gis_sweep):
            first_hit = None
            first_box = None
            first_reason = ""
            for i in candidates:
                box = self._building_boxes[i]
                hit = sweep_sphere(start, end, rad, box.closest)
                if hit is not None and (first_hit is None or hit.fraction < first_hit.fraction):
                    first_hit, first_box = hit, box
            if self._mesh_collider is not None:
                hit = self._mesh_collider.sweep_sphere_contact(start, end, rad)
                if hit is not None and (first_hit is None or hit.fraction < first_hit.fraction):
                    first_hit, first_box = hit, None
                    first_reason = f"mesh_collision ({self._mesh_collider.name})"
            if has_gis_sweep:
                gis_contact = self._rw_collision.sweep_flat_buildings(start, end, rad)
                if gis_contact is not None:
                    hit, bid = gis_contact
                    if first_hit is None or hit.fraction < first_hit.fraction:
                        first_hit, first_box = hit, None
                        first_reason = f"building_collision ({bid})"
            if first_hit is not None:
                n = first_hit.normal
                self.pos = start + first_hit.fraction * (end - start)
                if first_box is not None:
                    self.pos += CONTACT_EPS_M * n
                    building_response(first_box, n)
                else:
                    vn = float(self.vel @ n)
                    if not self.crashed and (vn < (-1.0 if is_aerial else -2.2) or (is_aerial and np.linalg.norm(self.vel) >= 1.5)):
                        self.crashed = True
                        self.crash_reason = first_reason
                        events.append({"kind": "crash", "reason": self.crash_reason})
                    _apply_sphere_impulse(n, vn, 0.0 if self.crashed else 0.25)
                    self.pos += CONTACT_EPS_M * n

        if self._rw_collision is not None:
            prev_vel = self.vel.copy()
            was_crashed_rw = self.crashed
            try:
                self.pos, self.vel, rw_crash = self._rw_collision.resolve_sphere_contacts(
                    self.pos,
                    self.vel,
                    rad,
                    is_aerial=is_aerial,
                    already_crashed=was_crashed_rw,
                )
            except TypeError:
                self.pos, self.vel, rw_crash = self._rw_collision.resolve_sphere_contacts(
                    self.pos,
                    self.vel,
                    rad,
                )
            dv_rw = float(np.linalg.norm(self.vel - prev_vel))
            if dv_rw > 1e-6:
                self.contact_count += 1
                self.contact_impulse_n_s += dv_rw * self.total_mass
            if rw_crash and not self.crashed:
                self.crashed = True
                self.crash_reason = rw_crash
                events.append({"kind": "crash", "reason": self.crash_reason})

        # Resolve stationary overlaps and spawns inside synthetic boxes.
        for i in candidates:
            box = self._building_boxes[i]
            signed_distance, normal = box.closest(self.pos)
            if signed_distance < rad:
                self.pos += (rad - signed_distance) * normal
                building_response(box, normal)

        # Synthetic trees (exact match to WorldBuilder3D.ts clamped dimensions & pine cone / deciduous ellipsoid)
        for tr in self.env.trees:
            tx = float(tr.position[0])
            ty = float(tr.position[1])
            tz = float(tr.position[2])
            h = max(2.0, float(tr.height_m))
            r = max(0.8, float(tr.radius_m))
            trunk_r = max(0.14, float(tr.trunk_radius_m))
            is_dec = str(tr.kind).lower() in ("deciduous", "oak", "broadleaf")
            trunk_h = h * (0.48 if is_dec else 0.35)
            max_z_tree = (tz + trunk_h + 1.5 * r) if is_dec else (tz + 1.0094 * h)

            if self.pos[2] + rad < tz or self.pos[2] - rad > max_z_tree:
                continue
            dx = float(self.pos[0]) - tx
            dy = float(self.pos[1]) - ty
            hd = math.hypot(dx, dy)
            if hd > max(r, trunk_r) + rad:
                continue
            ux, uy = (dx / hd, dy / hd) if hd > 1e-6 else (1.0, 0.0)

            # 3a. Trunk cylinder [tz, tz + trunk_h]
            cz_tr = float(np.clip(self.pos[2], tz, tz + trunk_h))
            if hd <= trunk_r and tz <= self.pos[2] <= tz + trunk_h:
                q_tr = np.array([tx + ux * trunk_r, ty + uy * trunk_r, float(self.pos[2])], dtype=np.float64)
                n_tr = np.array([ux, uy, 0.0], dtype=np.float64)
                hit_tr = True
            else:
                rho_q = min(hd, trunk_r)
                q_tr = np.array([tx + ux * rho_q, ty + uy * rho_q, cz_tr], dtype=np.float64)
                diff_tr = self.pos - q_tr
                d_tr = float(np.linalg.norm(diff_tr))
                hit_tr = d_tr < rad
                n_tr = (diff_tr / d_tr) if d_tr > 1e-6 else np.array([ux, uy, 0.0], dtype=np.float64)

            if hit_tr:
                self.pos = q_tr + n_tr * rad
                vn = float(np.dot(self.vel, n_tr))
                speed = float(np.linalg.norm(self.vel))
                was_crashed_t = self.crashed
                if (vn < (-1.0 if is_aerial else -2.5) or (is_aerial and speed >= 1.5)) and not self.crashed:
                    self.crashed = True
                    self.crash_reason = f"tree_collision ({tr.id})"
                    events.append({"kind": "crash", "reason": self.crash_reason})
                _apply_sphere_impulse(n_tr, vn, 0.0 if was_crashed_t else 0.25)
                if was_crashed_t and is_aerial:
                    self.vel *= 0.2
                    self.omega *= 0.2
                dx = float(self.pos[0]) - tx
                dy = float(self.pos[1]) - ty
                hd = math.hypot(dx, dy)
                ux, uy = (dx / hd, dy / hd) if hd > 1e-6 else (1.0, 0.0)

            # 3b. Crown: tapered pine cone or deciduous ellipsoid
            pz = float(self.pos[2])
            if not is_dec:
                z_base = tz + 0.2294 * h
                ch = 0.78 * h
                dz_c = pz - z_base
                inside_cone = (0.0 <= dz_c <= ch) and (hd <= r * (1.0 - dz_c / ch))

                seg_rho, seg_z = -r, ch
                t_s = float(np.clip(((hd - r) * seg_rho + (pz - z_base) * seg_z) / max(1e-9, seg_rho * seg_rho + seg_z * seg_z), 0.0, 1.0))
                q_slant_rho = r * (1.0 - t_s)
                q_slant_z = z_base + t_s * ch
                d_slant = math.hypot(hd - q_slant_rho, pz - q_slant_z)

                q_bot_rho = min(hd, r)
                d_bot = math.hypot(hd - q_bot_rho, pz - z_base)

                if d_slant <= d_bot:
                    q_rho, q_z, d_2d = q_slant_rho, q_slant_z, d_slant
                    sn_len = math.hypot(ch, r)
                    n_cone_2d = (ch / sn_len, r / sn_len)
                else:
                    q_rho, q_z, d_2d = q_bot_rho, z_base, d_bot
                    n_cone_2d = (0.0, -1.0)

                if inside_cone or d_2d < rad:
                    q_cr = np.array([tx + ux * q_rho, ty + uy * q_rho, q_z], dtype=np.float64)
                    if inside_cone:
                        n_cr = np.array([ux * n_cone_2d[0], uy * n_cone_2d[0], n_cone_2d[1]], dtype=np.float64)
                    else:
                        diff_cr = self.pos - q_cr
                        d_cr = float(np.linalg.norm(diff_cr))
                        n_cr = (diff_cr / d_cr) if d_cr > 1e-6 else np.array([ux * n_cone_2d[0], uy * n_cone_2d[0], n_cone_2d[1]], dtype=np.float64)
                    self.pos = q_cr + n_cr * rad
                    vn = float(np.dot(self.vel, n_cr))
                    speed = float(np.linalg.norm(self.vel))
                    was_crashed_c = self.crashed
                    if (vn < (-1.0 if is_aerial else -2.5) or (is_aerial and speed >= 1.5)) and not self.crashed:
                        self.crashed = True
                        self.crash_reason = f"tree_collision ({tr.id})"
                        events.append({"kind": "crash", "reason": self.crash_reason})
                    _apply_sphere_impulse(n_cr, vn, 0.0 if was_crashed_c else 0.25)
                    if was_crashed_c and is_aerial:
                        self.vel *= 0.2
                        self.omega *= 0.2
            else:
                cz_el = tz + 0.48 * h + 0.58 * r
                a_el = r
                b_el = 0.92 * r
                dz_el = pz - cz_el
                inside_el = ((hd / a_el) ** 2 + (dz_el / b_el) ** 2) <= 1.0
                z_abs = abs(dz_el)
                th_e = math.atan2(a_el * z_abs, b_el * max(1e-9, hd))
                e2 = a_el * a_el - b_el * b_el
                for _ in range(4):
                    st, ct = math.sin(th_e), math.cos(th_e)
                    f_val = e2 * st * ct - a_el * hd * st + b_el * z_abs * ct
                    df_val = e2 * (ct * ct - st * st) - a_el * hd * ct - b_el * z_abs * st
                    if abs(df_val) < 1e-9:
                        break
                    th_e = float(np.clip(th_e - f_val / df_val, 0.0, 0.5 * math.pi))
                q_rho = a_el * math.cos(th_e)
                q_z_rel = math.copysign(b_el * math.sin(th_e), dz_el if dz_el != 0.0 else 1.0)
                q_cr = np.array([tx + ux * q_rho, ty + uy * q_rho, cz_el + q_z_rel], dtype=np.float64)
                diff_cr = self.pos - q_cr
                d_cr = float(np.linalg.norm(diff_cr))
                if inside_el or d_cr < rad:
                    if inside_el:
                        nx_r = math.cos(th_e) / a_el
                        nz_r = math.copysign(math.sin(th_e) / b_el, dz_el if dz_el != 0.0 else 1.0)
                        n_cr = np.array([ux * nx_r, uy * nx_r, nz_r], dtype=np.float64)
                        n_cr /= max(1e-9, float(np.linalg.norm(n_cr)))
                    else:
                        n_cr = (diff_cr / d_cr) if d_cr > 1e-6 else np.array([ux, uy, 0.0], dtype=np.float64)
                    self.pos = q_cr + n_cr * rad
                    vn = float(np.dot(self.vel, n_cr))
                    speed = float(np.linalg.norm(self.vel))
                    was_crashed_e = self.crashed
                    if (vn < (-1.0 if is_aerial else -2.5) or (is_aerial and speed >= 1.5)) and not self.crashed:
                        self.crashed = True
                        self.crash_reason = f"tree_collision ({tr.id})"
                        events.append({"kind": "crash", "reason": self.crash_reason})
                    _apply_sphere_impulse(n_cr, vn, 0.0 if was_crashed_e else 0.25)
                    if was_crashed_e and is_aerial:
                        self.vel *= 0.2
                        self.omega *= 0.2

        # Custom 3D world mesh collider (.glb/.gltf/.obj/.stl)
        if self._mesh_collider is not None:
            prev_vel = self.vel.copy()
            was_crashed_m = self.crashed
            self.pos, self.vel, mesh_crash = self._mesh_collider.resolve_sphere_contact(
                self.pos,
                self.vel,
                rad,
                restitution=0.0 if was_crashed_m else float(np.clip(self.robot.restitution, 0.0, 0.6)),
                is_aerial=is_aerial,
                already_crashed=was_crashed_m,
            )
            dv_mesh = float(np.linalg.norm(self.vel - prev_vel))
            if dv_mesh > 1e-6:
                self.contact_count += 1
                self.contact_impulse_n_s += dv_mesh * self.total_mass
            if mesh_crash and not self.crashed:
                self.crashed = True
                self.crash_reason = mesh_crash
                events.append({"kind": "crash", "reason": self.crash_reason})

        # 5. Hard arena out-of-bounds crash check BEFORE world boundary clamp
        bx_half = 0.5 * float(self.env.bounds_m[0]) if len(self.env.bounds_m) >= 1 else self._half_w
        by_half = 0.5 * float(self.env.bounds_m[1]) if len(self.env.bounds_m) >= 2 else self._half_h
        bz_max = (float(self.env.bounds_m[2]) + 10.0) if len(self.env.bounds_m) >= 3 else 90.0
        if not self.crashed and (
            abs(float(self.pos[0])) > bx_half
            or abs(float(self.pos[1])) > by_half
            or float(self.pos[2]) > bz_max
        ):
            self.crashed = True
            self.crash_reason = "out_of_bounds"
            events.append({"kind": "crash", "reason": self.crash_reason})

        # World boundary clamp
        lim_x = max(20.0, self._half_w - 2.0)
        lim_y = max(20.0, self._half_h - 2.0)
        z_max = max(30.0, float(self.env.bounds_m[2]))
        if abs(self.pos[0]) > lim_x or abs(self.pos[1]) > lim_y or self.pos[2] > z_max:
            self.pos[0] = float(np.clip(self.pos[0], -lim_x, lim_x))
            self.pos[1] = float(np.clip(self.pos[1], -lim_y, lim_y))
            self.pos[2] = float(np.clip(self.pos[2], min_z, z_max))
            self.vel *= 0.25

    def _update_lidar(self) -> None:
        max_r = self._lidar_max_range()
        R = _quat_to_rotmat(self.quat)
        dirs_w = (R @ self._lidar_dirs_body.T).T
        n_rays = dirs_w.shape[0]
        ranges = np.full(n_rays, max_r, dtype=np.float64)
        if self._marine is not None and not self.in_water:
            self.lidar_ranges = ranges
            self.lidar_rays_world = []
            return

        # 1. Real-world GIS collision & terrain
        if self._rw_collision is not None:
            ranges = np.minimum(ranges, self._rw_collision.cast_lidar_rays(self.pos, dirs_w, max_r))
        else:
            # Vectorized terrain ray-march + 5-step bisection refinement (< 0.15 m accuracy)
            n_coarse = max(25, int(math.ceil(max_r / 0.85)))
            dists = np.linspace(0.05, max_r, n_coarse, dtype=np.float64)
            px = self.pos[0] + dirs_w[:, 0:1] * dists[None, :]
            py = self.pos[1] + dirs_w[:, 1:2] * dists[None, :]
            pz = self.pos[2] + dirs_w[:, 2:3] * dists[None, :]
            th = self.heights_at(px.ravel(), py.ravel()).reshape(n_rays, n_coarse)
            below = pz <= th
            any_hit = np.any(below, axis=1)
            if np.any(any_hit):
                first_idx = np.argmax(below[any_hit], axis=1)
                hi = dists[first_idx].copy()
                lo = np.where(first_idx > 0, dists[np.maximum(0, first_idx - 1)], 0.05)
                d_hit = dirs_w[any_hit]
                for _ in range(5):
                    mid = 0.5 * (lo + hi)
                    mx = self.pos[0] + d_hit[:, 0] * mid
                    my = self.pos[1] + d_hit[:, 1] * mid
                    mz = self.pos[2] + d_hit[:, 2] * mid
                    m_below = mz <= self.heights_at(mx, my)
                    hi = np.where(m_below, mid, hi)
                    lo = np.where(m_below, lo, mid)
                ranges[any_hit] = np.minimum(ranges[any_hit], np.maximum(0.05, hi))

        # 2. Cast against the same box extents as contact resolution.
        if self._building_boxes:
            n_b = len(self._building_boxes)
            centers = np.array([box.center for box in self._building_boxes])
            hx, hy, hz = np.array([box.half_extent for box in self._building_boxes]).T
            bx, by, bz = centers.T
            c_th = np.array([box.rotation[0, 0] for box in self._building_boxes])
            s_th = np.array([box.rotation[1, 0] for box in self._building_boxes])

            dx_o = self.pos[0] - bx
            dy_o = self.pos[1] - by
            ox_l = dx_o * c_th + dy_o * s_th
            oy_l = -dx_o * s_th + dy_o * c_th
            oz_l = float(self.pos[2])

            rx_l = dirs_w[:, 0:1] * c_th[None, :] + dirs_w[:, 1:2] * s_th[None, :]
            ry_l = -dirs_w[:, 0:1] * s_th[None, :] + dirs_w[:, 1:2] * c_th[None, :]
            rz_l = np.broadcast_to(dirs_w[:, 2:3], (n_rays, n_b))

            inv_rx = np.where(np.abs(rx_l) > 1e-8, 1.0 / np.where(np.abs(rx_l) > 1e-8, rx_l, 1.0), 1e9)
            inv_ry = np.where(np.abs(ry_l) > 1e-8, 1.0 / np.where(np.abs(ry_l) > 1e-8, ry_l, 1.0), 1e9)
            inv_rz = np.where(np.abs(rz_l) > 1e-8, 1.0 / np.where(np.abs(rz_l) > 1e-8, rz_l, 1.0), 1e9)

            tx1 = (-hx[None, :] - ox_l[None, :]) * inv_rx
            tx2 = (hx[None, :] - ox_l[None, :]) * inv_rx
            ty1 = (-hy[None, :] - oy_l[None, :]) * inv_ry
            ty2 = (hy[None, :] - oy_l[None, :]) * inv_ry
            tz1 = ((bz - hz)[None, :] - oz_l) * inv_rz
            tz2 = ((bz + hz)[None, :] - oz_l) * inv_rz

            tmin = np.maximum(0.05, np.maximum(np.minimum(tx1, tx2), np.maximum(np.minimum(ty1, ty2), np.minimum(tz1, tz2))))
            tmax = np.minimum(ranges[:, None], np.minimum(np.maximum(tx1, tx2), np.minimum(np.maximum(ty1, ty2), np.maximum(tz1, tz2))))
            hit_b = tmin <= tmax
            if np.any(hit_b):
                t_best = np.min(np.where(hit_b, tmin, max_r), axis=1)
                ranges = np.minimum(ranges, t_best)

        # 3. Vectorized trees (trunk cylinders + pine cones + deciduous ellipsoids)
        if self.env.trees:
            tx = np.array([float(tr.position[0]) for tr in self.env.trees], dtype=np.float64)
            ty = np.array([float(tr.position[1]) for tr in self.env.trees], dtype=np.float64)
            tz = np.array([float(tr.position[2]) for tr in self.env.trees], dtype=np.float64)
            th_a = np.array([max(2.0, float(tr.height_m)) for tr in self.env.trees], dtype=np.float64)
            tr_rad = np.array([max(0.8, float(tr.radius_m)) for tr in self.env.trees], dtype=np.float64)
            trunk_r = np.array([max(0.14, float(tr.trunk_radius_m)) for tr in self.env.trees], dtype=np.float64)
            is_dec = np.array([str(tr.kind).lower() in ("deciduous", "oak", "broadleaf") for tr in self.env.trees], dtype=bool)
            trunk_h = np.where(is_dec, 0.48 * th_a, 0.35 * th_a)

            ox_t = self.pos[0] - tx
            oy_t = self.pos[1] - ty
            dx_r = dirs_w[:, 0:1]
            dy_r = dirs_w[:, 1:2]
            dz_r = dirs_w[:, 2:3]

            # 3a. Trunk cylinders
            a_tr = dx_r * dx_r + dy_r * dy_r
            b_tr = 2.0 * (ox_t[None, :] * dx_r + oy_t[None, :] * dy_r)
            c_tr = (ox_t * ox_t + oy_t * oy_t - trunk_r * trunk_r)[None, :]
            disc_tr = b_tr * b_tr - 4.0 * a_tr * c_tr
            valid_tr = (a_tr > 1e-8) & (disc_tr >= 0.0)
            if np.any(valid_tr):
                sq_tr = np.sqrt(np.maximum(0.0, disc_tr))
                denom_tr = np.where(a_tr > 1e-8, 2.0 * a_tr, 1.0)
                for t_cand in ((-b_tr - sq_tr) / denom_tr, (-b_tr + sq_tr) / denom_tr):
                    hz_tr = self.pos[2] + dz_r * t_cand
                    ok_tr = (
                        valid_tr
                        & (t_cand > 0.05)
                        & (t_cand < ranges[:, None])
                        & (hz_tr >= tz[None, :])
                        & (hz_tr <= (tz + trunk_h)[None, :])
                    )
                    if np.any(ok_tr):
                        ranges = np.minimum(ranges, np.min(np.where(ok_tr, t_cand, max_r), axis=1))

            # 3b. Pine tapered cones
            pine_mask = ~is_dec
            if np.any(pine_mask):
                p_tx = tx[pine_mask]
                p_ty = ty[pine_mask]
                p_tz = tz[pine_mask]
                p_h = th_a[pine_mask]
                p_r = tr_rad[pine_mask]
                z_base = p_tz + 0.2294 * p_h
                ch = 0.78 * p_h
                z_top = p_tz + 1.0094 * p_h
                k2 = (p_r / ch) ** 2

                vx = self.pos[0] - p_tx
                vy = self.pos[1] - p_ty
                vz = self.pos[2] - z_top

                a_cn = dx_r * dx_r + dy_r * dy_r - k2[None, :] * dz_r * dz_r
                b_cn = 2.0 * (vx[None, :] * dx_r + vy[None, :] * dy_r - k2[None, :] * vz[None, :] * dz_r)
                c_cn = (vx * vx + vy * vy - k2 * vz * vz)[None, :]
                disc_cn = b_cn * b_cn - 4.0 * a_cn * c_cn

                quad_ok = (np.abs(a_cn) >= 1e-8) & (disc_cn >= 0.0)
                if np.any(quad_ok):
                    sq_cn = np.sqrt(np.maximum(0.0, disc_cn))
                    denom_cn = np.where(np.abs(a_cn) >= 1e-8, 2.0 * a_cn, 1.0)
                    for t_cand in ((-b_cn - sq_cn) / denom_cn, (-b_cn + sq_cn) / denom_cn):
                        hz_cn = self.pos[2] + dz_r * t_cand
                        ok_cn = (
                            quad_ok
                            & (t_cand > 0.05)
                            & (t_cand < ranges[:, None])
                            & (hz_cn >= z_base[None, :])
                            & (hz_cn <= z_top[None, :])
                        )
                        if np.any(ok_cn):
                            ranges = np.minimum(ranges, np.min(np.where(ok_cn, t_cand, max_r), axis=1))

                # Linear edge case when ray is parallel to cone generator
                lin_ok = (np.abs(a_cn) < 1e-8) & (np.abs(b_cn) > 1e-8)
                if np.any(lin_ok):
                    t_lin = -c_cn / np.where(np.abs(b_cn) > 1e-8, b_cn, 1.0)
                    hz_lin = self.pos[2] + dz_r * t_lin
                    ok_lin = (
                        lin_ok
                        & (t_lin > 0.05)
                        & (t_lin < ranges[:, None])
                        & (hz_lin >= z_base[None, :])
                        & (hz_lin <= z_top[None, :])
                    )
                    if np.any(ok_lin):
                        ranges = np.minimum(ranges, np.min(np.where(ok_lin, t_lin, max_r), axis=1))

                # Bottom disk cap at z = z_base
                cap_dz_ok = np.abs(dz_r) > 1e-6
                if np.any(cap_dz_ok):
                    t_cap = (z_base[None, :] - self.pos[2]) / np.where(cap_dz_ok, dz_r, 1.0)
                    hx_cap = self.pos[0] + dx_r * t_cap - p_tx[None, :]
                    hy_cap = self.pos[1] + dy_r * t_cap - p_ty[None, :]
                    ok_cap = (
                        cap_dz_ok
                        & (t_cap > 0.05)
                        & (t_cap < ranges[:, None])
                        & ((hx_cap * hx_cap + hy_cap * hy_cap) <= (p_r * p_r)[None, :])
                    )
                    if np.any(ok_cap):
                        ranges = np.minimum(ranges, np.min(np.where(ok_cap, t_cap, max_r), axis=1))

            # 3c. Deciduous crown ellipsoids
            if np.any(is_dec):
                d_tx = tx[is_dec]
                d_ty = ty[is_dec]
                d_tz = tz[is_dec]
                d_h = th_a[is_dec]
                d_r = tr_rad[is_dec]
                d_rz = 0.92 * d_r
                d_cz = d_tz + 0.48 * d_h + 0.58 * d_r

                vx_s = (self.pos[0] - d_tx) / d_r
                vy_s = (self.pos[1] - d_ty) / d_r
                vz_s = (self.pos[2] - d_cz) / d_rz
                dx_s = dx_r / d_r[None, :]
                dy_s = dy_r / d_r[None, :]
                dz_s = dz_r / d_rz[None, :]

                a_el = dx_s * dx_s + dy_s * dy_s + dz_s * dz_s
                b_el = 2.0 * (vx_s[None, :] * dx_s + vy_s[None, :] * dy_s + vz_s[None, :] * dz_s)
                c_el = (vx_s * vx_s + vy_s * vy_s + vz_s * vz_s - 1.0)[None, :]
                disc_el = b_el * b_el - 4.0 * a_el * c_el
                valid_el = (a_el > 1e-9) & (disc_el >= 0.0)
                if np.any(valid_el):
                    sq_el = np.sqrt(np.maximum(0.0, disc_el))
                    denom_el = np.where(a_el > 1e-9, 2.0 * a_el, 1.0)
                    t1_el = (-b_el - sq_el) / denom_el
                    t2_el = (-b_el + sq_el) / denom_el
                    t_el = np.where(
                        valid_el & (t1_el > 0.05),
                        t1_el,
                        np.where(valid_el & (t2_el > 0.05), t2_el, max_r),
                    )
                    t_el = np.where(t_el < ranges[:, None], t_el, max_r)
                    ranges = np.minimum(ranges, np.min(t_el, axis=1))

        # 4. Custom 3D mesh collider rays
        if self._mesh_collider is not None:
            ranges = np.minimum(ranges, self._mesh_collider.cast_rays(self.pos, dirs_w, max_r))

        # 5. Active incident spheres (vectorized + ray-gap angular projection)
        for inc in self.incidents.active:
            if inc.spec.type in ("wind_gust", "current_surge", "motor_failure", "gps_jamming"):
                continue
            oc = self.pos - inc.position
            r_eff = max(0.25, float(inc.spec.radius_m) * (1.35 if inc.spec.type == "bird_strike" else 1.0))
            c = float(np.dot(oc, oc)) - r_eff * r_eff
            bcoef = 2.0 * (dirs_w @ oc)
            disc = bcoef * bcoef - 4.0 * c
            hit = disc >= 0.0
            if np.any(hit):
                t_hit = np.where(hit, (-bcoef - np.sqrt(np.maximum(0.0, disc))) * 0.5, max_r)
                ok = hit & (t_hit > 0.05) & (t_hit < ranges)
                ranges = np.where(ok, t_hit, ranges)

            # Close discrete ray-spacing blind spot by projecting onto covering ray bin(s)
            center_dist = float(np.linalg.norm(inc.position - self.pos))
            surf_d = center_dist - r_eff
            if center_dist > 1e-6 and 0.05 < surf_d < max_r:
                u_inc = (inc.position - self.pos) / center_dist
                dots = dirs_w @ u_inc
                best_idx = int(np.argmax(dots))
                best_dot = float(dots[best_idx])
                if best_dot >= 0.78:
                    clamp_d = max(0.05, surf_d)
                    ranges[best_idx] = min(ranges[best_idx], clamp_d)
                    thresh = max(0.92, best_dot - 0.04)
                    adj = np.where(dots >= thresh)[0]
                    for j in adj:
                        ranges[int(j)] = min(ranges[int(j)], clamp_d)

        if self._marine is not None and not self._marine.surface:
            _, level, _ = self.water_level_at(float(self.pos[0]), float(self.pos[1]))
            ranges[dirs_w[:, 2] * ranges > level - self.pos[2]] = max_r
        self.lidar_ranges = np.clip(ranges, 0.05, max_r)
        # Export world-space endpoints for compact 3D laser rendering
        pts = self.pos[None, :] + dirs_w * self.lidar_ranges[:, None]
        self.lidar_rays_world = [
            [round(float(pts[i, 0]), 3), round(float(pts[i, 1]), 3), round(float(pts[i, 2]), 3)]
            for i in range(n_rays)
        ]

    def _update_sensors(
        self,
        render_vision: bool = False,
        camera_frame: Optional[np.ndarray] = None,
    ) -> Dict[str, Any]:
        th = self.terrain_height(float(self.pos[0]), float(self.pos[1]))
        agl = max(0.0, float(self.pos[2]) - th)
        motor_rpms = self.motor_omegas * (60.0 / (2.0 * math.pi))
        submerged = self._marine is not None and not self._marine.surface and self.in_water
        noise = self._sensor_noise_scale * self.marine_randomization.get("sensor_noise_scale", 1.0)
        self.sensors.measure(
            pos=self.pos,
            vel=self.vel,
            acc_world=self._last_acc_world,
            quat=self.quat,
            omega=self.omega,
            agl=agl,
            lidar_ranges=self.lidar_ranges,
            max_lidar_range=self._lidar_max_range(),
            gps_jammed=self.gps_jammed,
            gravity_mps2=float(self.env.physics.gravity_mps2),
            render_vision=render_vision,
            camera_frame=camera_frame,
            motor_rpms=motor_rpms,
            noise_scale=noise,
            latency_ms=self._effective_obs_delay_ms(),
            temp_c=float(self.thermal.config.ambient_temp_c),
            compute_latency_ms=float(self.thermal.added_latency_ms),
            submerged=submerged,
        )
        if self._marine is not None:
            rotation = _quat_to_rotmat(self.quat)
            water = self._marine_water(self.pos, rotation)
            if self._marine.surface:
                self._marine_sensors = {
                    "nav_position_m": self.sensors.to_dict().get("gps_pos_m") or self.pos.tolist(),
                    "speed_over_ground_mps": (self.vel + self._rng.normal(0, .025*noise, 3)).tolist(),
                    "radar_ranges_m": self.lidar_ranges.tolist(),
                    "water_current_mps": water.current.tolist(),
                    "sounder_depth_m": round(max(0., water.level-th), 3) if water.wet else None,
                }
                return self.get_sensor_dict()
            self._marine_sensors = self._marine_navigation.measure(
                self.t, self.pos, self.vel, rotation, water, agl, self.lidar_ranges,
                self._lidar_max_range(), float(self.env.physics.gravity_mps2), noise,
                clutter=(self.env.physics.acoustic_clutter if self.env.physics.acoustic_clutter is not None
                         else 0.17 if water.level - th > 200 else 0.36),
                bottom_slope=1.0 - float(self.terrain_normal(*self.pos[:2])[2]),
                self_noise=float(np.mean(np.abs(self.actuator_outputs) ** 2)),
            )
            if submerged:
                lights = float(self.robot.structure_profile.get("camera_lights_m", 8.0 if self.robot.sensors.camera_enabled else 0.0))
                self._marine_sensors.update(water_optics(self.env.physics, water.depth, water.level - th, lights))
        return self.get_sensor_dict()

    def get_sensor_dict(self) -> Dict[str, Any]:
        return {**self.sensors.to_dict(), **self._marine_sensors}

    def trigger_incident(
        self,
        incident_id: Optional[str] = None,
        incident_type: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        evt = self.incidents.trigger(
            self.pos,
            self.vel,
            incident_id=incident_id,
            incident_type=incident_type,
        )
        if evt:
            self._last_events.append(evt)
        return evt

    def step(
        self,
        action: np.ndarray | List[float],
        dt: Optional[float] = None,
        manual_override: Optional[Dict[str, float]] = None,
        fixed_step: bool = True,
        render_vision: bool = False,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Advance physics by `dt` seconds using RK4 substeps matching `physics_hz`."""
        if fixed_step:
            step_dt = FIXED_CONTROL_DT if dt is None else float(np.clip(dt, 0.005, 0.1))
            physics_hz = int(np.clip(self.env.physics.physics_hz, 60, 480))
            substeps = max(2, int(round(step_dt * physics_hz)))
            sub_dt = step_dt / float(substeps)
        else:
            step_dt = float(dt if dt is not None else FIXED_CONTROL_DT)
            step_dt = float(np.clip(step_dt, 0.002, 0.1))
            physics_hz = int(np.clip(self.env.physics.physics_hz, 60, 480))
            substeps = max(1, int(math.ceil(step_dt * physics_hz)))
            sub_dt = step_dt / float(substeps)

        self._last_events = []
        self.contact_count = 0
        self.contact_impulse_n_s = 0.0

        if manual_override is not None:
            act_vec = self.mixer.manual_to_action(
                float(manual_override.get("throttle", 0.0)),
                float(manual_override.get("pitch", 0.0)),
                float(manual_override.get("roll", 0.0)),
                float(manual_override.get("yaw", 0.0)),
            )
        else:
            act_vec = np.asarray(action, dtype=np.float64).ravel()

        if len(act_vec) < self.action_dim:
            padded = np.zeros(self.action_dim, dtype=np.float64)
            padded[: len(act_vec)] = act_vec
            act_vec = padded
        else:
            act_vec = act_vec[: self.action_dim]
        act_vec = np.clip(act_vec, -1.0, 1.0)
        self.last_jerk = float(np.mean(np.abs(act_vec - self.prev_action)))
        self.last_action_accel = float(np.mean(np.abs(act_vec - 2.0 * self.prev_action + self.prev_prev_action)))
        self.prev_prev_action = self.prev_action.copy()
        self.prev_action = act_vec.copy()

        # Timestamp commands so short transport delays are visible within a control step.
        act_delay_ms = self._effective_action_delay_ms()
        self.last_action_delay_ms = act_delay_ms
        if act_delay_ms > 0.0:
            arrives_at = self.t + act_delay_ms * 0.001
            if self._action_queue:
                # Preserve command order if compute or transport latency changes in flight.
                arrives_at = max(arrives_at, self._action_queue[-1][0])
            self._action_queue.append((arrives_at, act_vec))
        else:
            self._action_queue.clear()
            self._applied_action = act_vec

        # Wind + Dryden turbulence + boundary-layer wind shear near terrain surface
        base_wind = np.array(self.env.physics.wind_mps[:3], dtype=np.float64)
        ti = float(np.clip(self.env.physics.turbulence_intensity, 0.0, 2.0))
        sigma = ti * (1.2 + 0.3 * float(np.linalg.norm(base_wind)))
        alpha_t = math.exp(-step_dt / DRYDEN_TAU_S)
        noise = self._rng.normal(0.0, 1.0, size=3)
        self._turb_state = alpha_t * self._turb_state + math.sqrt(max(0.0, 1.0 - alpha_t * alpha_t)) * sigma * noise

        # Phase 1: incident triggers & non-physical field disturbances before RK4 substeps
        gust_add, gps_jam, failed_m, trig_events = self.incidents.step_triggers_and_fields(
            self.t,
            step_dt,
            self.pos,
            self.vel,
        )
        self._last_events.extend(trig_events)
        self.gps_jammed = gps_jam
        self.failed_motors = failed_m
        if self._marine is not None:
            self._marine_surge = self.incidents.current_surge.copy()

        th_now = self.terrain_height(float(self.pos[0]), float(self.pos[1]))
        agl_now = max(0.0, float(self.pos[2]) - th_now)
        shear_scale = 0.55 + 0.45 * min(1.0, agl_now / 10.0)
        self.current_wind = base_wind * shear_scale + self._turb_state + gust_add

        pos_before = self.pos.copy()
        prev_vel_step = self.vel.copy()
        total_prop_power = 0.0
        for i in range(substeps):
            substep_t = self.t + i * sub_dt
            while self._action_queue and self._action_queue[0][0] <= substep_t + 1e-10:
                _, self._applied_action = self._action_queue.popleft()
            cmds = self.mixer.mix(self._applied_action, self.quat, self.omega, sub_dt)
            for idx in self.failed_motors:
                if 0 <= idx < len(cmds):
                    cmds[idx] = 0.0
            for idx in self.thermal.burned_out_motors:
                if 0 <= idx < len(cmds):
                    cmds[idx] = 0.0
            self.actuator_outputs = cmds
            prev_substep_pos = self.pos
            self._rk4_substep(sub_dt, self.current_wind, cmds)
            total_prop_power += self._last_propulsion_power_w
            self._resolve_contacts(sub_dt, prev_substep_pos)
            if self.crash_reason in ("water_entry", "shoreline_grounding", "hull_depth_limit"):
                break

        # Inverted low-altitude crash & hard arena OOB safety check for aerial robots
        if self._is_aerial_robot() and not self.crashed:
            tilt_rad_post = self._body_tilt_rad()
            th_post = self.terrain_height(float(self.pos[0]), float(self.pos[1]))
            agl_post = float(self.pos[2]) - th_post
            if tilt_rad_post > math.radians(105.0) and agl_post < 2.0:
                self.crashed = True
                self.crash_reason = "inverted_ground_crash"
                self._last_events.append({"kind": "crash", "reason": self.crash_reason})
        if not self.crashed and len(self.env.bounds_m) >= 3:
            if (
                abs(float(self.pos[0])) > 0.5 * float(self.env.bounds_m[0])
                or abs(float(self.pos[1])) > 0.5 * float(self.env.bounds_m[1])
                or float(self.pos[2]) > float(self.env.bounds_m[2]) + 10.0
            ):
                self.crashed = True
                self.crash_reason = "out_of_bounds"
                self._last_events.append({"kind": "crash", "reason": self.crash_reason})

        # Phase 2: physical hazards using continuous swept relative motion [pos_before, self.pos]
        imp_dv, imp_dw, haz_events, min_inc_d = self.incidents.step_physical_hazards(
            dt=step_dt,
            prev_drone_pos=pos_before,
            drone_pos=self.pos,
            drone_vel=self.vel,
            drone_radius=self.body_radius,
            obstacle_radius=self.obstacle_radius_m,
            drone_mass=self.total_mass,
            terrain_height_fn=self.terrain_height,
            water_at=self.water_level_at,
            air_density=self._effective_rho,
            gravity_mps2=float(self.env.physics.gravity_mps2),
        )
        self._last_events.extend(haz_events)
        self.min_incident_dist = min_inc_d

        if np.any(np.abs(imp_dv) > 1e-6):
            self.vel += imp_dv
            self.omega += imp_dw
        for ev in haz_events:
            if ev.get("fatal") is True and not self.crashed:
                self.crashed = True
                self.crash_reason = str(ev.get("crash_reason") or "incident_impact")
                self._last_events.append({"kind": "crash", "reason": self.crash_reason})
                break

        self._last_acc_world = (self.vel - prev_vel_step) / max(1e-6, step_dt)
        self.t += step_dt
        avg_prop_power_w = total_prop_power / float(substeps)

        # Advance high-fidelity BMS & 3-node lumped RC Thermal Model
        b_tel = self.bms.step(
            dt=step_dt,
            propulsion_power_w=avg_prop_power_w,
            compute_power_w=self.thermal.compute_power_w,
            battery_temp_c=self.thermal.battery_temp_c,
        )
        self.power_w = float(b_tel.power_w)

        airspeed_mps = float(np.linalg.norm(self.vel - self.current_wind))
        t_tel = self.thermal.step(
            dt=step_dt,
            motor_copper_losses_w=self._motor_copper_losses,
            motor_core_losses_w=self._motor_core_losses,
            esc_loss_w=b_tel.esc_loss_w,
            motor_propwash_mps=self._motor_propwash_mps,
            battery_current_a=b_tel.current_a,
            battery_r_int_ohm=b_tel.internal_resistance_ohm,
            battery_chemistry=b_tel.chemistry,
            airspeed_mps=airspeed_mps,
            air_density_kgm3=self._effective_rho,
            ambient_temp_c=(self._marine_water(self.pos, _quat_to_rotmat(self.quat)).temperature_c
                            if self._marine and self.in_water else float(self.env.physics.temperature_c)),
        )
        # Emit battery / thermal state-transition events cleanly
        if b_tel.failsafe_state != self._last_battery_failsafe:
            self._last_battery_failsafe = b_tel.failsafe_state
            if b_tel.failsafe_state != "nominal":
                self._last_events.append(
                    {
                        "kind": f"battery_{b_tel.failsafe_state}",
                        "failsafe_state": b_tel.failsafe_state,
                        "reason": b_tel.failsafe_reason,
                        "soc_pct": b_tel.soc_pct,
                        "voltage_v": b_tel.terminal_voltage_v,
                    }
                )
        if t_tel.thermal_state != self._last_thermal_state:
            self._last_thermal_state = t_tel.thermal_state
            if t_tel.thermal_state in ("throttling", "derating", "critical_shutdown"):
                self._last_events.append(
                    {
                        "kind": f"thermal_{t_tel.thermal_state}",
                        "thermal_state": t_tel.thermal_state,
                        "motor_temp_c": t_tel.motor_temp_c,
                        "battery_temp_c": t_tel.battery_temp_c,
                        "compute_junction_temp_c": t_tel.compute_junction_temp_c,
                        "compute_throttle_factor": t_tel.compute_throttle_factor,
                        "warnings": list(t_tel.thermal_warnings),
                    }
                )

        # Only authored stops count as arrivals. Generated path nodes guide motion around obstacles.
        if not self.crashed and not self.task_completed and self._mission_nodes:
            goal = self.current_goal()
            arrival_index = self._mission_arrivals[self._mission_cursor]
            if self._destination_reached(pos_before, self.pos, goal, arrival_index is not None):
                self._mission_cursor += 1
                distance_to_reached = round(math.dist(self.pos, goal), 3)
                if arrival_index is None:
                    self._last_events.append({
                        "kind": "route_node_reached", "distance_to_reached_m": distance_to_reached,
                    })
                else:
                    self.waypoints_completed += 1
                    self.task_completed = self.waypoints_completed == self.total_waypoints
                    self.goal_index = min(arrival_index + 1, self.total_waypoints - 1)
                    self._last_events.append({
                        "kind": "waypoint_reached", "reached_index": arrival_index,
                        "distance_to_reached_m": distance_to_reached, "goal_index": self.goal_index,
                        "waypoints_completed": self.waypoints_completed, "total_waypoints": self.total_waypoints,
                        "final": self.task_completed,
                    })
                    if self.task_completed:
                        self._last_events.append({
                            "kind": "task_completed", "waypoints_completed": self.waypoints_completed,
                            "total_waypoints": self.total_waypoints, "sim_time_s": round(self.t, 3),
                        })

        # Append trajectory point
        pt = [round(float(x), 3) for x in self.pos]
        if not self.trajectory or math.dist(pt, self.trajectory[-1]) > 0.12:
            self.trajectory.append(pt)
            if len(self.trajectory) > 180:
                self.trajectory = self.trajectory[-180:]

        self._update_lidar()
        self._update_sensors(render_vision=render_vision)

        # Deliver timestamped samples in order, even when the control step length changes.
        obs_delay_ms = self._effective_obs_delay_ms()
        self.last_obs_delay_ms = obs_delay_ms
        self._latest_obs = self._build_obs_now(use_noisy=self._use_noisy_obs())
        if obs_delay_ms > 0.0:
            arrives_at = self.t + obs_delay_ms * 0.001
            if self._obs_queue:
                arrives_at = max(arrives_at, self._obs_queue[-1][0])
            self._obs_queue.append((arrives_at, self._latest_obs))
            while self._obs_queue and self._obs_queue[0][0] <= self.t + 1e-10:
                _, self._delayed_obs = self._obs_queue.popleft()
        else:
            if self._obs_queue:
                self._obs_queue.clear()
            self._delayed_obs = self._latest_obs.copy()

        obs = self.get_obs()
        state_dict = self.get_state_dict()
        return obs, state_dict

    def _build_obs_now(self, use_noisy: bool = False) -> np.ndarray:
        goal = self.current_goal()
        roll, pitch, yaw = _quat_to_euler(self.quat)
        if self._marine is not None:
            s = self.get_sensor_dict()
            pos_obs = np.asarray(s.get("nav_position_m", self.pos), dtype=np.float64)
            rel_goal = (goal - pos_obs) / 25.0
            if self._marine.surface:
                vel_obs = np.asarray(s.get("speed_over_ground_mps", [0.] * 3))
            else:
                vel_obs = _quat_to_rotmat(self.quat) @ np.asarray(s.get("dvl_velocity_body_mps", [0.0] * 3))
            roll_obs, pitch_obs, yaw_obs = roll, pitch, yaw
            if use_noisy:
                angles = self._rng.normal(0.0, 0.008 * self._sensor_noise_scale, size=3)
                roll_obs, pitch_obs, yaw_obs = np.asarray([roll, pitch, yaw]) + angles
            omega_obs = np.asarray(s.get("gyro_rads", self.omega), dtype=np.float64)
            clearance = s.get("sounder_depth_m" if self._marine.surface else "dvl_altitude_m")
            agl = -1.0 if clearance is None else float(clearance) / 20.0
            sonar = s.get("radar_ranges_m" if self._marine.surface else "sonar_ranges_m", [])
            lidar_norm = np.asarray(sonar) / self._lidar_max_range() if len(sonar) else np.ones_like(self.lidar_ranges)
        elif use_noisy:
            s = self.sensors.to_dict()
            pos_obs = np.array(s.get("gps_pos_m", self.pos), dtype=np.float64)
            rel_goal = (goal - pos_obs) / 25.0
            n_scale = max(0.0, float(self._sensor_noise_scale))
            vel_obs = self.vel + self._rng.normal(0.0, 0.04 * n_scale, size=3)
            att_noise = self._rng.normal(0.0, 0.008 * n_scale, size=3)
            roll_obs, pitch_obs, yaw_obs = roll + float(att_noise[0]), pitch + float(att_noise[1]), yaw + float(att_noise[2])
            omega_obs = np.array(s.get("gyro_rads", self.omega), dtype=np.float64)
            baro_alt = float(s.get("baro_alt_m", self.pos[2]))
            th = self.terrain_height(float(pos_obs[0]), float(pos_obs[1]))
            agl = (baro_alt - th) / 20.0
            raw_lidar = s.get("lidar_ranges_m")
            if isinstance(raw_lidar, list) and len(raw_lidar) == len(self.lidar_ranges):
                lidar_arr = np.array(raw_lidar, dtype=np.float64)
            else:
                lidar_arr = self.lidar_ranges
            lidar_norm = lidar_arr / max(1.0, self._lidar_max_range())
        else:
            rel_goal = (goal - self.pos) / 25.0
            if self.gps_jammed:
                rel_goal = rel_goal + self._rng.normal(0.0, 0.25, size=3)
            vel_obs = self.vel
            roll_obs, pitch_obs, yaw_obs = roll, pitch, yaw
            omega_obs = self.omega
            th = self.terrain_height(float(self.pos[0]), float(self.pos[1]))
            agl = (float(self.pos[2]) - th) / 20.0
            lidar_norm = self.lidar_ranges / max(1.0, self._lidar_max_range())

        if not self._mission_nodes or self.task_completed:
            rel_goal = np.zeros(3)
        wind_obs = np.zeros(3, dtype=np.float64) if self._hide_wind_in_obs else (self.current_wind / 15.0)
        if self._marine is not None and self._marine.surface:
            flow = self._marine_sensors.get("water_current_mps", [0., 0., 0.])
            wind_obs = np.array([flow[0], flow[1], float(self.sensors.to_dict().get("gps_valid", False))])
        elif self._marine is not None:
            depth = self._marine_sensors.get("pressure_depth_m")
            wind_obs = np.array([
                min(4.0, float(depth or 0.0) / max(40.0, self._marine.depth_rating_m / 4.0)),
                float(self._marine_sensors.get("dvl_bottom_lock", False)),
                float(depth is not None),
            ])
        parts = [
            np.clip(rel_goal, -4.0, 4.0),
            np.clip(vel_obs / 15.0, -4.0, 4.0),
            np.array([roll_obs / math.pi, pitch_obs / math.pi, yaw_obs / math.pi]),
            np.clip(omega_obs / 6.0, -4.0, 4.0),
            np.clip(wind_obs, -4.0, 4.0),
            np.array([self.battery_soc, float(np.clip(agl, -1.0, 4.0)), 1.0 if self.in_water else 0.0]),
            np.clip(lidar_norm, 0.0, 1.0),
        ]
        if getattr(self, "_include_thermo_obs", False):
            parts.append(self.get_battery_thermal_obs().astype(np.float64))
        obs = np.concatenate(parts).astype(np.float32)
        return np.nan_to_num(obs, nan=0.0, posinf=1.0, neginf=-1.0)

    def get_obs(self) -> np.ndarray:
        if self._use_noisy_obs() or self._effective_obs_delay_ms() > 0.0:
            out = self._delayed_obs.copy()
            if self._marine is None and self._hide_wind_in_obs and out.shape[0] >= 15:
                out[12:15] = 0.0
            return out
        return self._build_obs_now(use_noisy=False)

    def get_state_dict(self) -> Dict[str, Any]:
        goal = self.current_goal()
        dist_goal = float(np.linalg.norm(self.pos - goal))
        rpms = [round(float(w * (60.0 / (2.0 * math.pi))), 1) for w in self.motor_omegas]
        return {
            "t": round(self.t, 4),
            "position": [round(float(x), 4) for x in self.pos],
            "velocity": [round(float(x), 4) for x in self.vel],
            "acceleration": [round(float(x), 4) for x in self._last_acc_world],
            "quaternion": [round(float(x), 5) for x in self.quat],
            "angular_velocity": [round(float(x), 4) for x in self.omega],
            "actuator_outputs": [round(float(x), 4) for x in self.actuator_outputs],
            "motor_rpms": rpms,
            "battery_voltage_v": round(self.battery_voltage_v, 3),
            "battery_cutoff_v": float(self.bms.config.cutoff_voltage_v or self.robot.battery.cutoff_voltage_v),
            "battery_soc": round(self.battery_soc, 4),
            "power_w": round(self.power_w, 2),
            "battery": self.bms.to_dict(),
            "thermal": self.thermal.to_dict(),
            "earth_thermal": self.get_earth_thermal(),
            "battery_failsafe": self.bms.failsafe_state,
            "compute_throttle_factor": round(float(self.thermal.compute_throttle_factor), 4),
            "compute_latency_ms": round(float(self.thermal.added_latency_ms), 3),
            "compute_throttle_temp_c": float(self.thermal.config.compute_throttle_start_c),
            "motor_derating_factor": round(float(self.thermal.get_telemetry().motor_derating_factor), 4),
            "battery_thermal_obs": [round(float(x), 4) for x in self.get_battery_thermal_obs().tolist()],
            "wind_mps": [round(float(x), 3) for x in self.current_wind],
            "lidar_ranges": [round(float(x), 3) for x in self.lidar_ranges],
            "min_lidar_m": round(float(np.min(self.lidar_ranges)) if len(self.lidar_ranges) else 25.0, 3),
            "dist_goal_m": round(dist_goal, 3),
            "agl_m": round(float(self.pos[2]) - self.terrain_height(float(self.pos[0]), float(self.pos[1])), 3),
            "control_dt_s": FIXED_CONTROL_DT,
            "goal_index": self.goal_index,
            "goal_position": [round(float(x), 3) for x in goal],
            "task_completed": self.task_completed,
            "waypoints_completed": self.waypoints_completed,
            "total_waypoints": self.total_waypoints,
            "mission_has_goal": bool(self._mission_nodes) and not self.task_completed,
            "mission_error": self.mission_error,
            "crashed": self.crashed,
            "crash_reason": self.crash_reason,
            "in_water": self.in_water,
            "grounded": self.grounded,
            "gps_jammed": self.gps_jammed,
            "failed_motors": list(self.failed_motors),
            "sensors": self.get_sensor_dict(),
            "contact_count": int(self.contact_count),
            "contact_impulse_n_s": round(float(self.contact_impulse_n_s), 4),
            "min_incident_dist_m": round(self.min_incident_dist, 3),
            "jerk": round(self.last_jerk, 4),
            "action_accel": round(self.last_action_accel, 4),
            "events": list(self._last_events),
            "domain_context": self._compute_domain_context(),
        }

    def get_frame(
        self,
        mode: str = "preview",
        control_source: str = "idle",
        step: int = 0,
        episode: int = 0,
        episode_step: int = 0,
        reward: float = 0.0,
        episode_reward: float = 0.0,
        total_transitions: int = 0,
        human_transitions: int = 0,
        policy_loss: float = 0.0,
        value_loss: float = 0.0,
        bc_loss: float = 0.0,
        fps: float = 30.0,
    ) -> Dict[str, Any]:
        """Build a canonical SimFrame dict matching the locked WebSocket schema."""
        sd = self.get_state_dict()
        snapshot = SimStateSnapshot(**sd)
        frame = SimFrame(
            type="sim_frame",
            mode=mode,  # type: ignore[arg-type]
            control_source=control_source,  # type: ignore[arg-type]
            step=step,
            episode=episode,
            episode_step=episode_step,
            reward=round(float(reward), 4),
            episode_reward=round(float(episode_reward), 4),
            total_transitions=total_transitions,
            human_transitions=human_transitions,
            policy_loss=round(float(policy_loss), 6),
            value_loss=round(float(value_loss), 6),
            bc_loss=round(float(bc_loss), 6),
            sim2real_latency_ms=round(float(self.last_action_delay_ms + self.last_obs_delay_ms), 3),
            state=snapshot,
            mission_plan=self.mission_plan(),
            active_incidents=[i.to_dict() for i in self.incidents.active],
            events=list(self._last_events),
            lidar_rays_world=self.lidar_rays_world,
            trajectory=self.trajectory[-120:],
            fps=round(float(fps), 1),
        )
        frame_dict = frame.model_dump()
        frame_dict["battery"] = sd["battery"]
        frame_dict["thermal"] = sd["thermal"]
        frame_dict["earth_thermal"] = sd["earth_thermal"]
        frame_dict["state"]["battery"] = sd["battery"]
        frame_dict["state"]["thermal"] = sd["thermal"]
        frame_dict["state"]["battery_failsafe"] = sd["battery_failsafe"]
        frame_dict["state"]["compute_throttle_factor"] = sd["compute_throttle_factor"]
        frame_dict["state"]["compute_latency_ms"] = sd["compute_latency_ms"]
        frame_dict["state"]["motor_derating_factor"] = sd["motor_derating_factor"]
        return frame_dict
