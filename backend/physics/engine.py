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

import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from backend.physics.control_mixer import (
    ControlMixer,
    _quat_to_euler,
    _quat_to_rotmat,
    compute_derived_metrics,
)
from backend.physics.incidents import IncidentManager
from backend.schemas.models import EnvironmentSpec, RobotSpec, SimFrame, SimStateSnapshot

G0 = 9.80665


def _quat_normalize(q: np.ndarray) -> np.ndarray:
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
    """Symmetrize and regularize 3x3 inertia tensor so I^-1 is always well-conditioned."""
    try:
        mat = np.array(matrix_like, dtype=np.float64)
        if mat.shape != (3, 3) or not np.all(np.isfinite(mat)):
            raise ValueError("Invalid inertia")
    except Exception:
        dx, dy, dz = max(0.05, dims[0]), max(0.05, dims[1]), max(0.05, dims[2])
        mat = np.diag(
            [
                mass_kg * (dy * dy + dz * dz) / 12.0,
                mass_kg * (dx * dx + dz * dz) / 12.0,
                mass_kg * (dx * dx + dy * dy) / 12.0,
            ]
        )
    mat = 0.5 * (mat + mat.T)
    eigvals, eigvecs = np.linalg.eigh(mat)
    eigvals = np.maximum(eigvals, 1e-4)
    return eigvecs @ np.diag(eigvals) @ eigvecs.T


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

        # Terrain cache
        self._heights: np.ndarray = np.zeros((2, 2), dtype=np.float64)
        self._grid_size: int = 2
        self._terrain_size: float = 200.0
        self._half_size: float = 100.0
        self._cell_m: float = 200.0

        # Dynamic state
        self.t: float = 0.0
        self.pos = np.zeros(3, dtype=np.float64)
        self.vel = np.zeros(3, dtype=np.float64)
        self.quat = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
        self.omega = np.zeros(3, dtype=np.float64)
        self.motor_omegas = np.zeros(max(1, len(robot.actuators)), dtype=np.float64)
        self.actuator_outputs = np.zeros(max(1, len(robot.actuators)), dtype=np.float64)
        self.prev_action = np.zeros(self.action_dim, dtype=np.float64)
        self.last_jerk: float = 0.0

        # Power / battery
        self.battery_soc: float = 1.0
        self.battery_voltage_v: float = robot.battery.max_voltage_v
        self.power_w: float = robot.battery.avionics_power_w + robot.battery.compute_power_w

        # Wind turbulence (Dryden 1st-order colored noise state)
        self._turb_state = np.zeros(3, dtype=np.float64)
        self.current_wind = np.array(env.physics.wind_mps[:3], dtype=np.float64)

        # Navigation & status
        self.goal_index: int = 0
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
        self._effective_rho: float = 1.225

        self._rebuild_robot_cache()
        self._rebuild_env_cache()
        self.reset(seed=42)

    def _lidar_ray_count(self) -> int:
        if not self.robot.sensors.lidar_enabled:
            return 16
        return int(np.clip(self.robot.sensors.lidar_rays, 16, 64))

    def _lidar_max_range(self) -> float:
        return float(max(2.0, self.robot.sensors.lidar_max_range_m))

    @property
    def total_mass(self) -> float:
        return max(0.05, float(self.robot.mass_kg) + float(self.robot.payload_kg))

    @property
    def body_radius(self) -> float:
        dims = self.robot.dimensions_m
        return float(max(0.12, 0.42 * max(dims[0], dims[1], dims[2])))

    @property
    def body_half_height(self) -> float:
        return float(max(0.08, 0.5 * self.robot.dimensions_m[2]))

    @property
    def action_dim(self) -> int:
        return self.mixer.action_dim()

    @property
    def obs_dim(self) -> int:
        # 3 (rel goal) + 3 (vel) + 3 (rot rpy) + 3 (omega) + 3 (wind) + 1 (batt) + 1 (alt_agl) + 1 (in_water) + lidar_rays
        return 18 + self._lidar_ray_count()

    def _rebuild_robot_cache(self) -> None:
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
        self.mixer = ControlMixer(self.robot)
        n_act = max(1, len(self.robot.actuators))
        self.motor_omegas = np.zeros(n_act, dtype=np.float64)
        self.actuator_outputs = np.zeros(n_act, dtype=np.float64)
        self.prev_action = np.zeros(self.action_dim, dtype=np.float64)
        self.incidents.num_motors = n_act
        self._build_lidar_directions()

    def _rebuild_env_cache(self) -> None:
        ter = self.env.terrain
        g = max(2, int(ter.grid_size))
        self._grid_size = g
        self._terrain_size = max(10.0, float(ter.size_m))
        self._half_size = 0.5 * self._terrain_size
        self._cell_m = self._terrain_size / float(g - 1)
        if len(ter.heights) == g * g:
            self._heights = np.array(ter.heights, dtype=np.float64).reshape((g, g))
        else:
            self._heights = np.zeros((g, g), dtype=np.float64)

        p = self.env.physics
        self._effective_rho = (
            float(p.air_density_kgm3)
            if abs(p.air_density_kgm3 - 1.225) > 0.02
            else compute_air_density(p.temperature_c, p.pressure_hpa, p.humidity_pct)
        )
        self.incidents.set_incidents(
            self.env.incidents, num_motors=max(1, len(self.robot.actuators))
        )

    def _build_lidar_directions(self) -> None:
        n = self._lidar_ray_count()
        fov_rad = math.radians(float(np.clip(self.robot.sensors.lidar_fov_deg, 30.0, 360.0)))
        dirs: List[List[float]] = []
        if n <= 24:
            # Horizontal ring
            for i in range(n):
                ang = -0.5 * fov_rad + (fov_rad * i) / max(1, n if fov_rad >= 6.2 else n - 1)
                dirs.append([math.cos(ang), math.sin(ang), 0.0])
        else:
            # Multi-ring 3D dome (horizontal + slight up + slight down)
            n_h = n // 2
            n_u = (n - n_h) // 2
            n_d = n - n_h - n_u
            for ring_n, elev_deg in ((n_h, 0.0), (n_u, 22.0), (n_d, -22.0)):
                el = math.radians(elev_deg)
                ce, se = math.cos(el), math.sin(el)
                for i in range(ring_n):
                    ang = -0.5 * fov_rad + (fov_rad * i) / max(1, ring_n if fov_rad >= 6.2 else ring_n - 1)
                    dirs.append([ce * math.cos(ang), ce * math.sin(ang), se])
        self._lidar_dirs_body = np.array(dirs, dtype=np.float64)

    def set_robot(self, robot: RobotSpec) -> None:
        self.robot = robot
        self._rebuild_robot_cache()
        self.reset()

    def set_environment(self, env: EnvironmentSpec) -> None:
        self.env = env
        self._rebuild_env_cache()
        self.reset()

    def terrain_height(self, x: float, y: float) -> float:
        """Bilinear heightfield interpolation H(x, y)."""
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
        h0 = h00 * (1.0 - fu) + h10 * fu
        h1 = h01 * (1.0 - fu) + h11 * fu
        return float(h0 * (1.0 - fv) + h1 * fv)

    def terrain_normal(self, x: float, y: float) -> np.ndarray:
        """Unit surface normal from central finite differences on H(x, y)."""
        eps = max(0.25, self._cell_m * 0.5)
        dhdx = (self.terrain_height(x + eps, y) - self.terrain_height(x - eps, y)) / (2.0 * eps)
        dhdy = (self.terrain_height(x, y + eps) - self.terrain_height(x, y - eps)) / (2.0 * eps)
        n = np.array([-dhdx, -dhdy, 1.0], dtype=np.float64)
        return n / max(1e-9, float(np.linalg.norm(n)))

    def water_level_at(self, x: float, y: float) -> Tuple[bool, float, np.ndarray]:
        """Return (is_over_water, water_level_z, flow_mps) at world (x, y)."""
        p = self.env.physics
        for wz in self.env.water_zones:
            cx, cy = wz.center[0], wz.center[1]
            hx, hy = wz.size[0] * 0.5, wz.size[1] * 0.5
            if abs(x - cx) <= hx and abs(y - cy) <= hy:
                flow = np.array(wz.flow_mps[:3], dtype=np.float64) if len(wz.flow_mps) >= 3 else np.zeros(3)
                return True, float(wz.level_m), flow
        if p.water_enabled:
            return True, float(p.water_level_m), np.array(p.water_current_mps[:3], dtype=np.float64)
        return False, -1e6, np.zeros(3, dtype=np.float64)

    def reset(self, seed: Optional[int] = None) -> np.ndarray:
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        self.t = 0.0
        sp = self.env.spawn_position
        th = self.terrain_height(sp[0], sp[1])

        if self.robot.category in ("ugv_rover", "quadruped", "humanoid"):
            spawn_z = th + self.body_half_height + 0.04
        elif self.robot.category == "auv_underwater":
            over_w, w_lvl, _ = self.water_level_at(sp[0], sp[1])
            spawn_z = (w_lvl - 1.5) if over_w else max(th + 0.5, sp[2])
        else:
            spawn_z = max(th + self.body_half_height + 0.5, float(sp[2]))

        self.pos = np.array([float(sp[0]), float(sp[1]), spawn_z], dtype=np.float64)
        self.vel = np.zeros(3, dtype=np.float64)
        self.quat = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
        self.omega = np.zeros(3, dtype=np.float64)

        # Initialize multirotors near hover RPM so episodes start cleanly airborne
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
        self.last_jerk = 0.0
        self.battery_soc = 1.0
        self.battery_voltage_v = float(self.robot.battery.max_voltage_v)
        self.power_w = float(self.robot.battery.avionics_power_w + self.robot.battery.compute_power_w)
        self._turb_state[:] = 0.0
        self.current_wind = np.array(self.env.physics.wind_mps[:3], dtype=np.float64)

        self.goal_index = 1 if len(self.env.waypoints) > 1 else 0
        self.crashed = False
        self.crash_reason = ""
        self.in_water = False
        self.grounded = False
        self.gps_jammed = False
        self.failed_motors = []
        self.min_incident_dist = 999.0
        self._last_events = []
        self.trajectory = [[round(float(x), 3) for x in self.pos]]

        self.incidents.reset(seed=seed)
        self._update_lidar()
        return self.get_obs()

    def current_goal(self) -> np.ndarray:
        if not self.env.waypoints:
            return np.array([15.0, 10.0, 6.0], dtype=np.float64)
        wp = self.env.waypoints[self.goal_index % len(self.env.waypoints)]
        return np.array([float(wp[0]), float(wp[1]), float(wp[2])], dtype=np.float64)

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
        p = self.env.physics
        R = _quat_to_rotmat(quat)  # body -> world
        R_T = R.T
        mass = self.total_mass
        rho = self._effective_rho
        com = np.array(self.robot.com_offset_m[:3], dtype=np.float64)

        # Gravity
        F_world = np.array([0.0, 0.0, -mass * p.gravity_mps2], dtype=np.float64)
        tau_body = np.zeros(3, dtype=np.float64)
        elec_power_w = float(self.robot.battery.avionics_power_w + self.robot.battery.compute_power_w)

        th = self.terrain_height(float(pos[0]), float(pos[1]))
        agl = max(0.05, float(pos[2]) - th)

        # Actuator forces / torques
        for i, act in enumerate(self.robot.actuators):
            if i in self.failed_motors:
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

                # Ground effect (Cheeseman-Bennett) for downward-blowing rotors near terrain
                if act.type == "rotor" and p.ground_effect_enabled and axis[2] > 0.4 and agl < 4.0 * max(0.1, act.prop_diameter_m):
                    rad = max(0.05, 0.5 * act.prop_diameter_m)
                    denom = 1.0 - (rad / max(rad * 1.15, 4.0 * agl)) ** 2
                    ge_factor = float(np.clip(1.0 / max(0.65, denom), 1.0, 1.45))
                    thrust *= ge_factor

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
                tau_body += np.cross(r_arm, f_b) + float(act.spin_direction) * drag_q * axis

                # Electrical motor power: mechanical + copper loss
                mech_p = abs(drag_q * w_m)
                rpm = abs(w_m) * (60.0 / (2.0 * math.pi))
                bemf = rpm / max(50.0, float(act.kv_rpm_per_v))
                cur = min(float(act.max_current_a), abs(thrust) * 0.45 + float(act.no_load_current_a))
                elec_power_w += mech_p * 1.15 + cur * cur * float(act.winding_resistance_ohm) + 0.08 * bemf * cur

            elif act.type == "wheel" and self.grounded:
                f_max = max(10.0, float(act.max_current_a) * 1.8)
                cmd_norm = float(self.actuator_outputs[i]) if i < len(self.actuator_outputs) else 0.0
                f_b = cmd_norm * f_max * axis
                F_world += R @ f_b
                tau_body += np.cross(r_arm, f_b) * 0.35
                elec_power_w += abs(cmd_norm) * float(act.max_current_a) * 2.5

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
                    f_b = cmd_norm * min(60.0, mass * 1.4) * axis
                    F_world += R @ f_b
                    tau_body += np.cross(r_arm, f_b) * 0.15
                elec_power_w += abs(cmd_norm) * 8.0

        # Aerodynamic drag (anisotropic in body frame)
        v_air_world = vel - wind_world
        v_air_body = R_T @ v_air_world
        cd = np.array(self.robot.drag_coeffs[:3], dtype=np.float64)
        area = np.array(self.robot.frontal_areas_m2[:3], dtype=np.float64)
        f_drag_body = -0.5 * rho * cd * area * np.abs(v_air_body) * v_air_body
        F_world += R @ f_drag_body

        # Angular damping (rotational aero drag)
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

        # Water buoyancy, hydrodynamic drag, and current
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
                # Restoring metacentric righting torque underwater
                roll, pitch, _ = _quat_to_euler(quat)
                tau_body[0] += -1.8 * sub_frac * mass * roll - 0.6 * sub_frac * omega[0]
                tau_body[1] += -1.8 * sub_frac * mass * pitch - 0.6 * sub_frac * omega[1]
                tau_body[2] += -0.8 * sub_frac * omega[2]

        # Legged robot virtual spring-damper attitude stabilization on ground
        if self.robot.category in ("quadruped", "humanoid"):
            roll, pitch, _ = _quat_to_euler(quat)
            tau_body[0] += (-22.0 * roll - 6.0 * omega[0]) * self.mass_scale()
            tau_body[1] += (-22.0 * pitch - 6.0 * omega[1]) * self.mass_scale()

        # Grounded rover upright stabilization
        if self.robot.category == "ugv_rover" and self.grounded:
            roll, pitch, _ = _quat_to_euler(quat)
            tau_body[0] += (-28.0 * roll - 8.0 * omega[0]) * self.mass_scale()
            tau_body[1] += (-20.0 * pitch - 6.0 * omega[1]) * self.mass_scale()

        # Battery voltage sag & SoC clamp
        if self.battery_soc <= 0.01 and self.robot.category not in ("ugv_rover", "auv_underwater"):
            elec_power_w = float(self.robot.battery.avionics_power_w)

        return F_world, tau_body, elec_power_w

    def mass_scale(self) -> float:
        return max(0.05, float(self.total_mass) / 1.5)

    def _rk4_substep(self, dt: float, wind_world: np.ndarray, motor_cmds: np.ndarray) -> float:
        """Advance rigid body + motor lag by one RK4 substep."""
        mass = self.total_mass
        I = self._I
        I_inv = self._I_inv

        # Update BLDC motors first-order lag tau_m * dw/dt = w_cmd - w
        for i, act in enumerate(self.robot.actuators):
            if i in self.failed_motors or self.battery_soc <= 0.005:
                target_w = 0.0
            else:
                omega_max = act.max_rpm * (2.0 * math.pi / 60.0)
                target_w = float(motor_cmds[i]) * omega_max
            tau_m = max(0.005, float(act.motor_time_constant_s))
            alpha = 1.0 - math.exp(-dt / tau_m)
            self.motor_omegas[i] += alpha * (target_w - self.motor_omegas[i])

        def deriv(pos: np.ndarray, vel: np.ndarray, quat: np.ndarray, omega: np.ndarray):
            F_w, tau_b, pwr = self._compute_forces_and_torques(pos, vel, quat, omega, self.motor_omegas, wind_world)
            acc_w = F_w / mass
            # Euler rigid body equation: I * w_dot + w x (I * w) = tau
            gyro = np.cross(omega, I @ omega)
            alpha_b = I_inv @ (tau_b - gyro)
            dq = _quat_derivative(quat, omega)
            return vel, acc_w, dq, alpha_b, pwr

        p0, v0, q0, w0 = self.pos, self.vel, self.quat, self.omega
        k1p, k1v, k1q, k1w, pwr = deriv(p0, v0, q0, w0)
        k2p, k2v, k2q, k2w, _ = deriv(
            p0 + 0.5 * dt * k1p,
            v0 + 0.5 * dt * k1v,
            _quat_normalize(q0 + 0.5 * dt * k1q),
            w0 + 0.5 * dt * k1w,
        )
        k3p, k3v, k3q, k3w, _ = deriv(
            p0 + 0.5 * dt * k2p,
            v0 + 0.5 * dt * k2v,
            _quat_normalize(q0 + 0.5 * dt * k2q),
            w0 + 0.5 * dt * k2w,
        )
        k4p, k4v, k4q, k4w, _ = deriv(
            p0 + dt * k3p,
            v0 + dt * k3v,
            _quat_normalize(q0 + dt * k3q),
            w0 + dt * k3w,
        )

        self.pos = p0 + (dt / 6.0) * (k1p + 2.0 * k2p + 2.0 * k3p + k4p)
        self.vel = v0 + (dt / 6.0) * (k1v + 2.0 * k2v + 2.0 * k3v + k4v)
        self.quat = _quat_normalize(q0 + (dt / 6.0) * (k1q + 2.0 * k2q + 2.0 * k3q + k4q))
        self.omega = np.clip(w0 + (dt / 6.0) * (k1w + 2.0 * k2w + 2.0 * k3w + k4w), -25.0, 25.0)
        # Safety clamp against numerical blowup on extreme custom CAD specs
        self.vel = np.clip(self.vel, -80.0, 80.0)
        if not np.all(np.isfinite(self.pos)) or not np.all(np.isfinite(self.vel)):
            self.pos = np.array([0.0, 0.0, 2.5], dtype=np.float64)
            self.vel[:] = 0.0
            self.quat = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
            self.omega[:] = 0.0
            self.crashed = True
            self.crash_reason = "numerical_instability"
        return pwr

    def _resolve_contacts(self, dt: float) -> None:
        p = self.env.physics
        events = self._last_events

        # 1. Terrain contact with Coulomb static/dynamic friction
        th = self.terrain_height(float(self.pos[0]), float(self.pos[1]))
        min_z = th + self.body_half_height
        if self.pos[2] <= min_z:
            n = self.terrain_normal(float(self.pos[0]), float(self.pos[1]))
            vn = float(np.dot(self.vel, n))
            self.pos[2] = min_z
            self.grounded = True
            if vn < 0.0:
                impact_speed = -vn
                if impact_speed > 8.5 and self.robot.category not in ("ugv_rover", "quadruped", "humanoid"):
                    self.crashed = True
                    self.crash_reason = f"hard_terrain_impact ({impact_speed:.1f} m/s)"
                    events.append({"kind": "crash", "reason": self.crash_reason})
                e = float(np.clip(self.robot.restitution, 0.0, 0.6))
                self.vel = self.vel - (1.0 + e) * vn * n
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

        # 2. Water immersion flag
        over_w, w_lvl, _ = self.water_level_at(float(self.pos[0]), float(self.pos[1]))
        self.in_water = bool(over_w and (self.pos[2] < w_lvl))
        if self.in_water and self.robot.category not in ("auv_underwater", "custom"):
            # Aerial drone splashing into water logs warning / crash at high speed
            if float(np.linalg.norm(self.vel)) > 6.0 and not self.crashed:
                self.crashed = True
                self.crash_reason = "water_impact"
                events.append({"kind": "crash", "reason": self.crash_reason})

        # 3. Building AABB collision
        rad = self.body_radius
        for b in self.env.buildings:
            bx, by, bz = b.position[0], b.position[1], b.position[2]
            hx, hy, hz = b.size[0] * 0.5, b.size[1] * 0.5, b.size[2]
            cx = float(np.clip(self.pos[0], bx - hx, bx + hx))
            cy = float(np.clip(self.pos[1], by - hy, by + hy))
            cz = float(np.clip(self.pos[2], bz, bz + hz))
            diff = self.pos - np.array([cx, cy, cz], dtype=np.float64)
            d = float(np.linalg.norm(diff))
            if d < rad:
                n = diff / d if d > 1e-6 else np.array([0.0, 0.0, 1.0])
                self.pos = np.array([cx, cy, cz]) + n * rad
                vn = float(np.dot(self.vel, n))
                if vn < -2.2 and not self.crashed:
                    self.crashed = True
                    self.crash_reason = f"building_collision ({b.id})"
                    events.append({"kind": "crash", "reason": self.crash_reason})
                if vn < 0.0:
                    self.vel -= (1.0 + 0.25) * vn * n

        # 4. Tree trunk/canopy cylinder collision
        for tr in self.env.trees:
            dx = self.pos[0] - tr.position[0]
            dy = self.pos[1] - tr.position[1]
            dz = self.pos[2] - tr.position[2]
            if 0.0 <= dz <= tr.height_m:
                r_col = tr.trunk_radius_m if dz < tr.height_m * 0.35 else tr.radius_m * 0.65
                hd = math.sqrt(dx * dx + dy * dy)
                if hd < (r_col + rad):
                    nx = dx / max(1e-5, hd)
                    ny = dy / max(1e-5, hd)
                    self.pos[0] = tr.position[0] + nx * (r_col + rad)
                    self.pos[1] = tr.position[1] + ny * (r_col + rad)
                    vn = self.vel[0] * nx + self.vel[1] * ny
                    if vn < -2.5 and not self.crashed:
                        self.crashed = True
                        self.crash_reason = f"tree_collision ({tr.id})"
                        events.append({"kind": "crash", "reason": self.crash_reason})
                    if vn < 0.0:
                        self.vel[0] -= 1.25 * vn * nx
                        self.vel[1] -= 1.25 * vn * ny

        # 5. World boundary clamp
        lim = max(20.0, self._half_size - 2.0)
        z_max = max(30.0, float(self.env.bounds_m[2]))
        if abs(self.pos[0]) > lim or abs(self.pos[1]) > lim or self.pos[2] > z_max:
            self.pos[0] = float(np.clip(self.pos[0], -lim, lim))
            self.pos[1] = float(np.clip(self.pos[1], -lim, lim))
            self.pos[2] = float(np.clip(self.pos[2], min_z, z_max))
            self.vel *= 0.25

    def _update_lidar(self) -> None:
        max_r = self._lidar_max_range()
        R = _quat_to_rotmat(self.quat)
        dirs_w = (R @ self._lidar_dirs_body.T).T
        n_rays = dirs_w.shape[0]
        ranges = np.full(n_rays, max_r, dtype=np.float64)

        # Ray-march terrain coarsely + analytically intersect buildings/trees/incidents
        step_m = max(1.0, max_r / 20.0)
        dists = np.arange(step_m, max_r + 0.01, step_m)
        for idx in range(n_rays):
            dvec = dirs_w[idx]
            best = max_r
            # Terrain march
            for dist in dists:
                px = float(self.pos[0] + dvec[0] * dist)
                py = float(self.pos[1] + dvec[1] * dist)
                pz = float(self.pos[2] + dvec[2] * dist)
                if pz <= self.terrain_height(px, py):
                    best = float(dist)
                    break
            # Buildings slab AABB intersection
            for b in self.env.buildings:
                bx, by, bz = b.position[0], b.position[1], b.position[2]
                hx, hy = b.size[0] * 0.5, b.size[1] * 0.5
                bmin = (bx - hx, by - hy, bz)
                bmax = (bx + hx, by + hy, bz + b.size[2])
                tmin, tmax = 0.0, best
                hit = True
                for axis in range(3):
                    inv_d = 1.0 / dvec[axis] if abs(dvec[axis]) > 1e-6 else 1e9
                    t1 = (bmin[axis] - self.pos[axis]) * inv_d
                    t2 = (bmax[axis] - self.pos[axis]) * inv_d
                    if t1 > t2:
                        t1, t2 = t2, t1
                    tmin = max(tmin, t1)
                    tmax = min(tmax, t2)
                    if tmin > tmax:
                        hit = False
                        break
                if hit and 0.05 < tmin < best:
                    best = tmin
            # Tree cylinder check
            for tr in self.env.trees:
                ox = self.pos[0] - tr.position[0]
                oy = self.pos[1] - tr.position[1]
                r = tr.radius_m * 0.65
                a = dvec[0] * dvec[0] + dvec[1] * dvec[1]
                if a < 1e-6:
                    continue
                bcoef = 2.0 * (ox * dvec[0] + oy * dvec[1])
                c = ox * ox + oy * oy - r * r
                disc = bcoef * bcoef - 4.0 * a * c
                if disc >= 0.0:
                    t_hit = (-bcoef - math.sqrt(disc)) / (2.0 * a)
                    if 0.05 < t_hit < best:
                        pz = self.pos[2] + dvec[2] * t_hit
                        if tr.position[2] <= pz <= tr.position[2] + tr.height_m:
                            best = t_hit
            # Active incident spheres
            for inc in self.incidents.active:
                if inc.spec.type in ("wind_gust", "motor_failure", "gps_jamming"):
                    continue
                oc = self.pos - inc.position
                bcoef = 2.0 * float(np.dot(oc, dvec))
                r = max(0.25, inc.spec.radius_m)
                c = float(np.dot(oc, oc)) - r * r
                disc = bcoef * bcoef - 4.0 * c
                if disc >= 0.0:
                    t_hit = (-bcoef - math.sqrt(disc)) * 0.5
                    if 0.05 < t_hit < best:
                        best = t_hit

            ranges[idx] = best

        self.lidar_ranges = ranges
        # Export world-space endpoints for compact 3D laser rendering
        self.lidar_rays_world = [
            [
                round(float(self.pos[0] + dirs_w[i, 0] * ranges[i]), 3),
                round(float(self.pos[1] + dirs_w[i, 1] * ranges[i]), 3),
                round(float(self.pos[2] + dirs_w[i, 2] * ranges[i]), 3),
            ]
            for i in range(n_rays)
        ]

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
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Advance physics by `dt` seconds using RK4 substeps matching `physics_hz`."""
        step_dt = float(dt if dt is not None else 1.0 / 30.0)
        step_dt = float(np.clip(step_dt, 0.005, 0.1))
        physics_hz = int(np.clip(self.env.physics.physics_hz, 60, 480))
        substeps = max(2, int(round(step_dt * physics_hz)))
        sub_dt = step_dt / float(substeps)

        self._last_events = []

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
        self.prev_action = act_vec.copy()

        # Wind + Dryden turbulence
        base_wind = np.array(self.env.physics.wind_mps[:3], dtype=np.float64)
        ti = float(np.clip(self.env.physics.turbulence_intensity, 0.0, 2.0))
        sigma = ti * (1.2 + 0.3 * float(np.linalg.norm(base_wind)))
        alpha_t = math.exp(-step_dt / 1.8)
        noise = self._rng.normal(0.0, 1.0, size=3)
        self._turb_state = alpha_t * self._turb_state + math.sqrt(max(0.0, 1.0 - alpha_t * alpha_t)) * sigma * noise

        # Step dynamic incidents
        imp_dv, imp_dw, gust_add, gps_jam, failed_m, inc_events, min_inc_d = self.incidents.step(
            self.t,
            step_dt,
            self.pos,
            self.vel,
            self.body_radius,
            self.total_mass,
            self.terrain_height,
            self._effective_rho,
        )
        self._last_events.extend(inc_events)
        self.gps_jammed = gps_jam
        self.failed_motors = failed_m
        self.min_incident_dist = min_inc_d

        if np.any(np.abs(imp_dv) > 1e-6):
            self.vel += imp_dv
            self.omega += imp_dw

        self.current_wind = base_wind + self._turb_state + gust_add

        total_power = 0.0
        for _ in range(substeps):
            cmds = self.mixer.mix(act_vec, self.quat, self.omega, sub_dt)
            for idx in self.failed_motors:
                if 0 <= idx < len(cmds):
                    cmds[idx] = 0.0
            self.actuator_outputs = cmds
            pwr = self._rk4_substep(sub_dt, self.current_wind, cmds)
            total_power += pwr
            self._resolve_contacts(sub_dt)

        self.t += step_dt
        self.power_w = total_power / float(substeps)

        # Drain battery SoC & compute voltage sag
        batt = self.robot.battery
        cap_wh = max(0.5, batt.nominal_voltage_v * (batt.capacity_mah / 1000.0))
        d_soc = (self.power_w * (step_dt / 3600.0)) / cap_wh
        self.battery_soc = float(max(0.0, self.battery_soc - d_soc))
        ocv = batt.cutoff_voltage_v + (batt.max_voltage_v - batt.cutoff_voltage_v) * self.battery_soc
        current_a = self.power_w / max(1.0, batt.nominal_voltage_v)
        self.battery_voltage_v = float(max(batt.cutoff_voltage_v * 0.85, ocv - current_a * batt.internal_resistance_ohm))

        # Advance waypoint when reached
        goal = self.current_goal()
        if float(np.linalg.norm(self.pos - goal)) < 2.2 and len(self.env.waypoints) > 1:
            self.goal_index = (self.goal_index + 1) % len(self.env.waypoints)
            self._last_events.append({"kind": "waypoint_reached", "goal_index": self.goal_index})

        # Append trajectory point
        pt = [round(float(x), 3) for x in self.pos]
        if not self.trajectory or math.dist(pt, self.trajectory[-1]) > 0.12:
            self.trajectory.append(pt)
            if len(self.trajectory) > 180:
                self.trajectory = self.trajectory[-180:]

        self._update_lidar()

        obs = self.get_obs()
        state_dict = self.get_state_dict()
        return obs, state_dict

    def get_obs(self) -> np.ndarray:
        goal = self.current_goal()
        rel_goal = (goal - self.pos) / 25.0
        if self.gps_jammed:
            rel_goal = rel_goal + self._rng.normal(0.0, 0.25, size=3)
        roll, pitch, yaw = _quat_to_euler(self.quat)
        th = self.terrain_height(float(self.pos[0]), float(self.pos[1]))
        agl = (float(self.pos[2]) - th) / 20.0
        lidar_norm = self.lidar_ranges / max(1.0, self._lidar_max_range())

        obs = np.concatenate(
            [
                np.clip(rel_goal, -4.0, 4.0),
                np.clip(self.vel / 15.0, -4.0, 4.0),
                np.array([roll / math.pi, pitch / math.pi, yaw / math.pi]),
                np.clip(self.omega / 6.0, -4.0, 4.0),
                np.clip(self.current_wind / 15.0, -4.0, 4.0),
                np.array([self.battery_soc, float(np.clip(agl, -1.0, 4.0)), 1.0 if self.in_water else 0.0]),
                np.clip(lidar_norm, 0.0, 1.0),
            ]
        ).astype(np.float32)
        return np.nan_to_num(obs, nan=0.0, posinf=1.0, neginf=-1.0)

    def get_state_dict(self) -> Dict[str, Any]:
        goal = self.current_goal()
        dist_goal = float(np.linalg.norm(self.pos - goal))
        rpms = [round(float(w * (60.0 / (2.0 * math.pi))), 1) for w in self.motor_omegas]
        return {
            "t": round(self.t, 4),
            "position": [round(float(x), 4) for x in self.pos],
            "velocity": [round(float(x), 4) for x in self.vel],
            "quaternion": [round(float(x), 5) for x in self.quat],
            "angular_velocity": [round(float(x), 4) for x in self.omega],
            "actuator_outputs": [round(float(x), 4) for x in self.actuator_outputs],
            "motor_rpms": rpms,
            "battery_voltage_v": round(self.battery_voltage_v, 3),
            "battery_soc": round(self.battery_soc, 4),
            "power_w": round(self.power_w, 2),
            "wind_mps": [round(float(x), 3) for x in self.current_wind],
            "lidar_ranges": [round(float(x), 3) for x in self.lidar_ranges],
            "min_lidar_m": round(float(np.min(self.lidar_ranges)) if len(self.lidar_ranges) else 25.0, 3),
            "dist_goal_m": round(dist_goal, 3),
            "goal_index": self.goal_index,
            "goal_position": [round(float(x), 3) for x in goal],
            "crashed": self.crashed,
            "crash_reason": self.crash_reason,
            "in_water": self.in_water,
            "grounded": self.grounded,
            "gps_jammed": self.gps_jammed,
            "failed_motors": list(self.failed_motors),
            "min_incident_dist_m": round(self.min_incident_dist, 3),
            "jerk": round(self.last_jerk, 4),
            "events": list(self._last_events),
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
            state=snapshot,
            active_incidents=[i.to_dict() for i in self.incidents.active],
            events=list(self._last_events),
            lidar_rays_world=self.lidar_rays_world,
            trajectory=self.trajectory[-120:],
            fps=round(float(fps), 1),
        )
        return frame.model_dump()
