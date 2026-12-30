"""Body-frame hydrodynamics and navigation sensors for submerged vehicles.

The dynamics use a diagonal added-mass tensor around the centre of mass,
anisotropic damping, hydrostatic loads and reversible thrusters.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from backend.schemas.models import PhysicsParams, RobotSpec


def water_optics(physics: PhysicsParams, depth: float, bottom_depth: float, lights_m: float) -> dict[str, float]:
    """First-order ambient attenuation and light backscatter for the camera."""
    saltwater = physics.salinity_psu >= 20
    deep = saltwater and bottom_depth > 200
    visibility = physics.water_visibility_m if physics.water_visibility_m is not None else 26.0 if deep else 9.0
    snow = physics.marine_snow if physics.marine_snow is not None else 0.18 if deep else 0.40
    daylight = math.exp(-depth / (32.0 if deep else 15.0))
    lit_range = lights_m / (1.0 + 1.6 * snow) if lights_m > 0 else 0.0
    return {
        "optical_visibility_m": round(min(visibility, max(0.2, visibility * math.sqrt(daylight), lit_range)), 3),
        "marine_snow": float(snow),
        "ambient_light_fraction": daylight,
    }


def _coefficients(profile: dict, key: str, default: list[float]) -> np.ndarray:
    try:
        values = np.asarray(profile.get(key, default), dtype=np.float64)
    except (ValueError, TypeError):
        values = np.asarray(default)
    if values.ndim == 0 and key in ("added_mass_ratio", "added_inertia_ratio"):
        values = np.repeat(values, 3)
    if values.shape != (3,) or not np.all(np.isfinite(values)):
        values = np.asarray(default)
    return values


@dataclass
class WaterSample:
    wet: bool
    level: float
    depth: float
    density: float
    current: np.ndarray
    fraction: float
    normal: np.ndarray | None = None
    temperature_c: float = 12.0


class MarineCraft:
    def __init__(self, robot: RobotSpec):
        self.mass = robot.mass_kg + robot.payload_kg
        self.half_axes = 0.5 * np.maximum(0.02, robot.dimensions_m)
        profile = robot.structure_profile or {}
        self.surface = robot.category == "usv_surface"
        self.kind = profile.get("hull_type", "rov")
        self.metacentric_height = float(profile.get("metacentric_height_m", self.half_axes[1]*.5))
        self.ballast_m3 = float(profile.get("ballast_range_l", .5)) * .001
        self.span = float(profile.get("wing_span_m", 1.0))
        self.cb_relative = _coefficients(profile, "cb_offset_m", [0.0, 0.0, 0.025]) - robot.com_offset_m
        self.depth_rating_m = 0.0 if self.surface else float(profile.get("depth_rating_m", 100.0) or 100.0)
        self.volume = float(robot.buoyancy_volume_m3)
        self.mass_ratio = np.clip(_coefficients(profile, "added_mass_ratio", [0.25, 0.55, 0.75]), 0, 3)
        self.inertia_ratio = np.clip(_coefficients(profile, "added_inertia_ratio", [0.35, 0.60, 0.50]), 0, 3)
        self.drag_area = np.maximum(0, np.asarray(robot.drag_coeffs) * robot.frontal_areas_m2)
        self.linear_drag = np.maximum(0, _coefficients(profile, "water_linear_drag_n_per_mps", [3, 5, 7]))
        self.angular_drag = np.maximum(0, _coefficients(profile, "water_angular_drag_nm_per_radps", [0.7, 1.1, 1.0]))
        self.angular_quadratic = np.maximum(0, _coefficients(profile, "water_angular_quadratic_drag", [0.4, 0.6, 0.5]))
        self.arms = np.asarray([np.asarray(act.position) - robot.com_offset_m for act in robot.actuators])
        axes = np.asarray([act.axis for act in robot.actuators], dtype=np.float64).reshape(-1, 3)
        lengths = np.linalg.norm(axes, axis=1)
        axes[lengths < 1e-9] = [0, 0, 1]
        self.axes = axes / np.linalg.norm(axes, axis=1)[:, None]

    def waterline_offset(self, density: float) -> float:
        """Solve the same ellipsoidal cap equation used by the force model."""
        fraction = self.mass / max(1e-8, self.volume * density)
        lo, hi = -1., 1.
        for _ in range(24):
            mid = (lo + hi) / 2
            if .5 + .75 * mid - .25 * mid**3 < fraction:
                lo = mid
            else:
                hi = mid
        return -self.half_axes[2] * (lo + hi) / 2

    def sample_water(
        self, pos: np.ndarray, rotation: np.ndarray, wet: bool, level: float, current: np.ndarray,
        reference_density: float, gravity: float, time_s: float, variation: dict,
        physics: PhysicsParams | None = None,
    ) -> WaterSample:
        normal = None
        orbital = np.zeros(3)
        if wet and physics and physics.wave_height_m:
            # Linear deep-water wave, ENU heading from east. The phase and
            # elevation also drive the tessellated water surface in Three.js.
            w = math.tau / physics.wave_period_s
            k = w*w / max(.1, gravity)
            theta = math.radians(physics.wave_heading_deg)
            dx, dy = math.cos(theta), math.sin(theta)
            phase = k * (dx*pos[0] + dy*pos[1]) - w*time_s
            a = .5*physics.wave_height_m
            speed = a*w*math.exp(-k*max(0., level-pos[2]))
            orbital[:] = [speed*math.cos(phase)*dx, speed*math.cos(phase)*dy, speed*math.sin(phase)]
            slope = k*a*math.sin(phase)
            normal = np.array([slope*dx, slope*dy, 1.]) / math.hypot(1., slope)
            level += a*math.cos(phase)
        depth = max(0.0, level - pos[2]) if wet else 0.0
        half_height = float(np.linalg.norm(rotation[2] * self.half_axes))
        # The fraction of an ellipsoid below a plane follows a cubic cap curve.
        ratio = float(np.clip((level - pos[2]) / half_height, -1.0, 1.0)) if wet else -1.0
        fraction = 0.5 + 0.75 * ratio - 0.25 * ratio ** 3
        surface_temp = physics.water_temperature_c if physics else 12.
        temperature = 2.5 + (surface_temp - 2.5)*math.exp(-depth/350)
        density = (reference_density + .2*(surface_temp - temperature)) / (1.0 - min(0.08, reference_density * gravity * depth / 2.2e9))
        flow = np.asarray(current, dtype=np.float64).copy()
        # A prescribed depth shear with small time-varying cross-current.
        # Still water remains still unless the episode supplies a disturbance.
        if wet:
            surface_flow = float(np.linalg.norm(flow[:2]))
            flow[:2] *= 0.50 + 0.50 * math.exp(-depth / 50.0)
            flow[0] += 0.1 * surface_flow * math.sin(pos[1] / 45.0 + time_s / 24.0)
            flow[1] += 0.1 * surface_flow * math.cos(pos[0] / 50.0 - time_s / 31.0)
            flow += variation.get("current_delta_mps", [0.0, 0.0, 0.0])
        return WaterSample(bool(wet), float(level), float(depth), float(density), flow + orbital,
                           float(fraction), normal, float(temperature))

    def passive_loads(
        self, rotation: np.ndarray, velocity: np.ndarray, omega: np.ndarray, water: WaterSample,
        gravity: float, variation: dict,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        relative = rotation.T @ (velocity - water.current)
        buoyancy = water.density * self.volume * water.fraction * gravity * variation.get("buoyancy_scale", 1.0)
        vertical_body = rotation[2]
        force = (buoyancy - self.mass * gravity) * vertical_body
        drag_scale = water.fraction * variation.get("drag_scale", 1.0)
        force -= drag_scale * (self.linear_drag + 0.5 * water.density * self.drag_area * np.abs(relative)) * relative
        if self.surface:
            # The waterplane's centre of buoyancy migrates with heel.
            normal_b = rotation.T @ water.normal if water.normal is not None else vertical_body
            torque = self.metacentric_height * buoyancy * np.array([-normal_b[1], normal_b[0], 0.])
        else:
            torque = np.cross(self.cb_relative, buoyancy * vertical_body)
        torque -= drag_scale * (self.angular_drag + self.angular_quadratic * np.abs(omega)) * omega
        return force, torque, relative

    def control_loads(self, speeds, relative, water, gravity, rotation, force, torque) -> float:
        """Stern planes and buoyancy controls. Servo states are normalized."""
        if self.kind not in ("glider", "torpedo") or len(speeds) != 3:
            return 0.
        surge, _, heave = relative
        pump, trim, rudder = speeds
        arm = self.half_axes[0] * .82
        # Foil lift is perpendicular to the incident flow and vanishes at rest.
        dynamic = .5 * water.density * water.fraction * surge * abs(surge)
        fin_area = .38 * self.half_axes[2] * arm
        side = -dynamic * fin_area * rudder
        force[1] += side
        torque[2] -= arm * side
        if self.kind == "torpedo":
            lift = dynamic * fin_area * trim
            force[2] += lift
            torque[1] += arm * lift
            return 1.5 * (abs(trim) + abs(rudder))
        ballast = pump * self.ballast_m3 * water.density * gravity * water.fraction
        force += rotation[2] * ballast
        torque[1] += trim * self.mass * gravity * .006
        chord = .15 * arm
        factor = .5 * water.density * self.span * chord * water.fraction * 3.2 * heave
        force[0] += factor * heave
        force[2] -= factor * surge
        return 12*abs(pump) + 2*abs(trim) + abs(rudder)

    def acceleration(
        self, rotation: np.ndarray, force_b: np.ndarray, torque_b: np.ndarray, relative: np.ndarray,
        omega: np.ndarray, inertia: np.ndarray, water: WaterSample, variation: dict,
    ) -> tuple[np.ndarray, np.ndarray]:
        scale = water.fraction * (water.density / 1025.0) * variation.get("added_mass_scale", 1.0)
        added_m = self.mass * self.mass_ratio * scale
        added_i = np.diag(np.diag(inertia) * self.inertia_ratio * scale)
        linear_momentum = added_m * relative
        # Convert the derivative of body-relative velocity to world acceleration.
        # Over an RK stage the spatially varying flow is treated as locally steady.
        force_b += added_m * np.cross(omega, relative) - np.cross(omega, linear_momentum)
        total_inertia = inertia + added_i
        torque_b -= np.cross(omega, total_inertia @ omega) + np.cross(relative, linear_momentum)
        return rotation @ (force_b / (self.mass + added_m)), np.linalg.solve(total_inertia, torque_b)


class MarineNavigationSensors:
    """Pressure depth, intermittent DVL bottom lock and finite-rate acoustic range."""

    def __init__(self):
        self.reset(42, np.zeros(3))

    def reset(self, seed: int | None, pos: np.ndarray) -> None:
        self.rng = np.random.default_rng(seed)
        self.position = pos.copy()
        self.depth_bias_m = float(self.rng.normal(0.0, 0.025))
        self.last_time = 0.0
        self.next_ping = 0.0
        self.last_sonar: list[float] = []
        self.last_velocity = np.zeros(3)
        self.last_depth = 0.0
        self.last_clearance = None
        self.last_lock = False
        self.last_clutter_fraction = 0.0
        self.last_echo_fraction = 0.0

    def measure(
        self, now: float, pos: np.ndarray, vel: np.ndarray, rotation: np.ndarray,
        water: WaterSample, clearance: float, ranges: np.ndarray, max_range: float,
        gravity: float, noise_scale: float, clutter: float = 0.2,
        bottom_slope: float = 0.0, self_noise: float = 0.0,
    ) -> dict[str, Any]:
        submerged = water.depth > 0
        elapsed = max(0.0, now - self.last_time)
        self.last_time = now
        ping = False
        if not submerged:
            # Reacquire the deployment frame at the surface.
            self.position = pos.copy()
            self.last_lock = False
            self.last_clearance = None
            self.last_depth = 0.0
            self.last_sonar = []
            self.last_velocity[:] = 0.0
            self.next_ping = now
        else:
            if now + 1e-8 >= self.next_ping:
                ping = True
                sound_speed = 1449.2 + 4.6 * water.temperature_c - 0.055 * water.temperature_c ** 2 + 0.016 * water.depth
                self.next_ping = now + max(0.125, 2.0 * max_range / sound_speed + 0.025)
                self.last_depth = max(0.0, water.depth + noise_scale * (self.depth_bias_m + self.rng.normal(0.0, 0.015)))
                reverberation = float(np.clip(clutter + 0.24 * bottom_slope + 0.15 * self_noise
                                              + 0.20 * math.exp(-water.depth / 3), 0, 1))
                self.last_lock = (
                    0.15 <= clearance <= 45.0
                    and rotation[2, 2] > 0.68
                    and self.rng.random() >= min(0.8, 0.018 * noise_scale * (clearance / 12.0) + 0.30 * reverberation)
                )
                if self.last_lock:
                    self.last_velocity = rotation.T @ vel + self.rng.normal(0.0, 0.012 * noise_scale, 3)
                    self.last_clearance = max(0.0, clearance + self.rng.normal(0.0, 0.02 * noise_scale))
                else:
                    # Drift under inertial dead reckoning until a bottom or surface fix returns.
                    self.last_velocity = 0.96 * self.last_velocity + self.rng.normal(0.0, 0.025 * noise_scale, 3)
                    self.last_clearance = None
                p_drop = np.clip((0.1 * noise_scale + 0.48 * reverberation) * (ranges / max_range) ** 2, 0.0, 0.9)
                echo = (ranges < max_range) & (self.rng.random(ranges.size) >= p_drop)
                noisy = np.clip(ranges + self.rng.normal(0.0, (0.035 + 0.16 * reverberation) * noise_scale, ranges.size), 0.05, max_range)
                spurious = (~echo) & (self.rng.random(ranges.size) < 0.14 * reverberation)
                ghosts = self.rng.uniform(0.15, 0.9, ranges.size) * max_range
                self.last_sonar = np.round(np.where(echo, noisy, np.where(spurious, ghosts, max_range)), 3).tolist()
                self.last_clutter_fraction = float(np.mean(spurious))
                self.last_echo_fraction = float(np.mean(echo))
            self.position += (rotation @ self.last_velocity) * elapsed
            self.position[2] = water.level - self.last_depth
        pressure_kpa = 101.325 + water.density * gravity * self.last_depth / 1000.0
        return {
            "pressure_kpa": round(pressure_kpa, 3) if submerged else None,
            "pressure_depth_m": round(self.last_depth, 3) if submerged else None,
            "dvl_velocity_body_mps": np.round(self.last_velocity, 4).tolist(),
            "dvl_bottom_lock": self.last_lock,
            "dvl_altitude_m": None if self.last_clearance is None else round(self.last_clearance, 3),
            "sonar_ranges_m": self.last_sonar,
            "sonar_ping": ping,
            "sonar_echo_fraction": round(self.last_echo_fraction, 3) if submerged else 0.0,
            "sonar_clutter_fraction": round(self.last_clutter_fraction, 3) if submerged else 0.0,
            "acoustic_self_noise": round(self_noise, 3) if submerged else 0.0,
            "nav_position_m": np.round(self.position, 4).tolist(),
        }
