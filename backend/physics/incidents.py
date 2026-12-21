"""Physical dynamic incident manager (dropped objects, birds, projectiles, gusts, failures, jamming)."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from backend.schemas.models import IncidentSpec

G0 = 9.80665


@dataclass
class ActiveIncident:
    instance_id: str
    spec: IncidentSpec
    position: np.ndarray
    velocity: np.ndarray
    prev_position: np.ndarray
    age_s: float = 0.0
    duration_s: float = 4.0
    collided: bool = False
    motor_index: Optional[int] = None
    gust_vec: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float64))
    trail: List[List[float]] = field(default_factory=list)
    flap_phase: float = 0.0
    origin: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float64))
    alive: bool = True

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.instance_id,
            "spec_id": self.spec.id,
            "name": self.spec.name,
            "type": self.spec.type,
            "position": [round(float(x), 3) for x in self.position],
            "velocity": [round(float(x), 3) for x in self.velocity],
            "radius_m": float(self.spec.radius_m),
            "mass_kg": float(self.spec.mass_kg),
            "age_s": round(self.age_s, 3),
            "duration_s": round(self.duration_s, 3),
            "collided": self.collided,
            "motor_index": self.motor_index,
            "gust_mps": [round(float(x), 3) for x in self.gust_vec] if self.spec.type == "wind_gust" else None,
            "trail": self.trail[-12:],
            "flap_phase": round(self.flap_phase, 3),
        }


class IncidentManager:
    """Schedules, spawns, simulates, and resolves dynamic physical hazards."""

    def __init__(self, incidents: List[IncidentSpec], num_motors: int = 4) -> None:
        self.specs: List[IncidentSpec] = list(incidents)
        self.num_motors = max(1, num_motors)
        self.active: List[ActiveIncident] = []
        self._fired_time_ids: set[str] = set()
        self._next_random_t: Dict[str, float] = {}
        self._seq: int = 0
        self._rng = np.random.default_rng(42)

    def reset(self, seed: Optional[int] = None) -> None:
        self._rng = np.random.default_rng(seed if seed is not None else 42)
        self.active.clear()
        self._fired_time_ids.clear()
        self._next_random_t.clear()
        self._seq = 0
        for spec in self.specs:
            if spec.enabled and spec.trigger_mode == "random_interval":
                interval = max(2.0, float(spec.trigger_value))
                self._next_random_t[spec.id] = float(self._rng.uniform(interval * 0.5, interval * 1.4))

    def set_incidents(self, incidents: List[IncidentSpec], num_motors: int = 4) -> None:
        self.specs = list(incidents)
        self.num_motors = max(1, num_motors)

    def trigger(
        self,
        drone_pos: np.ndarray,
        drone_vel: np.ndarray,
        incident_id: Optional[str] = None,
        incident_type: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        """Manually spawn an incident by spec id, type, or first enabled spec."""
        chosen: Optional[IncidentSpec] = None
        if incident_id:
            for s in self.specs:
                if s.id == incident_id:
                    chosen = s
                    break
        if chosen is None and incident_type:
            for s in self.specs:
                if s.type == incident_type:
                    chosen = s
                    break
            if chosen is None:
                chosen = self._make_default_spec(incident_type)
        if chosen is None:
            enabled = [s for s in self.specs if s.enabled]
            chosen = enabled[0] if enabled else self._make_default_spec("bird_strike")

        inst = self._spawn(chosen, drone_pos, drone_vel)
        return {
            "kind": "incident_triggered",
            "id": inst.instance_id,
            "type": inst.spec.type,
            "name": inst.spec.name,
            "position": [round(float(x), 3) for x in inst.position],
            "motor_index": inst.motor_index,
        }

    def _make_default_spec(self, incident_type: str) -> IncidentSpec:
        if incident_type == "dropped_object":
            return IncidentSpec(
                id="dyn_drop",
                name="Dropped Bottle",
                type="dropped_object",
                spawn_offset_m=[0.5, 0.2, 8.0],
                velocity_mps=[0.0, 0.0, -1.0],
                mass_kg=0.75,
                radius_m=0.22,
                duration_s=5.0,
            )
        if incident_type == "projectile_bullet":
            return IncidentSpec(
                id="dyn_bullet",
                name="Ballistic Projectile",
                type="projectile_bullet",
                spawn_offset_m=[22.0, 1.5, 0.5],
                velocity_mps=[-45.0, -2.0, 0.4],
                mass_kg=0.05,
                radius_m=0.14,
                duration_s=2.5,
            )
        if incident_type == "wind_gust":
            return IncidentSpec(
                id="dyn_gust",
                name="Microburst Wind Gust",
                type="wind_gust",
                gust_mps=[9.5, -4.0, -2.2],
                duration_s=3.5,
            )
        if incident_type == "moving_obstacle":
            return IncidentSpec(
                id="dyn_mover",
                name="Moving Crane Arm",
                type="moving_obstacle",
                spawn_offset_m=[8.0, -4.0, 0.0],
                velocity_mps=[0.0, 3.0, 0.0],
                mass_kg=40.0,
                radius_m=0.9,
                duration_s=10.0,
            )
        if incident_type == "motor_failure":
            return IncidentSpec(
                id="dyn_motor_fail",
                name="ESC / Motor Failure",
                type="motor_failure",
                motor_index=0,
                duration_s=6.0,
            )
        if incident_type == "gps_jamming":
            return IncidentSpec(
                id="dyn_gps_jam",
                name="GNSS Jamming Burst",
                type="gps_jamming",
                duration_s=5.0,
            )
        return IncidentSpec(
            id="dyn_bird",
            name="Hawk Intercept",
            type="bird_strike",
            spawn_offset_m=[14.0, 4.0, 1.8],
            velocity_mps=[-11.0, -3.0, -0.4],
            mass_kg=0.9,
            radius_m=0.45,
            duration_s=5.0,
        )

    def _spawn(
        self,
        spec: IncidentSpec,
        drone_pos: np.ndarray,
        drone_vel: np.ndarray,
    ) -> ActiveIncident:
        self._seq += 1
        inst_id = f"{spec.id}_{self._seq}"
        offset = np.array(spec.spawn_offset_m[:3], dtype=np.float64)
        vel = np.array(spec.velocity_mps[:3], dtype=np.float64)

        if spec.randomize:
            angle = float(self._rng.uniform(0.0, 2.0 * math.pi))
            horiz = float(np.linalg.norm(offset[:2]))
            if spec.type == "dropped_object":
                offset[0] += float(self._rng.uniform(-0.8, 0.8))
                offset[1] += float(self._rng.uniform(-0.8, 0.8))
                offset[2] = max(4.0, offset[2] + float(self._rng.uniform(-1.5, 2.5)))
            elif horiz > 1.0:
                offset[0] = math.cos(angle) * horiz
                offset[1] = math.sin(angle) * horiz

        pos = drone_pos + offset
        pos[2] = max(0.3, pos[2])

        if spec.target_drone and spec.type in ("bird_strike", "projectile_bullet"):
            speed = max(8.0 if spec.type == "bird_strike" else 38.0, float(np.linalg.norm(vel)))
            # Lead target slightly for realistic intercept
            t_est = min(1.5, float(np.linalg.norm(drone_pos - pos)) / speed)
            aim = drone_pos + drone_vel * t_est * 0.4 - pos
            aim_norm = float(np.linalg.norm(aim))
            if aim_norm > 1e-3:
                vel = (aim / aim_norm) * speed

        motor_idx = None
        if spec.type == "motor_failure":
            if spec.motor_index is not None:
                motor_idx = int(spec.motor_index) % self.num_motors
            else:
                motor_idx = int(self._rng.integers(0, self.num_motors))

        gust = np.zeros(3, dtype=np.float64)
        if spec.type == "wind_gust":
            if spec.gust_mps and len(spec.gust_mps) >= 3:
                gust = np.array(spec.gust_mps[:3], dtype=np.float64)
            else:
                gust = np.array([8.0, -3.0, -1.5], dtype=np.float64)
            if spec.randomize:
                rot = float(self._rng.uniform(0.0, 2.0 * math.pi))
                mag = max(4.0, float(np.linalg.norm(gust[:2])))
                gust[0] = math.cos(rot) * mag
                gust[1] = math.sin(rot) * mag

        inst = ActiveIncident(
            instance_id=inst_id,
            spec=spec,
            position=pos.copy(),
            velocity=vel.copy(),
            prev_position=pos.copy(),
            duration_s=max(0.5, float(spec.duration_s)),
            motor_index=motor_idx,
            gust_vec=gust,
            origin=pos.copy(),
            trail=[[round(float(x), 3) for x in pos]],
        )
        self.active.append(inst)
        return inst

    def _segment_sphere_hit(
        self,
        p0: np.ndarray,
        p1: np.ndarray,
        center: np.ndarray,
        radius: float,
    ) -> bool:
        d = p1 - p0
        denom = float(np.dot(d, d))
        if denom < 1e-9:
            return float(np.linalg.norm(center - p0)) <= radius
        t = float(np.clip(np.dot(center - p0, d) / denom, 0.0, 1.0))
        closest = p0 + t * d
        return float(np.linalg.norm(center - closest)) <= radius

    def step(
        self,
        t_sim: float,
        dt: float,
        drone_pos: np.ndarray,
        drone_vel: np.ndarray,
        drone_radius: float,
        drone_mass: float,
        terrain_height_fn: Callable[[float, float], float],
        air_density: float = 1.225,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, bool, List[int], List[Dict[str, Any]], float]:
        """Advance incidents.

        Returns:
            impulse_vel_delta: linear velocity kick (m/s)
            impulse_omega_delta: angular velocity kick (rad/s)
            gust_wind_add: extra wind vector (m/s)
            gps_jammed: whether GNSS jamming is active
            failed_motors: list of disabled actuator indices
            events: list of step events
            min_incident_dist: nearest active physical hazard distance (m)
        """
        events: List[Dict[str, Any]] = []

        # Auto triggers
        for spec in self.specs:
            if not spec.enabled:
                continue
            if spec.trigger_mode == "time_s":
                if spec.id not in self._fired_time_ids and t_sim >= float(spec.trigger_value):
                    self._fired_time_ids.add(spec.id)
                    inst = self._spawn(spec, drone_pos, drone_vel)
                    events.append(
                        {
                            "kind": "incident_triggered",
                            "id": inst.instance_id,
                            "type": spec.type,
                            "name": spec.name,
                        }
                    )
            elif spec.trigger_mode == "random_interval":
                next_t = self._next_random_t.get(spec.id, 1e9)
                if t_sim >= next_t:
                    interval = max(2.0, float(spec.trigger_value))
                    self._next_random_t[spec.id] = t_sim + float(self._rng.uniform(interval * 0.7, interval * 1.5))
                    inst = self._spawn(spec, drone_pos, drone_vel)
                    events.append(
                        {
                            "kind": "incident_triggered",
                            "id": inst.instance_id,
                            "type": spec.type,
                            "name": spec.name,
                        }
                    )
            elif spec.trigger_mode == "proximity_m":
                if spec.id not in self._fired_time_ids:
                    dist_from_origin = float(np.linalg.norm(drone_pos))
                    if dist_from_origin >= float(spec.trigger_value):
                        self._fired_time_ids.add(spec.id)
                        inst = self._spawn(spec, drone_pos, drone_vel)
                        events.append(
                            {
                                "kind": "incident_triggered",
                                "id": inst.instance_id,
                                "type": spec.type,
                                "name": spec.name,
                            }
                        )

        impulse_dv = np.zeros(3, dtype=np.float64)
        impulse_dw = np.zeros(3, dtype=np.float64)
        gust_add = np.zeros(3, dtype=np.float64)
        gps_jammed = False
        failed_motors: List[int] = []
        min_inc_dist = 999.0

        for inst in self.active:
            inst.age_s += dt
            inst.prev_position = inst.position.copy()
            s = inst.spec
            t_frac = inst.age_s / max(0.01, inst.duration_s)

            if inst.age_s > inst.duration_s:
                inst.alive = False
                continue

            if s.type == "wind_gust":
                # Smooth bell envelope over duration
                env = math.sin(math.pi * min(1.0, max(0.0, t_frac)))
                gust_add += inst.gust_vec * env
                continue

            if s.type == "motor_failure":
                if inst.motor_index is not None and inst.motor_index not in failed_motors:
                    failed_motors.append(inst.motor_index)
                continue

            if s.type == "gps_jamming":
                gps_jammed = True
                continue

            if s.type == "dropped_object":
                # Gravity + quadratic drag
                speed = float(np.linalg.norm(inst.velocity))
                area = math.pi * (max(0.05, s.radius_m) ** 2)
                drag_a = -0.5 * air_density * 0.7 * area * speed * inst.velocity / max(0.05, s.mass_kg)
                inst.velocity += (np.array([0.0, 0.0, -G0]) + drag_a) * dt
                inst.position += inst.velocity * dt
                th = terrain_height_fn(float(inst.position[0]), float(inst.position[1]))
                if inst.position[2] < th + s.radius_m:
                    inst.position[2] = th + s.radius_m
                    inst.velocity[2] = abs(inst.velocity[2]) * 0.35
                    inst.velocity[0:2] *= 0.65

            elif s.type == "bird_strike":
                inst.flap_phase += dt * 16.0
                if s.target_drone and not inst.collided and inst.age_s < inst.duration_s * 0.7:
                    to_drone = drone_pos - inst.position
                    d = float(np.linalg.norm(to_drone))
                    if d > 0.2:
                        speed = max(6.0, float(np.linalg.norm(inst.velocity)))
                        desired_v = (to_drone / d) * speed
                        inst.velocity += (desired_v - inst.velocity) * min(1.0, dt * 1.8)
                inst.position += inst.velocity * dt

            elif s.type == "projectile_bullet":
                inst.velocity += np.array([0.0, 0.0, -G0]) * dt
                inst.position += inst.velocity * dt

            elif s.type == "moving_obstacle":
                amp = max(3.0, float(np.linalg.norm(s.velocity_mps)) * 1.5)
                dir_v = np.array(s.velocity_mps[:3], dtype=np.float64)
                dn = float(np.linalg.norm(dir_v))
                if dn < 1e-4:
                    dir_v = np.array([0.0, 1.0, 0.0])
                else:
                    dir_v = dir_v / dn
                omega = 1.6
                inst.position = inst.origin + dir_v * math.sin(omega * inst.age_s) * amp
                inst.velocity = dir_v * math.cos(omega * inst.age_s) * amp * omega

            inst.trail.append([round(float(x), 3) for x in inst.position])
            if len(inst.trail) > 16:
                inst.trail = inst.trail[-16:]

            dist = float(np.linalg.norm(inst.position - drone_pos))
            min_inc_dist = min(min_inc_dist, max(0.0, dist - s.radius_m - drone_radius))

            if not inst.collided and self._segment_sphere_hit(
                inst.prev_position,
                inst.position,
                drone_pos,
                drone_radius + s.radius_m,
            ):
                inst.collided = True
                rel_v = inst.velocity - drone_vel
                m_obj = max(0.02, float(s.mass_kg))
                m_d = max(0.05, drone_mass)
                # Inelastic-ish impulse transfer (restitution e=0.35)
                gain = (1.35 * m_obj) / (m_obj + m_d)
                dv = rel_v * gain
                impulse_dv += np.clip(dv, -18.0, 18.0)
                # Off-center hit produces tumbling angular impulse
                torque_arm = self._rng.uniform(-0.35, 0.35, size=3)
                impulse_dw += np.clip(np.cross(torque_arm, dv) * 4.5, -14.0, 14.0)
                events.append(
                    {
                        "kind": "incident_impact",
                        "id": inst.instance_id,
                        "type": s.type,
                        "name": s.name,
                        "delta_v_mps": round(float(np.linalg.norm(dv)), 2),
                    }
                )
                if s.type == "projectile_bullet":
                    inst.alive = False

        self.active = [i for i in self.active if i.alive]
        return impulse_dv, impulse_dw, gust_add, gps_jammed, failed_motors, events, min_inc_dist
