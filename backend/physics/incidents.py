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
    near_miss_logged: bool = False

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
            "gust_mps": [round(float(x), 3) for x in self.gust_vec] if self.spec.type in ("wind_gust", "current_surge") else None,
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
        self.current_surge = np.zeros(3)
        self._seq: int = 0
        self._rng = np.random.default_rng(42)

    def reset(self, seed: Optional[int] = None) -> None:
        self._rng = np.random.default_rng(seed if seed is not None else 42)
        self.current_surge = np.zeros(3)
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
        if incident_type == "fish_school":
            return IncidentSpec(id="school", type="fish_school", name="School of fish", radius_m=.5,
                                spawn_offset_m=[3, -4, -.6], velocity_mps=[-.45, 1.1, 0],
                                randomize=False, target_drone=False, duration_s=10.)
        if incident_type == "current_surge":
            return IncidentSpec(id="surge", type="current_surge", name="Current surge", gust_mps=[.55, .15, 0])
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
        if spec.type not in ("fish_school", "current_surge", "moving_obstacle"):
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
        if spec.type in ("wind_gust", "current_surge"):
            if spec.gust_mps and len(spec.gust_mps) >= 3:
                gust = np.array(spec.gust_mps[:3], dtype=np.float64)
            else:
                gust = np.array([.5, -.25, 0.] if spec.type == "current_surge" else [8.0, -3.0, -1.5])
            if spec.randomize and spec.type == "wind_gust":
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

    def _swept_relative_closest_approach(
        self,
        inc_p0: np.ndarray,
        inc_p1: np.ndarray,
        drone_p0: np.ndarray,
        drone_p1: np.ndarray,
    ) -> Tuple[float, np.ndarray, np.ndarray, float]:
        """Exact continuous closest approach between moving incident and moving drone segments."""
        r0 = inc_p0 - drone_p0
        r1 = inc_p1 - drone_p1
        dr = r1 - r0
        denom = float(np.dot(dr, dr))
        if denom < 1e-12:
            t_star = 0.0
        else:
            t_star = float(np.clip(-np.dot(r0, dr) / denom, 0.0, 1.0))
        p_inc_star = inc_p0 + t_star * (inc_p1 - inc_p0)
        p_drone_star = drone_p0 + t_star * (drone_p1 - drone_p0)
        d_min = float(np.linalg.norm(p_inc_star - p_drone_star))
        return d_min, p_inc_star, p_drone_star, t_star

    def _segment_sphere_hit(
        self,
        p0: np.ndarray,
        p1: np.ndarray,
        center: np.ndarray,
        radius: float,
    ) -> bool:
        d_min, _, _, _ = self._swept_relative_closest_approach(p0, p1, center, center)
        return d_min <= radius

    def step_triggers_and_fields(
        self,
        t_sim: float,
        dt: float,
        drone_pos: np.ndarray,
        drone_vel: np.ndarray,
    ) -> Tuple[np.ndarray, bool, List[int], List[Dict[str, Any]]]:
        """Process auto-triggers and advance non-physical field incidents before RK4 substeps."""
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

        self.current_surge.fill(0.)
        gust_add = np.zeros(3, dtype=np.float64)
        gps_jammed = False
        failed_motors: List[int] = []

        for inst in self.active:
            s = inst.spec
            if s.type not in ("wind_gust", "current_surge", "motor_failure", "gps_jamming"):
                continue
            inst.age_s += dt
            t_frac = inst.age_s / max(0.01, inst.duration_s)

            if inst.age_s > inst.duration_s:
                inst.alive = False
                events.append(
                    {
                        "kind": "incident_cleared",
                        "id": inst.instance_id,
                        "type": s.type,
                        "name": s.name,
                    }
                )
                continue

            if s.type == "current_surge":
                self.current_surge += inst.gust_vec * math.sin(math.pi*t_frac)
            elif s.type == "wind_gust":
                # Smooth bell envelope over duration
                env = math.sin(math.pi * min(1.0, max(0.0, t_frac)))
                gust_add += inst.gust_vec * env
            elif s.type == "motor_failure":
                if inst.motor_index is not None and inst.motor_index not in failed_motors:
                    failed_motors.append(inst.motor_index)
            elif s.type == "gps_jamming":
                gps_jammed = True

        self.active = [i for i in self.active if i.alive]
        return gust_add, gps_jammed, failed_motors, events

    def step_physical_hazards(
        self,
        dt: float,
        prev_drone_pos: np.ndarray,
        drone_pos: np.ndarray,
        drone_vel: np.ndarray,
        drone_radius: float,
        drone_mass: float,
        terrain_height_fn: Callable[[float, float], float],
        air_density: float = 1.225,
        obstacle_radius: Optional[float] = None,
        gravity_mps2: float = G0,
        water_at: Optional[Callable] = None,
    ) -> Tuple[np.ndarray, np.ndarray, List[Dict[str, Any]], float]:
        """Advance physical hazards and resolve swept relative-motion collision boundaries."""
        events: List[Dict[str, Any]] = []
        impulse_dv = np.zeros(3, dtype=np.float64)
        impulse_dw = np.zeros(3, dtype=np.float64)
        min_inc_dist = 999.0

        for inst in self.active:
            s = inst.spec
            if s.type in ("wind_gust", "current_surge", "motor_failure", "gps_jamming"):
                continue

            inst.age_s += dt
            inst.prev_position = inst.position.copy()

            if inst.age_s > inst.duration_s:
                inst.alive = False
                if not inst.collided:
                    events.append(
                        {
                            "kind": "incident_cleared",
                            "id": inst.instance_id,
                            "type": s.type,
                            "name": s.name,
                        }
                    )
                continue

            if s.type == "dropped_object":
                # Gravity + quadratic drag
                speed = float(np.linalg.norm(inst.velocity))
                radius = max(0.005, float(s.radius_m))
                area = math.pi * radius ** 2
                drag_a = -0.5 * air_density * 0.7 * area * speed * inst.velocity / max(0.05, s.mass_kg)
                inst.velocity += (np.array([0.0, 0.0, -gravity_mps2]) + drag_a) * dt
                inst.position += inst.velocity * dt
                th = terrain_height_fn(float(inst.position[0]), float(inst.position[1]))
                if inst.position[2] < th + radius:
                    inst.position[2] = th + radius
                    inst.velocity[2] = abs(inst.velocity[2]) * 0.35
                    inst.velocity[0:2] *= 0.65

            elif s.type == "bird_strike":
                inst.flap_phase += dt * 16.0
                if (
                    s.target_drone
                    and not inst.collided
                    and inst.age_s < inst.duration_s * 0.45
                ):
                    to_drone = drone_pos - inst.position
                    d = float(np.linalg.norm(to_drone))
                    if d > 4.5:
                        speed = max(6.0, float(np.linalg.norm(inst.velocity)))
                        desired_v = (to_drone / d) * speed
                        inst.velocity += (desired_v - inst.velocity) * min(1.0, dt * 0.95)
                inst.position += inst.velocity * dt

            elif s.type == "projectile_bullet":
                inst.velocity += np.array([0.0, 0.0, -G0]) * dt
                inst.position += inst.velocity * dt

            elif s.type == "fish_school":
                # Swim across the track, advect with flow and turn away from
                # nearby hulls. Treat the school as a sonar/avoidance volume.
                if water_at is None:
                    inst.alive = False
                    continue
                wet, level, flow = water_at(*inst.position[:2])
                clearance = max(.2, s.radius_m)
                floor = terrain_height_fn(*inst.position[:2]) + clearance
                if not wet or floor >= level-clearance:
                    inst.alive = False
                    continue
                separation = inst.position - drone_pos
                dist = max(.01, float(np.linalg.norm(separation)))
                swim = np.array(s.velocity_mps, dtype=float)
                swim[2] += .09 * math.sin(2*inst.age_s)
                swim += separation * max(0, 2.2 - dist) / dist
                inst.velocity = swim + flow + self.current_surge
                inst.position += inst.velocity*dt
                inst.position[2] = np.clip(inst.position[2], floor, level-clearance)
                miss = dist - clearance - drone_radius
                min_inc_dist = min(min_inc_dist, max(0., miss))
                if miss < .75 and not inst.near_miss_logged:
                    events.append({"kind": "fish_encounter", "name": s.name, "id": inst.instance_id})
                    inst.near_miss_logged = True
                continue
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

            civilian_contact = s.type in ("bird_strike", "dropped_object", "moving_obstacle")
            r_drone = obstacle_radius if civilian_contact and obstacle_radius is not None else drone_radius
            r_haz = max(0.005 if civilian_contact else 0.15, float(s.radius_m))
            if s.type == "bird_strike":
                # The swept wings extend beyond the configured body radius.
                r_outer = r_drone + 1.15 * r_haz
                r_core = r_drone + 0.90 * r_haz
                r_near_miss = r_outer + 1.0
            else:
                r_core = r_drone + 0.75 * r_haz
                r_outer = r_drone + r_haz
                r_near_miss = r_outer + 0.85

            d_min, p_inc_star, p_drone_star, _t_star = self._swept_relative_closest_approach(
                inst.prev_position,
                inst.position,
                prev_drone_pos,
                drone_pos,
            )
            min_inc_dist = min(min_inc_dist, max(0.0, d_min - r_outer))

            if not inst.collided and d_min <= r_outer:
                inst.collided = True
                rel_v = inst.velocity - drone_vel
                rel_speed = float(np.linalg.norm(rel_v))
                c_vec = p_inc_star - p_drone_star
                if civilian_contact and _t_star > 0.0:
                    relative_start = inst.prev_position - prev_drone_pos
                    if relative_start @ relative_start > r_outer * r_outer:
                        # Find the entering root using the already-computed closest point.
                        # The line can still be approaching at the end of this control step.
                        relative_delta = (inst.position - drone_pos) - relative_start
                        travel_sq = float(relative_delta @ relative_delta)
                        if travel_sq > 1e-12:
                            projection = -float(relative_start @ relative_delta) / travel_sq
                            closest = relative_start + projection * relative_delta
                            entry = projection - math.sqrt(max(0.0, r_outer * r_outer - float(closest @ closest)) / travel_sq)
                            c_vec = relative_start + float(np.clip(entry, 0.0, _t_star)) * relative_delta
                c_norm = float(np.linalg.norm(c_vec))
                if c_norm > 1e-6:
                    n_c = c_vec / c_norm
                elif rel_speed > 1e-6:
                    n_c = -rel_v / rel_speed
                else:
                    n_c = np.array([1.0, 0.0, 0.0], dtype=np.float64)

                if d_min <= 0.5 * r_core:
                    closing_speed = rel_speed
                else:
                    closing_speed = max(0.0, float(-np.dot(rel_v, n_c)))

                if d_min <= r_core:
                    severity = "core_strike"
                    hit_factor = 1.0
                else:
                    severity = "glancing_hit"
                    hit_factor = 0.35 + 0.50 * (r_outer - d_min) / max(1e-6, r_outer - r_core)

                m_obj = max(0.02, float(s.mass_kg))
                m_d = max(0.05, drone_mass)
                # Inelastic-ish impulse transfer (restitution e=0.35) scaled by hit tier
                gain = (1.35 * m_obj) / (m_obj + m_d) * hit_factor
                dv = rel_v * gain
                dv_mag = float(np.linalg.norm(dv))
                impulse_dv += np.clip(dv, -18.0, 18.0)

                # Deterministic contact-geometry torque arm (no random tumbling)
                arm_len = min(max(0.08, r_drone), max(0.05, d_min * 0.5))
                torque_arm = n_c * arm_len
                impulse_dw += np.clip(np.cross(torque_arm, dv) * 4.5, -14.0, 14.0)

                # Momentum recoil on bird / dropped object so it deflects instead of ghosting
                if s.type in ("bird_strike", "dropped_object"):
                    inst.velocity = inst.velocity - rel_v * (0.65 * m_d / (m_obj + m_d))
                    inst.velocity[2] -= 1.2 * hit_factor

                ke_j = 0.5 * (m_obj * m_d / (m_obj + m_d)) * (closing_speed ** 2) * hit_factor
                fatal = False
                crash_reason = ""
                if s.type == "bird_strike":
                    if rel_speed >= 2.0 or d_min <= r_core:
                        fatal = True
                        crash_reason = f"bird_strike ({s.name})"
                elif s.type == "moving_obstacle":
                    if closing_speed >= 1.0 or d_min <= r_core:
                        fatal = True
                        crash_reason = f"moving_obstacle_collision ({s.name})"
                elif s.type == "dropped_object":
                    if closing_speed >= 2.0 or ke_j >= 1.5 or d_min <= r_core:
                        fatal = True
                        crash_reason = f"dropped_object_impact ({s.name})"
                elif s.type == "projectile_bullet":
                    fatal = True
                    crash_reason = f"projectile_impact ({s.name})"

                ev: Dict[str, Any] = {
                    "kind": "incident_impact",
                    "id": inst.instance_id,
                    "type": s.type,
                    "name": s.name,
                    "delta_v_mps": round(dv_mag, 2),
                    "severity": severity,
                    "fatal": fatal,
                    "contact_dist_m": round(d_min, 3),
                    "closing_speed_mps": round(closing_speed, 2),
                }
                if fatal and crash_reason:
                    ev["crash_reason"] = crash_reason
                events.append(ev)

                if s.type == "projectile_bullet":
                    inst.alive = False
            elif not inst.collided and not inst.near_miss_logged and d_min <= r_near_miss:
                inst.near_miss_logged = True
                events.append(
                    {
                        "kind": "incident_near_miss",
                        "id": inst.instance_id,
                        "type": s.type,
                        "name": s.name,
                        "clearance_m": round(float(d_min - r_outer), 3),
                    }
                )

        self.active = [i for i in self.active if i.alive]
        return impulse_dv, impulse_dw, events, min_inc_dist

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
        prev_drone_pos: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, bool, List[int], List[Dict[str, Any]], float]:
        """Advance incidents (backward-compatible combined trigger + physical hazard step).

        Returns:
            impulse_vel_delta: linear velocity kick (m/s)
            impulse_omega_delta: angular velocity kick (rad/s)
            gust_wind_add: extra wind vector (m/s)
            gps_jammed: whether GNSS jamming is active
            failed_motors: list of disabled actuator indices
            events: list of step events
            min_incident_dist: nearest active physical hazard distance (m)
        """
        gust_add, gps_jammed, failed_motors, field_events = self.step_triggers_and_fields(
            t_sim, dt, drone_pos, drone_vel
        )
        p0_drone = (
            np.asarray(prev_drone_pos, dtype=np.float64)
            if prev_drone_pos is not None
            else (np.asarray(drone_pos, dtype=np.float64) - np.asarray(drone_vel, dtype=np.float64) * dt)
        )
        impulse_dv, impulse_dw, haz_events, min_inc_dist = self.step_physical_hazards(
            dt=dt,
            prev_drone_pos=p0_drone,
            drone_pos=drone_pos,
            drone_vel=drone_vel,
            drone_radius=drone_radius,
            drone_mass=drone_mass,
            terrain_height_fn=terrain_height_fn,
            air_density=air_density,
        )
        return impulse_dv, impulse_dw, gust_add, gps_jammed, failed_motors, field_events + haz_events, min_inc_dist
