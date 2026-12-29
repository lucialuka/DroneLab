"""Physically grounded onboard sensor suite simulation for DroneLab."""

from __future__ import annotations

import math
from typing import Any, Dict, Optional, Sequence

import numpy as np

from backend.physics.constants import G0
from backend.physics.control_mixer import _quat_to_rotmat
from backend.schemas.models import SensorSuiteSpec


def range_ray_count(spec: SensorSuiteSpec) -> int:
    return int(np.clip(spec.lidar_rays, 16, 64)) if spec.lidar_enabled else 16


def range_ray_directions(spec: SensorSuiteSpec) -> np.ndarray:
    """Ordered forward-left-up unit vectors shared by simulation and deployment."""
    count = range_ray_count(spec)
    fov = math.radians(float(np.clip(spec.lidar_fov_deg, 30.0, 360.0)))
    horizontal = count // 2
    upper = (count - horizontal) // 2
    rings = ((count, 0.0),) if count <= 24 else ((horizontal, 0.0), (upper, 22.0), (count - horizontal - upper, -22.0))
    directions = []
    for rays, elevation in rings:
        tilt = math.radians(elevation)
        for index in range(rays):
            angle = -0.5 * fov + fov * index / max(1, rays if fov >= 6.2 else rays - 1)
            directions.append([math.cos(tilt) * math.cos(angle), math.cos(tilt) * math.sin(angle), math.sin(tilt)])
    return np.asarray(directions, dtype=np.float64)


class SensorSuite:
    """Simulates IMU, barometer, GNSS (with jamming drift), optical flow, LiDAR, and on-demand camera."""

    def __init__(self, spec: Optional[SensorSuiteSpec] = None, seed: int = 42) -> None:
        self.spec: SensorSuiteSpec = spec or SensorSuiteSpec()
        self._base_seed: int = int(seed)
        self._rng = np.random.default_rng(self._base_seed)

        self._accel_bias = np.zeros(3, dtype=np.float64)
        self._gyro_bias = np.zeros(3, dtype=np.float64)
        self._baro_bias: float = 0.0
        self._last_gps_fix: Optional[np.ndarray] = None
        self._gps_jam_drift = np.zeros(3, dtype=np.float64)

        self.camera_frame: Optional[np.ndarray] = None
        self._last_dict: Dict[str, Any] = {}
        self.reset(seed=self._base_seed)

    def reset(self, seed: Optional[int] = None) -> None:
        if seed is not None:
            self._base_seed = int(seed)
        self._rng = np.random.default_rng(self._base_seed)

        # Deterministic per-reset turn-on sensor biases
        self._accel_bias = self._rng.normal(0.0, max(0.0, float(self.spec.imu_accel_noise)) * 0.2, size=3)
        self._gyro_bias = self._rng.normal(0.0, max(0.0, float(self.spec.imu_gyro_noise)) * 0.2, size=3)
        self._baro_bias = float(self._rng.normal(0.0, max(0.0, float(self.spec.baro_noise_m)) * 0.2))

        self._last_gps_fix = None
        self._gps_jam_drift[:] = 0.0
        self.camera_frame = None
        self._last_dict = {
            "accel_mps2": [0.0, 0.0, round(G0, 4)],
            "gyro_rads": [0.0, 0.0, 0.0],
            "baro_alt_m": 0.0,
            "gps_pos_m": [0.0, 0.0, 0.0],
            "gps_valid": True,
            "optical_flow_mps": [0.0, 0.0],
            "optical_flow_valid": False,
            "lidar_ranges_m": [],
            "min_lidar_m": float(self.spec.lidar_max_range_m),
            "latency_ms": 0.0,
            "compute_latency_ms": 0.0,
            "sensor_temp_c": 20.0,
            "vibration_level": 0.0,
            "camera_frame": None,
        }

    def measure(
        self,
        pos: np.ndarray,
        vel: np.ndarray,
        acc_world: np.ndarray,
        quat: np.ndarray,
        omega: np.ndarray,
        agl: float,
        lidar_ranges: np.ndarray,
        max_lidar_range: float,
        gps_jammed: bool = False,
        gravity_mps2: float = G0,
        render_vision: bool = False,
        camera_frame: Optional[np.ndarray] = None,
        motor_rpms: Optional[Sequence[float] | np.ndarray] = None,
        noise_scale: float = 1.0,
        latency_ms: float = 0.0,
        temp_c: Optional[float] = None,
        compute_latency_ms: float = 0.0,
        submerged: bool = False,
    ) -> Dict[str, Any]:
        R = _quat_to_rotmat(quat)
        R_T = R.T
        n_scale = max(0.0, float(noise_scale))
        lat_ms = max(0.0, float(latency_ms))
        comp_lat_ms = max(0.0, float(compute_latency_ms))
        sens_temp_c = 20.0 if temp_c is None else float(temp_c)
        # Subtle deterministic IMU/barometer thermal bias drift away from 20C calibration point
        dt_cal = (sens_temp_c - 20.0) if temp_c is not None else 0.0
        accel_thermal_bias = 0.0004 * dt_cal * n_scale
        gyro_thermal_bias = 0.00004 * dt_cal * n_scale
        baro_thermal_bias = 0.003 * dt_cal * n_scale

        # Rotor RPM-induced vibration intensity: mean((rpm / 10000)^2)
        vib_power = 0.0
        if motor_rpms is not None:
            rpm_arr = np.asarray(motor_rpms, dtype=np.float64).ravel()
            if rpm_arr.size > 0:
                rpm_norm = np.clip(np.abs(rpm_arr) / 10000.0, 0.0, 3.0)
                vib_power = float(np.mean(rpm_norm * rpm_norm))

        # Slow bias random walk (bounded so long horizons remain realistic)
        base_accel_noise = max(0.0, float(self.spec.imu_accel_noise)) * n_scale
        base_gyro_noise = max(0.0, float(self.spec.imu_gyro_noise)) * n_scale
        if base_accel_noise > 0.0:
            accel_lim = max(0.05, 3.0 * base_accel_noise)
            self._accel_bias = np.clip(
                self._accel_bias + self._rng.normal(0.0, 0.005 * base_accel_noise, size=3),
                -accel_lim,
                accel_lim,
            )
        if base_gyro_noise > 0.0:
            gyro_lim = max(0.005, 3.0 * base_gyro_noise)
            self._gyro_bias = np.clip(
                self._gyro_bias + self._rng.normal(0.0, 0.005 * base_gyro_noise, size=3),
                -gyro_lim,
                gyro_lim,
            )

        accel_vib_std = 0.12 * vib_power * n_scale
        gyro_vib_std = 0.010 * vib_power * n_scale
        accel_std = float(np.hypot(base_accel_noise, accel_vib_std))
        gyro_std = float(np.hypot(base_gyro_noise, gyro_vib_std))

        # 1. IMU (specific force + angular rate in body frame + rotor vibration & thermal bias)
        f_spec_world = np.asarray(acc_world, dtype=np.float64) - np.array([0.0, 0.0, -float(gravity_mps2)], dtype=np.float64)
        accel_mps2 = (
            R_T @ f_spec_world
            + self._accel_bias
            + accel_thermal_bias
            + self._rng.normal(0.0, accel_std, size=3)
        )
        gyro_rads = (
            np.asarray(omega, dtype=np.float64)
            + self._gyro_bias
            + gyro_thermal_bias
            + self._rng.normal(0.0, gyro_std, size=3)
        )

        # 2. Barometer
        baro_alt_m = (
            float(pos[2])
            + self._baro_bias
            + baro_thermal_bias
            + float(self._rng.normal(0.0, max(0.0, float(self.spec.baro_noise_m)) * n_scale))
        )

        # 3. GPS (with jamming hold + bounded random-walk drift)
        pos_arr = np.asarray(pos, dtype=np.float64)
        if submerged:
            gps_valid = False
            gps_pos_m = self._last_gps_fix if self._last_gps_fix is not None else np.array([])
        elif not gps_jammed:
            gps_valid = True
            gps_pos_m = pos_arr + self._rng.normal(0.0, max(0.0, float(self.spec.gps_noise_m)) * n_scale, size=3)
            self._last_gps_fix = gps_pos_m.copy()
            self._gps_jam_drift[:] = 0.0
        else:
            gps_valid = False
            if self._last_gps_fix is None:
                self._last_gps_fix = pos_arr.copy()
            self._gps_jam_drift = np.clip(
                self._gps_jam_drift + self._rng.normal(0.0, 0.35 * max(0.25, n_scale), size=3),
                -25.0,
                25.0,
            )
            gps_pos_m = self._last_gps_fix + self._gps_jam_drift

        # 4. Optical flow (body XY velocity normalized by AGL when < 15 m)
        flow_active = bool(self.spec.optical_flow and agl < 15.0 and not submerged)
        if flow_active:
            v_body = R_T @ np.asarray(vel, dtype=np.float64)
            optical_flow_mps = v_body[:2] / max(0.3, float(agl))
        else:
            optical_flow_mps = np.zeros(2, dtype=np.float64)

        # 5. Noisy LiDAR ranges
        max_r = max(2.0, float(max_lidar_range))
        ranges_arr = np.asarray(lidar_ranges, dtype=np.float64)
        if self.spec.lidar_enabled and ranges_arr.size > 0 and not submerged:
            noisy_lidar = np.clip(
                ranges_arr + self._rng.normal(0.0, 0.015 * n_scale, size=ranges_arr.shape),
                0.05,
                max_r,
            )
        else:
            noisy_lidar = np.full(ranges_arr.shape, max_r, dtype=np.float64)
        min_lidar_m = float(np.min(noisy_lidar)) if noisy_lidar.size > 0 else max_r

        # 6. Vision (on-demand only)
        if render_vision and self.spec.camera_enabled and camera_frame is not None:
            self.camera_frame = camera_frame
        else:
            self.camera_frame = None

        self._last_dict = {
            "accel_mps2": [round(float(x), 4) for x in accel_mps2],
            "gyro_rads": [round(float(x), 4) for x in gyro_rads],
            "baro_alt_m": None if submerged else round(float(baro_alt_m), 4),
            "gps_pos_m": [round(float(x), 4) for x in gps_pos_m],
            "gps_valid": gps_valid,
            "optical_flow_mps": [round(float(x), 4) for x in optical_flow_mps],
            "optical_flow_valid": flow_active,
            "lidar_ranges_m": [round(float(x), 3) for x in noisy_lidar],
            "min_lidar_m": round(float(min_lidar_m), 3),
            "latency_ms": round(lat_ms, 3),
            "compute_latency_ms": round(comp_lat_ms, 3),
            "sensor_temp_c": round(sens_temp_c, 2),
            "vibration_level": round(vib_power, 4),
            "camera_frame": None,
            "camera_frame_shape": list(self.camera_frame.shape) if self.camera_frame is not None else None,
        }
        return self.to_dict()

    def to_dict(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {}
        for k, v in self._last_dict.items():
            out[k] = list(v) if isinstance(v, list) else v
        return out


__all__ = ["SensorSuite"]
