"""Export passive Crazyflie microSD motor telemetry on its original clock."""

from __future__ import annotations

import argparse
from binascii import crc32
import importlib.util
import json
from pathlib import Path
import struct

import numpy as np
import pandas as pd


MOTORS = ("m1", "m2", "m3", "m4")
GYRO_AXES = "xyz"


def read_events(path: Path, firmware_dir: Path) -> dict:
    raw = path.read_bytes()
    if len(raw) < 9 or raw[0] != 0xBC:
        raise ValueError("Expected a Crazyflie microSD capture")
    if crc32(raw[:-4]) != struct.unpack("<I", raw[-4:])[0]:
        raise ValueError("The capture checksum is invalid or the logging session was unfinished")
    decoder_path = firmware_dir / "tools" / "usdlog" / "cfusdlog.py"
    spec = importlib.util.spec_from_file_location("cfusdlog", decoder_path)
    if spec is None or spec.loader is None:
        raise ValueError("The Bitcraze decoder is missing from the firmware checkout")
    decoder = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(decoder)
    return decoder.decode(str(path))


def read_capture(path: Path, firmware_dir: Path) -> dict:
    events = read_events(path, firmware_dir)
    if not events or "fixedFrequency" not in events:
        raise ValueError("The capture contains no fixed-frequency motor samples")
    return events["fixedFrequency"]


def export_samples(event: dict) -> tuple[pd.DataFrame, dict]:
    for name in ("timestamp", "pm.vbat", *(f"motor.{m}" for m in MOTORS), *(f"gyro.{a}" for a in GYRO_AXES)):
        if name not in event:
            raise ValueError(f"The capture is missing {name}")
    timestamp_ms = event["timestamp"].astype(float)
    elapsed_s = (timestamp_ms - timestamp_ms[0]) / 1000.0
    steps = np.diff(elapsed_s)
    if not len(steps) or not np.isfinite(timestamp_ms).all() or np.any(steps <= 0):
        raise ValueError("The capture needs at least two strictly increasing firmware timestamps")

    measurements = {f"motor_motor_{m}": event[f"motor.{m}"] for m in MOTORS}
    measurements.update({f"imu_gyro_{a}": np.radians(event[f"gyro.{a}"]) for a in GYRO_AXES})
    measurements["pwr_pm_vbat"] = event["pm.vbat"]
    trace = pd.DataFrame({"t": elapsed_s, "firmware_time_ms": timestamp_ms, **measurements})
    if not np.isfinite(trace.to_numpy()).all():
        raise ValueError("The capture contains nonfinite motor, gyro, or voltage measurements")
    pwm = trace[[f"motor_motor_{m}" for m in MOTORS]].to_numpy()
    if np.any((pwm < 0) | (pwm > 65535)):
        raise ValueError("The capture contains motor commands outside the PWM range")
    median = float(np.median(steps))
    return trace, {
        "samples": len(trace),
        "median_sample_rate_hz": 1.0 / median,
        "largest_interval_ms": float(1000.0 * steps.max()),
        "intervals_above_1_5_times_median": int(np.count_nonzero(steps > 1.5 * median)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    parser.add_argument("--firmware-dir", type=Path, required=True, help="Trusted Bitcraze firmware checkout")
    parser.add_argument("--output", type=Path, required=True, help="Destination CSV")
    args = parser.parse_args()
    try:
        trace, timing = export_samples(read_capture(args.capture, args.firmware_dir))
    except (OSError, ValueError, struct.error, KeyError) as exc:
        parser.error(str(exc))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    trace.to_csv(args.output, index=False)
    print(json.dumps(timing))


if __name__ == "__main__":
    main()
