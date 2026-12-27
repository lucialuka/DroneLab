"""Fit and test a NanoBench voltage forecast with logged PWM and with compiled firmware."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import nnls

from backend.schemas.models import RobotSpec
from backend.scripts.benchmark_nanobench import DATASET_URL, DT
from backend.scripts.benchmark_nanobench_firmware import (
    FIRMWARE_COMMIT,
    MOTOR_NAMES,
    PWM_MAX,
    STEP,
    THRUST_MAX_N,
    flight,
    hover_thrust_index,
)
from backend.scripts.nanobench_battery import (
    ANCHOR_S,
    IDLE_POWER_W,
    POWER_PER_THRUST_1_5,
    STAND_URL,
    BatteryFit,
    BatteryForecast,
    BrushedMotorLoad,
    anchor_rows,
)


DISCHARGE_HANDOFF_S = 15.0


@dataclass
class AirborneTrace:
    time: np.ndarray
    duty: np.ndarray
    voltage: np.ndarray
    handoff: int

    @property
    def prefix(self) -> slice:
        return slice(None, self.handoff + 1)

    @property
    def future(self) -> slice:
        return slice(self.handoff + 1, None)


def airborne_trace(data: pd.DataFrame, *, horizon_s: float, discharge: bool = False) -> AirborneTrace:
    time = data["t"].to_numpy()
    time = time - time[0]
    if not np.isfinite(time).all() or np.any(np.diff(time) <= 0):
        raise ValueError("Flight timestamps must be finite and strictly increasing")
    duty = data[[f"motor_motor_{motor}" for motor in MOTOR_NAMES]].to_numpy() / PWM_MAX
    voltage = data["pwr_pm_vbat"].to_numpy()
    valid = (data["pz"].to_numpy() > 0.38) & (duty.min(axis=1) > 0.15) & (duty.max(axis=1) <= 1.0)
    valid &= np.isfinite(voltage) & (voltage > 2.0)
    indices = np.flatnonzero(valid)
    spans = np.split(indices, np.flatnonzero(np.diff(indices) > 1) + 1)
    span = max(spans, key=len)
    if len(span) < 2:
        raise ValueError("Flight has no continuous airborne samples")
    first, last = span[[0, -1]]
    handoff = np.searchsorted(time, DISCHARGE_HANDOFF_S if discharge else time[first] + 2.0, side="left")
    if not first <= handoff < last or time[handoff] - time[first] < ANCHOR_S:
        raise ValueError("Flight has insufficient airborne data for a voltage forecast")
    end = min(last + 1, np.searchsorted(time, time[handoff] + horizon_s + 1e-5, side="right"))
    if end <= handoff + 1:
        raise ValueError("Flight has insufficient airborne data for a voltage forecast")
    return AirborneTrace(time[first:end], duty[first:end], voltage[first:end], handoff - first)


def fit_voltage_model(load: BrushedMotorLoad, traces: list[AirborneTrace]) -> tuple[BatteryFit, float]:
    design, drop, elapsed = [], [], []
    for trace in traces:
        current, charge = load.electrical_history(trace.time, trace.duty, trace.voltage)
        features = np.column_stack((current, charge))
        anchor = anchor_rows(trace.time[trace.prefix])
        design.append(features[trace.future] - features[trace.prefix][anchor].mean(axis=0))
        drop.append(trace.voltage[trace.prefix][anchor].mean() - trace.voltage[trace.future])
        elapsed.append(trace.time[trace.future] - trace.time[trace.prefix][anchor].mean())
    targets = np.concatenate(drop)
    terms = np.concatenate(design)
    scales = np.linalg.norm(terms, axis=0)
    if not np.all(scales > 0):
        raise ValueError("Voltage calibration requires variation in load and elapsed time")
    normalized = terms / scales
    coefficients, _, rank, _ = np.linalg.lstsq(normalized, targets, rcond=None)
    if rank < 2:
        raise ValueError("Voltage calibration requires variation in load and elapsed time")
    if np.any(coefficients < 0.0):
        coefficients, _ = nnls(normalized, targets)
    time = np.concatenate(elapsed)
    slope = float(max(0.0, np.sum(time * targets) / np.sum(time ** 2)))
    return BatteryFit(*(coefficients / scales).tolist()), slope


def voltage_metrics(
    trace: AirborneTrace, load: BrushedMotorLoad, fit: BatteryFit, time_slope: float,
) -> dict:
    time, duty, voltage = trace.time, trace.duty, trace.voltage
    forecast = BatteryForecast(load, fit, time[trace.prefix], duty[trace.prefix], voltage[trace.prefix])
    observed = voltage[trace.future]
    predicted = [
        forecast.advance(command, float(dt))
        for command, dt in zip(duty[trace.future], np.diff(time[trace.handoff:]))
    ]
    anchor = anchor_rows(time[trace.prefix])
    constant_v = voltage[trace.prefix][anchor].mean()
    time_only_v = constant_v - time_slope * (time[trace.future] - time[trace.prefix][anchor].mean())
    return {
        "duration_s": float(time[-1] - time[trace.handoff]),
        "samples": len(observed),
        "constant_voltage_rmse_v": float(np.sqrt(np.mean((constant_v - observed) ** 2))),
        "time_only_voltage_rmse_v": float(np.sqrt(np.mean((time_only_v - observed) ** 2))),
        "load_voltage_rmse_v": float(np.sqrt(np.mean((np.array(predicted) - observed) ** 2))),
    }


def aggregate_open_loop(results: dict) -> dict:
    return {
        key: float(np.sqrt(np.mean([row[key] ** 2 for row in results.values()])))
        for key in ("constant_voltage_rmse_v", "time_only_voltage_rmse_v", "load_voltage_rmse_v")
    }


def aggregate_firmware(results: dict) -> dict:
    modes = ("recorded", "constant", "forecast")
    complete = [row for row in results.values() if all(row[mode]["failure"] is None for mode in modes)]
    summary = {}
    for mode in modes:
        summary[mode] = {
            "completed": sum(row[mode]["failure"] is None for row in results.values()),
            **{
                key: float(np.sqrt(np.mean([row[mode][key] ** 2 for row in complete]))) if complete else None
                for key in ("position_gap_rmse_m", "attitude_gap_rmse_deg", "voltage_gap_rmse_v")
            },
        }
    return {"paired_completions": len(complete), "modes": summary}


def firmware_modes(firmware, model: RobotSpec, data: pd.DataFrame, duration: float, fit: BatteryFit) -> dict:
    return {
        mode: flight(firmware, model, data, 2.0, duration, calibrate_thrust=True, absolute_yaw=True,
                     voltage_source=source)
        for mode, source in (("recorded", "recorded"), ("constant", "constant"), ("forecast", fit))
    }


def discharge_firmware_trace(data: pd.DataFrame, duration_s: float) -> pd.DataFrame:
    """Resample a discharge log with dropped frames onto the firmware replay grid."""
    time = data["t"].to_numpy()
    handoff = np.searchsorted(time, time[0] + DISCHARGE_HANDOFF_S)
    if handoff == len(time):
        raise ValueError("Discharge log ends before the forecast handoff")
    time = time - time[handoff]
    grid = np.arange(-round(2.0 / DT), round(duration_s / DT) + 1) * DT
    if grid[0] < time[0] or grid[-1] > time[-1]:
        raise ValueError("Discharge replay needs two seconds of history and the requested forecast duration")
    resampled = pd.DataFrame({
        name: np.interp(grid, time, values.to_numpy())
        for name, values in data.select_dtypes(include="number").items() if name != "t"
    })
    resampled["t"] = grid
    quaternion = ["qw", "qx", "qy", "qz"]
    attitude = resampled[quaternion].to_numpy()
    resampled[quaternion] = attitude / np.linalg.norm(attitude, axis=1, keepdims=True)
    return resampled


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", type=Path)
    parser.add_argument("--fit", type=Path, nargs="+", required=True, help="Development CSVs for the load fit")
    parser.add_argument("--confirm", type=Path, nargs="+", required=True, help="Independent mixed-trajectory CSVs")
    parser.add_argument("--discharge", type=Path, nargs="+", required=True, help="Long battery discharge CSVs")
    parser.add_argument("--discharge-durations", type=float, nargs="+", default=[], metavar="SECONDS",
                        help="Run an additional closed-loop hover for each discharge flight")
    parser.add_argument("--firmware", type=Path, nargs="+", required=True, help="Held-out firmware trefoil CSVs")
    parser.add_argument("--extend", nargs="+", default=[], metavar="FLIGHT",
                        help="Firmware flight names to also test for 20 seconds")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.discharge_durations and (
        len(args.discharge_durations) != len(args.discharge)
        or any(not math.isfinite(duration) or duration < DT for duration in args.discharge_durations)
    ):
        parser.error("--discharge-durations requires a positive duration for every discharge flight")
    if set(args.extend) - {path.stem for path in args.firmware}:
        parser.error("--extend takes flight names from --firmware without the CSV extension")

    try:
        import cffirmware
    except ImportError as exc:
        parser.error(f"Put the pinned Crazyflie firmware bindings on PYTHONPATH: {exc}")
    if not np.isclose(cffirmware.powerDistributionGetMaxThrust(), 4 * THRUST_MAX_N):
        parser.error("Build the bindings with the default CF2.1+ thrust compensation configuration")

    model = RobotSpec.model_validate_json(args.profile.read_text())
    load = BrushedMotorLoad(model)
    digests, signatures = {}, set()

    def read(path: Path) -> pd.DataFrame:
        contents = path.read_bytes()
        digest = hashlib.sha256(contents).hexdigest()
        if path.stem in digests or digest in digests.values():
            parser.error(f"Flight {path} duplicates another input recording")
        data = pd.read_csv(io.BytesIO(contents))
        samples = set(pd.util.hash_pandas_object(data[["t", "px", "py", "pz"]].round(5), index=False))
        if len(samples & signatures) >= 20:
            parser.error(f"Flight {path} overlaps another input recording")
        signatures.update(samples)
        digests[path.stem] = digest
        return data

    training = [airborne_trace(read(path), horizon_s=24.0) for path in args.fit]
    fit, time_slope = fit_voltage_model(load, training)
    confirmation = {
        path.stem: voltage_metrics(airborne_trace(read(path), horizon_s=12.0), load, fit, time_slope)
        for path in args.confirm
    }
    discharge_data = {path.stem: read(path) for path in args.discharge}
    discharge = {name: voltage_metrics(airborne_trace(data, horizon_s=np.inf, discharge=True), load, fit, time_slope)
                 for name, data in discharge_data.items()}
    firmware_results, extended_results = {}, {}
    for path in args.firmware:
        data = read(path)
        for duration, results in ((12.0, firmware_results), (20.0, extended_results)):
            if duration == 20.0 and path.stem not in args.extend:
                continue
            results[path.stem] = firmware_modes(cffirmware, model, data, duration, fit)
            completions = sum(row["failure"] is None for row in results[path.stem].values())
            print(f"{path.stem} {duration:g}s completed in {completions}/3 modes", flush=True)

    discharge_results = {}
    for (name, data), requested in zip(discharge_data.items(), args.discharge_durations):
        duration = round(requested / DT) * DT
        discharge_results[name] = firmware_modes(cffirmware, model, discharge_firmware_trace(data, duration),
                                                 duration, fit)
        completions = sum(row["failure"] is None for row in discharge_results[name].values())
        print(f"{name} {duration:g}s completed in {completions}/3 voltage modes", flush=True)

    report = {
        "dataset": DATASET_URL,
        "stand_data": STAND_URL,
        "profile": model.id,
        "fit_flights": [path.stem for path in args.fit],
        "coefficients": asdict(fit),
        "time_only_discharge_v_per_s": time_slope,
        "idle_input_power_w": IDLE_POWER_W,
        "input_power_w_per_n_1_5": POWER_PER_THRUST_1_5,
        "voltage_anchor_s": ANCHOR_S,
        "flight_sha256": digests,
        "logged_pwm": {
            "confirmation": {"aggregate": aggregate_open_loop(confirmation), "flights": confirmation},
            "discharge": {"aggregate": aggregate_open_loop(discharge), "flights": discharge},
        },
        "closed_loop": {
            "firmware_commit": FIRMWARE_COMMIT,
            "firmware_hover_thrust_index": hover_thrust_index(cffirmware),
            "plant_step_s": STEP,
            "controller_warmup_s": 2.0,
            "12_s": {"aggregate": aggregate_firmware(firmware_results), "flights": firmware_results},
            "20_s": {"aggregate": aggregate_firmware(extended_results), "flights": extended_results},
            "discharge_hover": {"handoff_s": DISCHARGE_HANDOFF_S, "flights": discharge_results},
        },
    }
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
