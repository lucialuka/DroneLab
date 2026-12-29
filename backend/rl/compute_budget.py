"""Hardware/model realism validation and per-task onboard NPU/GPU compute budget enforcement.

Implements Requirement #8:
1. Strict realism validation rejecting physically impossible hardware/model pairings
   (low-TOPS NPU/GPU + large LLM, insufficient VRAM/RAM, inference latency exceeding
   control-loop period, TDP exceeding drone power/weight budget) with structured
   HTTP 422 payloads, bottleneck metric, and compatible suggestions.
2. Per-task onboard compute budget enforcement (BOTH local and remote SSH):
   even with N parallel training envs/tasks, each SINGLE simulation/training task is
   capped to the drone's onboard NPU/GPU equivalent TOPS/FLOPs, memory cap, latency
   floor, max control frequency, and per-task CPU/GPU thread & memory quotas, with a
   live thermal throttling multiplier hook.
"""

from __future__ import annotations

import json
import os
import threading
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Literal, Optional, Tuple

FitLevel = Literal["fit", "barely_fit", "not_fit"]

_FIT_LABELS: Dict[str, str] = {
    "fit": "Fit",
    "barely_fit": "Barely Fit",
    "not_fit": "Not Fit",
}

import torch

from backend.rl.model_registry import (
    MAX_MODEL_PARAMS,
    ModelSpecEntry,
    format_param_size,
    get_model_entry,
    list_model_catalog,
    validate_hf_repo_param_cap,
)
from backend.schemas.models import EdgeHardwareTarget, RLConfig, RobotSpec


# Chip profile table: (default_tops, default_vram_mb, min_tdp_w, mem_bw_gbps, util, max_threads)
_CHIP_PROFILES: Dict[str, Tuple[float, int, float, float, float, int]] = {
    "stm32f4": (0.1, 1, 0.3, 1.0, 0.35, 1),
    "stm32f7": (0.5, 2, 0.4, 1.5, 0.35, 1),
    "stm32h7": (0.5, 2, 0.5, 2.0, 0.35, 1),
    "gap8": (0.1, 1, 0.3, 1.0, 0.35, 1),
    "pixhawk": (0.5, 2, 0.5, 2.0, 0.35, 1),
    "jetson nano": (0.47, 4096, 5.0, 25.6, 0.30, 2),
    "raspberry pi zero": (0.5, 512, 1.5, 6.0, 0.25, 1),
    "raspberry pi 5": (1.2, 4096, 5.0, 17.0, 0.25, 2),
    "jetson tx2": (1.3, 4096, 7.5, 59.7, 0.32, 2),
    "coral": (4.0, 512, 2.0, 8.0, 0.45, 1),
    "edge tpu": (4.0, 512, 2.0, 8.0, 0.45, 1),
    "rk3588": (6.0, 8192, 6.0, 34.0, 0.35, 2),
    "hailo-8l": (13.0, 2048, 2.5, 16.0, 0.45, 1),
    "voxl 2": (15.0, 8192, 3.8, 44.0, 0.38, 2),
    "jetson xavier nx": (21.0, 8192, 10.0, 51.2, 0.38, 2),
    "hailo-8": (26.0, 4096, 3.5, 24.0, 0.45, 2),
    "jetson orin nano": (40.0, 8192, 7.0, 68.0, 0.38, 2),
    "jetson orin soc": (40.0, 8192, 7.0, 68.0, 0.38, 2),
    "apple m": (38.0, 16384, 15.0, 120.0, 0.40, 4),
    "jetson orin nx": (100.0, 16384, 10.0, 102.0, 0.40, 4),
    "jetson agx orin": (275.0, 32768, 15.0, 204.0, 0.42, 4),
    "rtx 4090": (660.0, 24576, 250.0, 1008.0, 0.45, 4),
    "rtx 4080": (480.0, 16384, 200.0, 716.0, 0.45, 4),
    "rtx": (200.0, 12288, 150.0, 450.0, 0.42, 4),
    "a100": (624.0, 81920, 250.0, 1555.0, 0.45, 4),
    "h100": (1000.0, 81920, 350.0, 2000.0, 0.45, 4),
}

_PREC_BYTES = {"fp32": 4.0, "fp16": 2.0, "int8": 1.0}
_PREC_TOPS_MULT = {"int8": 1.0, "fp16": 0.55, "fp32": 0.25}
_PREC_MIN_TOPS_MULT = {"int8": 0.75, "fp16": 1.0, "fp32": 1.6}


def _lookup_chip_profile(device_name: str, tops: float, vram_mb: int) -> Tuple[float, float, float, int]:
    """Return (min_tdp_w, mem_bw_gbps, utilization, max_threads) for an onboard compute chip."""
    dn = (device_name or "").strip().lower()
    # Match longest key first so 'jetson orin nano' beats 'jetson nano' and 'hailo-8l' beats 'hailo-8'
    for key in sorted(_CHIP_PROFILES.keys(), key=len, reverse=True):
        if key in dn:
            _, _, min_tdp, bw, util, threads = _CHIP_PROFILES[key]
            return min_tdp, bw, util, threads
    # Fallback physics-grounded estimate from TOPS
    est_tdp = max(0.3, min(120.0, tops / 16.0))
    est_bw = max(2.0, min(300.0, 1.8 * tops + 4.0))
    est_threads = 1 if tops < 5.0 else (2 if tops < 60.0 else 4)
    return est_tdp, est_bw, 0.35, est_threads


def extract_thermal_throttle_multiplier(source: Any) -> float:
    """Read thermal compute throttle multiplier in [0.15, 1.0] from state dict or engine."""
    if source is None:
        return 1.0
    if isinstance(source, (int, float)):
        return float(max(0.15, min(1.0, float(source))))
    sd: Dict[str, Any] = {}
    if isinstance(source, dict):
        sd = source
    elif hasattr(source, "get_state_dict"):
        try:
            sd = source.get_state_dict()
        except Exception:
            sd = {}
    thermal = sd.get("thermal") if isinstance(sd.get("thermal"), dict) else {}
    for container in (thermal, sd):
        for key in (
            "compute_throttle_factor",
            "compute_throttle_multiplier",
            "throttle_multiplier",
            "npu_throttle_factor",
            "thermal_throttle_multiplier",
        ):
            val = container.get(key)
            if isinstance(val, (int, float)) and val > 0.0:
                return float(max(0.15, min(1.0, float(val))))
    return 1.0


@dataclass
class OnboardComputeBudget:
    """Per-task onboard NPU/GPU compute budget for a single drone simulation/training task."""

    device_name: str
    model_id: str
    model_family: str
    param_count: int
    size_label: str
    precision: str
    rated_tops: float
    thermal_throttle_multiplier: float
    effective_tops: float
    vram_cap_mb: float
    usable_vram_mb: float
    model_memory_mb: float
    flops_per_step: int
    flops_budget_per_sec: float
    max_flops_per_control_step: float
    simulated_inference_latency_ms: float
    control_period_ms: float
    configured_control_hz: int
    max_control_hz: float
    tdp_w: float
    power_budget_w: float
    per_task_torch_threads: int
    per_task_gpu_mem_fraction: float
    parallel_tasks: int = 1
    execution_mode: str = "local"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def thermal_workload(self) -> Dict[str, Any]:
        return {
            "model_name": self.model_id,
            "model_param_count": self.param_count,
            "model_flops_per_inference": self.flops_per_step,
            "quantization": self.precision,
            "inference_hz": self.configured_control_hz,
            "base_inference_latency_ms": max(0.05, self.simulated_inference_latency_ms * self.thermal_throttle_multiplier),
        }


@dataclass
class RealismValidationResult:
    """Structured hardware/model realism validation result."""

    valid: bool
    model_id: str
    device_name: str
    reason: str
    bottleneck: Optional[str] = None
    bottleneck_metric: Optional[Dict[str, Any]] = None
    violations: List[Dict[str, Any]] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    compatible_models: List[Dict[str, Any]] = field(default_factory=list)
    suggestions: List[str] = field(default_factory=list)
    budget: Optional[OnboardComputeBudget] = None
    fit_level: FitLevel = "fit"
    fit_label: str = "Fit"
    fit_ratios: Dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        d: Dict[str, Any] = {
            "valid": self.valid,
            "ok": self.valid,
            "rejected": not self.valid,
            "fit_level": self.fit_level,
            "fit_label": self.fit_label,
            "fit_ratios": dict(self.fit_ratios),
            "model_id": self.model_id,
            "device_name": self.device_name,
            "reason": self.reason,
            "detail": self.reason,
            "bottleneck": self.bottleneck,
            "bottleneck_metric": self.bottleneck_metric,
            "violations": list(self.violations),
            "warnings": list(self.warnings),
            "compatible_models": list(self.compatible_models),
            "suggestions": list(self.suggestions),
            "budget": self.budget.to_dict() if self.budget is not None else None,
        }
        return d


class UnrealisticHardwareConfigError(ValueError):
    """Raised when a requested model/hardware/frequency configuration fails realism checks."""

    def __init__(self, result: RealismValidationResult) -> None:
        self.result = result
        super().__init__(result.reason)

    def to_response_dict(self) -> Dict[str, Any]:
        return self.result.to_dict()


def _resolve_model_metrics(model_id: str, precision: str) -> Tuple[str, int, str, float, int, float, int]:
    """Return (family, param_count, size_label, required_mem_mb, flops_per_step, min_tops_req, rec_max_hz)."""
    prec = (precision or "fp16").lower()
    if prec not in _PREC_BYTES:
        prec = "fp16"
    bpp = _PREC_BYTES[prec]

    entry: Optional[ModelSpecEntry] = get_model_entry(model_id)
    if entry is not None:
        family = entry.family
        param_count = int(entry.param_count)
        size_label = entry.size_label or format_param_size(param_count)
        flops_per_step = int(entry.flops_per_step)
        min_tops_req = float(entry.min_tops_required) * _PREC_MIN_TOPS_MULT[prec]
        rec_max_hz = int(entry.recommended_max_hz)
        if family == "hf_llm":
            mem_mult = {"fp32": 1.95, "fp16": 1.0, "int8": 0.58}[prec]
            req_mem_mb = round(float(entry.memory_mb) * mem_mult, 2)
        elif family == "decision_model":
            weights_mb = (param_count * bpp) / (1024.0 * 1024.0)
            req_mem_mb = round(weights_mb + 6.0, 2)
        else:
            weights_mb = (param_count * bpp) / (1024.0 * 1024.0)
            runtime_mb = 0.25 if (entry.model_id == "edge_mlp" and prec == "int8") else 2.5
            req_mem_mb = round(weights_mb + runtime_mb, 2)
        return family, param_count, size_label, req_mem_mb, flops_per_step, round(min_tops_req, 3), rec_max_hz

    # Unknown / custom HF repo ID: estimate from param cap validator
    est_params = validate_hf_repo_param_cap(model_id, allow_network=False) or 500_000_000
    weights_mb = (est_params * bpp) / (1024.0 * 1024.0)
    req_mem_mb = round(weights_mb + max(180.0, 0.22 * weights_mb), 2)
    flops_per_step = int(est_params * 32)
    min_tops_req = round(max(1.0, (est_params / 1_000_000_000.0) * 35.0) * _PREC_MIN_TOPS_MULT[prec], 3)
    return "hf_llm", int(est_params), format_param_size(est_params), req_mem_mb, flops_per_step, min_tops_req, 10


def derive_onboard_compute_budget(
    *,
    robot: RobotSpec,
    model_id: str,
    control_hz: Optional[int] = None,
    edge_target_override: Optional[EdgeHardwareTarget] = None,
    thermal_throttle_multiplier: float = 1.0,
    parallel_tasks: int = 1,
    tdp_override_w: Optional[float] = None,
    execution_mode: str = "local",
) -> OnboardComputeBudget:
    """Compute the exact per-task onboard NPU/GPU compute budget for ONE drone instance."""
    et = edge_target_override or robot.edge_target
    device_name = str(et.device_name or "Jetson Orin Nano")
    rated_tops = max(0.01, float(et.tops))
    vram_cap_mb = max(0.5, float(et.vram_mb))
    precision = str(et.precision or "fp16").lower()
    if precision not in _PREC_BYTES:
        precision = "fp16"

    cfg_hz = max(1, int(control_hz if control_hz is not None else (et.target_hz or 30)))
    throttle = float(max(0.15, min(1.0, float(thermal_throttle_multiplier))))

    family, param_count, size_label, req_mem_mb, flops_per_step, _, _ = _resolve_model_metrics(model_id, precision)
    min_tdp_w, mem_bw_gbps, util, max_threads = _lookup_chip_profile(device_name, rated_tops, int(vram_cap_mb))

    effective_tops = max(1e-4, rated_tops * _PREC_TOPS_MULT[precision] * util * throttle)
    flops_budget_per_sec = effective_tops * 1e12
    max_flops_per_control_step = flops_budget_per_sec / float(cfg_hz)

    # Roofline latency model: max(compute-bound, memory-bandwidth-bound) + dispatch overhead
    compute_ms = (float(flops_per_step) / flops_budget_per_sec) * 1000.0
    bpp = _PREC_BYTES[precision]
    if family == "hf_llm":
        bytes_moved_gb = (float(param_count) * bpp * 16.0) / 1e9
        overhead_ms = 1.5
    else:
        bytes_moved_gb = (float(param_count) * bpp * 1.5) / 1e9
        overhead_ms = 0.8 if rated_tops < 0.25 else 0.12
    bw_ms = (bytes_moved_gb / max(0.5, mem_bw_gbps * throttle)) * 1000.0
    sim_latency_ms = round(max(0.05, max(compute_ms, bw_ms) + overhead_ms), 3)

    control_period_ms = round(1000.0 / float(cfg_hz), 3)
    max_control_hz = round(min(1000.0, 1000.0 / sim_latency_ms), 2)

    batt = robot.battery
    declared_compute_w = max(0.1, float(getattr(batt, "compute_power_w", 10.0) or 10.0))
    tdp_w = float(tdp_override_w) if tdp_override_w is not None else max(declared_compute_w, min_tdp_w)

    batt_max_power_w = (
        max(1.0, float(batt.nominal_voltage_v))
        * max(0.05, float(batt.capacity_mah) / 1000.0)
        * max(1.0, float(batt.c_rating))
    )
    is_aerial = robot.category not in ("ugv_rover", "quadruped", "humanoid", "auv_underwater", "usv_surface")
    mass_power_cap_w = max(1.5, float(robot.mass_kg) * (35.0 if is_aerial else 50.0))
    power_budget_w = round(min(batt_max_power_w * 0.45, mass_power_cap_w), 2)

    # GPU memory fraction cap if running on a host/remote CUDA GPU with larger VRAM
    gpu_mem_fraction = 1.0
    try:
        if torch.cuda.is_available():
            host_vram_mb = float(torch.cuda.get_device_properties(0).total_memory) / (1024.0 * 1024.0)
            if host_vram_mb > 0:
                gpu_mem_fraction = round(min(1.0, max(0.02, vram_cap_mb / host_vram_mb)), 4)
    except Exception:
        gpu_mem_fraction = 1.0

    return OnboardComputeBudget(
        device_name=device_name,
        model_id=model_id,
        model_family=family,
        param_count=param_count,
        size_label=size_label,
        precision=precision,
        rated_tops=round(rated_tops, 3),
        thermal_throttle_multiplier=round(throttle, 4),
        effective_tops=round(effective_tops, 4),
        vram_cap_mb=round(vram_cap_mb, 2),
        usable_vram_mb=round(vram_cap_mb * 0.85, 2),
        model_memory_mb=req_mem_mb,
        flops_per_step=flops_per_step,
        flops_budget_per_sec=flops_budget_per_sec,
        max_flops_per_control_step=max_flops_per_control_step,
        simulated_inference_latency_ms=sim_latency_ms,
        control_period_ms=control_period_ms,
        configured_control_hz=cfg_hz,
        max_control_hz=max_control_hz,
        tdp_w=round(tdp_w, 2),
        power_budget_w=power_budget_w,
        per_task_torch_threads=max(1, int(max_threads)),
        per_task_gpu_mem_fraction=gpu_mem_fraction,
        parallel_tasks=max(1, int(parallel_tasks)),
        execution_mode=execution_mode,
    )


def validate_hardware_model_realism(
    *,
    robot: RobotSpec,
    rl_config: Optional[RLConfig] = None,
    model_id: Optional[str] = None,
    edge_target_override: Optional[EdgeHardwareTarget] = None,
    control_hz: Optional[int] = None,
    thermal_throttle_multiplier: float = 1.0,
    tdp_override_w: Optional[float] = None,
    execution_mode: str = "local",
    include_suggestions: bool = True,
) -> RealismValidationResult:
    """Strictly validate whether (robot onboard NPU/GPU, model, control frequency, power) is physically realistic."""
    et = edge_target_override or robot.edge_target
    resolved_mid = (
        str(model_id or "").strip()
        or (str(rl_config.selected_model_id or "").strip() if rl_config else "")
        or (str(rl_config.policy_type) if rl_config else "edge_mlp")
    )
    cfg_hz = int(control_hz if control_hz is not None else (rl_config.target_sim_hz if rl_config else et.target_hz))
    n_tasks = int(rl_config.num_envs) if rl_config is not None else 1

    # 1. Hard 2B parameter cap check
    try:
        cap_params = validate_hf_repo_param_cap(resolved_mid, allow_network=False)
    except ValueError as exc:
        return RealismValidationResult(
            valid=False,
            model_id=resolved_mid,
            device_name=str(et.device_name),
            reason=str(exc),
            bottleneck="param_count",
            bottleneck_metric={"max_allowed": MAX_MODEL_PARAMS},
            violations=[{"code": "param_cap_exceeded", "metric": "param_count", "message": str(exc)}],
            suggestions=["Select a model within the 2B parameter cap (e.g. decision_transformer, edge_gru, or edge_mlp)."],
            fit_level="not_fit",
            fit_label=_FIT_LABELS["not_fit"],
            fit_ratios={},
        )

    budget = derive_onboard_compute_budget(
        robot=robot,
        model_id=resolved_mid,
        control_hz=cfg_hz,
        edge_target_override=et,
        thermal_throttle_multiplier=thermal_throttle_multiplier,
        parallel_tasks=n_tasks,
        tdp_override_w=tdp_override_w,
        execution_mode=execution_mode,
    )
    family, param_count, _, _, _, min_tops_req, _ = _resolve_model_metrics(resolved_mid, budget.precision)

    # HuggingFace-style 3-level fit ratios
    effective_rated_tops = round(budget.rated_tops * budget.thermal_throttle_multiplier, 3)
    vram_ratio = budget.model_memory_mb / max(1.0, budget.vram_cap_mb)
    tops_ratio = min_tops_req / max(0.01, effective_rated_tops)
    latency_ratio = budget.simulated_inference_latency_ms / max(0.1, budget.control_period_ms)
    tdp_ratio = budget.tdp_w / max(0.5, budget.power_budget_w)
    fit_ratios: Dict[str, float] = {
        "vram_ratio": round(vram_ratio, 4),
        "tops_ratio": round(tops_ratio, 4),
        "latency_ratio": round(latency_ratio, 4),
        "tdp_ratio": round(tdp_ratio, 4),
    }

    violations: List[Dict[str, Any]] = []
    warnings: List[str] = []

    if (cap_params is not None and cap_params > MAX_MODEL_PARAMS) or param_count > MAX_MODEL_PARAMS:
        over_params = cap_params if (cap_params is not None and cap_params > MAX_MODEL_PARAMS) else param_count
        violations.append({
            "code": "param_cap_exceeded",
            "metric": "param_count",
            "required": over_params,
            "available": MAX_MODEL_PARAMS,
            "message": f"Model '{resolved_mid}' exceeds the 2B parameter cap.",
        })

    # 2. VRAM / memory capacity check (not_fit only if > 105% of total VRAM)
    if vram_ratio > 1.05:
        violations.append({
            "code": "insufficient_vram",
            "metric": "vram_mb",
            "required": budget.model_memory_mb,
            "available": round(budget.vram_cap_mb * 1.05, 2),
            "message": (
                f"Model '{resolved_mid}' ({budget.size_label}, {budget.precision}) requires "
                f"{budget.model_memory_mb:.1f} MB VRAM/RAM ({vram_ratio * 100:.0f}% of {budget.vram_cap_mb:.0f} MB), "
                f"exceeding {budget.device_name}'s hard limit (105%)."
            ),
        })

    # 3. Minimum onboard TOPS check (not_fit only if > 1.85x rated TOPS)
    if tops_ratio > 1.85:
        violations.append({
            "code": "insufficient_tops",
            "metric": "tops",
            "required": min_tops_req,
            "available": effective_rated_tops,
            "message": (
                f"Model '{resolved_mid}' ({budget.size_label}) requires {min_tops_req:.2f} TOPS "
                f"({tops_ratio:.2f}x {budget.device_name}'s {effective_rated_tops:.2f} TOPS), exceeding 1.85x hard limit."
            ),
        })

    # 4. Control-loop inference latency check (relaxed per model family)
    hard_lat_ratio = 15.0 if family == "hf_llm" else 2.5
    if latency_ratio > hard_lat_ratio:
        violations.append({
            "code": "latency_exceeds_control_period",
            "metric": "inference_latency_ms",
            "required": budget.control_period_ms,
            "available": budget.simulated_inference_latency_ms,
            "message": (
                f"Estimated onboard inference latency ({budget.simulated_inference_latency_ms:.2f} ms, "
                f"max {budget.max_control_hz:.1f} Hz) is {latency_ratio:.2f}x the {budget.configured_control_hz} Hz "
                f"control period ({budget.control_period_ms:.2f} ms) on {budget.device_name} (hard limit {hard_lat_ratio:.1f}x)."
            ),
        })

    # 5. Compute TDP vs drone power/airframe budget check (not_fit only if > 1.35x or > 85% batt peak)
    batt = robot.battery
    batt_max_w = (
        max(1.0, float(batt.nominal_voltage_v))
        * max(0.05, float(batt.capacity_mah) / 1000.0)
        * max(1.0, float(batt.c_rating))
    )
    avionics_w = float(getattr(batt, "avionics_power_w", 8.0) or 8.0)
    if tdp_ratio > 1.35 or (budget.tdp_w + avionics_w) > (batt_max_w * 0.85):
        violations.append({
            "code": "tdp_exceeds_power_budget",
            "metric": "tdp_w",
            "required": budget.tdp_w,
            "available": budget.power_budget_w,
            "message": (
                f"Onboard compute TDP ({budget.tdp_w:.1f} W for {budget.device_name}) exceeds "
                f"{robot.name}'s realistic onboard compute power budget ({budget.power_budget_w:.1f} W, "
                f"{tdp_ratio:.2f}x ratio)."
            ),
        })

    if budget.thermal_throttle_multiplier < 0.99:
        warnings.append(
            f"Thermal throttling active ({int(round(budget.thermal_throttle_multiplier * 100))}% compute capacity)."
        )

    # Determine HuggingFace-style 3-level fit classification
    comfort_lat_ratio = 4.0 if family == "hf_llm" else 1.0
    if violations:
        fit_level: FitLevel = "not_fit"
    elif (
        vram_ratio <= 0.70
        and tops_ratio <= 0.85
        and latency_ratio <= comfort_lat_ratio
        and tdp_ratio <= 1.0
    ):
        fit_level = "fit"
    else:
        fit_level = "barely_fit"
        tight_parts: List[str] = []
        if vram_ratio > 0.70:
            tight_parts.append(f"VRAM {vram_ratio * 100:.0f}% (comfort <=70%)")
        if tops_ratio > 0.85:
            tight_parts.append(f"TOPS {tops_ratio:.2f}x (comfort <=0.85x)")
        if latency_ratio > comfort_lat_ratio:
            tight_parts.append(f"latency {latency_ratio:.2f}x period (comfort <={comfort_lat_ratio:.1f}x)")
        if tdp_ratio > 1.0:
            tight_parts.append(f"TDP {tdp_ratio:.2f}x budget (comfort <=1.0x)")
        if tight_parts:
            warnings.append(
                f"Barely Fit on {budget.device_name}: tight resources — " + ", ".join(tight_parts) + ". "
                "Training is allowed but may run slower or require quantization / lower Hz."
            )

    fit_label = _FIT_LABELS[fit_level]

    compatible: List[Dict[str, Any]] = []
    suggestions: List[str] = []
    if violations and include_suggestions:
        for cand in list_model_catalog():
            if cand.model_id == resolved_mid:
                continue
            check = validate_hardware_model_realism(
                robot=robot,
                rl_config=rl_config,
                model_id=cand.model_id,
                edge_target_override=et,
                control_hz=cfg_hz,
                thermal_throttle_multiplier=thermal_throttle_multiplier,
                tdp_override_w=tdp_override_w,
                execution_mode=execution_mode,
                include_suggestions=False,
            )
            if check.fit_level != "not_fit" and check.budget is not None:
                compatible.append({
                    "model_id": cand.model_id,
                    "display_name": cand.display_name,
                    "size_label": cand.size_label,
                    "param_count": cand.param_count,
                    "fit_level": check.fit_level,
                    "fit_label": check.fit_label,
                    "est_latency_ms": check.budget.simulated_inference_latency_ms,
                    "memory_mb": check.budget.model_memory_mb,
                    "description": cand.description,
                })
        compatible.sort(key=lambda c: 0 if c["fit_level"] == "fit" else 1)
        if compatible:
            top_names = ", ".join(
                f"{c['model_id']} ({c['fit_label']})" for c in compatible[:4]
            )
            suggestions.append(f"Compatible models for {budget.device_name} at {cfg_hz} Hz: {top_names}.")
        codes = {v["code"] for v in violations}
        if "latency_exceeds_control_period" in codes and budget.max_control_hz >= 1.0:
            suggestions.append(
                f"Reduce control frequency to <= {int(budget.max_control_hz)} Hz or choose a smaller policy."
            )
        if "insufficient_vram" in codes and budget.precision != "int8":
            suggestions.append("Switch onboard precision to INT8 or upgrade onboard VRAM.")
        if "tdp_exceeds_power_budget" in codes:
            suggestions.append(
                f"Select an edge NPU/SoC within {budget.power_budget_w:.1f} W TDP (e.g. Coral, Hailo-8, or Orin Nano)."
            )

    if fit_level != "not_fit":
        summary_msg = (
            f"Configuration valid ({fit_label}): '{resolved_mid}' ({budget.size_label}) fits {budget.device_name} at {cfg_hz} Hz."
            if fit_level == "fit"
            else f"Barely Fit: '{resolved_mid}' ({budget.size_label}) can run on {budget.device_name} at {cfg_hz} Hz with tight headroom."
        )
        return RealismValidationResult(
            valid=True,
            model_id=resolved_mid,
            device_name=budget.device_name,
            reason=summary_msg,
            warnings=warnings,
            budget=budget,
            fit_level=fit_level,
            fit_label=fit_label,
            fit_ratios=fit_ratios,
        )

    primary = violations[0]
    return RealismValidationResult(
        valid=False,
        model_id=resolved_mid,
        device_name=budget.device_name,
        reason=primary["message"],
        bottleneck=primary["metric"],
        bottleneck_metric={
            "code": primary["code"],
            "metric": primary["metric"],
            "required": primary.get("required"),
            "available": primary.get("available"),
        },
        violations=violations,
        warnings=warnings,
        compatible_models=compatible[:8],
        suggestions=suggestions,
        budget=budget,
        fit_level="not_fit",
        fit_label=fit_label,
        fit_ratios=fit_ratios,
    )


class ComputeBudgetEnforcer:
    """Runtime enforcer capping each single sim/training task to the drone's onboard NPU/GPU budget."""

    def __init__(self, budget: OnboardComputeBudget) -> None:
        self._lock = threading.RLock()
        self.budget = budget
        self._base_rated_tops = float(budget.rated_tops)
        self._base_latency_ms = float(budget.simulated_inference_latency_ms) * float(budget.thermal_throttle_multiplier)
        self._steps_enforced: int = 0
        self._budget_overruns: int = 0
        self._avg_measured_infer_ms: float = 0.0
        self._last_effective_latency_ms: float = float(budget.simulated_inference_latency_ms)
        self._prev_torch_threads: Optional[int] = None

    def apply_process_quotas(self, device: Optional[torch.device] = None) -> Dict[str, Any]:
        """Enforce per-task CPU thread cap and CUDA memory fraction cap."""
        applied: Dict[str, Any] = {
            "per_task_torch_threads": self.budget.per_task_torch_threads,
            "per_task_gpu_mem_fraction": self.budget.per_task_gpu_mem_fraction,
            "vram_cap_mb": self.budget.vram_cap_mb,
        }
        try:
            if self._prev_torch_threads is None:
                self._prev_torch_threads = torch.get_num_threads()
            torch.set_num_threads(max(1, int(self.budget.per_task_torch_threads)))
        except Exception:
            pass
        if device is not None and device.type == "cuda" and torch.cuda.is_available():
            try:
                frac = float(max(0.02, min(1.0, self.budget.per_task_gpu_mem_fraction)))
                torch.cuda.set_per_process_memory_fraction(frac, device=device.index or 0)
                applied["cuda_mem_fraction_applied"] = frac
            except Exception:
                pass
        return applied

    def update_thermal_throttle(self, multiplier: float) -> float:
        """Update live compute budget from thermal throttling multiplier in [0.15, 1.0]."""
        m = float(max(0.15, min(1.0, float(multiplier))))
        with self._lock:
            old_m = max(0.15, float(self.budget.thermal_throttle_multiplier))
            if abs(m - old_m) > 1e-4:
                self.budget.thermal_throttle_multiplier = round(m, 4)
                self.budget.effective_tops = round(self.budget.effective_tops * (m / old_m), 4)
                self.budget.flops_budget_per_sec = self.budget.effective_tops * 1e12
                self.budget.max_flops_per_control_step = self.budget.flops_budget_per_sec / float(
                    max(1, self.budget.configured_control_hz)
                )
                self.budget.simulated_inference_latency_ms = round(max(0.05, self._base_latency_ms / m), 3)
                self.budget.max_control_hz = round(min(1000.0, 1000.0 / self.budget.simulated_inference_latency_ms), 2)
        return m

    def measure_and_enforce_step(
        self,
        actual_infer_ms: float,
        *,
        model_flops: Optional[int] = None,
        enforce_wall_sleep: bool = False,
    ) -> Dict[str, Any]:
        """Record measured step inference time and enforce onboard latency floor & FLOPs budget."""
        with self._lock:
            floor_ms = float(self.budget.simulated_inference_latency_ms)
            eff_ms = max(float(actual_infer_ms), floor_ms)
            if enforce_wall_sleep and actual_infer_ms < floor_ms:
                extra_s = min(floor_ms - actual_infer_ms, self.budget.control_period_ms) / 1000.0
                if extra_s > 0.0005:
                    time.sleep(extra_s)
            flops = int(model_flops if model_flops is not None else self.budget.flops_per_step)
            if flops > self.budget.max_flops_per_control_step or eff_ms > self.budget.control_period_ms:
                self._budget_overruns += 1
            self._steps_enforced += 1
            alpha = 0.2 if self._steps_enforced > 1 else 1.0
            self._avg_measured_infer_ms = (1.0 - alpha) * self._avg_measured_infer_ms + alpha * float(actual_infer_ms)
            self._last_effective_latency_ms = eff_ms
            return self.to_telemetry_dict()

    def to_telemetry_dict(self) -> Dict[str, Any]:
        with self._lock:
            flops_util = min(
                100.0,
                round(100.0 * (float(self.budget.flops_per_step) / max(1.0, self.budget.max_flops_per_control_step)), 2),
            )
            mem_util = min(
                100.0,
                round(100.0 * (float(self.budget.model_memory_mb) / max(1.0, self.budget.usable_vram_mb)), 2),
            )
            return {
                "device_name": self.budget.device_name,
                "model_id": self.budget.model_id,
                "precision": self.budget.precision,
                "rated_tops": self.budget.rated_tops,
                "effective_tops": self.budget.effective_tops,
                "thermal_throttle_multiplier": self.budget.thermal_throttle_multiplier,
                "enforced_latency_floor_ms": self.budget.simulated_inference_latency_ms,
                "measured_infer_ms": round(self._avg_measured_infer_ms, 3),
                "effective_latency_ms": round(self._last_effective_latency_ms, 3),
                "latency_ms": round(self._last_effective_latency_ms, 3),
                "control_period_ms": self.budget.control_period_ms,
                "configured_control_hz": self.budget.configured_control_hz,
                "max_control_hz": self.budget.max_control_hz,
                "vram_cap_mb": self.budget.vram_cap_mb,
                "model_memory_mb": self.budget.model_memory_mb,
                "memory_utilization_pct": mem_util,
                "flops_per_step": self.budget.flops_per_step,
                "flops_utilization_pct": flops_util,
                "tdp_w": self.budget.tdp_w,
                "power_budget_w": self.budget.power_budget_w,
                "per_task_torch_threads": self.budget.per_task_torch_threads,
                "per_task_gpu_mem_fraction": self.budget.per_task_gpu_mem_fraction,
                "parallel_tasks": self.budget.parallel_tasks,
                "steps_enforced": self._steps_enforced,
                "budget_overruns": self._budget_overruns,
                "execution_mode": self.budget.execution_mode,
            }

    def to_remote_env_vars(self) -> Dict[str, str]:
        """Environment variables exported to remote SSH worker to enforce identical per-task caps."""
        threads = str(max(1, int(self.budget.per_task_torch_threads)))
        return {
            "OMP_NUM_THREADS": threads,
            "MKL_NUM_THREADS": threads,
            "OPENBLAS_NUM_THREADS": threads,
            "TORCH_NUM_THREADS": threads,
            "DRONELAB_COMPUTE_BUDGET_JSON": json.dumps(self.budget.to_dict()),
        }


__all__ = [
    "ComputeBudgetEnforcer",
    "FitLevel",
    "OnboardComputeBudget",
    "RealismValidationResult",
    "UnrealisticHardwareConfigError",
    "derive_onboard_compute_budget",
    "extract_thermal_throttle_multiplier",
    "validate_hardware_model_realism",
]
