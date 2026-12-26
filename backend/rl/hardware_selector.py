"""Hardware capability probing and deterministic hardware-aware AI model selection."""

from __future__ import annotations

import os
import platform
import subprocess
import sys
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, Literal, Optional

import torch

from backend.config import MODELS_DIR, is_public_mode
from backend.rl.model_registry import (
    MAX_MODEL_PARAMS,
    ModelFamily,
    ModelSpecEntry,
    get_model_entry,
    validate_hf_repo_param_cap,
)
from backend.schemas.models import ModelSelectionMode, RLConfig, RobotSpec

try:
    import psutil  # type: ignore
except Exception:  # pragma: no cover - optional fallback
    psutil = None  # type: ignore


AcceleratorTier = Literal[
    "cuda_high_vram",
    "unified_mps_16gb",
    "unified_mps_low_mem",
    "npu_edge",
    "cpu_standard",
    "cpu_constrained",
]
GPUBackend = Literal["cuda", "mps", "none"]
EffectiveDevice = Literal["cuda", "mps", "npu", "cpu"]

_NEURAL_OR_DECISION_MODELS = {
    "edge_mlp",
    "edge_gru",
    "lidar_cnn",
    "hf_backbone_adapter",
    "decision_transformer",
    "tcn_decision",
}


@dataclass
class HardwareCapabilities:
    """Detected or simulated compute hardware envelope for model selection."""

    platform: str
    machine: str
    cpu_brand: str
    cpu_cores: int
    total_ram_gb: float
    available_ram_gb: float
    cuda_available: bool
    cuda_vram_gb: float
    mps_available: bool
    npu_available: bool
    npu_backend: Optional[str]
    gpu_backend: GPUBackend
    accelerator_tier: AcceleratorTier
    effective_device: EffectiveDevice
    public_mode: bool
    deployment_target: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class ModelSelectionDecision:
    """Resolved model selection result with target device, dtype, and rationale."""

    selection_mode: ModelSelectionMode
    model_id: str
    family: ModelFamily
    architecture: str
    device: str
    dtype: str
    reason: str
    within_2b_cap: bool
    hardware: HardwareCapabilities

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@lru_cache(maxsize=1)
def _probe_cpu_brand() -> str:
    if sys.platform == "darwin":
        try:
            out = subprocess.check_output(
                ["sysctl", "-n", "machdep.cpu.brand_string"],
                stderr=subprocess.DEVNULL,
                text=True,
                timeout=1.0,
            ).strip()
            if out:
                return out
        except Exception:
            pass
    proc = platform.processor() or platform.machine() or "unknown"
    return str(proc).strip()


def _probe_system_memory_gb() -> tuple[float, float]:
    if psutil is not None:
        try:
            vm = psutil.virtual_memory()
            total_gb = float(vm.total) / (1024.0**3)
            avail_gb = float(vm.available) / (1024.0**3)
            return round(total_gb, 2), round(avail_gb, 2)
        except Exception:
            pass
    try:
        pages = os.sysconf("SC_PHYS_PAGES")
        page_sz = os.sysconf("SC_PAGE_SIZE")
        total_gb = float(pages * page_sz) / (1024.0**3)
        return round(total_gb, 2), round(total_gb * 0.5, 2)
    except Exception:
        return 16.0, 8.0


def _probe_cuda() -> tuple[bool, float]:
    try:
        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            vram_gb = float(getattr(props, "total_memory", 0)) / (1024.0**3)
            return True, round(vram_gb, 2)
    except Exception:
        pass
    return False, 0.0


def _probe_mps() -> bool:
    try:
        return bool(hasattr(torch.backends, "mps") and torch.backends.mps.is_available())
    except Exception:
        return False


def _detect_npu(
    robot: Optional[RobotSpec],
    machine: str,
) -> tuple[bool, Optional[str], Optional[str]]:
    deployment_target: Optional[str] = None
    if robot is not None and getattr(robot, "edge_target", None) is not None:
        dev_name = str(getattr(robot.edge_target, "device_name", "") or "").strip()
        if dev_name:
            deployment_target = dev_name
            low = dev_name.lower()
            if "hailo" in low:
                return True, "hailo", deployment_target
            if "rk3588" in low:
                return True, "rk3588", deployment_target
            if "directml" in low:
                return True, "directml", deployment_target
            if "ane" in low:
                return True, "apple_ane", deployment_target
            if "npu" in low or "coral" in low:
                return True, "npu", deployment_target

    env_npu = os.getenv("DRONELAB_NPU_BACKEND", "").strip().lower()
    if env_npu and env_npu not in ("0", "false", "none", "off"):
        return True, env_npu, deployment_target

    if sys.platform == "darwin" and machine.lower() in ("arm64", "aarch64"):
        return True, "apple_ane", deployment_target

    return False, None, deployment_target


def probe_hardware_capabilities(
    overrides: Optional[Dict[str, Any]] = None,
    robot: Optional[RobotSpec] = None,
) -> HardwareCapabilities:
    """Probe host compute hardware, applying overrides before recomputing derived tiers."""
    plat = platform.platform()
    machine = platform.machine() or "unknown"
    cpu_brand = _probe_cpu_brand()
    cpu_cores = max(1, int(os.cpu_count() or 1))
    total_ram_gb, available_ram_gb = _probe_system_memory_gb()
    cuda_available, cuda_vram_gb = _probe_cuda()
    mps_available = _probe_mps()
    npu_available, npu_backend, deployment_target = _detect_npu(robot=robot, machine=machine)
    public_mode = is_public_mode()

    raw: Dict[str, Any] = {
        "platform": plat,
        "machine": machine,
        "cpu_brand": cpu_brand,
        "cpu_cores": cpu_cores,
        "total_ram_gb": float(total_ram_gb),
        "available_ram_gb": float(available_ram_gb),
        "cuda_available": bool(cuda_available),
        "cuda_vram_gb": float(cuda_vram_gb),
        "mps_available": bool(mps_available),
        "npu_available": bool(npu_available),
        "npu_backend": npu_backend,
        "public_mode": bool(public_mode),
        "deployment_target": deployment_target,
    }

    ov = dict(overrides or {})
    for k, v in ov.items():
        if k in raw:
            raw[k] = v

    c_avail = bool(raw["cuda_available"])
    c_vram = float(raw["cuda_vram_gb"])
    m_avail = bool(raw["mps_available"])
    n_avail = bool(raw["npu_available"])
    tot_ram = float(raw["total_ram_gb"])
    avail_ram = float(raw["available_ram_gb"])

    # Recompute derived fields unless explicitly provided in overrides
    if "gpu_backend" in ov:
        gpu_backend: GPUBackend = ov["gpu_backend"]
    elif c_avail:
        gpu_backend = "cuda"
    elif m_avail:
        gpu_backend = "mps"
    else:
        gpu_backend = "none"

    if "effective_device" in ov:
        effective_device: EffectiveDevice = ov["effective_device"]
    elif c_avail:
        effective_device = "cuda"
    elif m_avail:
        effective_device = "mps"
    elif n_avail:
        effective_device = "npu"
    else:
        effective_device = "cpu"

    if "accelerator_tier" in ov:
        accelerator_tier: AcceleratorTier = ov["accelerator_tier"]
    elif c_avail and c_vram >= 6.0:
        accelerator_tier = "cuda_high_vram"
    elif m_avail:
        if tot_ram >= 14.0 and avail_ram >= 5.0:
            accelerator_tier = "unified_mps_16gb"
        else:
            accelerator_tier = "unified_mps_low_mem"
    elif n_avail:
        accelerator_tier = "npu_edge"
    elif tot_ram < 6.0 or avail_ram < 2.5:
        accelerator_tier = "cpu_constrained"
    else:
        accelerator_tier = "cpu_standard"

    return HardwareCapabilities(
        platform=str(raw["platform"]),
        machine=str(raw["machine"]),
        cpu_brand=str(raw["cpu_brand"]),
        cpu_cores=max(1, int(raw["cpu_cores"])),
        total_ram_gb=round(tot_ram, 2),
        available_ram_gb=round(avail_ram, 2),
        cuda_available=c_avail,
        cuda_vram_gb=round(c_vram, 2),
        mps_available=m_avail,
        npu_available=n_avail,
        npu_backend=raw["npu_backend"],
        gpu_backend=gpu_backend,
        accelerator_tier=accelerator_tier,
        effective_device=effective_device,
        public_mode=bool(raw["public_mode"]),
        deployment_target=raw["deployment_target"],
    )


def _is_lora_adapter_ready() -> bool:
    return (MODELS_DIR / "qwen2.5-1.5b-flight-control-lora" / "adapter_config.json").exists()


def _decision_from_catalog(
    entry: ModelSpecEntry,
    *,
    selection_mode: ModelSelectionMode,
    device: str,
    dtype: str,
    reason: str,
    hardware: HardwareCapabilities,
) -> ModelSelectionDecision:
    return ModelSelectionDecision(
        selection_mode=selection_mode,
        model_id=entry.model_id,
        family=entry.family,
        architecture=entry.architecture,
        device=device,
        dtype=dtype,
        reason=reason,
        within_2b_cap=bool(entry.within_2b_cap and entry.param_count <= MAX_MODEL_PARAMS),
        hardware=hardware,
    )


def _resolve_device_for_entry(
    entry: ModelSpecEntry,
    hw: HardwareCapabilities,
    requested_device: str = "auto",
    target_sim_hz: int = 30,
) -> tuple[str, str]:
    req = (requested_device or "auto").strip().lower()
    if req in ("cuda", "mps", "cpu"):
        if req == "cuda" and hw.cuda_available:
            return "cuda", "float16" if entry.family == "hf_llm" else "fp32"
        if req == "mps" and hw.mps_available:
            return "mps", "float16" if entry.family == "hf_llm" else "fp32"
        return "cpu", "float32" if entry.family == "hf_llm" else "fp32"

    if entry.family == "hf_llm":
        if hw.cuda_available and hw.cuda_vram_gb >= 4.0:
            return "cuda", "float16"
        if hw.mps_available and hw.available_ram_gb >= entry.min_ram_gb:
            return "mps", "float16"
        return "cpu", "float32"

    # neural_policy / decision_model
    if hw.cuda_available and hw.cuda_vram_gb >= 6.0 and entry.model_id == "decision_transformer":
        return "cuda", "fp16"
    if hw.mps_available and target_sim_hz < 15 and entry.model_id in ("decision_transformer", "hf_backbone_adapter"):
        return "mps", "fp32"
    if entry.model_id == "edge_mlp" and hw.npu_available and not hw.mps_available and not hw.cuda_available:
        return "cpu", "int8"
    return "cpu", "fp32"


def select_default_model(
    hardware: Optional[HardwareCapabilities] = None,
    *,
    family_hint: Optional[ModelFamily] = None,
    system_settings: Optional[Dict[str, Any]] = None,
    target_sim_hz: int = 30,
    lora_ready: Optional[bool] = None,
    robot: Optional[RobotSpec] = None,
) -> ModelSelectionDecision:
    """Deterministically select default AI model suited to detected hardware and system settings."""
    hw = hardware or probe_hardware_capabilities(robot=robot)
    settings = dict(system_settings or {})

    # 1. System setting override (DRONELAB_DEFAULT_MODEL_ID / system_settings)
    sys_model = str(settings.get("default_model_id") or os.getenv("DRONELAB_DEFAULT_MODEL_ID") or "").strip()
    if sys_model and sys_model.lower() != "auto":
        validate_hf_repo_param_cap(sys_model, allow_network=not hw.public_mode)
        entry = get_model_entry(sys_model)
        if entry is not None:
            if (family_hint is None or entry.family == family_hint) and entry.min_ram_gb <= hw.available_ram_gb:
                dev, dt = _resolve_device_for_entry(entry, hw, requested_device="auto", target_sim_hz=target_sim_hz)
                return _decision_from_catalog(
                    entry,
                    selection_mode="auto",
                    device=dev,
                    dtype=dt,
                    reason="system_setting_default",
                    hardware=hw,
                )
        elif family_hint in (None, "hf_llm") and hw.available_ram_gb >= 2.0:
            dev = "cuda" if hw.cuda_available else ("mps" if hw.mps_available else "cpu")
            dt = "float16" if dev in ("cuda", "mps") else "float32"
            return ModelSelectionDecision(
                selection_mode="auto",
                model_id=sys_model,
                family="hf_llm",
                architecture="CausalLM",
                device=dev,
                dtype=dt,
                reason="system_setting_default",
                within_2b_cap=True,
                hardware=hw,
            )

    is_lora = _is_lora_adapter_ready() if lora_ready is None else bool(lora_ready)

    # 2. Explicit family_hint == "hf_llm"
    if family_hint == "hf_llm":
        if hw.cuda_available and hw.cuda_vram_gb >= 6.0 and hw.total_ram_gb >= 12.0:
            entry = get_model_entry("Qwen/Qwen2.5-1.5B-Instruct")
            assert entry is not None
            return _decision_from_catalog(
                entry,
                selection_mode="auto",
                device="cuda",
                dtype="float16",
                reason="cuda_high_vram_hf_default",
                hardware=hw,
            )
        if hw.mps_available and hw.total_ram_gb >= 14.0 and hw.available_ram_gb >= 6.0:
            if is_lora and hw.available_ram_gb >= 7.0:
                entry = get_model_entry("Qwen/Qwen2.5-1.5B-Instruct")
                assert entry is not None
                return _decision_from_catalog(
                    entry,
                    selection_mode="auto",
                    device="mps",
                    dtype="float16",
                    reason="mps_16gb_lora_ready_hf_default",
                    hardware=hw,
                )
            entry = get_model_entry("Qwen/Qwen2.5-0.5B-Instruct")
            assert entry is not None
            return _decision_from_catalog(
                entry,
                selection_mode="auto",
                device="mps",
                dtype="float16",
                reason="mps_sub1b_headroom_hf_default",
                hardware=hw,
            )
        entry = get_model_entry("HuggingFaceTB/SmolLM2-360M-Instruct")
        assert entry is not None
        if hw.npu_available or hw.total_ram_gb >= 6.0:
            dev = "mps" if (hw.mps_available and hw.available_ram_gb >= 3.0) else "cpu"
            dt = "float16" if dev == "mps" else "float32"
            return _decision_from_catalog(
                entry,
                selection_mode="auto",
                device=dev,
                dtype=dt,
                reason="compact_sub1b_hf_default",
                hardware=hw,
            )
        return _decision_from_catalog(
            entry,
            selection_mode="auto",
            device="cpu",
            dtype="float32",
            reason="low_memory_warning_sub1b_hf_fallback",
            hardware=hw,
        )

    # 3. Family hints for non-LLM architectures
    if family_hint == "neural_policy":
        if (hw.npu_available and not hw.mps_available and not hw.cuda_available) or hw.total_ram_gb < 6.0 or hw.available_ram_gb < 3.0:
            entry = get_model_entry("edge_mlp")
            assert entry is not None
            return _decision_from_catalog(
                entry,
                selection_mode="auto",
                device="cpu",
                dtype="int8" if hw.npu_available else "fp32",
                reason="neural_policy_edge_mlp_default",
                hardware=hw,
            )
        entry = get_model_entry("edge_gru")
        assert entry is not None
        return _decision_from_catalog(
            entry,
            selection_mode="auto",
            device="cpu",
            dtype="fp32",
            reason="neural_policy_edge_gru_default",
            hardware=hw,
        )

    if family_hint == "decision_model":
        if hw.cuda_available and hw.cuda_vram_gb >= 8.0:
            entry = get_model_entry("decision_transformer")
            assert entry is not None
            return _decision_from_catalog(
                entry,
                selection_mode="auto",
                device="cuda",
                dtype="fp16",
                reason="cuda_decision_transformer_default",
                hardware=hw,
            )
        if hw.mps_available and hw.total_ram_gb >= 14.0 and hw.available_ram_gb >= 5.0:
            entry = get_model_entry("decision_transformer")
            assert entry is not None
            dev = "cpu" if int(target_sim_hz) >= 15 else "mps"
            return _decision_from_catalog(
                entry,
                selection_mode="auto",
                device=dev,
                dtype="fp32",
                reason="mps_decision_transformer_default",
                hardware=hw,
            )
        entry = get_model_entry("tcn_decision")
        assert entry is not None
        return _decision_from_catalog(
            entry,
            selection_mode="auto",
            device="cpu",
            dtype="fp32",
            reason="tcn_decision_cpu_default",
            hardware=hw,
        )

    # 4. General / closed-loop default (family_hint is None)
    non_ane_npu = hw.npu_available and hw.npu_backend not in (None, "apple_ane")
    edge_npu_only = hw.npu_available and not hw.mps_available and not hw.cuda_available
    if edge_npu_only or non_ane_npu or hw.total_ram_gb < 6.0 or hw.available_ram_gb < 3.0:
        entry = get_model_entry("edge_mlp")
        assert entry is not None
        reason = "npu_edge_low_latency_default" if (edge_npu_only or non_ane_npu) else "low_ram_edge_mlp_default"
        return _decision_from_catalog(
            entry,
            selection_mode="auto",
            device="cpu",
            dtype="int8" if (edge_npu_only or non_ane_npu) else "fp32",
            reason=reason,
            hardware=hw,
        )

    if hw.cuda_available and hw.cuda_vram_gb >= 8.0:
        if int(target_sim_hz) <= 5:
            entry = get_model_entry("Qwen/Qwen2.5-1.5B-Instruct")
            assert entry is not None
            return _decision_from_catalog(
                entry,
                selection_mode="auto",
                device="cuda",
                dtype="float16",
                reason="cuda_high_vram_low_hz_llm_default",
                hardware=hw,
            )
        entry = get_model_entry("decision_transformer")
        assert entry is not None
        return _decision_from_catalog(
            entry,
            selection_mode="auto",
            device="cuda",
            dtype="fp16",
            reason="cuda_high_vram_decision_transformer_default",
            hardware=hw,
        )

    if hw.mps_available and hw.total_ram_gb >= 14.0:
        if hw.available_ram_gb >= 5.0:
            entry = get_model_entry("decision_transformer")
            assert entry is not None
            dev = "cpu" if int(target_sim_hz) >= 15 else "mps"
            return _decision_from_catalog(
                entry,
                selection_mode="auto",
                device=dev,
                dtype="fp32",
                reason="mps_16gb_decision_transformer_default",
                hardware=hw,
            )
        entry = get_model_entry("edge_gru")
        assert entry is not None
        return _decision_from_catalog(
            entry,
            selection_mode="auto",
            device="cpu",
            dtype="fp32",
            reason="mps_low_avail_mem_edge_gru_default",
            hardware=hw,
        )

    if hw.mps_available:
        entry = get_model_entry("edge_gru")
        assert entry is not None
        return _decision_from_catalog(
            entry,
            selection_mode="auto",
            device="cpu",
            dtype="fp32",
            reason="mps_low_mem_edge_gru_default",
            hardware=hw,
        )

    # Standard CPU (>= 6 GB total RAM, >= 3 GB available RAM)
    entry = get_model_entry("tcn_decision")
    assert entry is not None
    return _decision_from_catalog(
        entry,
        selection_mode="auto",
        device="cpu",
        dtype="fp32",
        reason="cpu_standard_tcn_decision_default",
        hardware=hw,
    )


def _resolve_explicit_model(
    target_id: str,
    *,
    hw: HardwareCapabilities,
    requested_device: str,
    target_sim_hz: int,
    reason: str = "explicit_engineer_selection",
) -> ModelSelectionDecision:
    rid = str(target_id or "").strip()
    if not rid or rid.lower() == "auto":
        raise ValueError("Explicit model selection requires a non-empty model_id")

    entry = get_model_entry(rid)
    if entry is not None:
        dev, dt = _resolve_device_for_entry(entry, hw, requested_device=requested_device, target_sim_hz=target_sim_hz)
        return _decision_from_catalog(
            entry,
            selection_mode="explicit",
            device=dev,
            dtype=dt,
            reason=reason,
            hardware=hw,
        )

    # Check if local artifact file/directory or HF repo ID
    p = Path(rid).expanduser()
    is_local = p.exists()
    is_hf_like = "/" in rid
    if not is_local and not is_hf_like:
        raise ValueError(f"Unknown model_id '{rid}'")

    validate_hf_repo_param_cap(rid, allow_network=not hw.public_mode)

    if is_local and p.is_file():
        # Local neural/decision policy artifact
        dev = "cpu" if requested_device == "auto" else requested_device
        return ModelSelectionDecision(
            selection_mode="explicit",
            model_id=str(p.resolve()),
            family="neural_policy",
            architecture="LocalPolicyArtifact",
            device=dev,
            dtype="fp32",
            reason=reason,
            within_2b_cap=True,
            hardware=hw,
        )

    # HF repo ID or local HF directory
    req = (requested_device or "auto").lower()
    if req in ("cuda", "mps", "cpu"):
        dev = "cuda" if (req == "cuda" and hw.cuda_available) else ("mps" if (req == "mps" and hw.mps_available) else "cpu")
    else:
        dev = "cuda" if hw.cuda_available else ("mps" if hw.mps_available else "cpu")
    dt = "float16" if dev in ("cuda", "mps") else "float32"
    return ModelSelectionDecision(
        selection_mode="explicit",
        model_id=rid,
        family="hf_llm",
        architecture="CausalLM",
        device=dev,
        dtype=dt,
        reason=reason,
        within_2b_cap=True,
        hardware=hw,
    )


def resolve_model_selection(
    *,
    selection_mode: Optional[ModelSelectionMode] = None,
    model_id: Optional[str] = None,
    family_hint: Optional[ModelFamily] = None,
    requested_device: str = "auto",
    rl_config: Optional[RLConfig] = None,
    hardware: Optional[HardwareCapabilities] = None,
    hardware_overrides: Optional[Dict[str, Any]] = None,
    system_settings: Optional[Dict[str, Any]] = None,
    target_sim_hz: Optional[int] = None,
    lora_ready: Optional[bool] = None,
    robot: Optional[RobotSpec] = None,
    force_auto: bool = False,
) -> ModelSelectionDecision:
    """Resolve final model selection honoring explicit choice, RLConfig precedence, or hardware-aware auto."""
    hw = hardware or probe_hardware_capabilities(overrides=hardware_overrides, robot=robot)
    sim_hz = int(target_sim_hz if target_sim_hz is not None else (rl_config.target_sim_hz if rl_config is not None else 30))

    raw_mid = (model_id or "").strip() or None
    if raw_mid is not None and raw_mid.lower() == "auto":
        if selection_mode == "explicit":
            raise ValueError("Explicit selection mode cannot use model_id='auto'")
        raw_mid = None

    eff_mode: Optional[ModelSelectionMode] = selection_mode
    if eff_mode is None and rl_config is not None:
        eff_mode = rl_config.model_selection_mode

    # 1. Explicit model_id passed directly or explicit selection_mode
    if raw_mid is not None or eff_mode == "explicit":
        target = raw_mid
        if target is None and rl_config is not None:
            target = rl_config.selected_model_id or rl_config.policy_type
        if not target:
            raise ValueError("Explicit selection mode requires a valid model_id")
        return _resolve_explicit_model(
            target,
            hw=hw,
            requested_device=requested_device,
            target_sim_hz=sim_hz,
            reason="explicit_engineer_selection",
        )

    # 2. Backwards-compatible RLConfig(policy_type=...) precedence
    if (
        not force_auto
        and rl_config is not None
        and "policy_type" in rl_config.model_fields_set
        and "model_selection_mode" not in rl_config.model_fields_set
        and not rl_config.selected_model_id
    ):
        dev_req = rl_config.device if requested_device == "auto" and "device" in rl_config.model_fields_set else requested_device
        return _resolve_explicit_model(
            rl_config.policy_type,
            hw=hw,
            requested_device=dev_req,
            target_sim_hz=sim_hz,
            reason="rl_config_explicit_policy_type_preserved",
        )

    # 3. Hardware-aware automatic default selection
    decision = select_default_model(
        hardware=hw,
        family_hint=family_hint,
        system_settings=system_settings,
        target_sim_hz=sim_hz,
        lora_ready=lora_ready,
        robot=robot,
    )
    if requested_device and requested_device.lower() != "auto":
        entry = get_model_entry(decision.model_id)
        if entry is not None:
            dev, dt = _resolve_device_for_entry(entry, hw, requested_device=requested_device, target_sim_hz=sim_hz)
            decision.device = dev
            decision.dtype = dt
    return decision


from backend.rl.compute_budget import (
    ComputeBudgetEnforcer,
    OnboardComputeBudget,
    RealismValidationResult,
    UnrealisticHardwareConfigError,
    derive_onboard_compute_budget,
    extract_thermal_throttle_multiplier,
    validate_hardware_model_realism,
)

__all__ = [
    "AcceleratorTier",
    "ComputeBudgetEnforcer",
    "EffectiveDevice",
    "GPUBackend",
    "HardwareCapabilities",
    "ModelSelectionDecision",
    "OnboardComputeBudget",
    "RealismValidationResult",
    "UnrealisticHardwareConfigError",
    "derive_onboard_compute_budget",
    "extract_thermal_throttle_multiplier",
    "probe_hardware_capabilities",
    "resolve_model_selection",
    "select_default_model",
    "validate_hardware_model_realism",
]
