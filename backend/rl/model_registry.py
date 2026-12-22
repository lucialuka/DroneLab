"""Unified model catalog and <=2B parameter-cap enforcement for DroneLab."""

from __future__ import annotations

import json
import os
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional

from backend.config import MODELS_DIR

MAX_MODEL_PARAMS = 2_000_000_000

ModelFamily = Literal["hf_llm", "neural_policy", "decision_model"]

_SIZE_TAG_RE = re.compile(r"(?:^|[-_/])(\d+(?:\.\d+)?)\s*([bm])(?:$|[-_/])", re.IGNORECASE)


@dataclass(frozen=True)
class ModelSpecEntry:
    """Catalog metadata entry for a supported DroneLab AI model or policy architecture."""

    model_id: str
    display_name: str
    family: ModelFamily
    architecture: str
    param_count: int
    within_2b_cap: bool
    min_ram_gb: float
    preferred_devices: List[str] = field(default_factory=list)
    requires_hf_download: bool = False
    description: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


_CATALOG_ENTRIES: List[ModelSpecEntry] = [
    # Family A: Small Hugging Face Language Models (<= 2B)
    ModelSpecEntry(
        model_id="HuggingFaceTB/SmolLM2-360M-Instruct",
        display_name="SmolLM2 360M Instruct",
        family="hf_llm",
        architecture="LlamaForCausalLM",
        param_count=361_821_120,
        within_2b_cap=True,
        min_ram_gb=2.0,
        preferred_devices=["mps", "cpu", "cuda"],
        requires_hf_download=True,
        description="Ultra-compact <0.4B instruction LM suitable for low-RAM hosts and fast CPU/MPS inference.",
    ),
    ModelSpecEntry(
        model_id="Qwen/Qwen2.5-0.5B-Instruct",
        display_name="Qwen2.5 0.5B Instruct",
        family="hf_llm",
        architecture="Qwen2ForCausalLM",
        param_count=494_032_768,
        within_2b_cap=True,
        min_ram_gb=2.5,
        preferred_devices=["mps", "cuda", "cpu"],
        requires_hf_download=True,
        description="Lightweight <1B Qwen2.5 instruction model with reliable structured JSON output.",
    ),
    ModelSpecEntry(
        model_id="Qwen/Qwen3-0.6B",
        display_name="Qwen3 0.6B",
        family="hf_llm",
        architecture="Qwen3ForCausalLM",
        param_count=751_632_384,
        within_2b_cap=True,
        min_ram_gb=3.0,
        preferred_devices=["mps", "cuda", "cpu"],
        requires_hf_download=True,
        description="Compact 0.6B Qwen3 causal LM (configured with non-thinking structured flight output).",
    ),
    ModelSpecEntry(
        model_id="Qwen/Qwen2.5-1.5B-Instruct",
        display_name="Qwen2.5 1.5B Instruct",
        family="hf_llm",
        architecture="Qwen2ForCausalLM",
        param_count=1_543_714_304,
        within_2b_cap=True,
        min_ram_gb=5.0,
        preferred_devices=["mps", "cuda", "cpu"],
        requires_hf_download=True,
        description="1.54B Qwen2.5 instruction model compatible with DroneLab structured control LoRA adapters.",
    ),
    ModelSpecEntry(
        model_id="Qwen/Qwen3-1.7B",
        display_name="Qwen3 1.7B",
        family="hf_llm",
        architecture="Qwen3ForCausalLM",
        param_count=1_720_574_976,
        within_2b_cap=True,
        min_ram_gb=6.0,
        preferred_devices=["mps", "cuda", "cpu"],
        requires_hf_download=True,
        description="1.7B Qwen3 causal LM within the 2B cap for higher-capacity reasoning.",
    ),
    # Family B: Non-LLM Neural Policies
    ModelSpecEntry(
        model_id="edge_mlp",
        display_name="Edge MLP Policy",
        family="neural_policy",
        architecture="EdgeMLPPolicy",
        param_count=29_836,
        within_2b_cap=True,
        min_ram_gb=0.5,
        preferred_devices=["npu", "cpu", "mps", "cuda"],
        requires_hf_download=False,
        description="Ultra-low-latency feedforward actor-critic ideal for edge NPUs and constrained CPUs.",
    ),
    ModelSpecEntry(
        model_id="edge_gru",
        display_name="Edge GRU Policy",
        family="neural_policy",
        architecture="EdgeGRUPolicy",
        param_count=123_532,
        within_2b_cap=True,
        min_ram_gb=0.5,
        preferred_devices=["cpu", "mps", "cuda"],
        requires_hf_download=False,
        description="Recurrent GRU memory policy for partially observable wind, occlusion, and GPS-denied flight.",
    ),
    ModelSpecEntry(
        model_id="lidar_cnn",
        display_name="LiDAR 1D-CNN Policy",
        family="neural_policy",
        architecture="LiDARCNNPolicy",
        param_count=41_844,
        within_2b_cap=True,
        min_ram_gb=0.5,
        preferred_devices=["cpu", "mps", "cuda"],
        requires_hf_download=False,
        description="1D convolutional spatial LiDAR encoder fused with proprioceptive drone state.",
    ),
    ModelSpecEntry(
        model_id="hf_backbone_adapter",
        display_name="HF Backbone Adapter Policy",
        family="neural_policy",
        architecture="HFBackboneAdapterPolicy",
        param_count=94_284,
        within_2b_cap=True,
        min_ram_gb=1.0,
        preferred_devices=["mps", "cpu", "cuda"],
        requires_hf_download=False,
        description="Residual LayerNorm/SiLU adapter network for distilled foundation representations.",
    ),
    # Family C: Sequence / Decision Model Architectures
    ModelSpecEntry(
        model_id="decision_transformer",
        display_name="Decision Transformer Policy",
        family="decision_model",
        architecture="DecisionTransformerPolicy",
        param_count=205_836,
        within_2b_cap=True,
        min_ram_gb=1.0,
        preferred_devices=["mps", "cuda", "cpu"],
        requires_hf_download=False,
        description="Pure-tensor causal multi-head attention sequence decision model (TorchScript & ONNX exportable).",
    ),
    ModelSpecEntry(
        model_id="tcn_decision",
        display_name="Temporal Dilated Decision Net (TCN+GLU)",
        family="decision_model",
        architecture="TemporalDecisionPolicy",
        param_count=152_460,
        within_2b_cap=True,
        min_ram_gb=0.8,
        preferred_devices=["cpu", "mps", "cuda"],
        requires_hf_download=False,
        description="Multi-scale dilated Conv1d residual network with GLU gated decision head.",
    ),
]

_CATALOG_MAP: Dict[str, ModelSpecEntry] = {entry.model_id: entry for entry in _CATALOG_ENTRIES}
_CATALOG_MAP_LOWER: Dict[str, ModelSpecEntry] = {entry.model_id.lower(): entry for entry in _CATALOG_ENTRIES}


def list_model_catalog(family: Optional[ModelFamily] = None) -> List[ModelSpecEntry]:
    """Return catalog entries, optionally filtered by family."""
    if family is None:
        return list(_CATALOG_ENTRIES)
    return [entry for entry in _CATALOG_ENTRIES if entry.family == family]


def get_model_entry(model_id: str) -> Optional[ModelSpecEntry]:
    """Look up a catalog entry by exact or case-insensitive model_id."""
    if not model_id:
        return None
    key = str(model_id).strip()
    return _CATALOG_MAP.get(key) or _CATALOG_MAP_LOWER.get(key.lower())


def validate_param_cap(param_count: int, model_id: str = "") -> int:
    """Validate that a model's parameter count does not exceed MAX_MODEL_PARAMS (2B)."""
    count = int(param_count)
    if count > MAX_MODEL_PARAMS:
        label = model_id or "unknown"
        raise ValueError(
            f"Model '{label}' has {count:,} parameters, exceeding the {MAX_MODEL_PARAMS:,} (2B) parameter cap"
        )
    return count


def estimate_hf_config_params(config_dict: Dict[str, Any]) -> Optional[int]:
    """Estimate CausalLM parameter count from a Hugging Face config.json dictionary."""
    if not isinstance(config_dict, dict):
        return None
    explicit_total = config_dict.get("num_parameters") or config_dict.get("n_params")
    if isinstance(explicit_total, (int, float)) and explicit_total > 0:
        return int(explicit_total)

    vocab_size = int(config_dict.get("vocab_size") or 0)
    hidden_size = int(config_dict.get("hidden_size") or config_dict.get("n_embd") or 0)
    num_layers = int(config_dict.get("num_hidden_layers") or config_dict.get("n_layer") or 0)
    if vocab_size <= 0 or hidden_size <= 0 or num_layers <= 0:
        return None

    num_heads = max(1, int(config_dict.get("num_attention_heads") or config_dict.get("n_head") or 1))
    num_kv_heads = int(config_dict.get("num_key_value_heads") or num_heads)
    head_dim = int(config_dict.get("head_dim") or max(1, hidden_size // num_heads))
    intermediate_size = int(config_dict.get("intermediate_size") or (4 * hidden_size))
    tie_word_embeddings = bool(config_dict.get("tie_word_embeddings", True))

    embed_params = vocab_size * hidden_size * (1 if tie_word_embeddings else 2)
    q_proj = hidden_size * (num_heads * head_dim)
    k_proj = hidden_size * (num_kv_heads * head_dim)
    v_proj = hidden_size * (num_kv_heads * head_dim)
    o_proj = (num_heads * head_dim) * hidden_size
    # Standard gated SwiGLU (gate + up + down) vs 2-proj FFN
    has_mlp_gate = str(config_dict.get("hidden_act", "")).lower() in ("silu", "swiglu", "geglu") or "qwen" in str(
        config_dict.get("model_type", "")
    ).lower() or "llama" in str(config_dict.get("model_type", "")).lower()
    mlp_factor = 3 if has_mlp_gate else 2
    mlp_params = mlp_factor * hidden_size * intermediate_size
    norm_params = 2 * hidden_size
    per_layer = q_proj + k_proj + v_proj + o_proj + mlp_params + norm_params
    return int(embed_params + num_layers * per_layer + hidden_size)


def _safetensors_param_count_from_dir(model_dir: Path) -> Optional[int]:
    """Read total parameter count from local safetensors index or header metadata without loading weights."""
    idx_file = model_dir / "model.safetensors.index.json"
    if idx_file.exists():
        try:
            data = json.loads(idx_file.read_text(encoding="utf-8"))
            meta = data.get("metadata") or {}
            total_size = meta.get("total_size")
            if isinstance(total_size, (int, float)) and total_size > 0:
                # total_size is usually bytes (fp16=2 bytes/param) when dtype unknown, so inspect weight_map files instead
                pass
        except Exception:
            pass

    st_files = sorted(model_dir.glob("*.safetensors"))
    if not st_files:
        return None
    try:
        from safetensors import safe_open

        total_params = 0
        for sf in st_files:
            with safe_open(str(sf), framework="pt", device="cpu") as f:
                for key in f.keys():
                    shape = f.get_slice(key).get_shape()
                    n = 1
                    for dim in shape:
                        n *= int(dim)
                    total_params += n
        if total_params > 0:
            return int(total_params)
    except Exception:
        return None
    return None


def _estimate_params_from_local_dir(model_dir: Path) -> Optional[int]:
    if not model_dir.exists() or not model_dir.is_dir():
        return None
    st_count = _safetensors_param_count_from_dir(model_dir)
    if st_count is not None:
        return st_count
    cfg_path = model_dir / "config.json"
    if cfg_path.exists():
        try:
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            return estimate_hf_config_params(cfg)
        except Exception:
            return None
    return None


def _infer_param_count_from_repo_name(repo_id: str) -> Optional[int]:
    """Conservative fallback heuristic from explicit repo-name size tags (e.g., '-7B', '-3B', '-0.5B')."""
    matches = _SIZE_TAG_RE.findall(repo_id)
    if not matches:
        return None
    # Prefer the largest explicit B/M tag found in repo name
    best: Optional[int] = None
    for num_str, unit in matches:
        val = float(num_str)
        mult = 1_000_000_000 if unit.lower() == "b" else 1_000_000
        est = int(val * mult)
        if best is None or est > best:
            best = est
    return best


def validate_hf_repo_param_cap(repo_id: str, allow_network: bool = True) -> Optional[int]:
    """Verify a Hugging Face repo ID or local snapshot path obeys MAX_MODEL_PARAMS (2B).

    Checks:
    1. Known DroneLab model registry entry.
    2. Local directory path or DRONELAB_HOME/models/<org__model> snapshot.
    3. Local Hugging Face Hub cache (`config.json` / safetensors).
    4. Hugging Face Hub `HfApi().model_info(repo_id)` metadata (if `allow_network=True`).
    5. Repo-name size tag heuristic (e.g. '7B', '3B') if metadata is unavailable offline.

    Raises ValueError immediately if parameter count exceeds MAX_MODEL_PARAMS.
    """
    rid = str(repo_id or "").strip()
    if not rid:
        raise ValueError("Model identifier cannot be empty")

    # 1. Known catalog entry
    entry = get_model_entry(rid)
    if entry is not None:
        return validate_param_cap(entry.param_count, rid)

    # 2. Explicit local path or workspace models/<org__model>
    cand_paths = [Path(rid).expanduser(), MODELS_DIR / rid.replace("/", "__")]
    for cp in cand_paths:
        est_local = _estimate_params_from_local_dir(cp)
        if est_local is not None:
            return validate_param_cap(est_local, rid)

    # 3. Cached HF hub snapshot config.json
    try:
        from huggingface_hub import try_to_load_from_cache

        cached_cfg = try_to_load_from_cache(repo_id=rid, filename="config.json")
        if isinstance(cached_cfg, str) and Path(cached_cfg).exists():
            cfg = json.loads(Path(cached_cfg).read_text(encoding="utf-8"))
            est_cached = estimate_hf_config_params(cfg)
            if est_cached is not None:
                return validate_param_cap(est_cached, rid)
    except ValueError:
        raise
    except Exception:
        pass

    # 4. HF Hub API metadata (if enabled)
    if allow_network and not os.path.exists(rid):
        try:
            from huggingface_hub import HfApi

            api = HfApi()
            info = api.model_info(rid)
            st_info = getattr(info, "safetensors", None)
            total = getattr(st_info, "total", None) if st_info is not None else None
            if isinstance(total, (int, float)) and total > 0:
                return validate_param_cap(int(total), rid)

            cfg_dict = getattr(info, "config", None)
            if isinstance(cfg_dict, dict):
                est_info = estimate_hf_config_params(cfg_dict)
                if est_info is not None:
                    return validate_param_cap(est_info, rid)
        except ValueError:
            raise
        except Exception:
            pass

    # 5. Fallback explicit repo-name size tag check (catches e.g. 'meta-llama/Llama-3-8B' offline)
    name_est = _infer_param_count_from_repo_name(rid)
    if name_est is not None:
        return validate_param_cap(name_est, rid)

    return None


__all__ = [
    "MAX_MODEL_PARAMS",
    "ModelFamily",
    "ModelSpecEntry",
    "estimate_hf_config_params",
    "get_model_entry",
    "list_model_catalog",
    "validate_hf_repo_param_cap",
    "validate_param_cap",
]
