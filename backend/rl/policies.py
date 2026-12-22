"""Edge-deployable PyTorch RL policy architectures, profiling, and ONNX/TorchScript export."""

from __future__ import annotations

import copy
import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file as safetensors_load_file
from safetensors.torch import save_file as safetensors_save_file
from torch.distributions import Normal

# Approximate effective TOPS/throughput table for edge deployment latency estimates
_EDGE_DEVICE_SPEED = {
    "jetson orin nano": 40.0,
    "jetson orin nx": 100.0,
    "jetson agx orin": 275.0,
    "rk3588": 6.0,
    "hailo-8": 26.0,
    "raspberry pi 5": 1.2,
    "stm32h7": 0.05,
    "apple m": 38.0,
}

_PRECISION_MULT = {"fp32": 1.0, "fp16": 0.55, "int8": 0.30}


def select_device(requested: str = "auto") -> torch.device:
    """Resolve requested compute device ('auto', 'mps', 'cuda', 'cpu')."""
    req = (requested or "auto").lower()
    if req == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    if req == "mps" and torch.backends.mps.is_available():
        return torch.device("mps")
    if req == "cpu":
        return torch.device("cpu")
    # auto
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _mlp(in_dim: int, hidden_dims: List[int], out_dim: int, activation: type[nn.Module] = nn.Tanh) -> nn.Sequential:
    layers: List[nn.Module] = []
    cur = in_dim
    for h in hidden_dims:
        layers.append(nn.Linear(cur, h))
        layers.append(activation())
        cur = h
    layers.append(nn.Linear(cur, out_dim))
    return nn.Sequential(*layers)


class BaseActorCritic(nn.Module):
    """Unified interface for PPO / SAC / TD3 / BC-DAgger actor-critic policies."""

    def __init__(self, obs_dim: int, action_dim: int, hidden_dims: List[int] | None = None) -> None:
        super().__init__()
        self.obs_dim = int(obs_dim)
        self.action_dim = int(action_dim)
        self.hidden_dims = list(hidden_dims or [128, 128])
        self.log_std = nn.Parameter(torch.full((self.action_dim,), -0.4))

    def encode(self, obs: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def forward(self, obs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return (action_mean in [-1, 1], state_value)."""
        raise NotImplementedError

    def get_distribution(self, obs: torch.Tensor) -> Tuple[Normal, torch.Tensor, torch.Tensor]:
        mean, value = self.forward(obs)
        std = torch.exp(torch.clamp(self.log_std, -3.5, 1.0)).expand_as(mean)
        return Normal(mean, std), mean, value

    def act(self, obs: torch.Tensor, deterministic: bool = False) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        dist, mean, value = self.get_distribution(obs)
        if deterministic:
            raw_action = mean
        else:
            raw_action = dist.sample()
        action = torch.clamp(raw_action, -1.0, 1.0)
        log_prob = dist.log_prob(action).sum(dim=-1)
        return action, log_prob, value.squeeze(-1)

    def evaluate_actions(self, obs: torch.Tensor, actions: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        dist, _, value = self.get_distribution(obs)
        log_prob = dist.log_prob(actions).sum(dim=-1)
        entropy = dist.entropy().sum(dim=-1)
        return log_prob, entropy, value.squeeze(-1)

    def actor_only(self, obs: torch.Tensor) -> torch.Tensor:
        """Deterministic action mean for edge ONNX/TorchScript inference."""
        mean, _ = self.forward(obs)
        return mean


class EdgeMLPPolicy(BaseActorCritic):
    """Ultra-lightweight MLP policy ideal for STM32 / Hailo / RK3588 / Jetson Orin Nano."""

    def __init__(self, obs_dim: int, action_dim: int, hidden_dims: List[int] | None = None) -> None:
        super().__init__(obs_dim, action_dim, hidden_dims)
        self.actor_net = _mlp(self.obs_dim, self.hidden_dims, self.action_dim, nn.Tanh)
        self.critic_net = _mlp(self.obs_dim, self.hidden_dims, 1, nn.Tanh)

    def encode(self, obs: torch.Tensor) -> torch.Tensor:
        return obs

    def forward(self, obs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        mean = torch.tanh(self.actor_net(obs))
        value = self.critic_net(obs)
        return mean, value


class EdgeGRUPolicy(BaseActorCritic):
    """Recurrent GRU policy for partially observable flights (wind, GPS jamming, occlusions)."""

    def __init__(self, obs_dim: int, action_dim: int, hidden_dims: List[int] | None = None) -> None:
        super().__init__(obs_dim, action_dim, hidden_dims)
        h0 = int(self.hidden_dims[0]) if self.hidden_dims else 128
        self.in_proj = nn.Linear(self.obs_dim, h0)
        self.gru = nn.GRU(h0, h0, batch_first=True)
        self.actor_head = nn.Sequential(nn.Tanh(), nn.Linear(h0, self.action_dim))
        self.critic_head = nn.Sequential(nn.Tanh(), nn.Linear(h0, 1))

    def encode(self, obs: torch.Tensor) -> torch.Tensor:
        x = F.tanh(self.in_proj(obs))
        if x.dim() == 2:
            out, _ = self.gru(x.unsqueeze(1))
            return out[:, -1, :]
        out, _ = self.gru(x)
        return out[:, -1, :]

    def forward(self, obs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        feat = self.encode(obs)
        return torch.tanh(self.actor_head(feat)), self.critic_head(feat)


class LiDARCNNPolicy(BaseActorCritic):
    """1D Convolutional LiDAR encoder fused with proprioceptive robot state."""

    def __init__(self, obs_dim: int, action_dim: int, hidden_dims: List[int] | None = None) -> None:
        super().__init__(obs_dim, action_dim, hidden_dims)
        self.proprio_dim = min(18, self.obs_dim)
        self.lidar_dim = max(0, self.obs_dim - self.proprio_dim)
        h = int(self.hidden_dims[0]) if self.hidden_dims else 128
        if self.lidar_dim >= 8:
            self.lidar_conv = nn.Sequential(
                nn.Conv1d(1, 16, kernel_size=3, padding=1),
                nn.GELU(),
                nn.Conv1d(16, 24, kernel_size=3, stride=2, padding=1),
                nn.GELU(),
                nn.AdaptiveAvgPool1d(4),
                nn.Flatten(),
            )
            fused_dim = self.proprio_dim + 24 * 4
        else:
            self.lidar_conv = None
            fused_dim = self.obs_dim

        self.trunk = _mlp(fused_dim, self.hidden_dims[:-1] or [h], h, nn.GELU)
        self.actor_head = nn.Linear(h, self.action_dim)
        self.critic_head = nn.Linear(h, 1)

    def encode(self, obs: torch.Tensor) -> torch.Tensor:
        if self.lidar_conv is None:
            return F.gelu(self.trunk(obs))
        proprio = obs[:, : self.proprio_dim]
        lidar = obs[:, self.proprio_dim :].unsqueeze(1)
        l_feat = self.lidar_conv(lidar)
        return F.gelu(self.trunk(torch.cat([proprio, l_feat], dim=-1)))

    def forward(self, obs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        feat = self.encode(obs)
        return torch.tanh(self.actor_head(feat)), self.critic_head(feat)


class HFBackboneAdapterPolicy(BaseActorCritic):
    """Adapter network bridging Hugging Face pretrained embeddings to dynamic robot controls."""

    def __init__(self, obs_dim: int, action_dim: int, hidden_dims: List[int] | None = None, adapter_dim: int = 192) -> None:
        super().__init__(obs_dim, action_dim, hidden_dims)
        self.pre_adapter = nn.Sequential(
            nn.Linear(self.obs_dim, adapter_dim),
            nn.LayerNorm(adapter_dim),
            nn.SiLU(),
        )
        self.backbone_block = nn.Sequential(
            nn.Linear(adapter_dim, adapter_dim),
            nn.SiLU(),
            nn.Linear(adapter_dim, adapter_dim),
        )
        self.post_norm = nn.LayerNorm(adapter_dim)
        self.actor_head = nn.Linear(adapter_dim, self.action_dim)
        self.critic_head = nn.Linear(adapter_dim, 1)

    def encode(self, obs: torch.Tensor) -> torch.Tensor:
        h = self.pre_adapter(obs)
        return self.post_norm(h + self.backbone_block(h))

    def forward(self, obs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        feat = self.encode(obs)
        return torch.tanh(self.actor_head(feat)), self.critic_head(feat)


class TwinQCritic(nn.Module):
    """Twin continuous action-value Q-networks used by SAC and TD3."""

    def __init__(self, obs_dim: int, action_dim: int, hidden_dims: List[int] | None = None) -> None:
        super().__init__()
        h = list(hidden_dims or [128, 128])
        self.q1 = _mlp(obs_dim + action_dim, h, 1, nn.ReLU)
        self.q2 = _mlp(obs_dim + action_dim, h, 1, nn.ReLU)

    def forward(self, obs: torch.Tensor, action: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        xa = torch.cat([obs, action], dim=-1)
        return self.q1(xa).squeeze(-1), self.q2(xa).squeeze(-1)


class _EdgeActorWrapper(nn.Module):
    """Clean single-output wrapper used during ONNX and TorchScript export."""

    def __init__(self, policy: BaseActorCritic) -> None:
        super().__init__()
        self.policy = policy

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.policy.actor_only(obs)


def infer_policy_type(policy: BaseActorCritic) -> str:
    if hasattr(policy, "backbone_type"):
        return str(getattr(policy, "backbone_type")).lower()
    if isinstance(policy, EdgeGRUPolicy):
        return "edge_gru"
    if isinstance(policy, LiDARCNNPolicy):
        return "lidar_cnn"
    if isinstance(policy, HFBackboneAdapterPolicy):
        return "hf_backbone_adapter"
    return "edge_mlp"


class _TorchScriptPolicyAdapter(BaseActorCritic):
    """Wraps a traced TorchScript actor module in the BaseActorCritic interface."""

    def __init__(self, script_mod: torch.jit.ScriptModule, obs_dim: int, action_dim: int) -> None:
        super().__init__(obs_dim, action_dim, hidden_dims=[])
        self.script_mod = script_mod

    def encode(self, obs: torch.Tensor) -> torch.Tensor:
        return obs

    def forward(self, obs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        mean = self.script_mod(obs)
        value = torch.zeros((obs.shape[0], 1), dtype=mean.dtype, device=mean.device)
        return mean, value


def build_policy(
    policy_type: str,
    obs_dim: int,
    action_dim: int,
    hidden_dims: List[int] | None = None,
    *,
    use_control_prior: bool = False,
    control_mode: str = "ctbr",
    residual_scale: float = 0.65,
    lidar_max_range_m: float = 25.0,
    lidar_fov_deg: float = 360.0,
) -> BaseActorCritic:
    pt = (policy_type or "edge_mlp").lower()
    if pt == "edge_gru":
        backbone: BaseActorCritic = EdgeGRUPolicy(obs_dim, action_dim, hidden_dims)
    elif pt == "lidar_cnn":
        backbone = LiDARCNNPolicy(obs_dim, action_dim, hidden_dims)
    elif pt == "hf_backbone_adapter":
        backbone = HFBackboneAdapterPolicy(obs_dim, action_dim, hidden_dims)
    else:
        pt = "edge_mlp"
        backbone = EdgeMLPPolicy(obs_dim, action_dim, hidden_dims)

    if use_control_prior:
        from backend.control.dynamic_controller import ControlAugmentedActorCritic

        return ControlAugmentedActorCritic(
            backbone,
            control_mode=control_mode,
            backbone_type=pt,
            residual_scale=residual_scale,
            lidar_max_range_m=lidar_max_range_m,
            lidar_fov_deg=lidar_fov_deg,
        )
    return backbone


def count_parameters(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters())


def estimate_edge_profile(
    policy: BaseActorCritic,
    device_name: str = "Jetson Orin Nano",
    precision: str = "fp16",
) -> Dict[str, Any]:
    params = count_parameters(policy)
    bytes_per_param = {"fp32": 4, "fp16": 2, "int8": 1}.get(precision.lower(), 2)
    size_kb = round((params * bytes_per_param) / 1024.0, 2)
    macs = max(1, params * 2)
    dn = (device_name or "Jetson Orin Nano").lower()
    tops = 40.0
    for key, val in _EDGE_DEVICE_SPEED.items():
        if key in dn:
            tops = val
            break
    pm = _PRECISION_MULT.get(precision.lower(), 0.55)
    # Realistic single-batch overhead + compute estimate (ms)
    compute_ms = (macs / max(1e6, tops * 1e11)) * 1000.0 * pm
    overhead_ms = 0.08 if "stm32" not in dn else 0.9
    if "hailo" in dn:
        overhead_ms = 0.12
    latency_ms = round(max(0.05, compute_ms + overhead_ms), 3)
    return {
        "param_count": params,
        "precision": precision,
        "est_size_kb": size_kb,
        "target_device": device_name,
        "est_latency_ms": latency_ms,
        "est_max_hz": round(min(2000.0, 1000.0 / latency_ms), 1),
    }


def export_edge_model(
    policy: BaseActorCritic,
    obs_dim: int,
    output_dir: Path,
    filename_prefix: str = "dronelab_edge_policy",
    precision: str = "fp32",
    target_device: str = "Jetson Orin Nano",
    obs_mean: Optional[Any] = None,
    obs_std: Optional[Any] = None,
    policy_type: Optional[str] = None,
    metrics: Optional[Dict[str, Any]] = None,
    hidden_dims: Optional[List[int]] = None,
) -> Dict[str, Any]:
    """Export trained policy to ONNX, TorchScript .pt, .safetensors, and .manifest.json."""
    output_dir.mkdir(parents=True, exist_ok=True)
    ts = int(time.time())
    safe_prefix = "".join(c for c in filename_prefix if c.isalnum() or c in ("_", "-")) or "dronelab_edge_policy"
    stem = f"{safe_prefix}_{precision}_{ts}"

    # Work on a clean CPU eval copy so MPS/CUDA device tensors never break export
    cpu_policy = copy.deepcopy(policy).to("cpu").eval()
    wrapper = _EdgeActorWrapper(cpu_policy).eval()
    dummy_obs = torch.zeros(1, int(obs_dim), dtype=torch.float32, device="cpu")

    onnx_path = output_dir / f"{stem}.onnx"
    pt_path = output_dir / f"{stem}.pt"
    safetensors_path = output_dir / f"{stem}.safetensors"
    manifest_path = output_dir / f"{stem}.manifest.json"

    exported_format = "onnx"
    filename = onnx_path.name
    out_path = onnx_path
    error_note = ""
    onnx_ok = False
    pt_ok = False

    try:
        torch.onnx.export(
            wrapper,
            dummy_obs,
            str(onnx_path),
            export_params=True,
            opset_version=17,
            do_constant_folding=True,
            input_names=["obs"],
            output_names=["action"],
            dynamic_axes={"obs": {0: "batch"}, "action": {0: "batch"}},
            dynamo=False,
        )
        if not onnx_path.exists() or onnx_path.stat().st_size == 0:
            raise RuntimeError("ONNX export produced empty file")
        onnx_ok = True
    except Exception as exc:
        error_note = f"ONNX fallback to TorchScript: {str(exc)[:180]}"
        exported_format = "torchscript"
        filename = pt_path.name
        out_path = pt_path

    try:
        traced = torch.jit.trace(wrapper, dummy_obs)
        traced.save(str(pt_path))
        if pt_path.exists() and pt_path.stat().st_size > 0:
            pt_ok = True
    except Exception as exc:
        if not onnx_ok:
            raise RuntimeError(f"Both ONNX and TorchScript export failed: {exc}") from exc
        error_note = (error_note + f"; TorchScript note: {str(exc)[:120]}").lstrip("; ")

    # Always write .safetensors with policy weights + optional obs normalization stats
    st_tensors: Dict[str, torch.Tensor] = {
        k: v.detach().cpu().contiguous() for k, v in cpu_policy.state_dict().items()
    }
    obs_mean_list: Optional[List[float]] = None
    obs_std_list: Optional[List[float]] = None
    if obs_mean is not None and obs_std is not None:
        mean_arr = np.asarray(obs_mean, dtype=np.float32).reshape(-1)
        std_arr = np.maximum(np.asarray(obs_std, dtype=np.float32).reshape(-1), 1e-6)
        st_tensors["obs_mean"] = torch.from_numpy(mean_arr.copy()).contiguous()
        st_tensors["obs_std"] = torch.from_numpy(std_arr.copy()).contiguous()
        obs_mean_list = [round(float(x), 6) for x in mean_arr.tolist()]
        obs_std_list = [round(float(x), 6) for x in std_arr.tolist()]
    safetensors_save_file(st_tensors, str(safetensors_path))

    arch = (policy_type or infer_policy_type(cpu_policy)).lower()
    h_dims = list(hidden_dims if hidden_dims is not None else getattr(cpu_policy, "hidden_dims", [128, 128]))
    has_cp = hasattr(cpu_policy, "control_prior")
    cp_mode = str(getattr(cpu_policy, "control_mode", "ctbr")) if has_cp else None
    cp_res_scale = float(getattr(cpu_policy, "residual_scale").item()) if has_cp and hasattr(cpu_policy, "residual_scale") else None
    cp_lidar_max = float(getattr(cpu_policy.control_prior, "lidar_max_range_m", 25.0)) if has_cp else None
    profile = estimate_edge_profile(cpu_policy, device_name=target_device, precision=precision)
    artifacts = {
        "onnx": str(onnx_path) if onnx_ok else None,
        "torchscript": str(pt_path) if pt_ok else None,
        "safetensors": str(safetensors_path),
        "manifest": str(manifest_path),
    }
    manifest = {
        "filename": filename,
        "format": exported_format,
        "architecture": arch,
        "policy_type": arch,
        "hidden_dims": h_dims,
        "obs_dim": int(obs_dim),
        "action_dim": int(cpu_policy.action_dim),
        "precision": precision,
        "created_at": ts,
        "use_control_prior": has_cp,
        "control_mode": cp_mode,
        "control_prior_residual_scale": cp_res_scale,
        "lidar_max_range_m": cp_lidar_max,
        "edge_profile": profile,
        "artifacts": artifacts,
        "obs_mean": obs_mean_list,
        "obs_std": obs_std_list,
        "metrics": metrics or {},
        "note": error_note,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    return {
        "ok": True,
        "filename": filename,
        "format": exported_format,
        "path": str(out_path),
        "size_bytes": int(out_path.stat().st_size),
        "download_url": f"/api/models/download/{filename}",
        "onnx": str(onnx_path) if onnx_ok else None,
        "torchscript": str(pt_path) if pt_ok else None,
        "safetensors": str(safetensors_path),
        "manifest_path": str(manifest_path),
        "artifacts": artifacts,
        "manifest": manifest,
        "edge_profile": profile,
        "error": error_note,
    }


def _has_control_prior_keys(state_dict: Dict[str, torch.Tensor]) -> bool:
    return any(k.startswith("control_prior.") or k.startswith("backbone.") for k in state_dict.keys())


def _infer_arch_from_state_dict(
    state_dict: Dict[str, torch.Tensor],
    obs_dim_hint: Optional[int] = None,
) -> Tuple[str, int, int, List[int]]:
    if _has_control_prior_keys(state_dict):
        sub = {k[len("backbone."):]: v for k, v in state_dict.items() if k.startswith("backbone.")}
        if sub:
            return _infer_arch_from_state_dict(sub, obs_dim_hint=obs_dim_hint)
    if "in_proj.weight" in state_dict and "gru.weight_ih_l0" in state_dict:
        w_in = state_dict["in_proj.weight"]
        h0, obs_d = int(w_in.shape[0]), int(w_in.shape[1])
        act_d = int(state_dict["log_std"].shape[0]) if "log_std" in state_dict else int(state_dict["actor_head.1.weight"].shape[0])
        return "edge_gru", obs_d, act_d, [h0, h0]
    if "pre_adapter.0.weight" in state_dict:
        w_in = state_dict["pre_adapter.0.weight"]
        obs_d = int(w_in.shape[1])
        act_d = int(state_dict["log_std"].shape[0]) if "log_std" in state_dict else int(state_dict["actor_head.weight"].shape[0])
        return "hf_backbone_adapter", obs_d, act_d, [int(w_in.shape[0])]
    if "trunk.0.weight" in state_dict:
        act_d = int(state_dict["log_std"].shape[0]) if "log_std" in state_dict else int(state_dict["actor_head.weight"].shape[0])
        h = int(state_dict["actor_head.weight"].shape[1])
        obs_d = int(obs_dim_hint) if obs_dim_hint is not None else 50
        return "lidar_cnn", obs_d, act_d, [h, h]
    # Default: EdgeMLPPolicy
    linear_keys = sorted(
        (int(k.split(".")[1]), k)
        for k in state_dict.keys()
        if k.startswith("actor_net.") and k.endswith(".weight")
    )
    if linear_keys:
        first_w = state_dict[linear_keys[0][1]]
        last_w = state_dict[linear_keys[-1][1]]
        obs_d = int(first_w.shape[1])
        act_d = int(last_w.shape[0])
        h_dims = [int(state_dict[k].shape[0]) for _, k in linear_keys[:-1]]
        return "edge_mlp", obs_d, act_d, h_dims or [128, 128]
    raise ValueError("Unable to infer policy architecture from state_dict keys")


def _extract_obs_rms(
    manifest: Dict[str, Any],
    tensor_dict: Optional[Dict[str, Any]] = None,
) -> Optional[Dict[str, np.ndarray]]:
    if tensor_dict is not None and "obs_mean" in tensor_dict and "obs_std" in tensor_dict:
        m = tensor_dict["obs_mean"]
        s = tensor_dict["obs_std"]
        mean_arr = m.detach().cpu().numpy() if isinstance(m, torch.Tensor) else np.asarray(m)
        std_arr = s.detach().cpu().numpy() if isinstance(s, torch.Tensor) else np.asarray(s)
        return {
            "mean": mean_arr.astype(np.float32).reshape(-1),
            "std": np.maximum(std_arr.astype(np.float32).reshape(-1), 1e-6),
        }
    if manifest.get("obs_mean") is not None and manifest.get("obs_std") is not None:
        return {
            "mean": np.asarray(manifest["obs_mean"], dtype=np.float32).reshape(-1),
            "std": np.maximum(np.asarray(manifest["obs_std"], dtype=np.float32).reshape(-1), 1e-6),
        }
    return None


def _resolve_manifest_path(p: Path) -> Optional[Path]:
    if p.name.endswith(".manifest.json"):
        return p if p.exists() else None
    candidates = [
        p.with_suffix(".manifest.json"),
        p.parent / f"{p.stem}.manifest.json",
    ]
    for cand in candidates:
        if cand.exists() and cand.is_file():
            return cand
    return None


def load_edge_policy(
    artifact_path: Union[str, Path],
) -> Tuple[BaseActorCritic, Optional[Dict[str, np.ndarray]], Dict[str, Any]]:
    """Load a trained/exported policy (.safetensors, .pt, .manifest.json, or .onnx)."""
    p = Path(artifact_path).expanduser().resolve()
    if not p.exists():
        raise FileNotFoundError(f"Policy artifact not found: {p}")

    manifest_path = _resolve_manifest_path(p)
    manifest: Dict[str, Any] = {}
    if manifest_path is not None:
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except Exception:
            manifest = {}

    # Resolve target weights file when given .manifest.json or .onnx
    target_path = p
    if p.name.endswith(".manifest.json") or p.suffix.lower() == ".onnx":
        arts = manifest.get("artifacts", {}) if isinstance(manifest.get("artifacts"), dict) else {}
        st_cand = Path(arts["safetensors"]) if arts.get("safetensors") else p.with_suffix(".safetensors")
        if p.name.endswith(".manifest.json") and not arts.get("safetensors"):
            stem_base = p.name[: -len(".manifest.json")]
            st_cand = p.parent / f"{stem_base}.safetensors"
        pt_cand = Path(arts["torchscript"]) if arts.get("torchscript") else p.with_suffix(".pt")
        if p.name.endswith(".manifest.json") and not arts.get("torchscript"):
            stem_base = p.name[: -len(".manifest.json")]
            pt_cand = p.parent / f"{stem_base}.pt"
        if st_cand.exists():
            target_path = st_cand
        elif pt_cand.exists():
            target_path = pt_cand
        else:
            raise FileNotFoundError(
                f"No loadable .safetensors or .pt weights found alongside {p}"
            )

    suffix = target_path.suffix.lower()
    if suffix == ".safetensors":
        raw_tensors = safetensors_load_file(str(target_path), device="cpu")
        obs_rms = _extract_obs_rms(manifest, raw_tensors)
        state_dict = {k: v for k, v in raw_tensors.items() if k not in ("obs_mean", "obs_std")}
        obs_hint = int(manifest["obs_dim"]) if manifest.get("obs_dim") else (
            int(obs_rms["mean"].shape[0]) if obs_rms is not None else None
        )
        inferred_type, inferred_obs, inferred_act, inferred_hidden = _infer_arch_from_state_dict(
            state_dict, obs_dim_hint=obs_hint
        )
        policy_type = str(manifest.get("policy_type") or manifest.get("architecture") or inferred_type)
        obs_dim = int(manifest.get("obs_dim") or inferred_obs)
        action_dim = int(manifest.get("action_dim") or inferred_act)
        hidden_dims = list(manifest.get("hidden_dims") or inferred_hidden)
        use_cp = bool(manifest.get("use_control_prior") or _has_control_prior_keys(state_dict))
        cp_mode = str(manifest.get("control_mode") or "ctbr")
        cp_res = float(manifest.get("control_prior_residual_scale") or 0.65)
        cp_lidar_max = float(manifest.get("lidar_max_range_m") or 25.0)
        policy = build_policy(
            policy_type,
            obs_dim,
            action_dim,
            hidden_dims=hidden_dims,
            use_control_prior=use_cp,
            control_mode=cp_mode,
            residual_scale=cp_res,
            lidar_max_range_m=cp_lidar_max,
        )
        policy.load_state_dict(state_dict, strict=True)
        if use_cp and obs_rms is not None and hasattr(policy, "set_obs_normalization") and "control_prior.obs_mean" not in state_dict:
            policy.set_obs_normalization(obs_rms["mean"], obs_rms["std"])
        policy.eval()
        return policy, obs_rms, manifest

    if suffix == ".pt":
        # Prefer companion .safetensors if loading a TorchScript export without full critic/log_std
        loaded_obj = None
        is_script_module = False
        try:
            loaded_obj = torch.load(str(target_path), map_location="cpu", weights_only=False)
            if isinstance(loaded_obj, torch.jit.ScriptModule):
                is_script_module = True
        except Exception:
            loaded_obj = torch.jit.load(str(target_path), map_location="cpu")
            is_script_module = True

        if not is_script_module and isinstance(loaded_obj, dict) and "policy_state_dict" in loaded_obj:
            state_dict = loaded_obj["policy_state_dict"]
            obs_rms_raw = loaded_obj.get("obs_rms")
            obs_rms: Optional[Dict[str, np.ndarray]] = None
            if isinstance(obs_rms_raw, dict) and "mean" in obs_rms_raw:
                mean_arr = np.asarray(obs_rms_raw["mean"], dtype=np.float32).reshape(-1)
                if "std" in obs_rms_raw:
                    std_arr = np.asarray(obs_rms_raw["std"], dtype=np.float32).reshape(-1)
                elif "var" in obs_rms_raw:
                    std_arr = np.sqrt(np.maximum(np.asarray(obs_rms_raw["var"], dtype=np.float32).reshape(-1), 1e-6))
                else:
                    std_arr = np.ones_like(mean_arr)
                obs_rms = {"mean": mean_arr, "std": np.maximum(std_arr, 1e-6)}
            else:
                obs_rms = _extract_obs_rms(manifest, None)

            cfg_dict = loaded_obj.get("config", {}) if isinstance(loaded_obj.get("config"), dict) else {}
            obs_hint = int(loaded_obj.get("obs_dim") or manifest.get("obs_dim") or 50)
            inferred_type, inferred_obs, inferred_act, inferred_hidden = _infer_arch_from_state_dict(
                state_dict, obs_dim_hint=obs_hint
            )
            policy_type = str(
                loaded_obj.get("policy_type")
                or cfg_dict.get("policy_type")
                or manifest.get("policy_type")
                or inferred_type
            )
            obs_dim = int(loaded_obj.get("obs_dim") or manifest.get("obs_dim") or inferred_obs)
            action_dim = int(loaded_obj.get("action_dim") or manifest.get("action_dim") or inferred_act)
            hidden_dims = list(
                loaded_obj.get("hidden_dims")
                or cfg_dict.get("hidden_dims")
                or manifest.get("hidden_dims")
                or inferred_hidden
            )
            use_cp = bool(
                loaded_obj.get("use_control_prior")
                or manifest.get("use_control_prior")
                or _has_control_prior_keys(state_dict)
            )
            cp_mode = str(loaded_obj.get("control_mode") or manifest.get("control_mode") or "ctbr")
            cp_res = float(
                loaded_obj.get("control_prior_residual_scale")
                or manifest.get("control_prior_residual_scale")
                or cfg_dict.get("control_prior_residual_scale")
                or 0.65
            )
            cp_lidar_max = float(manifest.get("lidar_max_range_m") or 25.0)
            policy = build_policy(
                policy_type,
                obs_dim,
                action_dim,
                hidden_dims=hidden_dims,
                use_control_prior=use_cp,
                control_mode=cp_mode,
                residual_scale=cp_res,
                lidar_max_range_m=cp_lidar_max,
            )
            policy.load_state_dict(state_dict, strict=True)
            if use_cp and obs_rms is not None and hasattr(policy, "set_obs_normalization") and "control_prior.obs_mean" not in state_dict:
                policy.set_obs_normalization(obs_rms["mean"], obs_rms["std"])
            policy.eval()
            merged_manifest = dict(manifest)
            merged_manifest.setdefault("policy_type", policy_type)
            merged_manifest.setdefault("obs_dim", obs_dim)
            merged_manifest.setdefault("action_dim", action_dim)
            merged_manifest.setdefault("hidden_dims", hidden_dims)
            merged_manifest.setdefault("use_control_prior", use_cp)
            merged_manifest.setdefault("control_mode", cp_mode)
            return policy, obs_rms, merged_manifest

        # TorchScript archive: check if sibling .safetensors exists for full BaseActorCritic fidelity
        sibling_st = target_path.with_suffix(".safetensors")
        if sibling_st.exists():
            return load_edge_policy(sibling_st)

        if not is_script_module:
            loaded_obj = torch.jit.load(str(target_path), map_location="cpu")
        loaded_obj.eval()
        obs_dim = int(manifest.get("obs_dim") or 50)
        action_dim = int(manifest.get("action_dim") or 4)
        obs_rms = _extract_obs_rms(manifest, None)
        adapter = _TorchScriptPolicyAdapter(loaded_obj, obs_dim=obs_dim, action_dim=action_dim)
        adapter.eval()
        return adapter, obs_rms, manifest

    raise ValueError(f"Unsupported policy artifact format: {target_path.suffix}")
