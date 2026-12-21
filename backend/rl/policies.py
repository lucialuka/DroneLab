"""Edge-deployable PyTorch RL policy architectures, profiling, and ONNX/TorchScript export."""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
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
        log_prob = dist.log_prob(raw_action).sum(dim=-1)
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


def build_policy(
    policy_type: str,
    obs_dim: int,
    action_dim: int,
    hidden_dims: List[int] | None = None,
) -> BaseActorCritic:
    pt = (policy_type or "edge_mlp").lower()
    if pt == "edge_gru":
        return EdgeGRUPolicy(obs_dim, action_dim, hidden_dims)
    if pt == "lidar_cnn":
        return LiDARCNNPolicy(obs_dim, action_dim, hidden_dims)
    if pt == "hf_backbone_adapter":
        return HFBackboneAdapterPolicy(obs_dim, action_dim, hidden_dims)
    return EdgeMLPPolicy(obs_dim, action_dim, hidden_dims)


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
) -> Dict[str, Any]:
    """Export trained policy actor to ONNX (dynamo=False) with TorchScript .pt fallback."""
    output_dir.mkdir(parents=True, exist_ok=True)
    ts = int(time.time())
    safe_prefix = "".join(c for c in filename_prefix if c.isalnum() or c in ("_", "-")) or "dronelab_edge_policy"

    # Work on a clean CPU eval copy so MPS/CUDA device tensors never break export
    import copy

    cpu_policy = copy.deepcopy(policy).to("cpu").eval()
    wrapper = _EdgeActorWrapper(cpu_policy).eval()
    dummy_obs = torch.zeros(1, int(obs_dim), dtype=torch.float32, device="cpu")

    exported_format = "onnx"
    filename = f"{safe_prefix}_{precision}_{ts}.onnx"
    out_path = output_dir / filename
    error_note = ""

    try:
        torch.onnx.export(
            wrapper,
            dummy_obs,
            str(out_path),
            export_params=True,
            opset_version=17,
            do_constant_folding=True,
            input_names=["obs"],
            output_names=["action"],
            dynamic_axes={"obs": {0: "batch"}, "action": {0: "batch"}},
            dynamo=False,
        )
        if not out_path.exists() or out_path.stat().st_size == 0:
            raise RuntimeError("ONNX export produced empty file")
    except Exception as exc:
        error_note = f"ONNX fallback to TorchScript: {str(exc)[:180]}"
        exported_format = "torchscript"
        filename = f"{safe_prefix}_{precision}_{ts}.pt"
        out_path = output_dir / filename
        traced = torch.jit.trace(wrapper, dummy_obs)
        traced.save(str(out_path))

    profile = estimate_edge_profile(cpu_policy, device_name=target_device, precision=precision)
    manifest_name = f"{safe_prefix}_{precision}_{ts}.manifest.json"
    manifest_path = output_dir / manifest_name
    manifest = {
        "filename": filename,
        "format": exported_format,
        "obs_dim": int(obs_dim),
        "action_dim": int(cpu_policy.action_dim),
        "precision": precision,
        "created_at": ts,
        "edge_profile": profile,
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
        "manifest": manifest,
        "edge_profile": profile,
        "error": error_note,
    }
