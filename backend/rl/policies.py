"""Edge-deployable PyTorch RL policy architectures, profiling, and ONNX/TorchScript export."""

from __future__ import annotations

import copy
import inspect
import json
import math
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file as safetensors_load_file
from safetensors.torch import save_file as safetensors_save_file
from torch.distributions import Normal

from backend.rl.deployment import write_deployment_bundle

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


class _PureCausalTransformerBlock(nn.Module):
    """Pure-tensor causal multi-head attention + FFN block (TorchScript & ONNX opset 17 safe)."""

    def __init__(self, d_model: int, num_heads: int = 4, max_seq_len: int = 64) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.num_heads = int(num_heads)
        self.head_dim = self.d_model // self.num_heads
        self.scale = 1.0 / math.sqrt(float(max(1, self.head_dim)))

        self.ln1 = nn.LayerNorm(self.d_model)
        self.dt_q_proj = nn.Linear(self.d_model, self.d_model)
        self.dt_k_proj = nn.Linear(self.d_model, self.d_model)
        self.dt_v_proj = nn.Linear(self.d_model, self.d_model)
        self.dt_out_proj = nn.Linear(self.d_model, self.d_model)

        self.ln2 = nn.LayerNorm(self.d_model)
        self.ffn = nn.Sequential(
            nn.Linear(self.d_model, self.d_model * 2),
            nn.GELU(),
            nn.Linear(self.d_model * 2, self.d_model),
        )
        # Additive causal mask (-1e4 above diagonal avoids fp16 overflow while zeroing softmax weights)
        mask = torch.triu(torch.full((max_seq_len, max_seq_len), -1e4, dtype=torch.float32), diagonal=1)
        self.register_buffer("causal_mask", mask, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, d_model = x.shape
        x_norm = self.ln1(x)
        q = self.dt_q_proj(x_norm).view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.dt_k_proj(x_norm).view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.dt_v_proj(x_norm).view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        if seq_len <= self.causal_mask.shape[0]:
            mask = self.causal_mask[:seq_len, :seq_len].to(dtype=scores.dtype)
        else:
            mask = torch.triu(
                torch.full((seq_len, seq_len), -1e4, dtype=scores.dtype, device=scores.device),
                diagonal=1,
            )
        scores = scores + mask.unsqueeze(0).unsqueeze(0)
        attn = F.softmax(scores, dim=-1)
        ctx = torch.matmul(attn, v).transpose(1, 2).contiguous().view(bsz, seq_len, d_model)
        x = x + self.dt_out_proj(ctx)
        x = x + self.ffn(self.ln2(x))
        return x


class DecisionTransformerPolicy(BaseActorCritic):
    """Pure-tensor causal Decision Transformer actor-critic for closed-loop flight control."""

    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        hidden_dims: List[int] | None = None,
        num_layers: int = 2,
        max_seq_len: int = 64,
    ) -> None:
        super().__init__(obs_dim, action_dim, hidden_dims)
        raw_d = int(self.hidden_dims[0]) if self.hidden_dims else 128
        # Ensure d_model is cleanly divisible by num_heads
        if raw_d % 4 == 0 and raw_d >= 16:
            num_heads = 4
            d_model = raw_d
        elif raw_d % 2 == 0 and raw_d >= 8:
            num_heads = 2
            d_model = raw_d
        else:
            num_heads = 1
            d_model = max(8, raw_d)

        self.d_model = d_model
        self.num_heads = num_heads
        self.max_seq_len = max(8, int(max_seq_len))

        self.in_proj = nn.Linear(self.obs_dim, d_model)

        # Semantic token projections for 2D (B, obs_dim) observation tokenization
        self._goal_vel_end = min(6, self.obs_dim)
        self._att_wind_start = 6 if self.obs_dim > 6 else 0
        self._att_wind_end = min(18, self.obs_dim) if self.obs_dim > 6 else self.obs_dim
        self._lidar_start = 18 if self.obs_dim > 18 else 0
        self._lidar_end = self.obs_dim

        self.dt_token_proj = nn.ModuleDict(
            {
                "goal_vel": nn.Linear(self._goal_vel_end, d_model),
                "attitude_wind": nn.Linear(self._att_wind_end - self._att_wind_start, d_model),
                "lidar_summary": nn.Linear(self._lidar_end - self._lidar_start, d_model),
            }
        )
        self.dt_task_token = nn.Parameter(torch.zeros(1, 1, d_model))
        self.dt_pos_emb = nn.Parameter(torch.randn(1, self.max_seq_len, d_model) * 0.02)
        self.dt_blocks = nn.ModuleList(
            [_PureCausalTransformerBlock(d_model, num_heads=num_heads, max_seq_len=self.max_seq_len) for _ in range(num_layers)]
        )
        self.dt_out_norm = nn.LayerNorm(d_model)
        self.actor_head = nn.Linear(d_model, self.action_dim)
        self.critic_head = nn.Linear(d_model, 1)

    def encode(self, obs: torch.Tensor) -> torch.Tensor:
        if obs.dim() == 2:
            base = F.silu(self.in_proj(obs))
            tok_goal = F.silu(self.dt_token_proj["goal_vel"](obs[:, : self._goal_vel_end]))
            tok_att = F.silu(self.dt_token_proj["attitude_wind"](obs[:, self._att_wind_start : self._att_wind_end]))
            tok_lidar = F.silu(self.dt_token_proj["lidar_summary"](obs[:, self._lidar_start : self._lidar_end]))
            tok_query = base + self.dt_task_token.squeeze(1)
            tokens = torch.stack([tok_goal, tok_att, tok_lidar, tok_query], dim=1) + self.dt_pos_emb[:, :4, :]
            for blk in self.dt_blocks:
                tokens = blk(tokens)
            return self.dt_out_norm(tokens[:, -1, :] + base)

        # 3D sequence (B, T, obs_dim): attend causally across timesteps 1..T
        seq_len = int(obs.shape[1])
        h = F.silu(self.in_proj(obs)) + self.dt_task_token
        if seq_len <= self.max_seq_len:
            tokens = h + self.dt_pos_emb[:, :seq_len, :]
        else:
            pos_idx = torch.arange(seq_len, device=obs.device) % self.max_seq_len
            tokens = h + self.dt_pos_emb[:, pos_idx, :]
        for blk in self.dt_blocks:
            tokens = blk(tokens)
        return self.dt_out_norm(tokens[:, -1, :] + h[:, -1, :])

    def forward(self, obs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        feat = self.encode(obs)
        return torch.tanh(self.actor_head(feat)), self.critic_head(feat)


class _DilatedCausalTCNBlock(nn.Module):
    """Causal dilated Conv1d residual block (TorchScript & ONNX opset 17 safe)."""

    def __init__(self, channels: int, kernel_size: int = 3, dilation: int = 1) -> None:
        super().__init__()
        self.pad = (int(kernel_size) - 1) * int(dilation)
        self.conv1 = nn.Conv1d(channels, channels, kernel_size=kernel_size, dilation=dilation, padding=0)
        self.norm1 = nn.GroupNorm(1, channels)
        self.conv2 = nn.Conv1d(channels, channels, kernel_size=kernel_size, dilation=dilation, padding=0)
        self.norm2 = nn.GroupNorm(1, channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.pad(x, (self.pad, 0))
        h = F.silu(self.norm1(self.conv1(h)))
        h = F.pad(h, (self.pad, 0))
        h = F.silu(self.norm2(self.conv2(h)))
        return x + h


class TemporalDecisionPolicy(BaseActorCritic):
    """Multi-scale dilated Conv1d residual + GLU gated decision network."""

    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        hidden_dims: List[int] | None = None,
        dilations: Tuple[int, ...] = (1, 2, 4),
    ) -> None:
        super().__init__(obs_dim, action_dim, hidden_dims)
        h = max(16, int(self.hidden_dims[0]) if self.hidden_dims else 128)
        self.hidden_channels = h
        self.num_tokens = 8

        self.in_proj = nn.Linear(self.obs_dim, h)
        self.tcn_stem = nn.Linear(h, h * self.num_tokens)
        self.tcn_blocks = nn.ModuleList(
            [_DilatedCausalTCNBlock(h, kernel_size=3, dilation=int(d)) for d in dilations]
        )
        self.glu_proj = nn.Linear(h * 2, h * 2)
        self.out_norm = nn.LayerNorm(h)
        self.actor_head = nn.Linear(h, self.action_dim)
        self.critic_head = nn.Linear(h, 1)

    def encode(self, obs: torch.Tensor) -> torch.Tensor:
        if obs.dim() == 2:
            base = F.silu(self.in_proj(obs))
            seq = F.silu(self.tcn_stem(base)).view(obs.shape[0], self.num_tokens, self.hidden_channels).transpose(1, 2)
        else:
            proj = F.silu(self.in_proj(obs))
            base = proj[:, -1, :]
            seq = proj.transpose(1, 2)

        for blk in self.tcn_blocks:
            seq = blk(seq)
        seq_last = seq[:, :, -1]
        glu_in = self.glu_proj(torch.cat([base, seq_last], dim=-1))
        val, gate = glu_in.chunk(2, dim=-1)
        return self.out_norm(val * torch.sigmoid(gate))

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
    if isinstance(policy, DecisionTransformerPolicy):
        return "decision_transformer"
    if isinstance(policy, TemporalDecisionPolicy):
        return "tcn_decision"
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
    control_config: Optional[Any] = None,
) -> BaseActorCritic:
    pt = (policy_type or "edge_mlp").lower()
    if pt == "edge_gru":
        backbone: BaseActorCritic = EdgeGRUPolicy(obs_dim, action_dim, hidden_dims)
    elif pt == "lidar_cnn":
        backbone = LiDARCNNPolicy(obs_dim, action_dim, hidden_dims)
    elif pt == "hf_backbone_adapter":
        backbone = HFBackboneAdapterPolicy(obs_dim, action_dim, hidden_dims)
    elif pt == "decision_transformer":
        backbone = DecisionTransformerPolicy(obs_dim, action_dim, hidden_dims)
    elif pt == "tcn_decision":
        backbone = TemporalDecisionPolicy(obs_dim, action_dim, hidden_dims)
    else:
        pt = "edge_mlp"
        backbone = EdgeMLPPolicy(obs_dim, action_dim, hidden_dims)

    if use_control_prior:
        from backend.control.dynamic_controller import ControlAugmentedActorCritic

        wrapped = ControlAugmentedActorCritic(
            backbone,
            control_mode=control_mode,
            backbone_type=pt,
            residual_scale=residual_scale,
            config=control_config,
            lidar_max_range_m=lidar_max_range_m,
            lidar_fov_deg=lidar_fov_deg,
        )
        wrapped.lidar_fov_deg = float(lidar_fov_deg)
        return wrapped
    backbone.lidar_fov_deg = float(lidar_fov_deg)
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


def _extract_control_config_dict(
    policy: BaseActorCritic,
    control_config: Optional[Any] = None,
) -> Optional[Dict[str, Any]]:
    if hasattr(policy, "to_control_config"):
        try:
            cfg_obj = policy.to_control_config()
            if hasattr(cfg_obj, "to_dict"):
                return cfg_obj.to_dict()
        except Exception:
            pass
    if control_config is not None:
        if hasattr(control_config, "to_dict"):
            return control_config.to_dict()
        if isinstance(control_config, dict):
            return dict(control_config)
    if hasattr(policy, "control_prior") and hasattr(policy.control_prior, "cfg"):
        cfg_obj = policy.control_prior.cfg
        if hasattr(cfg_obj, "to_dict"):
            out = dict(cfg_obj.to_dict())
            if hasattr(policy, "residual_scale"):
                try:
                    out["residual_scale"] = float(getattr(policy, "residual_scale").item())
                except Exception:
                    pass
            return out
    return None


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
    control_config: Optional[Any] = None,
    lidar_fov_deg: Optional[float] = None,
    deployment: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Export trained policy to ONNX, TorchScript .pt, .safetensors, and .manifest.json."""
    output_dir.mkdir(parents=True, exist_ok=True)
    ts = int(time.time())
    safe_prefix = "".join(c for c in filename_prefix if c.isalnum() or c in ("_", "-")) or "dronelab_edge_policy"
    # All current exporters write FP32 weights. Keep the request for diagnostics.
    stem = f"{safe_prefix}_fp32_{ts}_{uuid.uuid4().hex[:8]}"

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
        # Intel's bundled PyTorch uses the legacy exporter and predates this keyword.
        exporter_options = {"dynamo": False} if "dynamo" in inspect.signature(torch.onnx.export).parameters else {}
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
            **exporter_options,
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
        obs_mean_list = mean_arr.tolist()
        obs_std_list = std_arr.tolist()
    safetensors_save_file(st_tensors, str(safetensors_path))

    arch = (policy_type or infer_policy_type(cpu_policy)).lower()
    h_dims = list(hidden_dims if hidden_dims is not None else getattr(cpu_policy, "hidden_dims", [128, 128]))
    has_cp = hasattr(cpu_policy, "control_prior")
    cp_mode = str(getattr(cpu_policy, "control_mode", "ctbr")) if has_cp else None
    cp_res_scale = float(getattr(cpu_policy, "residual_scale").item()) if has_cp and hasattr(cpu_policy, "residual_scale") else None
    cp_lidar_max = float(getattr(cpu_policy.control_prior, "lidar_max_range_m", 25.0)) if has_cp else None
    cp_lidar_fov = (
        float(lidar_fov_deg)
        if lidar_fov_deg is not None
        else float(
            getattr(cpu_policy, "lidar_fov_deg", None)
            or (getattr(cpu_policy.control_prior, "lidar_fov_deg", None) if has_cp else None)
            or 360.0
        )
    )
    ctrl_cfg_dict = _extract_control_config_dict(cpu_policy, control_config=control_config)
    profile = estimate_edge_profile(cpu_policy, device_name=target_device, precision="fp32")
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
        "precision": "fp32",
        "requested_precision": precision,
        "created_at": ts,
        "use_control_prior": has_cp,
        "control_mode": cp_mode,
        "control_prior_residual_scale": cp_res_scale,
        "control_config": ctrl_cfg_dict,
        "lidar_max_range_m": cp_lidar_max,
        "lidar_fov_deg": cp_lidar_fov,
        "edge_profile": profile,
        "artifacts": artifacts,
        "obs_mean": obs_mean_list,
        "obs_std": obs_std_list,
        "metrics": metrics or {},
        "note": error_note,
    }
    deployment_path = None
    deployment_issue = "This checkpoint has no recorded training target."
    if deployment is not None:
        deployment_issue = deployment.get("blocking_issue")
        if not deployment_issue and not onnx_ok:
            deployment_issue = "This policy could not be exported to ONNX."
        if not deployment_issue:
            import onnx
            onnx.checker.check_model(str(onnx_path))
            observation = np.zeros(obs_dim, dtype=np.float32)
            observation[15] = 0.9  # State of charge
            for i, field in enumerate(deployment["observations"]):
                if field["name"].startswith("range_"):
                    observation[i] = 1.0
            policy_input = observation
            normalization = None
            if obs_mean_list is not None and obs_std_list is not None:
                policy_input = np.clip((observation - mean_arr) / std_arr, -10.0, 10.0)
                normalization = {"mean": obs_mean_list, "std": obs_std_list, "clip": 10.0}
            with torch.no_grad():
                action = wrapper(torch.from_numpy(policy_input[np.newaxis, :]))[0].tolist()
            runtime_profile = {
                **deployment, "normalization": normalization, "control_config": ctrl_cfg_dict,
            }
            deployment_path = write_deployment_bundle(
                onnx_path, runtime_profile, {"observation": observation.tolist(), "action": action},
            )
        manifest["deployment"] = deployment
        manifest["deployment_trained"] = True
    manifest["deployment_issue"] = deployment_issue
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
        "bundle_filename": deployment_path.name if deployment_path is not None else None,
        "deployment_issue": deployment_issue,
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
    if "in_proj.weight" in state_dict and (
        any(k.startswith("dt_blocks.") or k.startswith("dt_token_proj.") or "dt_q_proj" in k for k in state_dict.keys())
    ):
        w_in = state_dict["in_proj.weight"]
        d_model, obs_d = int(w_in.shape[0]), int(w_in.shape[1])
        act_d = (
            int(state_dict["log_std"].shape[0])
            if "log_std" in state_dict
            else int(state_dict["actor_head.weight"].shape[0])
        )
        return "decision_transformer", obs_d, act_d, [d_model, d_model]
    if "in_proj.weight" in state_dict and (
        any(k.startswith("tcn_blocks.") or k.startswith("tcn_stem.") for k in state_dict.keys())
    ):
        w_in = state_dict["in_proj.weight"]
        h0, obs_d = int(w_in.shape[0]), int(w_in.shape[1])
        act_d = (
            int(state_dict["log_std"].shape[0])
            if "log_std" in state_dict
            else int(state_dict["actor_head.weight"].shape[0])
        )
        return "tcn_decision", obs_d, act_d, [h0, h0]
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
    if "trunk.0.weight" in state_dict and "actor.weight" in state_dict and "actor_head.weight" not in state_dict:
        trunk_keys = sorted(
            (int(k.split(".")[1]), k)
            for k in state_dict.keys()
            if k.startswith("trunk.") and k.endswith(".weight")
        )
        obs_d = int(state_dict[trunk_keys[0][1]].shape[1])
        act_d = int(state_dict["log_std"].shape[0]) if "log_std" in state_dict else int(state_dict["actor.weight"].shape[0])
        h_dims = [int(state_dict[k].shape[0]) for _, k in trunk_keys]
        return "edge_mlp", obs_d, act_d, h_dims or [128, 128]
    if "trunk.0.weight" in state_dict:
        act_d = int(state_dict["log_std"].shape[0]) if "log_std" in state_dict else int(state_dict["actor_head.weight"].shape[0])
        h = int(state_dict["actor_head.weight"].shape[1])
        obs_d = int(obs_dim_hint) if obs_dim_hint is not None else 50
        trunk_keys = sorted(
            (int(k.split(".")[1]), k)
            for k in state_dict.keys()
            if k.startswith("trunk.") and k.endswith(".weight")
        )
        h_dims = [int(state_dict[k].shape[0]) for _, k in trunk_keys] if trunk_keys else [h, h]
        return "lidar_cnn", obs_d, act_d, h_dims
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


def _infer_obs_dim_from_state_dict(
    state_dict: Dict[str, torch.Tensor],
    obs_dim_hint: Optional[int] = None,
) -> int:
    _, obs_d, _, _ = _infer_arch_from_state_dict(state_dict, obs_dim_hint=obs_dim_hint)
    return int(obs_d)


def _restore_control_config(raw_cfg: Any) -> Optional[Any]:
    if not isinstance(raw_cfg, dict) or not raw_cfg:
        return None
    from backend.control.dynamic_controller import ControlEngineeringConfig

    return ControlEngineeringConfig.from_dict(raw_cfg)


def _upgrade_legacy_shared_trunk_state_dict(state_dict: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    """Convert legacy shared-trunk EdgeMLP checkpoints (trunk/actor/critic) to actor_net/critic_net."""
    if not (
        "trunk.0.weight" in state_dict
        and "actor.weight" in state_dict
        and "actor_head.weight" not in state_dict
        and "actor_net.0.weight" not in state_dict
    ):
        return state_dict
    trunk_indices = [
        int(k.split(".")[1])
        for k in state_dict.keys()
        if k.startswith("trunk.") and k.endswith(".weight")
    ]
    final_idx = (max(trunk_indices) + 2) if trunk_indices else 0
    upgraded: Dict[str, torch.Tensor] = {}
    for k, v in state_dict.items():
        if k.startswith("trunk."):
            rest = k[len("trunk."):]
            upgraded[f"actor_net.{rest}"] = v
            upgraded[f"critic_net.{rest}"] = v
        elif k.startswith("actor."):
            param = k[len("actor."):]
            upgraded[f"actor_net.{final_idx}.{param}"] = v
        elif k.startswith("critic."):
            param = k[len("critic."):]
            upgraded[f"critic_net.{final_idx}.{param}"] = v
        else:
            upgraded[k] = v
    return upgraded


def _load_state_dict_with_legacy_control_prior_backfill(
    policy: BaseActorCritic,
    state_dict: Dict[str, torch.Tensor],
    *,
    use_control_prior: bool,
) -> None:
    """Load state_dict strictly, backfilling ONLY newly added missing control_prior.* keys for legacy artifacts."""
    state_dict = _upgrade_legacy_shared_trunk_state_dict(state_dict)
    if not use_control_prior:
        policy.load_state_dict(state_dict, strict=True)
        return

    expected = policy.state_dict()
    missing = [k for k in expected.keys() if k not in state_dict]
    unexpected = [k for k in state_dict.keys() if k not in expected]
    if missing and not unexpected and all(k.startswith("control_prior.") for k in missing):
        patched = dict(state_dict)
        for k in missing:
            patched[k] = expected[k].detach().clone()
        policy.load_state_dict(patched, strict=True)
        return

    policy.load_state_dict(state_dict, strict=True)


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
        hidden_dims = list(inferred_hidden) if inferred_hidden else list(manifest.get("hidden_dims") or [])
        use_cp = bool(manifest.get("use_control_prior") or _has_control_prior_keys(state_dict))
        cp_mode = str(manifest.get("control_mode") or "ctbr")
        cp_res = float(manifest.get("control_prior_residual_scale") or 0.65)
        cp_lidar_max = float(manifest.get("lidar_max_range_m") or 25.0)
        cp_lidar_fov = float(manifest.get("lidar_fov_deg") or 360.0)
        ctrl_cfg = _restore_control_config(manifest.get("control_config"))
        policy = build_policy(
            policy_type,
            obs_dim,
            action_dim,
            hidden_dims=hidden_dims,
            use_control_prior=use_cp,
            control_mode=cp_mode,
            residual_scale=cp_res,
            lidar_max_range_m=cp_lidar_max,
            lidar_fov_deg=cp_lidar_fov,
            control_config=ctrl_cfg,
        )
        _load_state_dict_with_legacy_control_prior_backfill(policy, state_dict, use_control_prior=use_cp)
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

        if not is_script_module and isinstance(loaded_obj, dict) and (
            "policy_state_dict" in loaded_obj or "state_dict" in loaded_obj
        ):
            state_dict = (
                loaded_obj["policy_state_dict"]
                if "policy_state_dict" in loaded_obj
                else loaded_obj["state_dict"]
            )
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
            meta_hidden = list(
                loaded_obj.get("hidden_dims")
                or cfg_dict.get("hidden_dims")
                or manifest.get("hidden_dims")
                or []
            )
            hidden_dims = list(inferred_hidden) if inferred_hidden else meta_hidden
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
            cp_lidar_max = float(loaded_obj.get("lidar_max_range_m") or manifest.get("lidar_max_range_m") or 25.0)
            cp_lidar_fov = float(loaded_obj.get("lidar_fov_deg") or manifest.get("lidar_fov_deg") or 360.0)
            ctrl_cfg = _restore_control_config(
                loaded_obj.get("control_config")
                or manifest.get("control_config")
                or cfg_dict.get("control_config")
            )
            policy = build_policy(
                policy_type,
                obs_dim,
                action_dim,
                hidden_dims=hidden_dims,
                use_control_prior=use_cp,
                control_mode=cp_mode,
                residual_scale=cp_res,
                lidar_max_range_m=cp_lidar_max,
                lidar_fov_deg=cp_lidar_fov,
                control_config=ctrl_cfg,
            )
            _load_state_dict_with_legacy_control_prior_backfill(policy, state_dict, use_control_prior=use_cp)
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
            if "deployment" in loaded_obj:
                merged_manifest.setdefault("deployment", loaded_obj["deployment"])
                merged_manifest.setdefault("deployment_trained", loaded_obj.get("deployment_trained", False))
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
