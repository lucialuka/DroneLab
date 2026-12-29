"""Headless, unthrottled, parallel PPO RL trainer & deterministic policy evaluator."""

from __future__ import annotations

import math
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from backend.config import MODELS_DIR
from backend.control.adaptive_control import (
    clamp_control_config,
    derive_context_control_config,
)
from backend.control.dynamic_controller import (
    ControlEngineeringConfig,
    is_aerial_control_robot,
)
from backend.physics.constants import FIXED_CONTROL_DT
from backend.rl.deployment import policy_deployment
from backend.physics.engine import PhysicsEngine
from backend.rl.compute_budget import (
    ComputeBudgetEnforcer,
    UnrealisticHardwareConfigError,
    validate_hardware_model_realism,
)
from backend.rl.external_data import ExternalDatasetManager, UserSchemaCoTrainer
from backend.rl.marine_training import marine_episode_conditions, marine_reward_default
from backend.rl.ssh_runner import get_ssh_runner
from backend.rl.policies import (
    BaseActorCritic,
    EdgeGRUPolicy,
    EdgeMLPPolicy,
    HFBackboneAdapterPolicy,
    LiDARCNNPolicy,
    build_policy,
    export_edge_model,
    load_edge_policy,
    select_device,
)
from backend.rl.reward import compute_reward
from backend.rl.vec_env import VectorizedDroneEnv, _default_reward_for_task
from backend.schemas.models import (
    DomainRandomizationConfig,
    EnvironmentSpec,
    RLConfig,
    RewardConfig,
    RobotSpec,
)


class RunningMeanStd:
    """Welford/Chan running observation mean and variance normalizer."""

    def __init__(self, shape: Tuple[int, ...] = (), epsilon: float = 1.0) -> None:
        self.mean = np.zeros(shape, dtype=np.float64)
        self.var = np.ones(shape, dtype=np.float64)
        self.count = float(max(1e-2, epsilon))

    @property
    def std(self) -> np.ndarray:
        return np.sqrt(np.maximum(self.var, 1e-3)).astype(np.float32)

    def update(self, x: np.ndarray) -> None:
        arr = np.asarray(x, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        if arr.shape[0] == 0:
            return
        if self.mean.shape == ():
            self.mean = np.zeros(arr.shape[1:], dtype=np.float64)
            self.var = np.ones(arr.shape[1:], dtype=np.float64)
        batch_mean = np.mean(arr, axis=0)
        batch_var = np.var(arr, axis=0)
        batch_count = float(arr.shape[0])

        delta = batch_mean - self.mean
        tot_count = self.count + batch_count
        new_mean = self.mean + delta * (batch_count / tot_count)
        m_a = self.var * self.count
        m_b = batch_var * batch_count
        m2 = m_a + m_b + np.square(delta) * (self.count * batch_count / tot_count)
        self.mean = new_mean
        self.var = np.maximum(m2 / tot_count, 1e-3)
        self.count = tot_count

    def normalize(self, x: np.ndarray, clip: float = 10.0) -> np.ndarray:
        arr = np.asarray(x, dtype=np.float64)
        if self.mean.shape == () or self.count <= 1e-3:
            out = np.clip(arr, -clip, clip)
            return np.nan_to_num(out, nan=0.0, posinf=clip, neginf=-clip).astype(np.float32)
        std = np.sqrt(np.maximum(self.var, 1e-3))
        out = np.clip((arr - self.mean) / std, -clip, clip)
        return np.nan_to_num(out, nan=0.0, posinf=clip, neginf=-clip).astype(np.float32)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "mean": [round(float(v), 6) for v in np.asarray(self.mean).ravel().tolist()],
            "var": [round(float(v), 6) for v in np.asarray(self.var).ravel().tolist()],
            "std": [round(float(v), 6) for v in self.std.ravel().tolist()],
            "count": float(self.count),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "RunningMeanStd":
        mean_arr = np.asarray(data["mean"], dtype=np.float64)
        rms = cls(shape=mean_arr.shape, epsilon=float(data.get("count", 1.0)))
        rms.mean = mean_arr
        if "var" in data and data["var"] is not None:
            rms.var = np.maximum(np.asarray(data["var"], dtype=np.float64), 1e-6)
        elif "std" in data and data["std"] is not None:
            std_arr = np.maximum(np.asarray(data["std"], dtype=np.float64), 1e-6)
            rms.var = np.square(std_arr)
        return rms

    def to_tensors(self) -> Dict[str, torch.Tensor]:
        return {
            "obs_mean": torch.as_tensor(self.mean, dtype=torch.float32).contiguous(),
            "obs_std": torch.as_tensor(self.std, dtype=torch.float32).contiguous(),
        }


def normalize_obs_with_stats(
    obs: np.ndarray,
    obs_rms: Optional[Union[RunningMeanStd, Dict[str, Any]]],
    clip: float = 10.0,
) -> np.ndarray:
    """Normalize observation array using RunningMeanStd or a {'mean', 'std'} dict."""
    arr = np.asarray(obs, dtype=np.float32)
    if obs_rms is None:
        return arr
    if isinstance(obs_rms, RunningMeanStd):
        return obs_rms.normalize(arr, clip=clip)
    if isinstance(obs_rms, dict):
        mean_raw = obs_rms.get("mean", obs_rms.get("obs_mean"))
        std_raw = obs_rms.get("std", obs_rms.get("obs_std"))
        if mean_raw is not None and std_raw is not None:
            m = np.asarray(mean_raw, dtype=np.float32)
            s = np.maximum(np.asarray(std_raw, dtype=np.float32), 1e-6)
            out = np.clip((arr - m) / s, -clip, clip)
            return np.nan_to_num(out, nan=0.0, posinf=clip, neginf=-clip).astype(np.float32)
    return arr


def _policy_device(policy: BaseActorCritic) -> torch.device:
    try:
        return next(policy.parameters()).device
    except StopIteration:
        return torch.device("cpu")


def _init_actor_critic_weights(policy: BaseActorCritic) -> None:
    """Initialize policy with gentle exploration std while preserving untrained network behavior."""
    if hasattr(policy, "log_std") and isinstance(policy.log_std, nn.Parameter):
        with torch.no_grad():
            if hasattr(policy, "control_prior"):
                policy.log_std.fill_(-1.6)
            else:
                policy.log_std.fill_(-1.15)


def evaluate_policy(
    policy: BaseActorCritic,
    env_spec: EnvironmentSpec,
    robot_spec: RobotSpec,
    num_episodes: int = 5,
    seed: int = 100,
    task: str = "obstacle_avoidance",
    reward_cfg: Optional[RewardConfig] = None,
    obs_rms: Optional[Union[RunningMeanStd, Dict[str, Any]]] = None,
    max_episode_steps: int = 300,
    deterministic: bool = True,
    compute_workload: Optional[Dict[str, Any]] = None,
    domain_randomization: Optional[DomainRandomizationConfig] = None,
) -> Dict[str, Any]:
    """Run deterministic/stochastic held-out evaluation episodes in fixed-dt PhysicsEngine."""
    n_eps = max(1, int(num_episodes))
    max_steps = max(1, int(max_episode_steps))
    r_cfg = reward_cfg.model_copy(deep=True) if reward_cfg is not None else _default_reward_for_task(task)
    is_marine = robot_spec.category in ("auv_underwater", "usv_surface")
    if is_marine:
        r_cfg = marine_reward_default(reward_cfg)
    eval_dr = domain_randomization or DomainRandomizationConfig()
    task_l = str(task or "obstacle_avoidance").lower()

    was_training = policy.training
    policy.eval()
    dev = _policy_device(policy)

    engine = PhysicsEngine(robot_spec.model_copy(deep=True), env_spec.model_copy(deep=True))
    if compute_workload is not None:
        engine.set_compute_thermal_input(engine.thermal.config.compute_input.model_copy(update=compute_workload))
    episodes: List[Dict[str, Any]] = []

    try:
        for ep_idx in range(n_eps):
            ep_seed = int(seed) + ep_idx * 10007
            if is_marine:
                engine.marine_randomization = marine_episode_conditions(eval_dr, seed, 0, ep_idx, evaluation=True)
            obs = engine.reset(seed=ep_seed % (2 ** 64))
            sd0 = engine.get_state_dict()
            init_dist = float(sd0.get("dist_goal_m", 10.0))
            prev_dist = init_dist
            ep_return = 0.0
            min_lidar = float(sd0.get("min_lidar_m", 25.0))
            waypoints_reached = 0
            crashed = False
            crash_reason = ""
            steps_taken = 0
            completed = False
            min_bottom_clearance = float(sd0["domain_context"]["altitude_above_seabed_m"])
            dvl_frames = 0
            energy_wh = 0.0

            for _ in range(max_steps):
                norm_obs = normalize_obs_with_stats(obs, obs_rms)
                with torch.no_grad():
                    obs_t = torch.as_tensor(norm_obs, dtype=torch.float32, device=dev).unsqueeze(0)
                    act_t, _, _ = policy.act(obs_t, deterministic=deterministic)
                    act_np = act_t.squeeze(0).detach().cpu().numpy().astype(np.float32)

                next_obs, state_dict = engine.step(
                    act_np,
                    dt=FIXED_CONTROL_DT,
                    fixed_step=True,
                    render_vision=False,
                )
                rew, _ = compute_reward(
                    r_cfg,
                    prev_dist_goal=prev_dist,
                    state_dict=state_dict,
                    events=state_dict.get("events"),
                    bounds_m=engine.env.bounds_m,
                    robot_category=engine.robot.category,
                )
                ep_return += float(rew)
                steps_taken += 1
                if is_marine:
                    min_bottom_clearance = min(min_bottom_clearance, state_dict["domain_context"]["altitude_above_seabed_m"])
                    dvl_frames += int(bool(state_dict["sensors"].get("dvl_bottom_lock")))
                    energy_wh += float(state_dict["power_w"]) * FIXED_CONTROL_DT / 3600
                prev_dist = float(state_dict.get("dist_goal_m", 0.0))
                min_lidar = min(min_lidar, float(state_dict.get("min_lidar_m", 25.0)))
                for ev in state_dict.get("events", []):
                    if isinstance(ev, dict) and ev.get("kind") == "waypoint_reached":
                        waypoints_reached += 1

                obs = next_obs
                if state_dict.get("crashed", False):
                    crashed = True
                    crash_reason = str(state_dict.get("crash_reason", ""))
                    break
                if is_marine and state_dict.get("task_completed", False):
                    completed = True
                    break

            if crashed:
                success = False
            elif is_marine:
                success = completed
            elif task_l in ("flight_control", "incident_recovery"):
                success = steps_taken >= max_steps
            else:
                success = (waypoints_reached > 0) or ((init_dist - prev_dist) >= 2.0)

            episodes.append(
                {
                    "episode": ep_idx,
                    "seed": ep_seed,
                    "return": round(ep_return, 4),
                    "steps": steps_taken,
                    "crashed": crashed,
                    "crash_reason": crash_reason,
                    "min_lidar_m": round(min_lidar, 3),
                    "waypoints_reached": waypoints_reached,
                    "final_dist_goal_m": round(prev_dist, 3),
                    "success": bool(success),
                }
            )
            if is_marine:
                episodes[-1].update(
                    task_completed=completed,
                    min_bottom_clearance_m=round(min_bottom_clearance, 3),
                    dvl_lock_fraction=round(dvl_frames / max(1, steps_taken), 4),
                    energy_wh=round(energy_wh, 5),
                    marine_conditions=dict(engine.marine_randomization),
                )
    finally:
        policy.train(was_training)

    mean_return = float(np.mean([e["return"] for e in episodes]))
    success_rate = float(np.mean([1.0 if e["success"] else 0.0 for e in episodes]))
    collision_rate = float(np.mean([1.0 if e["crashed"] else 0.0 for e in episodes]))
    mean_min_lidar_m = float(np.mean([e["min_lidar_m"] for e in episodes]))
    mean_steps = float(np.mean([e["steps"] for e in episodes]))

    return {
        "mean_return": round(mean_return, 4),
        "success_rate": round(success_rate, 4),
        "collision_rate": round(collision_rate, 4),
        "mean_min_lidar_m": round(mean_min_lidar_m, 3),
        "mean_steps": round(mean_steps, 2),
        "num_episodes": n_eps,
        "episodes": episodes,
    }


def _resolve_reward_config(config: RLConfig) -> RewardConfig:
    task = str(config.task or "obstacle_avoidance").lower()
    default_r = _default_reward_for_task(task)
    if config.reward == RewardConfig():
        return default_r
    r = config.reward.model_copy(deep=True)
    if (r.preset_name or "").lower() in ("", "balanced_flight") and task in (
        "obstacle_avoidance",
        "flight_control",
        "incident_recovery",
        "waypoint_nav",
    ):
        r.preset_name = default_r.preset_name
    return r


class HeadlessRLTrainer:
    """Unthrottled parallel vectorized PPO trainer for local onboard autonomy policies."""

    def __init__(
        self,
        robot: RobotSpec,
        env: EnvironmentSpec,
        config: Optional[RLConfig] = None,
        models_dir: Optional[Path] = None,
        bc_dataset: Optional[Sequence[Tuple[np.ndarray, np.ndarray]]] = None,
        user_data_manager: Optional[ExternalDatasetManager] = None,
    ) -> None:
        self.robot = robot.model_copy(deep=True)
        self.env = env.model_copy(deep=True)
        self.config = config.model_copy(deep=True) if config is not None else RLConfig()
        self.models_dir = (models_dir or MODELS_DIR).resolve()
        self.models_dir.mkdir(parents=True, exist_ok=True)
        self.bc_dataset: List[Tuple[np.ndarray, np.ndarray]] = (
            [(np.asarray(o, dtype=np.float32), np.asarray(a, dtype=np.float32)) for o, a in bc_dataset]
            if bc_dataset
            else []
        )
        self.user_data_manager: Optional[ExternalDatasetManager] = user_data_manager
        self.user_cotrainer = UserSchemaCoTrainer()

        # For compact edge MLP/GRU/CNN models under 'auto', CPU avoids per-step MPS launch overhead
        req_dev = (self.config.device or "auto").lower()
        self.device = torch.device("cpu") if req_dev == "auto" else select_device(req_dev)

        self.policy: Optional[BaseActorCritic] = None
        self.obs_rms: Optional[RunningMeanStd] = None
        self.optimizer: Optional[torch.optim.Adam] = None
        self.control_config: ControlEngineeringConfig = ControlEngineeringConfig()

    def _compute_bc_loss(self, batch_size: int) -> Optional[torch.Tensor]:
        if self.policy is None or not self.bc_dataset or self.obs_rms is None:
            return None
        n_bc = len(self.bc_dataset)
        k = min(max(1, batch_size), n_bc)
        idx = np.random.choice(n_bc, size=k, replace=False)
        obs_batch = np.stack([self.bc_dataset[i][0] for i in idx], axis=0)
        act_batch = np.stack([self.bc_dataset[i][1] for i in idx], axis=0)
        norm_obs = self.obs_rms.normalize(obs_batch)
        obs_t = torch.as_tensor(norm_obs, dtype=torch.float32, device=self.device)
        act_t = torch.as_tensor(act_batch, dtype=torch.float32, device=self.device)
        pred_mean, _ = self.policy(obs_t)
        return F.mse_loss(pred_mean, act_t)

    def train(
        self,
        total_steps: int = 8192,
        eval_episodes: int = 5,
        eval_seed: int = 100,
        export_precision: str = "fp32",
        progress_cb: Optional[Callable[[float, str], None]] = None,
        filename_prefix: Optional[str] = None,
        stop_event: Optional[threading.Event] = None,
        enforce_realism: bool = True,
        rollout_cb: Optional[Callable[..., None]] = None,
    ) -> Dict[str, Any]:
        # Req #8: Strictly reject unrealistic hardware/model combinations before any training
        ssh = get_ssh_runner()
        exec_mode = "remote_ssh" if ssh.is_remote_mode_active() else "local"
        if self.config.execution_target == "remote_ssh" and exec_mode == "local":
            raise ValueError("Connect an SSH training host before starting remote training.")
        val = validate_hardware_model_realism(
            robot=self.robot,
            rl_config=self.config,
            execution_mode=exec_mode,
        )
        if enforce_realism and not val.valid:
            raise UnrealisticHardwareConfigError(val)

        # Req #3: Pure Remote SSH Execution — ZERO local simulation/training when SSH mode is active
        if ssh.is_remote_mode_active():
            ssh_cfg = ssh.get_active_config()
            assert ssh_cfg is not None
            if progress_cb:
                progress_cb(15.0, "Routing headless training strictly to remote SSH host (0% local compute)...")
            remote_res = ssh.sync_and_run(
                ssh_cfg,
                self.config,
                robot=self.robot,
                env=self.env,
                enforce_realism=enforce_realism,
                headless={
                    "total_steps": total_steps, "eval_episodes": eval_episodes,
                    "eval_seed": eval_seed, "export_precision": export_precision,
                    "filename_prefix": filename_prefix,
                },
            )
            if progress_cb:
                progress_cb(100.0, "Remote SSH training launched (0% local compute).")
            return {
                "ok": bool(remote_res.get("ok", False)),
                "execution_mode": "remote_ssh",
                "local_compute_pct": 0.0,
                "remote_job": remote_res,
                "compute_budget": val.budget.to_dict() if val.budget is not None else None,
            }

        # Req #8: Enforce per-task onboard NPU/GPU compute budget quotas locally
        budget_enforcer = ComputeBudgetEnforcer(val.budget) if val.budget is not None else None
        workload = val.budget.thermal_workload() if val.budget is not None else None
        if budget_enforcer is not None:
            budget_enforcer.apply_process_quotas(self.device)

        seed = int(self.config.seed)
        np.random.seed(seed)
        torch.manual_seed(seed)

        num_envs = max(1, int(self.config.num_envs))
        max_ep_steps = max(16, int(self.config.max_episode_steps))
        task = str(self.config.task or "obstacle_avoidance")
        is_marine = self.robot.category in ("auv_underwater", "usv_surface")
        reward_cfg = marine_reward_default(self.config.reward) if is_marine else _resolve_reward_config(self.config)
        dr_cfg = (
            self.config.domain_randomization.model_copy(deep=True)
            if self.config.domain_randomization is not None
            else DomainRandomizationConfig()
        )

        rollout_T = max(16, int(self.config.rollout_steps))
        batch_size = max(16, int(self.config.batch_size))
        gamma = float(self.config.gamma)
        gae_lambda = float(self.config.gae_lambda)
        clip_eps = float(self.config.clip_ratio)
        ent_coef = float(self.config.entropy_coef)
        val_coef = float(self.config.value_coef)
        bc_coef = float(self.config.bc_coef)
        lr = max(1e-6, float(self.config.learning_rate))
        ppo_epochs = 4
        target_kl = 0.04

        vec_env = VectorizedDroneEnv(
            robot=self.robot,
            env=self.env,
            num_envs=num_envs,
            max_episode_steps=max_ep_steps,
            task=task,
            reward_cfg=reward_cfg,
            domain_rand=dr_cfg,
            base_seed=seed,
            backend="auto",
            render_vision=False,
            compute_workload=workload,
        )

        try:
            obs_dim = vec_env.obs_dim
            act_dim = vec_env.action_dim
            deployment = policy_deployment(self.robot, obs_dim, act_dim)
            hidden_dims = list(self.config.hidden_dims or [128, 128])
            self.obs_rms = RunningMeanStd(shape=(obs_dim,), epsilon=64.0)

            if bool(self.config.adaptive_control_enabled):
                ctx_cfg, ctx_summary = derive_context_control_config(
                    robot=self.robot,
                    env=self.env,
                    task=task,
                )
            else:
                ctx_cfg = ControlEngineeringConfig()
                ctx_summary = {"robot_id": self.robot.id, "env_id": self.env.id, "task": task}
            if self.config.control_config:
                merged_ctrl = {**ctx_cfg.to_dict(), **self.config.control_config}
                init_ctrl_cfg = clamp_control_config(ControlEngineeringConfig.from_dict(merged_ctrl))
            else:
                init_ctrl_cfg = ctx_cfg
            self.control_config = init_ctrl_cfg

            effective_policy_type = str(self.config.policy_type)
            if (
                self.config.model_selection_mode == "explicit"
                and self.config.selected_model_id
                and self.config.selected_model_id in (
                    "edge_mlp",
                    "edge_gru",
                    "lidar_cnn",
                    "hf_backbone_adapter",
                    "decision_transformer",
                    "tcn_decision",
                )
            ):
                effective_policy_type = str(self.config.selected_model_id)

            if self.config.resume_checkpoint:
                loaded_pol, loaded_rms, loaded_mf = load_edge_policy(self.config.resume_checkpoint)
                if loaded_pol.obs_dim != obs_dim or loaded_pol.action_dim != act_dim:
                    raise ValueError(
                        f"Checkpoint dims ({loaded_pol.obs_dim}, {loaded_pol.action_dim}) "
                        f"do not match env ({obs_dim}, {act_dim})"
                    )
                self.policy = loaded_pol.to(self.device)
                if loaded_rms is not None and "mean" in loaded_rms and "std" in loaded_rms:
                    self.obs_rms = RunningMeanStd.from_dict(
                        {
                            "mean": loaded_rms["mean"].tolist(),
                            "std": loaded_rms["std"].tolist(),
                            "count": 1000.0,
                        }
                    )
                if hasattr(self.policy, "log_std"):
                    with torch.no_grad():
                        self.policy.log_std.clamp_(min=-1.2, max=0.5)
                if isinstance(loaded_mf, dict) and isinstance(loaded_mf.get("control_config"), dict):
                    self.control_config = clamp_control_config(
                        ControlEngineeringConfig.from_dict(loaded_mf["control_config"])
                    )
                elif hasattr(self.policy, "to_control_config"):
                    self.control_config = clamp_control_config(self.policy.to_control_config())
            else:
                use_cp = bool(self.config.use_control_prior and is_aerial_control_robot(self.robot))
                res_scale = (
                    float(self.config.control_prior_residual_scale)
                    if ("control_prior_residual_scale" in self.config.model_fields_set or not self.config.adaptive_control_enabled)
                    else float(init_ctrl_cfg.residual_scale)
                )
                self.policy = build_policy(
                    effective_policy_type,
                    obs_dim=obs_dim,
                    action_dim=act_dim,
                    hidden_dims=hidden_dims,
                    use_control_prior=use_cp,
                    control_mode=self.robot.control_mode,
                    residual_scale=res_scale,
                    lidar_max_range_m=float(self.robot.sensors.lidar_max_range_m),
                    lidar_fov_deg=float(self.robot.sensors.lidar_fov_deg),
                    control_config=init_ctrl_cfg,
                ).to(self.device)
                _init_actor_critic_weights(self.policy)
            if hasattr(self.policy, "set_obs_normalization"):
                self.policy.set_obs_normalization(self.obs_rms.mean, self.obs_rms.std)

            self.optimizer = torch.optim.Adam(self.policy.parameters(), lr=lr, eps=1e-5)
            user_data_enabled = bool(self.config.user_data_enabled and self.user_data_manager is not None)
            user_data_weight = max(0.0, float(self.config.user_data_weight))
            user_data_bs = max(1, int(self.config.user_data_batch_size))
            user_adapter_opt: Optional[torch.optim.Adam] = None
            if user_data_enabled:
                self.user_cotrainer.sync_datasets(
                    self.user_data_manager,
                    obs_dim,
                    act_dim,
                    self.device,
                )
                adapter_params = list(self.user_cotrainer.parameters())
                if adapter_params:
                    user_adapter_opt = torch.optim.Adam(adapter_params, lr=lr, eps=1e-5)

            eval_max_steps = min(max_ep_steps, 1500 if is_marine else 240)
            if progress_cb:
                progress_cb(5.0, "Evaluating untrained baseline policy...")

            baseline_metrics = evaluate_policy(
                self.policy,
                self.env,
                self.robot,
                num_episodes=eval_episodes,
                seed=eval_seed,
                task=task,
                reward_cfg=reward_cfg,
                obs_rms=self.obs_rms,
                max_episode_steps=eval_max_steps,
                deterministic=True,
                compute_workload=workload,
                domain_randomization=dr_cfg,
            )

            # Collect rollouts & run vectorized PPO
            steps_per_update = rollout_T * num_envs
            num_updates = max(1, math.ceil(max(steps_per_update, int(total_steps)) / steps_per_update))
            actual_steps = num_updates * steps_per_update

            raw_obs_buf = np.zeros((rollout_T, num_envs, obs_dim), dtype=np.float32)
            obs_buf = np.zeros((rollout_T, num_envs, obs_dim), dtype=np.float32)
            act_buf = np.zeros((rollout_T, num_envs, act_dim), dtype=np.float32)
            logp_buf = np.zeros((rollout_T, num_envs), dtype=np.float32)
            rew_buf = np.zeros((rollout_T, num_envs), dtype=np.float32)
            val_buf = np.zeros((rollout_T, num_envs), dtype=np.float32)
            done_buf = np.zeros((rollout_T, num_envs), dtype=np.float32)

            raw_obs, _ = vec_env.reset(seed=seed)

            history: List[Dict[str, Any]] = []
            t_start = time.perf_counter()

            for update_idx in range(1, num_updates + 1):
                if stop_event is not None and stop_event.is_set():
                    return {
                        "ok": False,
                        "stopped": True,
                        "cancelled": True,
                        "steps_completed": (update_idx - 1) * steps_per_update,
                        "history": history,
                    }
                # Linear learning-rate schedule
                frac = 1.0 - (update_idx - 1) / float(max(1, num_updates))
                cur_lr = lr * max(0.15, frac)
                for pg in self.optimizer.param_groups:
                    pg["lr"] = cur_lr

                self.policy.eval()
                for t in range(rollout_T):
                    if stop_event is not None and stop_event.is_set():
                        return {
                            "ok": False,
                            "stopped": True,
                            "cancelled": True,
                            "steps_completed": (update_idx - 1) * steps_per_update + t * num_envs,
                            "history": history,
                        }
                    raw_obs_buf[t] = raw_obs
                    norm_obs = self.obs_rms.normalize(raw_obs)
                    obs_buf[t] = norm_obs

                    inference_started = time.perf_counter()
                    with torch.no_grad():
                        obs_t = torch.as_tensor(norm_obs, dtype=torch.float32, device=self.device)
                        act_t, logp_t, val_t = self.policy.act(obs_t, deterministic=False)
                        act_np = act_t.detach().cpu().numpy().astype(np.float32)

                    latency_ms = (time.perf_counter() - inference_started) * 1000 / num_envs
                    next_raw_obs, rews, terms, truncs, infos = vec_env.step(act_np)
                    if budget_enforcer is not None:
                        budget_enforcer.update_thermal_throttle(min(info["state"]["compute_throttle_factor"] for info in infos))
                        budget_enforcer.measure_and_enforce_step(latency_ms, enforce_wall_sleep=False)
                    if rollout_cb is not None:
                        step = ((update_idx - 1) * rollout_T + t) * num_envs + 1
                        rollout_cb(step, raw_obs, act_np, rews, infos)
                    dones = np.logical_or(terms, truncs)

                    act_buf[t] = act_np
                    logp_buf[t] = logp_t.detach().cpu().numpy().astype(np.float32)
                    val_buf[t] = val_t.detach().cpu().numpy().astype(np.float32)
                    done_buf[t] = dones.astype(np.float32)

                    step_rews = rews.astype(np.float32).copy()
                    # Bootstrap value on time-limit truncations (not crash terminations)
                    trunc_indices = [i for i in range(num_envs) if truncs[i] and not terms[i]]
                    if trunc_indices:
                        term_obs_batch = np.stack(
                            [
                                np.asarray(infos[i].get("terminal_observation", next_raw_obs[i]), dtype=np.float32)
                                for i in trunc_indices
                            ],
                            axis=0,
                        )
                        norm_term = self.obs_rms.normalize(term_obs_batch)
                        with torch.no_grad():
                            _, term_vals = self.policy(
                                torch.as_tensor(norm_term, dtype=torch.float32, device=self.device)
                            )
                            term_vals_np = term_vals.squeeze(-1).detach().cpu().numpy().astype(np.float32)
                        for k, env_i in enumerate(trunc_indices):
                            step_rews[env_i] += gamma * float(term_vals_np[k])

                    rew_buf[t] = step_rews
                    raw_obs = next_raw_obs

                # Bootstrap value at T with consistent rollout-frozen obs_rms, then update obs_rms
                norm_last = self.obs_rms.normalize(raw_obs)
                with torch.no_grad():
                    _, last_val_t = self.policy(
                        torch.as_tensor(norm_last, dtype=torch.float32, device=self.device)
                    )
                    last_val = last_val_t.squeeze(-1).detach().cpu().numpy().astype(np.float32)
                self.obs_rms.update(raw_obs_buf.reshape(-1, obs_dim))
                if hasattr(self.policy, "set_obs_normalization"):
                    self.policy.set_obs_normalization(self.obs_rms.mean, self.obs_rms.std)

                # Vectorized [T, N] GAE
                adv_buf = np.zeros((rollout_T, num_envs), dtype=np.float32)
                last_gae = np.zeros(num_envs, dtype=np.float32)
                for t in reversed(range(rollout_T)):
                    next_nonterminal = 1.0 - done_buf[t]
                    next_vals = last_val if t == rollout_T - 1 else val_buf[t + 1]
                    delta = rew_buf[t] + gamma * next_vals * next_nonterminal - val_buf[t]
                    last_gae = delta + gamma * gae_lambda * next_nonterminal * last_gae
                    adv_buf[t] = last_gae
                ret_buf = adv_buf + val_buf

                # Flatten [T, N, ...] -> [T*N, ...]
                b_obs = torch.as_tensor(obs_buf.reshape(-1, obs_dim), dtype=torch.float32, device=self.device)
                b_act = torch.as_tensor(act_buf.reshape(-1, act_dim), dtype=torch.float32, device=self.device)
                b_logp = torch.as_tensor(logp_buf.reshape(-1), dtype=torch.float32, device=self.device)
                b_adv = torch.as_tensor(adv_buf.reshape(-1), dtype=torch.float32, device=self.device)
                b_ret = torch.as_tensor(ret_buf.reshape(-1), dtype=torch.float32, device=self.device)

                b_adv = (b_adv - b_adv.mean()) / (b_adv.std(unbiased=False) + 1e-8)

                n_samples = b_obs.shape[0]
                mb_size = min(n_samples, max(32, batch_size))
                self.policy.train()

                p_losses, v_losses, ent_vals, bc_losses, ud_losses = [], [], [], [], []
                stop_early = False
                for _ in range(ppo_epochs):
                    perm = torch.randperm(n_samples, device=self.device)
                    for start in range(0, n_samples, mb_size):
                        mb_idx = perm[start : start + mb_size]
                        new_logp, entropy, new_val = self.policy.evaluate_actions(b_obs[mb_idx], b_act[mb_idx])
                        log_ratio = torch.clamp(new_logp - b_logp[mb_idx], -10.0, 10.0)
                        ratio = torch.exp(log_ratio)

                        with torch.no_grad():
                            approx_kl = float(((ratio - 1.0) - log_ratio).mean().item())

                        mb_adv = b_adv[mb_idx]
                        surr1 = ratio * mb_adv
                        surr2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * mb_adv
                        p_loss = -torch.min(surr1, surr2).mean()
                        v_loss = 0.5 * F.smooth_l1_loss(new_val, b_ret[mb_idx], beta=5.0)
                        ent_mean = entropy.mean()
                        total_loss = p_loss + val_coef * v_loss - ent_coef * ent_mean

                        bc_val = 0.0
                        if bc_coef > 0.0 and self.bc_dataset:
                            bc_term = self._compute_bc_loss(min(mb_size, len(self.bc_dataset)))
                            if bc_term is not None:
                                total_loss = total_loss + bc_coef * bc_term
                                bc_val = float(bc_term.item())

                        ud_val = 0.0
                        if user_data_enabled and user_data_weight > 0.0 and self.user_cotrainer.active_count() > 0:
                            u_loss, u_stats = self.user_cotrainer.compute_loss(
                                self.policy,
                                critic=None,
                                batch_size=user_data_bs,
                                device=self.device,
                            )
                            if u_loss is not None:
                                total_loss = total_loss + user_data_weight * u_loss
                                ud_val = float(u_stats.get("user_data_loss", 0.0))

                        self.optimizer.zero_grad()
                        if user_adapter_opt is not None:
                            user_adapter_opt.zero_grad()
                        total_loss.backward()
                        nn.utils.clip_grad_norm_(self.policy.parameters(), 0.5)
                        if user_adapter_opt is not None:
                            nn.utils.clip_grad_norm_(self.user_cotrainer.parameters(), 0.5)
                        self.optimizer.step()
                        if user_adapter_opt is not None:
                            user_adapter_opt.step()

                        p_losses.append(float(p_loss.item()))
                        v_losses.append(float(v_loss.item()))
                        ent_vals.append(float(ent_mean.item()))
                        bc_losses.append(bc_val)
                        ud_losses.append(ud_val)

                        if approx_kl > target_kl:
                            stop_early = True
                            break
                    if stop_early:
                        break

                mean_step_rew = float(np.mean(rew_buf))
                history.append(
                    {
                        "update": update_idx,
                        "steps": update_idx * steps_per_update,
                        "mean_step_reward": round(mean_step_rew, 5),
                        "policy_loss": round(float(np.mean(p_losses)), 5),
                        "value_loss": round(float(np.mean(v_losses)), 5),
                        "entropy": round(float(np.mean(ent_vals)), 5),
                        "bc_loss": round(float(np.mean(bc_losses)), 5),
                        "user_data_loss": round(float(np.mean(ud_losses)), 5),
                    }
                )
                if progress_cb:
                    pct = 10.0 + 78.0 * (update_idx / float(num_updates))
                    progress_cb(
                        round(pct, 1),
                        f"PPO update {update_idx}/{num_updates} ({update_idx * steps_per_update}/{actual_steps} steps)",
                    )

            elapsed_s = max(1e-6, time.perf_counter() - t_start)

            if progress_cb:
                progress_cb(90.0, "Evaluating trained policy on held-out seeds...")

            trained_metrics = evaluate_policy(
                self.policy,
                self.env,
                self.robot,
                num_episodes=eval_episodes,
                seed=eval_seed,
                task=task,
                reward_cfg=reward_cfg,
                obs_rms=self.obs_rms,
                max_episode_steps=eval_max_steps,
                deterministic=True,
                compute_workload=workload,
                domain_randomization=dr_cfg,
            )

            ts = int(time.time())
            prefix = filename_prefix or f"{self.robot.id}_{task}_{effective_policy_type}"
            safe_prefix = "".join(c for c in prefix if c.isalnum() or c in ("_", "-")) or "dronelab_headless"
            if hasattr(self.policy, "set_obs_normalization"):
                self.policy.set_obs_normalization(self.obs_rms.mean, self.obs_rms.std)

            if hasattr(self.policy, "to_control_config"):
                adapted_ctrl_cfg = clamp_control_config(self.policy.to_control_config())
            else:
                adapted_ctrl_cfg = init_ctrl_cfg
            self.control_config = adapted_ctrl_cfg
            adapted_ctrl_dict = adapted_ctrl_cfg.to_dict()

            ckpt_path = self.models_dir / f"{safe_prefix}_ckpt_{ts}.pt"
            has_cp = hasattr(self.policy, "control_prior")
            torch.save(
                {
                    "algorithm": "ppo",
                    "task": task,
                    "policy_type": effective_policy_type,
                    "obs_dim": obs_dim,
                    "action_dim": act_dim,
                    "hidden_dims": hidden_dims,
                    "use_control_prior": has_cp,
                    "control_mode": str(getattr(self.policy, "control_mode", self.robot.control_mode)),
                    "control_prior_residual_scale": (
                        float(getattr(self.policy, "residual_scale").item())
                        if has_cp and hasattr(self.policy, "residual_scale")
                        else None
                    ),
                    "control_config": adapted_ctrl_dict,
                    "lidar_fov_deg": float(self.robot.sensors.lidar_fov_deg),
                    "total_steps": actual_steps,
                    "policy_state_dict": {k: v.detach().cpu() for k, v in self.policy.state_dict().items()},
                    "obs_rms": self.obs_rms.to_dict(),
                    "user_data_schemas": self.user_cotrainer.export_metadata(),
                    "user_adapter_state_dict": {k: v.detach().cpu() for k, v in self.user_cotrainer.state_dict().items()},
                    "config": self.config.model_dump(),
                    "baseline_metrics": baseline_metrics,
                    "trained_metrics": trained_metrics,
                    "deployment": deployment,
                    "deployment_trained": actual_steps > 0,
                },
                str(ckpt_path),
            )

            exported = export_edge_model(
                self.policy,
                obs_dim=obs_dim,
                output_dir=self.models_dir,
                filename_prefix=safe_prefix,
                precision=export_precision,
                target_device=self.robot.edge_target.device_name,
                obs_mean=self.obs_rms.mean,
                obs_std=self.obs_rms.std,
                policy_type=effective_policy_type,
                hidden_dims=hidden_dims,
                control_config=adapted_ctrl_cfg,
                lidar_fov_deg=float(self.robot.sensors.lidar_fov_deg),
                deployment=deployment if actual_steps > 0 else None,
                metrics={
                    "task": task,
                    "total_steps": actual_steps,
                    "steps_per_sec": round(actual_steps / elapsed_s, 2),
                    "baseline": baseline_metrics,
                    "trained": trained_metrics,
                },
            )

            if progress_cb:
                progress_cb(100.0, "Headless training & edge export completed.")

            return {
                "ok": True,
                "task": task,
                "algorithm": "ppo",
                "policy_type": effective_policy_type,
                "use_control_prior": bool(has_cp),
                "control_config": adapted_ctrl_dict,
                "control_context": ctx_summary,
                "num_envs": num_envs,
                "total_steps": actual_steps,
                "elapsed_s": round(elapsed_s, 3),
                "steps_per_sec": round(actual_steps / elapsed_s, 2),
                "baseline_metrics": baseline_metrics,
                "trained_metrics": trained_metrics,
                "delta_reward": round(trained_metrics["mean_return"] - baseline_metrics["mean_return"], 4),
                "checkpoint_path": str(ckpt_path),
                "exported": exported,
                "compute_budget": budget_enforcer.to_telemetry_dict() if budget_enforcer is not None else None,
                "execution_mode": "local",
                "history": history,
            }
        finally:
            vec_env.close()


__all__ = ["HeadlessRLTrainer", "RunningMeanStd", "evaluate_policy", "normalize_obs_with_stats"]
