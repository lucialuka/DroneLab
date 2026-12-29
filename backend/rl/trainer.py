"""Real async PyTorch OnlineRLManager tightly coupled to PhysicsEngine.

Supports:
- PPO (GAE + clipped surrogate + value + entropy + grad clip)
- SAC (twin Q + target soft-update + replay buffer + auto alpha)
- TD3 (twin Q + delayed actor + target policy smoothing)
- BC / DAgger (supervised imitation + online interactive dagger updates)
- Real-time keyboard manual override tagged `human_override` with live BC loss term
- Instant start / pause / resume / stop / preview with checkpointing & dataset flush
- WebSocket 30Hz+ frame broadcaster callback hook
"""

from __future__ import annotations

import asyncio
import copy
import io
import logging
import os
import random
import threading
import time
import uuid
from collections import deque
from pathlib import Path
from typing import Any, Callable, Deque, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from backend.config import MODELS_DIR
from backend.control.adaptive_control import (
    AdaptiveControlSettingsManager,
    clamp_control_config,
)
from backend.control.dynamic_controller import ControlEngineeringConfig
from backend.physics.constants import FIXED_CONTROL_DT
from backend.physics.engine import PhysicsEngine
from backend.rl.compute_budget import (
    ComputeBudgetEnforcer,
    UnrealisticHardwareConfigError,
    derive_onboard_compute_budget,
    extract_thermal_throttle_multiplier,
    validate_hardware_model_realism,
)
from backend.rl.readiness import TrainingReadinessError, validate_training_readiness
from backend.rl.dataset import DatasetPipeline
from backend.rl.external_data import ExternalDatasetManager, UserSchemaCoTrainer
from backend.rl.hardware_selector import (
    ModelSelectionDecision,
    resolve_model_selection,
)
from backend.rl.headless_trainer import RunningMeanStd, normalize_obs_with_stats
from backend.rl.history import SimulationHistoryStore
from backend.rl.marine_training import marine_episode_conditions, marine_reward_default
from backend.rl.deployment import policy_deployment, verify_policy_target
from backend.rl.policies import (
    BaseActorCritic,
    TwinQCritic,
    build_policy,
    estimate_edge_profile,
    export_edge_model,
    load_edge_policy,
    select_device,
)
from backend.rl.reward import compute_reward
from backend.rl.ssh_runner import get_ssh_runner
from backend.schemas.models import EnvironmentSpec, RLConfig, RobotSpec
from backend.sim_state import reset_simulation_state

logger = logging.getLogger("dronelab.rl")


class ReplayBuffer:
    """Fast numpy ring buffer for SAC / TD3 / BC transitions."""

    def __init__(self, capacity: int = 20000) -> None:
        self.buf: Deque[Tuple[np.ndarray, np.ndarray, float, np.ndarray, float]] = deque(maxlen=capacity)

    def push(self, obs: np.ndarray, act: np.ndarray, rew: float, next_obs: np.ndarray, done: bool) -> None:
        self.buf.append((obs.astype(np.float32), act.astype(np.float32), float(rew), next_obs.astype(np.float32), 1.0 if done else 0.0))

    def sample(self, batch_size: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        batch = random.sample(self.buf, min(batch_size, len(self.buf)))
        obs, act, rew, nobs, done = zip(*batch)
        return (
            np.stack(obs, axis=0),
            np.stack(act, axis=0),
            np.asarray(rew, dtype=np.float32),
            np.stack(nobs, axis=0),
            np.asarray(done, dtype=np.float32),
        )

    def __len__(self) -> int:
        return len(self.buf)


class HumanBCBuffer:
    """Stores human-override (obs, action) demonstrations for live BC / DAgger updates."""

    def __init__(self, capacity: int = 10000) -> None:
        self.buf: Deque[Tuple[np.ndarray, np.ndarray]] = deque(maxlen=capacity)

    def push(self, obs: np.ndarray, act: np.ndarray) -> None:
        self.buf.append((obs.astype(np.float32), act.astype(np.float32)))

    def sample(self, batch_size: int) -> Tuple[np.ndarray, np.ndarray]:
        batch = random.sample(self.buf, min(batch_size, len(self.buf)))
        obs, act = zip(*batch)
        return np.stack(obs, axis=0), np.stack(act, axis=0)

    def __len__(self) -> int:
        return len(self.buf)


class OnlineRLManager:
    """Singleton orchestrating real-time online RL training, human override BC, and telemetry."""

    def __init__(
        self,
        engine: Optional[PhysicsEngine] = None,
        dataset: Optional[DatasetPipeline] = None,
        config: Optional[RLConfig] = None,
        external_data: Optional[ExternalDatasetManager] = None,
        history_store: Optional[SimulationHistoryStore] = None,
    ) -> None:
        self._lock = threading.RLock()
        self.engine: Optional[PhysicsEngine] = engine
        self.dataset: DatasetPipeline = dataset or DatasetPipeline()
        self.config: RLConfig = config or RLConfig()
        self.external_data: ExternalDatasetManager = external_data or ExternalDatasetManager()
        self.user_cotrainer = UserSchemaCoTrainer()
        self._user_adapter_opt: Optional[torch.optim.Adam] = None
        self.history: SimulationHistoryStore = history_store or SimulationHistoryStore()
        self._history_count: int = self.history.count()
        self.current_run_id: str = self._new_run_id()
        self._metrics_curve: List[Dict[str, Any]] = []
        self._best_reward: Optional[float] = None
        self._preserve_on_next_start: bool = False
        self._active_robot_snap: Optional[RobotSpec] = engine.robot.model_copy(deep=True) if engine is not None else None
        self._active_env_snap: Optional[EnvironmentSpec] = engine.env.model_copy(deep=True) if engine is not None else None
        self.device: torch.device = select_device(self.config.device)

        self.mode: str = "stopped"  # training | preview | paused | stopped
        self._loop_task: Optional[asyncio.Task[Any]] = None
        self._ws_callbacks: List[Callable[[Dict[str, Any]], Any]] = []
        self._stop_event = threading.Event()
        self._cancel_jobs_cb: Optional[Callable[[], List[str]]] = None
        self.compute_budget_enforcer: Optional[ComputeBudgetEnforcer] = None
        self.local_step_executions: int = 0
        self.local_train_updates: int = 0
        self._policy_deployment: Optional[Dict[str, Any]] = None
        self._deployment_start_updates = 0
        self._deployment_pretrained = False

        # Networks & optimizers
        self.obs_dim: int = 50
        self.action_dim: int = 4
        self.policy: Optional[BaseActorCritic] = None
        self.critic: Optional[TwinQCritic] = None
        self.target_critic: Optional[TwinQCritic] = None
        self.target_policy: Optional[BaseActorCritic] = None
        self.actor_opt: Optional[torch.optim.Adam] = None
        self.critic_opt: Optional[torch.optim.Adam] = None
        self.log_alpha: Optional[torch.Tensor] = None
        self.alpha_opt: Optional[torch.optim.Adam] = None
        self._td3_step_counter: int = 0

        # Buffers
        self.replay = ReplayBuffer(20000)
        self.human_bc = HumanBCBuffer(10000)
        self._ppo_obs: List[np.ndarray] = []
        self._ppo_act: List[np.ndarray] = []
        self._ppo_logp: List[float] = []
        self._ppo_rew: List[float] = []
        self._ppo_val: List[float] = []
        self._ppo_done: List[float] = []

        # Manual override state
        self.manual_state: Dict[str, Any] = {
            "active": False,
            "sticky": False,
            "throttle": 0.0,
            "pitch": 0.0,
            "roll": 0.0,
            "yaw": 0.0,
        }

        # Counters & metrics
        self.step_count: int = 0
        self.episode: int = 0
        self.episode_step: int = 0
        self.episode_reward: float = 0.0
        self.last_reward: float = 0.0
        self.human_transitions: int = 0
        self.total_transitions: int = 0
        self.policy_loss: float = 0.0
        self.value_loss: float = 0.0
        self.bc_loss: float = 0.0
        self.user_data_loss: float = 0.0
        self.user_data_samples: int = 0
        self.active_user_datasets: int = 0
        self.sim2real_latency_ms: float = 0.0
        self.fps: float = 30.0
        self.last_checkpoint: str = ""
        self._last_obs: Optional[np.ndarray] = None
        self._prev_dist_goal: float = 10.0
        self.eval_policy_active: bool = False
        self.loaded_policy_path: Optional[str] = None
        self._obs_rms: Optional[Dict[str, np.ndarray]] = None
        self._obs_rms_tracker: Optional[RunningMeanStd] = None
        self.control_prior_active: bool = False
        self._loaded_lidar_fov_deg: Optional[float] = None
        self._weight_generation: int = 0
        self.active_model_decision: Optional[ModelSelectionDecision] = None
        self.adaptive_ctrl: AdaptiveControlSettingsManager = AdaptiveControlSettingsManager(
            robot=engine.robot if engine is not None else None,
            env=engine.env if engine is not None else None,
            task=self.config.task,
            adaptive_enabled=bool(self.config.adaptive_control_enabled),
        )
        self._apply_config_control_overrides(self.config)

        if engine is not None:
            self.bind_engine(engine)
        ssh = get_ssh_runner()
        ssh.set_dataset_sink(self.dataset)
        ssh.register_frame_callback(self._emit_frame)

    def is_remote_ssh_active(self) -> bool:
        return get_ssh_runner().is_remote_mode_active()

    def register_cancel_jobs_callback(self, cb: Callable[[], List[str]]) -> None:
        self._cancel_jobs_cb = cb

    def refresh_compute_budget(self, *, apply_quotas: bool = False) -> Optional[ComputeBudgetEnforcer]:
        if self.engine is None:
            return None
        model_id = (
            (self.active_model_decision.model_id if self.active_model_decision is not None else None)
            or self.config.selected_model_id
            or self.config.policy_type
        )
        throttle = extract_thermal_throttle_multiplier(self.engine)
        budget = derive_onboard_compute_budget(
            robot=self.engine.robot,
            model_id=model_id,
            control_hz=int(self.config.target_sim_hz),
            thermal_throttle_multiplier=throttle,
            parallel_tasks=int(self.config.num_envs),
            execution_mode="remote_ssh" if self.is_remote_ssh_active() else "local",
        )
        self.compute_budget_enforcer = ComputeBudgetEnforcer(budget)
        self.engine.set_compute_thermal_input(
            self.engine.thermal.config.compute_input.model_copy(update=budget.thermal_workload()),
        )
        if apply_quotas:
            self.compute_budget_enforcer.apply_process_quotas(self.device)
        return self.compute_budget_enforcer

    # --- Engine / Callback Binding ---

    @staticmethod
    def _new_run_id() -> str:
        return f"run_{int(time.time())}_{uuid.uuid4().hex[:6]}"

    def _sync_user_cotrainer(self) -> bool:
        if not bool(self.config.user_data_enabled):
            self.active_user_datasets = 0
            return False
        changed = self.user_cotrainer.sync_datasets(
            self.external_data,
            self.obs_dim,
            self.action_dim,
            self.device,
        )
        self.active_user_datasets = self.user_cotrainer.active_count()
        adapter_params = list(self.user_cotrainer.parameters())
        if changed or (self._user_adapter_opt is None and adapter_params):
            lr = max(1e-6, float(self.config.learning_rate))
            self._user_adapter_opt = torch.optim.Adam(adapter_params, lr=lr) if adapter_params else None
        elif not adapter_params:
            self._user_adapter_opt = None
        return self.active_user_datasets > 0

    def _compute_user_loss_term(self, critic: Optional[nn.Module] = None) -> Optional[torch.Tensor]:
        if self.policy is None or not bool(self.config.user_data_enabled):
            self.user_data_loss = 0.0
            self.user_data_samples = 0
            self.active_user_datasets = 0
            return None
        if not self._sync_user_cotrainer():
            self.user_data_loss = 0.0
            self.user_data_samples = 0
            return None
        if float(self.config.user_data_weight) <= 0.0:
            self.user_data_loss = 0.0
            self.user_data_samples = 0
            return None
        u_loss, u_stats = self.user_cotrainer.compute_loss(
            self.policy,
            critic=critic,
            batch_size=int(self.config.user_data_batch_size),
            device=self.device,
        )
        self.user_data_loss = float(u_stats.get("user_data_loss", 0.0))
        self.user_data_samples = int(u_stats.get("user_data_samples", 0))
        self.active_user_datasets = int(u_stats.get("active_user_datasets", 0))
        return u_loss

    def _apply_config_control_overrides(self, cfg: RLConfig) -> None:
        if cfg.control_config:
            merged = {**self.adaptive_ctrl.current_config.to_dict(), **cfg.control_config}
            self.adaptive_ctrl.current_config = clamp_control_config(
                ControlEngineeringConfig.from_dict(merged)
            )

    def bind_engine(self, engine: PhysicsEngine) -> None:
        with self._lock:
            self.engine = engine
            self._active_robot_snap = engine.robot.model_copy(deep=True)
            self._active_env_snap = engine.env.model_copy(deep=True)
            self.adaptive_ctrl.adaptive_enabled = bool(self.config.adaptive_control_enabled)
            self.adaptive_ctrl.set_context(
                robot=engine.robot,
                env=engine.env,
                task=self.config.task,
            )
            self._apply_config_control_overrides(self.config)
            self._rebuild_networks(engine.obs_dim, engine.action_dim)
            self._last_obs = engine.get_obs()
            self._prev_dist_goal = float(engine.get_state_dict().get("dist_goal_m", 10.0))

    def attach_engine(self, engine: PhysicsEngine) -> None:
        self.bind_engine(engine)

    def _reset_engine_episode(self, *, training: bool) -> None:
        assert self.engine is not None
        seed = None
        if self.engine.robot.category in ("auv_underwater", "usv_surface"):
            dr_cfg = self.config.domain_randomization
            seed = (int(self.config.seed) + self.episode * 10007) % (2 ** 64)
            self.engine.marine_randomization = (
                marine_episode_conditions(dr_cfg, int(dr_cfg.seed) ^ self.config.seed, 0, self.episode)
                if training else {}
            )
        self._last_obs = self.engine.reset(seed=seed)
        self._prev_dist_goal = float(self.engine.get_state_dict().get("dist_goal_m", 10.0))

    def _reset_training_state(self, *, reset_engine: bool = True, clear_human_bc: bool = True) -> None:
        self._clear_ppo_rollout()
        self.replay = ReplayBuffer(20000)
        if clear_human_bc:
            self.human_bc = HumanBCBuffer(10000)
        self.step_count = 0
        self.episode = 0
        self.episode_step = 0
        self.last_reward = 0.0
        self.episode_reward = 0.0
        self.human_transitions = 0
        self.total_transitions = 0
        self.policy_loss = 0.0
        self.value_loss = 0.0
        self.bc_loss = 0.0
        self.user_data_loss = 0.0
        self.user_data_samples = 0
        self._metrics_curve.clear()
        self._best_reward = None
        self._td3_step_counter = 0
        if reset_engine and self.engine is not None:
            self._reset_engine_episode(training=self.mode == "training")

    def on_robot_changed(self, robot: RobotSpec) -> None:
        if self.engine is None:
            return
        if self.step_count > 0:
            try:
                self.archive_current_run(reason="robot_changed")
            except Exception as exc:
                logger.warning("History archive failed on robot change: %s", exc)
        with self._lock:
            self._active_robot_snap = robot.model_copy(deep=True)
            self._active_env_snap = self.engine.env.model_copy(deep=True)
            self.current_run_id = self._new_run_id()
            self.adaptive_ctrl.set_context(
                robot=robot,
                env=self.engine.env,
                task=self.config.task,
                policy=None,
            )
            self._apply_config_control_overrides(self.config)
            self._rebuild_networks(self.engine.obs_dim, self.engine.action_dim)
            self._reset_training_state(reset_engine=True, clear_human_bc=True)

    def on_env_changed(self, env: EnvironmentSpec) -> None:
        if self.engine is None:
            return
        if self.step_count > 0:
            try:
                self.archive_current_run(reason="env_changed")
            except Exception as exc:
                logger.warning("History archive failed on env change: %s", exc)
        with self._lock:
            self._active_env_snap = env.model_copy(deep=True)
            self.current_run_id = self._new_run_id()
            self.adaptive_ctrl.set_context(
                robot=self.engine.robot,
                env=env,
                task=self.config.task,
                policy=None,
            )
            self._apply_config_control_overrides(self.config)
            self._rebuild_networks(self.engine.obs_dim, self.engine.action_dim)
            self._reset_training_state(reset_engine=True, clear_human_bc=True)

    def register_ws_callback(self, cb: Callable[[Dict[str, Any]], Any]) -> None:
        if cb not in self._ws_callbacks:
            self._ws_callbacks.append(cb)

    def unregister_ws_callback(self, cb: Callable[[Dict[str, Any]], Any]) -> None:
        if cb in self._ws_callbacks:
            self._ws_callbacks.remove(cb)

    def _emit_frame(self, frame: Dict[str, Any]) -> None:
        for cb in list(self._ws_callbacks):
            try:
                cb(frame)
            except Exception:
                continue

    # --- Networks ---

    def _rebuild_networks(self, obs_dim: int, action_dim: int) -> None:
        self.obs_dim = int(obs_dim)
        self.action_dim = int(action_dim)

        decision = resolve_model_selection(
            rl_config=self.config,
            requested_device=self.config.device,
            target_sim_hz=int(self.config.target_sim_hz),
            robot=self.engine.robot if self.engine is not None else None,
        )
        self.active_model_decision = decision
        if decision.family in ("neural_policy", "decision_model"):
            effective_pt = decision.model_id
            if self.config.policy_type != effective_pt:
                self.config.policy_type = effective_pt  # type: ignore[assignment]
            dev_req = self.config.device
            if dev_req == "auto":
                dev_req = "cpu" if decision.device == "npu" else decision.device
            self.device = select_device(dev_req)
        else:
            effective_pt = self.config.policy_type
            self.device = select_device(self.config.device)

        torch.manual_seed(int(self.config.seed))

        from backend.control.dynamic_controller import is_aerial_control_robot

        use_cp = bool(
            self.config.use_control_prior
            and self.engine is not None
            and is_aerial_control_robot(self.engine.robot)
        )
        ctrl_mode = self.engine.robot.control_mode if self.engine is not None else "ctbr"
        lidar_max = float(self.engine.robot.sensors.lidar_max_range_m) if self.engine is not None else 25.0
        lidar_fov = float(self.engine.robot.sensors.lidar_fov_deg) if self.engine is not None else 360.0
        res_scale = (
            float(self.config.control_prior_residual_scale)
            if ("control_prior_residual_scale" in self.config.model_fields_set or not self.config.adaptive_control_enabled)
            else float(self.adaptive_ctrl.current_config.residual_scale)
        )
        ctrl_cfg_arg = (
            self.adaptive_ctrl.current_config
            if bool(self.config.adaptive_control_enabled)
            else None
        )

        self.policy = build_policy(
            effective_pt,
            self.obs_dim,
            self.action_dim,
            hidden_dims=list(self.config.hidden_dims or [128, 128]),
            use_control_prior=use_cp,
            control_mode=ctrl_mode,
            residual_scale=res_scale,
            lidar_max_range_m=lidar_max,
            lidar_fov_deg=lidar_fov,
            control_config=ctrl_cfg_arg,
        ).to(self.device)
        self.control_prior_active = use_cp
        self._policy_deployment = (
            policy_deployment(self.engine.robot, self.obs_dim, self.action_dim) if self.engine is not None else None
        )
        self._deployment_start_updates = self.local_train_updates
        self._deployment_pretrained = False

        if use_cp:
            self._obs_rms_tracker = RunningMeanStd(shape=(self.obs_dim,), epsilon=64.0)
            self._obs_rms = {
                "mean": self._obs_rms_tracker.mean.astype(np.float32),
                "std": self._obs_rms_tracker.std.astype(np.float32),
            }
            if hasattr(self.policy, "set_obs_normalization"):
                self.policy.set_obs_normalization(self._obs_rms["mean"], self._obs_rms["std"])
        else:
            self._obs_rms_tracker = None
            self._obs_rms = None

        self.target_policy = copy.deepcopy(self.policy).to(self.device).eval()

        self.critic = TwinQCritic(self.obs_dim, self.action_dim, hidden_dims=list(self.config.hidden_dims or [128, 128])).to(self.device)
        self.target_critic = copy.deepcopy(self.critic).to(self.device).eval()

        lr = max(1e-6, float(self.config.learning_rate))
        self.actor_opt = torch.optim.Adam(self.policy.parameters(), lr=lr)
        self.critic_opt = torch.optim.Adam(self.critic.parameters(), lr=lr)
        self._user_adapter_opt = None
        if bool(self.config.user_data_enabled):
            try:
                self.user_cotrainer.sync_datasets(
                    self.external_data,
                    self.obs_dim,
                    self.action_dim,
                    self.device,
                )
                self.active_user_datasets = self.user_cotrainer.active_count()
                adapter_params = list(self.user_cotrainer.parameters())
                if adapter_params:
                    self._user_adapter_opt = torch.optim.Adam(adapter_params, lr=lr)
            except Exception:
                self.active_user_datasets = 0

        self.log_alpha = torch.zeros(1, device=self.device, requires_grad=True)
        self.alpha_opt = torch.optim.Adam([self.log_alpha], lr=lr)

        self._clear_ppo_rollout()
        self.replay = ReplayBuffer(20000)
        self.eval_policy_active = False
        self.loaded_policy_path = None
        self._loaded_lidar_fov_deg = None
        self._weight_generation += 1
        self.refresh_compute_budget(apply_quotas=False)

    def _clear_ppo_rollout(self) -> None:
        self._ppo_obs.clear()
        self._ppo_act.clear()
        self._ppo_logp.clear()
        self._ppo_rew.clear()
        self._ppo_val.clear()
        self._ppo_done.clear()

    # --- Control & Config ---

    def update_config(self, new_cfg: RLConfig) -> RLConfig:
        with self._lock:
            task_changed = str(new_cfg.task) != str(self.config.task)
            adaptive_changed = bool(new_cfg.adaptive_control_enabled) != bool(self.config.adaptive_control_enabled)
            selection_changed = (
                new_cfg.model_selection_mode != self.config.model_selection_mode
                or new_cfg.selected_model_id != self.config.selected_model_id
            )
            keep_existing_auto_pt = (
                self.policy is not None
                and new_cfg.model_selection_mode == "auto"
                and "policy_type" not in new_cfg.model_fields_set
                and not new_cfg.selected_model_id
                and self.config.model_selection_mode == "auto"
                and not self.config.selected_model_id
            )
            target_pt = self.config.policy_type if keep_existing_auto_pt else new_cfg.policy_type
            arch_changed = (
                target_pt != self.config.policy_type
                or selection_changed
                or list(new_cfg.hidden_dims) != list(self.config.hidden_dims)
                or new_cfg.device != self.config.device
                or bool(new_cfg.use_control_prior) != bool(self.config.use_control_prior)
            )
            self.config = new_cfg
            if keep_existing_auto_pt:
                self.config.policy_type = target_pt

            self.adaptive_ctrl.adaptive_enabled = bool(new_cfg.adaptive_control_enabled)
            if (task_changed or adaptive_changed) and self.engine is not None:
                self.adaptive_ctrl.set_context(
                    robot=self.engine.robot,
                    env=self.engine.env,
                    task=new_cfg.task,
                    policy=(None if arch_changed else (self.policy if bool(new_cfg.adaptive_control_enabled) else None)),
                )
            if new_cfg.control_config:
                self._apply_config_control_overrides(new_cfg)
                if not arch_changed and self.policy is not None:
                    self.adaptive_ctrl._apply_to_policy(self.policy, self.adaptive_ctrl.current_config)

            if arch_changed and self.engine is not None:
                self._rebuild_networks(self.engine.obs_dim, self.engine.action_dim)
                self._reset_training_state(reset_engine=True, clear_human_bc=True)
            elif self.actor_opt is not None:
                lr_val = max(1e-6, float(new_cfg.learning_rate))
                for pg in self.actor_opt.param_groups:
                    pg["lr"] = lr_val
                if self.critic_opt is not None:
                    for pg in self.critic_opt.param_groups:
                        pg["lr"] = lr_val
                if self._user_adapter_opt is not None:
                    for pg in self._user_adapter_opt.param_groups:
                        pg["lr"] = lr_val
            return self.config

    def set_manual_control(
        self,
        active: bool,
        throttle: float = 0.0,
        pitch: float = 0.0,
        roll: float = 0.0,
        yaw: float = 0.0,
        sticky: bool = False,
    ) -> None:
        self.manual_state.update({
            "active": bool(active),
            "sticky": bool(sticky),
            "throttle": float(np.clip(throttle, -1.0, 1.0)),
            "pitch": float(np.clip(pitch, -1.0, 1.0)),
            "roll": float(np.clip(roll, -1.0, 1.0)),
            "yaw": float(np.clip(yaw, -1.0, 1.0)),
        })

    def trigger_incident(self, incident_id: Optional[str] = None, incident_type: Optional[str] = None) -> Optional[Dict[str, Any]]:
        if self.engine is None:
            return None
        with self._lock:
            return self.engine.trigger_incident(incident_id=incident_id, incident_type=incident_type)

    def reset_episode(self) -> None:
        if self.engine is None:
            return
        with self._lock:
            self._reset_engine_episode(training=self.mode == "training")
            self.episode_step = 0
            self.episode_reward = 0.0

    # --- RL Gradient Updates ---

    def _compute_bc_loss_term(self, batch_size: int = 32) -> Optional[torch.Tensor]:
        if self.policy is None or len(self.human_bc) == 0:
            return None
        h_obs_np, h_act_np = self.human_bc.sample(batch_size)
        if self._obs_rms is not None:
            h_obs_np = normalize_obs_with_stats(h_obs_np, self._obs_rms)
        h_obs = torch.as_tensor(h_obs_np, dtype=torch.float32, device=self.device)
        h_act = torch.as_tensor(h_act_np, dtype=torch.float32, device=self.device)
        pred_mean, _ = self.policy(h_obs)
        return F.mse_loss(pred_mean, h_act)

    def update_ppo(self) -> Tuple[float, float, float]:
        """Run PPO update with GAE + clipped surrogate + value + entropy + human BC term."""
        if self.policy is None or self.actor_opt is None or len(self._ppo_obs) < 2:
            return self.policy_loss, self.value_loss, self.bc_loss

        obs_raw_np = np.stack(self._ppo_obs, axis=0)
        obs_norm_np = normalize_obs_with_stats(obs_raw_np, self._obs_rms) if self._obs_rms is not None else obs_raw_np
        obs_t = torch.as_tensor(obs_norm_np, dtype=torch.float32, device=self.device)
        act_t = torch.as_tensor(np.stack(self._ppo_act, axis=0), dtype=torch.float32, device=self.device)
        old_logp_t = torch.as_tensor(self._ppo_logp, dtype=torch.float32, device=self.device)
        rewards = np.asarray(self._ppo_rew, dtype=np.float32)
        values = np.asarray(self._ppo_val, dtype=np.float32)
        dones = np.asarray(self._ppo_done, dtype=np.float32)

        # Bootstrap last value with frozen rollout normalization, then refresh stats
        with torch.no_grad():
            last_obs = self._last_obs if self._last_obs is not None else self._ppo_obs[-1]
            last_norm = normalize_obs_with_stats(last_obs, self._obs_rms) if self._obs_rms is not None else last_obs
            _, last_v = self.policy(torch.as_tensor(last_norm, dtype=torch.float32, device=self.device).unsqueeze(0))
            next_val = float(last_v.item())

        gamma = float(self.config.gamma)
        lam = float(self.config.gae_lambda)
        adv = np.zeros_like(rewards)
        gae = 0.0
        for t in reversed(range(len(rewards))):
            nv = next_val if t == len(rewards) - 1 else values[t + 1]
            delta = rewards[t] + gamma * nv * (1.0 - dones[t]) - values[t]
            gae = delta + gamma * lam * (1.0 - dones[t]) * gae
            adv[t] = gae
        returns_np = adv + values
        adv_t = torch.as_tensor(adv, dtype=torch.float32, device=self.device)
        adv_t = (adv_t - adv_t.mean()) / (adv_t.std(unbiased=False) + 1e-6)
        ret_t = torch.as_tensor(returns_np, dtype=torch.float32, device=self.device)

        clip_eps = float(self.config.clip_ratio)
        ent_coef = float(self.config.entropy_coef)
        val_coef = float(self.config.value_coef)
        bc_w = float(self.config.bc_coef)

        n = obs_t.shape[0]
        bs = max(8, min(int(self.config.batch_size), n))
        p_losses, v_losses, bc_losses = [], [], []

        for _ in range(3):
            perm = torch.randperm(n, device=self.device)
            for start in range(0, n, bs):
                idx = perm[start : start + bs]
                new_logp, entropy, pred_v = self.policy.evaluate_actions(obs_t[idx], act_t[idx])
                ratio = torch.exp(torch.clamp(new_logp - old_logp_t[idx], -10.0, 10.0))
                surr1 = ratio * adv_t[idx]
                surr2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv_t[idx]
                p_loss = -torch.min(surr1, surr2).mean()
                v_loss = F.mse_loss(pred_v, ret_t[idx])
                total_loss = p_loss + val_coef * v_loss - ent_coef * entropy.mean()

                bc_val = 0.0
                if bc_w > 0.0 and len(self.human_bc) > 0:
                    bc_term = self._compute_bc_loss_term(min(bs, len(self.human_bc)))
                    if bc_term is not None:
                        total_loss = total_loss + bc_w * bc_term
                        bc_val = float(bc_term.item())

                u_term = self._compute_user_loss_term(critic=None)
                if u_term is not None:
                    total_loss = total_loss + float(self.config.user_data_weight) * u_term

                self.actor_opt.zero_grad()
                if self._user_adapter_opt is not None:
                    self._user_adapter_opt.zero_grad()
                total_loss.backward()
                torch.nn.utils.clip_grad_norm_(self.policy.parameters(), 0.5)
                if self._user_adapter_opt is not None:
                    torch.nn.utils.clip_grad_norm_(self.user_cotrainer.parameters(), 0.5)
                self.actor_opt.step()
                if self._user_adapter_opt is not None:
                    self._user_adapter_opt.step()

                p_losses.append(float(p_loss.item()))
                v_losses.append(float(v_loss.item()))
                bc_losses.append(bc_val)

        self._clear_ppo_rollout()
        if self._obs_rms_tracker is not None and obs_raw_np.shape[0] > 0:
            self._obs_rms_tracker.update(obs_raw_np)
            self._obs_rms = {
                "mean": self._obs_rms_tracker.mean.astype(np.float32),
                "std": self._obs_rms_tracker.std.astype(np.float32),
            }
            if hasattr(self.policy, "set_obs_normalization"):
                self.policy.set_obs_normalization(self._obs_rms["mean"], self._obs_rms["std"])
        self.policy_loss = float(np.mean(p_losses)) if p_losses else 0.0
        self.value_loss = float(np.mean(v_losses)) if v_losses else 0.0
        self.bc_loss = float(np.mean(bc_losses)) if bc_losses else 0.0
        if self.config.adaptive_control_enabled:
            self.adaptive_ctrl.sync_from_policy(self.policy)
        return self.policy_loss, self.value_loss, self.bc_loss

    def update_sac(self) -> Tuple[float, float, float]:
        """Run one SAC gradient step (twin Q + target soft-update + auto alpha + human BC)."""
        if (
            self.policy is None
            or self.critic is None
            or self.target_critic is None
            or self.actor_opt is None
            or self.critic_opt is None
            or self.log_alpha is None
            or self.alpha_opt is None
            or len(self.replay) < 8
        ):
            return self.policy_loss, self.value_loss, self.bc_loss

        bs = min(int(self.config.batch_size), len(self.replay))
        obs_np, act_np, rew_np, nobs_np, done_np = self.replay.sample(bs)
        obs = torch.as_tensor(obs_np, device=self.device)
        act = torch.as_tensor(act_np, device=self.device)
        rew = torch.as_tensor(rew_np, device=self.device)
        nobs = torch.as_tensor(nobs_np, device=self.device)
        done = torch.as_tensor(done_np, device=self.device)

        alpha = torch.exp(self.log_alpha.detach())
        gamma = float(self.config.gamma)
        tau = 0.005

        with torch.no_grad():
            n_dist, _, _ = self.policy.get_distribution(nobs)
            n_raw = n_dist.rsample()
            n_act = torch.tanh(n_raw)
            n_logp = (n_dist.log_prob(n_raw) - torch.log(1.0 - n_act.pow(2) + 1e-6)).sum(dim=-1)
            tq1, tq2 = self.target_critic(nobs, n_act)
            target_q = rew + gamma * (1.0 - done) * (torch.min(tq1, tq2) - alpha * n_logp)

        q1, q2 = self.critic(obs, act)
        q_loss = F.mse_loss(q1, target_q) + F.mse_loss(q2, target_q)
        self.critic_opt.zero_grad()
        q_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.critic.parameters(), 1.0)
        self.critic_opt.step()

        dist, _, _ = self.policy.get_distribution(obs)
        raw_a = dist.rsample()
        pi_a = torch.tanh(raw_a)
        logp = (dist.log_prob(raw_a) - torch.log(1.0 - pi_a.pow(2) + 1e-6)).sum(dim=-1)
        pq1, pq2 = self.critic(obs, pi_a)
        p_loss = (alpha * logp - torch.min(pq1, pq2)).mean()

        bc_val = 0.0
        bc_w = float(self.config.bc_coef)
        if bc_w > 0.0 and len(self.human_bc) > 0:
            bc_term = self._compute_bc_loss_term(min(bs, len(self.human_bc)))
            if bc_term is not None:
                p_loss = p_loss + bc_w * bc_term
                bc_val = float(bc_term.item())

        u_term = self._compute_user_loss_term(critic=self.critic)
        if u_term is not None:
            p_loss = p_loss + float(self.config.user_data_weight) * u_term

        self.actor_opt.zero_grad()
        if self._user_adapter_opt is not None:
            self._user_adapter_opt.zero_grad()
        p_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.policy.parameters(), 1.0)
        if self._user_adapter_opt is not None:
            torch.nn.utils.clip_grad_norm_(self.user_cotrainer.parameters(), 1.0)
        self.actor_opt.step()
        if self._user_adapter_opt is not None:
            self._user_adapter_opt.step()

        # Auto temperature alpha
        target_entropy = -float(self.action_dim)
        alpha_loss = -(self.log_alpha * (logp + target_entropy).detach()).mean()
        self.alpha_opt.zero_grad()
        alpha_loss.backward()
        self.alpha_opt.step()

        # Soft target update
        with torch.no_grad():
            for tp, p in zip(self.target_critic.parameters(), self.critic.parameters()):
                tp.data.mul_(1.0 - tau).add_(tau * p.data)

        self.policy_loss = float(p_loss.item())
        self.value_loss = float(q_loss.item())
        self.bc_loss = bc_val
        if self.config.adaptive_control_enabled:
            self.adaptive_ctrl.sync_from_policy(self.policy)
        return self.policy_loss, self.value_loss, self.bc_loss

    def update_td3(self) -> Tuple[float, float, float]:
        """Run one TD3 step (twin Q + target policy smoothing + delayed actor + human BC)."""
        if (
            self.policy is None
            or self.target_policy is None
            or self.critic is None
            or self.target_critic is None
            or self.actor_opt is None
            or self.critic_opt is None
            or len(self.replay) < 8
        ):
            return self.policy_loss, self.value_loss, self.bc_loss

        bs = min(int(self.config.batch_size), len(self.replay))
        obs_np, act_np, rew_np, nobs_np, done_np = self.replay.sample(bs)
        obs = torch.as_tensor(obs_np, device=self.device)
        act = torch.as_tensor(act_np, device=self.device)
        rew = torch.as_tensor(rew_np, device=self.device)
        nobs = torch.as_tensor(nobs_np, device=self.device)
        done = torch.as_tensor(done_np, device=self.device)

        with torch.no_grad():
            noise = (torch.randn_like(act) * 0.2).clamp(-0.5, 0.5)
            n_act = (self.target_policy.actor_only(nobs) + noise).clamp(-1.0, 1.0)
            tq1, tq2 = self.target_critic(nobs, n_act)
            target_q = rew + float(self.config.gamma) * (1.0 - done) * torch.min(tq1, tq2)

        q1, q2 = self.critic(obs, act)
        q_loss = F.mse_loss(q1, target_q) + F.mse_loss(q2, target_q)
        self.critic_opt.zero_grad()
        q_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.critic.parameters(), 1.0)
        self.critic_opt.step()

        self._td3_step_counter += 1
        bc_val = self.bc_loss
        if self._td3_step_counter % 2 == 0:
            pi_a = self.policy.actor_only(obs)
            pq1, _ = self.critic(obs, pi_a)
            p_loss = -pq1.mean()
            if float(self.config.bc_coef) > 0.0 and len(self.human_bc) > 0:
                bc_term = self._compute_bc_loss_term(min(bs, len(self.human_bc)))
                if bc_term is not None:
                    p_loss = p_loss + float(self.config.bc_coef) * bc_term
                    bc_val = float(bc_term.item())
            u_term = self._compute_user_loss_term(critic=self.critic)
            if u_term is not None:
                p_loss = p_loss + float(self.config.user_data_weight) * u_term
            self.actor_opt.zero_grad()
            if self._user_adapter_opt is not None:
                self._user_adapter_opt.zero_grad()
            p_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.policy.parameters(), 1.0)
            if self._user_adapter_opt is not None:
                torch.nn.utils.clip_grad_norm_(self.user_cotrainer.parameters(), 1.0)
            self.actor_opt.step()
            if self._user_adapter_opt is not None:
                self._user_adapter_opt.step()
            with torch.no_grad():
                for tp, p in zip(self.target_critic.parameters(), self.critic.parameters()):
                    tp.data.mul_(0.995).add_(0.005 * p.data)
                for tp, p in zip(self.target_policy.parameters(), self.policy.parameters()):
                    tp.data.mul_(0.995).add_(0.005 * p.data)
            self.policy_loss = float(p_loss.item())
            if self.config.adaptive_control_enabled:
                self.adaptive_ctrl.sync_from_policy(self.policy)

        self.value_loss = float(q_loss.item())
        self.bc_loss = bc_val
        return self.policy_loss, self.value_loss, self.bc_loss

    def update_bc_dagger(self) -> Tuple[float, float, float]:
        """Run supervised BC / interactive DAgger update on human demos + BYOD user datasets."""
        if self.policy is None or self.actor_opt is None:
            return self.policy_loss, self.value_loss, self.bc_loss
        bs = max(8, int(self.config.batch_size))
        total_loss: Optional[torch.Tensor] = None
        bc_val = self.bc_loss
        if len(self.human_bc) > 0:
            bc_term = self._compute_bc_loss_term(min(bs, len(self.human_bc)))
            if bc_term is not None:
                total_loss = bc_term
                bc_val = float(bc_term.item())
        u_term = self._compute_user_loss_term(critic=None)
        if u_term is not None:
            weighted_u = float(self.config.user_data_weight) * u_term
            total_loss = weighted_u if total_loss is None else (total_loss + weighted_u)
        if total_loss is None:
            return self.policy_loss, self.value_loss, self.bc_loss
        self.actor_opt.zero_grad()
        if self._user_adapter_opt is not None:
            self._user_adapter_opt.zero_grad()
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.policy.parameters(), 1.0)
        if self._user_adapter_opt is not None:
            torch.nn.utils.clip_grad_norm_(self.user_cotrainer.parameters(), 1.0)
        self.actor_opt.step()
        if self._user_adapter_opt is not None:
            self._user_adapter_opt.step()
        self.policy_loss = float(total_loss.item())
        self.value_loss = 0.0
        self.bc_loss = bc_val
        if self.config.adaptive_control_enabled:
            self.adaptive_ctrl.sync_from_policy(self.policy)
        return self.policy_loss, self.value_loss, self.bc_loss

    # --- Single Sim/Train Step ---

    def step_once(self, dt: float = FIXED_CONTROL_DT, train_enabled: bool = True) -> Dict[str, Any]:
        """Advance physics by 1 frame, compute reward, record dataset, and update policy."""
        if self.is_remote_ssh_active():
            raise RuntimeError(
                "Local simulation/training step blocked: SSH remote execution mode is active (0% local compute)."
            )
        assert self.engine is not None, "PhysicsEngine not bound"
        with self._lock:
            if self._last_obs is None:
                self._reset_engine_episode(training=train_enabled)

            obs = self._last_obs
            policy_obs = normalize_obs_with_stats(obs, self._obs_rms) if self._obs_rms is not None else obs
            m = self.manual_state
            manual_active = bool(self.config.human_override_enabled and (m.get("active") or m.get("sticky")))
            t_infer_start = time.perf_counter()

            if manual_active:
                manual_dict = {
                    "throttle": float(m.get("throttle", 0.0)),
                    "pitch": float(m.get("pitch", 0.0)),
                    "roll": float(m.get("roll", 0.0)),
                    "yaw": float(m.get("yaw", 0.0)),
                }
                act_np = self.engine.mixer.manual_to_action(
                    manual_dict["throttle"], manual_dict["pitch"], manual_dict["roll"], manual_dict["yaw"]
                ).astype(np.float32)
                logp_val = 0.0
                val_est = 0.0
                if self.policy is not None:
                    with torch.no_grad():
                        obs_t = torch.as_tensor(policy_obs, dtype=torch.float32, device=self.device).unsqueeze(0)
                        lp, _, v = self.policy.evaluate_actions(
                            obs_t, torch.as_tensor(act_np, dtype=torch.float32, device=self.device).unsqueeze(0)
                        )
                        logp_val = float(lp.item())
                        val_est = float(v.item())
                control_source = "human_override"
                self.human_bc.push(obs, act_np)
                if self.config.adaptive_control_enabled:
                    pre_state = self.engine.get_state_dict()
                    self.adaptive_ctrl.apply_user_override_nudge(
                        throttle=manual_dict["throttle"],
                        pitch=manual_dict["pitch"],
                        roll=manual_dict["roll"],
                        yaw=manual_dict["yaw"],
                        state_dict=pre_state,
                        dt=FIXED_CONTROL_DT,
                        policy=self.policy,
                    )
            else:
                manual_dict = None
                eval_preview = (not train_enabled) and (self.mode == "preview") and self.eval_policy_active
                if self.policy is not None and (train_enabled or eval_preview):
                    with torch.no_grad():
                        obs_t = torch.as_tensor(policy_obs, dtype=torch.float32, device=self.device).unsqueeze(0)
                        a_t, lp_t, v_t = self.policy.act(obs_t, deterministic=eval_preview)
                        act_np = a_t.squeeze(0).cpu().numpy().astype(np.float32)
                        logp_val = float(lp_t.item())
                        val_est = float(v_t.item())
                    control_source = "ai_policy"
                else:
                    act_np = np.zeros(self.engine.action_dim, dtype=np.float32)
                    logp_val = 0.0
                    val_est = 0.0
                    control_source = "idle"

            measured_infer_ms = (time.perf_counter() - t_infer_start) * 1000.0
            next_obs, state_dict = self.engine.step(act_np, dt=dt, manual_override=manual_dict, fixed_step=True)
            self.local_step_executions += 1

            # Req #8: Update thermal throttling hook & enforce per-task onboard compute budget
            cb_telemetry: Optional[Dict[str, Any]] = None
            if self.compute_budget_enforcer is None:
                self.refresh_compute_budget(apply_quotas=False)
            if self.compute_budget_enforcer is not None:
                self.compute_budget_enforcer.update_thermal_throttle(
                    extract_thermal_throttle_multiplier(state_dict)
                )
                cb_telemetry = self.compute_budget_enforcer.measure_and_enforce_step(
                    measured_infer_ms,
                    enforce_wall_sleep=False,
                )
            if cb_telemetry is not None:
                state_dict["compute_budget"] = cb_telemetry
            is_marine = self.engine.robot.category in ("auv_underwater", "usv_surface")
            reward, reward_components = compute_reward(
                marine_reward_default(self.config.reward) if is_marine else self.config.reward,
                prev_dist_goal=self._prev_dist_goal,
                state_dict=state_dict,
                bounds_m=self.engine.env.bounds_m,
                robot_category=self.engine.robot.category,
            )
            self._prev_dist_goal = float(state_dict.get("dist_goal_m", 0.0))
            crashed = bool(state_dict.get("crashed", False))
            task_completed = bool(state_dict.get("task_completed", False))
            timeout = bool(
                train_enabled
                and (is_marine or bool(self.config.reset_on_timeout))
                and (self.episode_step + 1 >= int(self.config.max_episode_steps))
            )
            done = crashed or task_completed or timeout

            self.step_count += 1
            self.episode_step += 1
            self.last_reward = reward
            self.episode_reward += reward
            if self._best_reward is None or self.episode_reward > self._best_reward:
                self._best_reward = float(self.episode_reward)

            phys = self.engine.env.physics
            base_delay_ms = (
                float(getattr(phys, "action_delay_ms", 0.0) or 0.0)
                + float(getattr(phys, "obs_delay_ms", 0.0) or 0.0)
            )
            enforced_infer_ms = float(cb_telemetry.get("effective_latency_ms", 0.0)) if cb_telemetry else 0.0
            self.sim2real_latency_ms = round(base_delay_ms + enforced_infer_ms, 2)

            if train_enabled:
                self.replay.push(obs, act_np, reward, next_obs, done)
                algo = self.config.algorithm.lower()
                if algo == "ppo":
                    self._ppo_obs.append(obs.astype(np.float32))
                    self._ppo_act.append(act_np.astype(np.float32))
                    self._ppo_logp.append(logp_val)
                    self._ppo_rew.append(float(reward))
                    self._ppo_val.append(val_est)
                    self._ppo_done.append(1.0 if done else 0.0)
                    rollout_cap = max(16, int(self.config.rollout_steps))
                    if len(self._ppo_obs) >= rollout_cap or (done and len(self._ppo_obs) >= 16):
                        self.update_ppo()
                        self.local_train_updates += 1
                elif algo == "sac":
                    if len(self.replay) >= max(16, int(self.config.batch_size) // 2):
                        self.update_sac()
                        self.local_train_updates += 1
                elif algo == "td3":
                    if len(self.replay) >= max(16, int(self.config.batch_size) // 2):
                        self.update_td3()
                        self.local_train_updates += 1
                elif algo == "bc_dagger":
                    if self.step_count % 4 == 0 and (
                        len(self.human_bc) >= 4
                        or (bool(self.config.user_data_enabled) and self._sync_user_cotrainer())
                    ):
                        self.update_bc_dagger()
                        self.local_train_updates += 1

            if train_enabled or manual_active:
                self.total_transitions += 1
                if control_source == "human_override":
                    self.human_transitions += 1
                self.dataset.record({
                    "step": self.step_count,
                    "episode": self.episode,
                    "episode_step": self.episode_step,
                    "timestamp": round(time.time(), 4),
                    "control_source": control_source,
                    "reward": round(float(reward), 5),
                    "episode_reward": round(float(self.episode_reward), 4),
                    "policy_loss": round(float(self.policy_loss), 6),
                    "value_loss": round(float(self.value_loss), 6),
                    "bc_loss": round(float(self.bc_loss), 6),
                    "user_data_loss": round(float(self.user_data_loss), 6),
                    "action": [round(float(x), 4) for x in act_np],
                    "obs": [round(float(x), 4) for x in obs],
                    "position": state_dict["position"],
                    "velocity": state_dict["velocity"],
                    "acceleration": state_dict.get("acceleration", [0.0, 0.0, 0.0]),
                    "quaternion": state_dict["quaternion"],
                    "angular_velocity": state_dict["angular_velocity"],
                    "motor_rpms": state_dict["motor_rpms"],
                    "lidar_ranges": state_dict["lidar_ranges"],
                    "min_lidar_m": state_dict["min_lidar_m"],
                    "dist_goal_m": state_dict["dist_goal_m"],
                    "power_w": state_dict["power_w"],
                    "crashed": crashed,
                    "crash_reason": state_dict.get("crash_reason", ""),
                    "in_water": bool(state_dict.get("in_water", False)),
                    "task_completed": bool(state_dict.get("task_completed", False)),
                    "waypoints_completed": int(state_dict.get("waypoints_completed", 0) or 0),
                    "total_waypoints": int(state_dict.get("total_waypoints", 0) or 0),
                    "dt_s": float(dt),
                    "domain_context": dict(state_dict.get("domain_context") or {}),
                    **({
                        "sensors": state_dict["sensors"],
                        "marine_conditions": dict(self.engine.marine_randomization),
                    } if is_marine else {}),
                })
                if self.step_count % 5 == 0 or done or len(self._metrics_curve) < 20:
                    self._metrics_curve.append({
                        "step": int(self.step_count),
                        "episode": int(self.episode),
                        "reward": round(float(self.last_reward), 4),
                        "episode_reward": round(float(self.episode_reward), 4),
                        "policy_loss": round(float(self.policy_loss), 6),
                        "value_loss": round(float(self.value_loss), 6),
                        "bc_loss": round(float(self.bc_loss), 6),
                        "user_data_loss": round(float(self.user_data_loss), 6),
                    })
                    if len(self._metrics_curve) > 500:
                        self._metrics_curve = self._metrics_curve[::2]

            self._last_obs = next_obs
            is_training = self.mode == "training"
            show_reward = train_enabled or manual_active or (self.mode == "preview" and self.eval_policy_active)
            if timeout and not crashed and not task_completed:
                self.engine._last_events.append(
                    {
                        "kind": "episode_timeout",
                        "reason": "max_episode_steps",
                        "episode": int(self.episode),
                        "episode_step": int(self.episode_step),
                        "max_episode_steps": int(self.config.max_episode_steps),
                    }
                )
            frame = self.engine.get_frame(
                mode=self.mode,
                control_source=control_source,
                step=self.step_count,
                episode=self.episode,
                episode_step=self.episode_step,
                reward=self.last_reward if show_reward else 0.0,
                episode_reward=self.episode_reward if show_reward else 0.0,
                total_transitions=self.total_transitions,
                human_transitions=self.human_transitions,
                policy_loss=self.policy_loss,
                value_loss=self.value_loss,
                bc_loss=self.bc_loss,
                fps=self.fps,
            )
            frame["is_training"] = is_training
            frame["reward_components"] = reward_components if show_reward else {}
            frame["user_data_loss"] = round(float(self.user_data_loss), 6)
            frame["user_data_samples"] = int(self.user_data_samples)
            frame["active_user_datasets"] = int(self.active_user_datasets)
            frame["sim2real_latency_ms"] = float(self.sim2real_latency_ms)
            frame["execution_mode"] = "local"
            frame["local_compute_pct"] = 100.0
            if cb_telemetry is not None:
                frame["compute_budget"] = cb_telemetry

            if train_enabled and self.policy is not None and self.step_count > 0 and self.step_count % 500 == 0:
                try:
                    self.save_checkpoint(tag="auto")
                except Exception as exc:
                    logger.warning("Checkpoint save failed during training: %s", exc)

            if done:
                self.episode += 1
                self.episode_step = 0
                self.episode_reward = 0.0
                self._reset_engine_episode(training=train_enabled)

            return frame

    # --- Async Loop Lifecycle ---

    def _ensure_loop(self) -> None:
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        if self._loop_task is None or self._loop_task.done():
            self._loop_task = loop.create_task(self._run_loop())

    async def _run_loop(self) -> None:
        last_t = time.perf_counter()
        accumulator = 0.0
        while self.mode in ("training", "preview") and not self._stop_event.is_set() and not self.is_remote_ssh_active():
            now = time.perf_counter()
            frame_dt = min(0.1, max(0.0, now - last_t))
            last_t = now
            accumulator += frame_dt

            steps = 0
            try:
                while accumulator >= FIXED_CONTROL_DT and steps < 2:
                    if self.mode not in ("training", "preview") or self._stop_event.is_set() or self.is_remote_ssh_active():
                        break
                    if self.engine is not None:
                        frame = await asyncio.to_thread(
                            self.step_once,
                            FIXED_CONTROL_DT,
                            self.mode == "training",
                        )
                        if self.mode not in ("training", "preview") or self._stop_event.is_set():
                            break
                        self._emit_frame(frame)
                    accumulator -= FIXED_CONTROL_DT
                    steps += 1
                    self.fps = 0.8 * self.fps + 0.2 * min(120.0, 1.0 / max(1e-3, frame_dt))
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.exception("Online RL loop step failed")
                await asyncio.sleep(0.05)
                continue

            if accumulator > 2.0 * FIXED_CONTROL_DT:
                accumulator = 0.0

            await asyncio.sleep(max(0.002, FIXED_CONTROL_DT - accumulator))

    def load_eval_policy(self, artifact_path: str) -> Dict[str, Any]:
        policy, obs_rms, manifest = load_edge_policy(artifact_path)
        expected_obs = self.engine.obs_dim if self.engine is not None else self.obs_dim
        expected_act = self.engine.action_dim if self.engine is not None else self.action_dim
        if policy.obs_dim != expected_obs or policy.action_dim != expected_act:
            raise ValueError(
                f"Loaded policy dims ({policy.obs_dim}, {policy.action_dim}) "
                f"do not match active robot ({expected_obs}, {expected_act})"
            )
        with self._lock:
            self.policy = policy.to(self.device).eval()
            self.target_policy = copy.deepcopy(self.policy).to(self.device).eval()
            lr = max(1e-6, float(self.config.learning_rate))
            self.actor_opt = torch.optim.Adam(self.policy.parameters(), lr=lr)
            self._obs_rms = obs_rms
            self._obs_rms_tracker = None
            self.control_prior_active = hasattr(self.policy, "control_prior")
            if self.control_prior_active and obs_rms is not None and hasattr(self.policy, "set_obs_normalization"):
                self.policy.set_obs_normalization(obs_rms["mean"], obs_rms["std"])
            self.loaded_policy_path = str(Path(artifact_path).expanduser().resolve())
            self.eval_policy_active = True
            self._policy_deployment = manifest.get("deployment")
            self._deployment_start_updates = self.local_train_updates
            self._deployment_pretrained = bool(manifest.get("deployment_trained"))
            self.config.use_control_prior = bool(self.control_prior_active)
            pt = str(manifest.get("policy_type") or manifest.get("architecture") or "").lower()
            if pt in (
                "edge_mlp",
                "edge_gru",
                "lidar_cnn",
                "hf_backbone_adapter",
                "decision_transformer",
                "tcn_decision",
            ):
                self.config.policy_type = pt  # type: ignore[assignment]
                self.config.model_selection_mode = "explicit"
                self.config.selected_model_id = pt
            inferred_h = list(getattr(self.policy, "hidden_dims", []) or [])
            if not inferred_h and isinstance(manifest.get("hidden_dims"), list) and manifest["hidden_dims"]:
                inferred_h = [int(x) for x in manifest["hidden_dims"]]
            if not inferred_h:
                try:
                    from backend.rl.policies import _infer_arch_from_state_dict

                    _, _, _, arch_h = _infer_arch_from_state_dict(
                        self.policy.state_dict(), obs_dim_hint=self.policy.obs_dim
                    )
                    inferred_h = [int(x) for x in arch_h]
                except Exception:
                    pass
            if inferred_h:
                self.config.hidden_dims = [int(x) for x in inferred_h]
            raw_fov = manifest.get("lidar_fov_deg")
            if raw_fov is None:
                raw_fov = getattr(self.policy, "lidar_fov_deg", None)
            self._loaded_lidar_fov_deg = float(raw_fov) if raw_fov is not None else None
            raw_ctrl = manifest.get("control_config")
            if isinstance(raw_ctrl, dict) and raw_ctrl:
                self.adaptive_ctrl.current_config = clamp_control_config(
                    ControlEngineeringConfig.from_dict(raw_ctrl)
                )
                if self.control_prior_active and self.config.adaptive_control_enabled:
                    self.adaptive_ctrl._apply_to_policy(self.policy, self.adaptive_ctrl.current_config)
            elif self.control_prior_active and hasattr(self.policy, "to_control_config"):
                self.adaptive_ctrl.current_config = clamp_control_config(self.policy.to_control_config())
            # Rebuild critic/alpha optimizers cleanly while preserving loaded policy weights & control_config
            self.critic = TwinQCritic(
                self.obs_dim if self.engine is None else self.engine.obs_dim,
                self.action_dim if self.engine is None else self.engine.action_dim,
                hidden_dims=list(self.config.hidden_dims or [128, 128]),
            ).to(self.device)
            self.target_critic = copy.deepcopy(self.critic).to(self.device).eval()
            self.critic_opt = torch.optim.Adam(self.critic.parameters(), lr=lr)
            self.log_alpha = torch.zeros(1, device=self.device, requires_grad=True)
            self.alpha_opt = torch.optim.Adam([self.log_alpha], lr=lr)
            self._weight_generation += 1
            self._reset_training_state(reset_engine=True, clear_human_bc=True)
        return {
            "ok": True,
            "artifact_path": self.loaded_policy_path,
            "policy_type": manifest.get("policy_type", self.config.policy_type),
            "obs_dim": int(expected_obs),
            "action_dim": int(expected_act),
            "has_obs_rms": obs_rms is not None,
            "eval_policy_active": self.eval_policy_active,
            "manifest": manifest,
        }

    def start_eval_preview(self) -> Dict[str, Any]:
        if self.is_remote_ssh_active():
            return self.get_status()
        with self._lock:
            if self.policy is not None:
                self.eval_policy_active = True
        return self.start_preview()

    def _build_checkpoint_payload(self) -> Dict[str, Any]:
        assert self.policy is not None
        fov_deg = (
            float(self._loaded_lidar_fov_deg)
            if (self.eval_policy_active and self._loaded_lidar_fov_deg is not None)
            else (
                float(self.engine.robot.sensors.lidar_fov_deg)
                if self.engine is not None
                else float(getattr(self.policy, "lidar_fov_deg", 360.0))
            )
        )
        ckpt_payload: Dict[str, Any] = {
            "algorithm": self.config.algorithm,
            "policy_type": self.config.policy_type,
            "obs_dim": self.obs_dim,
            "action_dim": self.action_dim,
            "hidden_dims": list(self.config.hidden_dims or [128, 128]),
            "use_control_prior": bool(hasattr(self.policy, "control_prior")),
            "control_mode": str(getattr(self.policy, "control_mode", "ctbr")),
            "control_config": self.adaptive_ctrl.current_config.to_dict(),
            "lidar_fov_deg": fov_deg,
            "step": self.step_count,
            "episode": self.episode,
            "policy_state_dict": {k: v.detach().cpu() for k, v in self.policy.state_dict().items()},
            "user_data_schemas": self.user_cotrainer.export_metadata(),
            "user_adapter_state_dict": {k: v.detach().cpu() for k, v in self.user_cotrainer.state_dict().items()},
            "config": self.config.model_dump(),
            "deployment": self._policy_deployment,
            "deployment_trained": self._deployment_pretrained or self.local_train_updates > self._deployment_start_updates,
        }
        if self._obs_rms is not None:
            ckpt_payload["obs_rms"] = {
                "mean": self._obs_rms["mean"].tolist(),
                "std": self._obs_rms["std"].tolist(),
            }
        return ckpt_payload

    def archive_current_run(self, reason: str = "stop") -> Optional[Dict[str, Any]]:
        """Persist current run into the 5-slot history store when step_count > 0."""
        with self._lock:
            if self.step_count <= 0 or self.engine is None:
                return None
            run_id = self.current_run_id
            robot = (self._active_robot_snap or self.engine.robot).model_copy(deep=True)
            env = (self._active_env_snap or self.engine.env).model_copy(deep=True)
            rl_cfg = self.config.model_copy(deep=True)
            curve = list(self._metrics_curve)
            rewards = [float(p.get("reward", 0.0) or 0.0) for p in curve]
            avg_rew = sum(rewards) / len(rewards) if rewards else float(self.last_reward)
            final_rew = float(self.episode_reward if self.episode_step > 0 else self.last_reward)
            best_rew = float(self._best_reward) if self._best_reward is not None else max(rewards, default=final_rew)
            stats = {
                "steps": int(self.step_count),
                "episodes": int(self.episode),
                "best_reward": round(best_rew, 4),
                "avg_reward": round(avg_rew, 4),
                "final_reward": round(final_rew, 4),
            }
            ckpt_bytes: Optional[bytes] = None
            if self.policy is not None:
                buf = io.BytesIO()
                torch.save(self._build_checkpoint_payload(), buf)
                ckpt_bytes = buf.getvalue()

        try:
            uds_refs = [
                {
                    "id": m.get("id"),
                    "name": m.get("name"),
                    "source_format": m.get("source_format"),
                    "row_count": m.get("row_count"),
                    "obs_dim": m.get("obs_dim"),
                    "action_dim": m.get("action_dim"),
                    "active": m.get("active"),
                    "training_mode": m.get("training_mode"),
                }
                for m in self.external_data.list_datasets()
            ]
        except Exception:
            uds_refs = []

        stats["user_datasets_count"] = len(uds_refs)
        meta = self.history.save_run(
            run_id=run_id,
            robot=robot,
            env=env,
            rl_config=rl_cfg,
            checkpoint_bytes_or_path=ckpt_bytes,
            stats=stats,
            metrics_curve=curve,
            user_datasets=uds_refs,
            reason=reason,
        )
        self._history_count = self.history.count()
        return meta

    def start_new_simulation(
        self,
        *,
        archive_current: bool = True,
        clear_dataset: bool = True,
        reset_robot_pose: bool = True,
        override_cfg: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Archive prior run (if any), reset model weights/buffers/counters fresh, preserve BYOD data."""
        self.mode = "stopped"
        loop_task = self._loop_task
        if loop_task is not None and not loop_task.done():
            loop_task.cancel()

        try:
            self.dataset.flush()
        except Exception:
            pass

        if archive_current and self.step_count > 0:
            try:
                self.archive_current_run(reason="new_simulation")
            except Exception as exc:
                logger.warning("History archive failed before new simulation: %s", exc)

        if override_cfg:
            merged = self.config.model_dump()
            for k, v in override_cfg.items():
                if v is not None and k != "resume":
                    merged[k] = v
            self.config = RLConfig.model_validate(merged)

        with self._lock:
            self._preserve_on_next_start = False
            self.current_run_id = self._new_run_id()
            self.eval_policy_active = False
            self.loaded_policy_path = None
            if self.engine is not None:
                self._active_robot_snap = self.engine.robot.model_copy(deep=True)
                self._active_env_snap = self.engine.env.model_copy(deep=True)
                self.adaptive_ctrl.adaptive_enabled = bool(self.config.adaptive_control_enabled)
                self.adaptive_ctrl.set_context(
                    robot=self.engine.robot,
                    env=self.engine.env,
                    task=self.config.task,
                    policy=None,
                )
                self._apply_config_control_overrides(self.config)
                self._rebuild_networks(self.engine.obs_dim, self.engine.action_dim)
            else:
                self._rebuild_networks(self.obs_dim, self.action_dim)
            self._reset_training_state(reset_engine=reset_robot_pose, clear_human_bc=True)

        if clear_dataset:
            self.dataset.clear()
        return self.get_status()

    def restore_from_history(self, run_id: str) -> Dict[str, Any]:
        """Restore robot, environment, RL config, and model checkpoint from 5-slot history."""
        entry = self.history.load_entry(run_id)
        self.mode = "stopped"
        loop_task = self._loop_task
        if loop_task is not None and not loop_task.done():
            loop_task.cancel()

        robot = RobotSpec(**entry["robot"])
        env = EnvironmentSpec(**entry["env"])
        rl_cfg = RLConfig(**entry["rl_config"])

        with self._lock:
            self.config = rl_cfg
            self.current_run_id = str(entry["meta"]["run_id"])
            if self.engine is not None:
                self.engine.set_robot(robot)
                self.engine.set_environment(env)
                self._active_robot_snap = robot.model_copy(deep=True)
                self._active_env_snap = env.model_copy(deep=True)
                self.adaptive_ctrl.adaptive_enabled = bool(self.config.adaptive_control_enabled)
                self.adaptive_ctrl.set_context(
                    robot=self.engine.robot,
                    env=self.engine.env,
                    task=self.config.task,
                    policy=None,
                )
                self._apply_config_control_overrides(self.config)
                self._rebuild_networks(self.engine.obs_dim, self.engine.action_dim)
            else:
                self._active_robot_snap = robot.model_copy(deep=True)
                self._active_env_snap = env.model_copy(deep=True)
                self._rebuild_networks(self.obs_dim, self.action_dim)

            ckpt_path = entry.get("checkpoint_path")
            if ckpt_path and Path(ckpt_path).is_file() and self.policy is not None:
                ckpt = torch.load(ckpt_path, map_location=self.device, weights_only=False)
                if isinstance(ckpt, dict) and "policy_state_dict" in ckpt:
                    self.policy.load_state_dict(ckpt["policy_state_dict"], strict=False)
                    self.target_policy = copy.deepcopy(self.policy).to(self.device).eval()
                if isinstance(ckpt, dict) and isinstance(ckpt.get("obs_rms"), dict):
                    raw_rms = ckpt["obs_rms"]
                    if "mean" in raw_rms and "std" in raw_rms:
                        self._obs_rms = {
                            "mean": np.asarray(raw_rms["mean"], dtype=np.float32),
                            "std": np.asarray(raw_rms["std"], dtype=np.float32),
                        }
                        if hasattr(self.policy, "set_obs_normalization"):
                            self.policy.set_obs_normalization(self._obs_rms["mean"], self._obs_rms["std"])
                if isinstance(ckpt, dict) and isinstance(ckpt.get("user_adapter_state_dict"), dict):
                    self._sync_user_cotrainer()
                    self.user_cotrainer.load_adapter_state_dict(ckpt["user_adapter_state_dict"])
                if isinstance(ckpt, dict):
                    self.step_count = int(ckpt.get("step", entry["meta"].get("steps", 0)) or 0)
                    self.episode = int(ckpt.get("episode", entry["meta"].get("episodes", 0)) or 0)
                    self._policy_deployment = ckpt.get("deployment")
                    self._deployment_pretrained = bool(ckpt.get("deployment_trained"))
                self.last_checkpoint = str(ckpt_path)
            else:
                self.step_count = int(entry["meta"].get("steps", 0) or 0)
                self.episode = int(entry["meta"].get("episodes", 0) or 0)

            self._metrics_curve = list(entry.get("metrics_curve") or [])
            self._best_reward = float(entry["meta"].get("best_reward", 0.0) or 0.0)
            self._preserve_on_next_start = True
            if self.engine is not None:
                self._last_obs = self.engine.reset()
                self._prev_dist_goal = float(self.engine.get_state_dict().get("dist_goal_m", 10.0))

        return {
            "ok": True,
            "run_id": self.current_run_id,
            "meta": entry["meta"],
            "robot": robot.model_dump(),
            "env": env.model_dump(),
            "rl_config": rl_cfg.model_dump(),
            "status": self.get_status(),
        }

    def _sanitize_and_prepare_for_start(self, candidate_cfg: RLConfig) -> Tuple[RLConfig, List[str]]:
        """Clamp unsafe hyperparams, synthesize missing waypoints, fall back SSH->local, never raise."""
        warnings: List[str] = []
        data = candidate_cfg.model_dump()

        algo = str(data.get("algorithm") or "ppo").strip().lower()
        if algo not in ("ppo", "sac", "td3", "bc_dagger"):
            warnings.append(f"Unsupported algorithm '{algo}' normalized to 'ppo'.")
            algo = "ppo"
        data["algorithm"] = algo

        try:
            lr = float(data.get("learning_rate", 3e-4))
        except (TypeError, ValueError):
            lr = 3e-4
        if not np.isfinite(lr) or lr < 1e-6 or lr > 0.1:
            clamped_lr = 3e-4 if not np.isfinite(lr) else float(np.clip(lr, 1e-6, 0.1))
            warnings.append(f"learning_rate {lr} clamped to {clamped_lr}.")
            data["learning_rate"] = clamped_lr

        try:
            gamma = float(data.get("gamma", 0.99))
        except (TypeError, ValueError):
            gamma = 0.99
        if not np.isfinite(gamma) or gamma < 0.5 or gamma > 0.9999:
            clamped_gamma = 0.99 if not np.isfinite(gamma) else float(np.clip(gamma, 0.5, 0.9999))
            warnings.append(f"gamma {gamma} clamped to {clamped_gamma}.")
            data["gamma"] = clamped_gamma

        try:
            batch_size = int(data.get("batch_size", 64) or 64)
        except (TypeError, ValueError):
            batch_size = 64
        if not 8 <= batch_size <= 4096:
            data["batch_size"] = max(8, min(batch_size, 4096))
            warnings.append(f"Batch size adjusted to {data['batch_size']}.")

        try:
            rollout_steps = int(data.get("rollout_steps", 128) or 128)
        except (TypeError, ValueError):
            rollout_steps = 128
        if not 16 <= rollout_steps <= 65536:
            data["rollout_steps"] = max(16, min(rollout_steps, 65536))
            warnings.append(f"Rollout steps adjusted to {data['rollout_steps']}.")

        hidden_dims = data.get("hidden_dims") or []
        if not 1 <= len(hidden_dims) <= 8 or any(not 1 <= width <= 4096 for width in hidden_dims):
            data["hidden_dims"] = [128, 128]
            warnings.append("Invalid policy layer sizes were replaced with the default architecture.")
        seed = int(data["seed"])
        if not -(2 ** 63) <= seed < 2 ** 64:
            data["seed"] = 42
            warnings.append("Seed was outside the supported range. Using 42.")

        try:
            max_ep = int(data.get("max_episode_steps", 1500) or 1500)
        except (TypeError, ValueError):
            max_ep = 1500
        if max_ep < 32:
            warnings.append(f"max_episode_steps {max_ep} raised to 32.")
            data["max_episode_steps"] = 32

        try:
            num_envs = int(data.get("num_envs", 4) or 4)
        except (TypeError, ValueError):
            num_envs = 4
        if num_envs < 1 or num_envs > 64:
            clamped_envs = int(np.clip(num_envs, 1, 64))
            warnings.append(f"num_envs {num_envs} clamped to {clamped_envs}.")
            data["num_envs"] = clamped_envs

        try:
            hz = int(data.get("target_sim_hz", 30) or 30)
        except (TypeError, ValueError):
            hz = 30
        if hz < 1 or hz > 240:
            clamped_hz = int(np.clip(hz, 1, 240))
            warnings.append(f"target_sim_hz {hz} clamped to {clamped_hz}.")
            data["target_sim_hz"] = clamped_hz

        if data.get("execution_target") == "remote_ssh" and not self.is_remote_ssh_active():
            warnings.append("Remote SSH is not connected; falling back to local execution.")
            data["execution_target"] = "local"

        raw_sel_id = data.get("selected_model_id")
        if (raw_sel_id is not None and not str(raw_sel_id).strip()) or (
            data.get("model_selection_mode") == "explicit" and not str(raw_sel_id or "").strip()
        ):
            data["selected_model_id"] = str(data.get("policy_type") or "edge_mlp").strip() or "edge_mlp"

        # Auto-synthesize 3 waypoints relative to spawn if the active environment has none
        if self.engine is not None and self.engine.robot.category not in ("auv_underwater", "usv_surface") and not self.engine.env.waypoints:
            sp = list(self.engine.env.spawn_position or [0.0, 0.0, 5.0])
            sx, sy = float(sp[0]), float(sp[1])
            sz = float(sp[2]) if len(sp) >= 3 else 5.0
            bounds = list(self.engine.env.bounds_m or [200.0, 200.0, 80.0])
            hx = max(10.0, 0.5 * float(bounds[0]) - 6.0)
            hy = max(10.0, 0.5 * float(bounds[1]) - 6.0)
            z_cap = max(8.0, float(bounds[2]) - 4.0) if len(bounds) >= 3 else 70.0
            offsets = [(12.0, 0.0), (24.0, 8.0), (14.0, 18.0)] if self.engine.robot.category in ("ugv_rover", "quadruped", "humanoid") else [(12.0, 0.0), (22.0, 10.0), (8.0, 20.0)]
            syn_wps: List[List[float]] = []
            for ox, oy in offsets:
                wx = float(np.clip(sx + ox, -hx, hx))
                wy = float(np.clip(sy + oy, -hy, hy))
                th = self.engine.terrain_height(wx, wy)
                if self.engine.robot.category in ("ugv_rover", "quadruped", "humanoid"):
                    wz = float(self.engine._surface_height_at(wx, wy, sz) + self.engine.body_half_height)
                else:
                    wz = float(np.clip(max(sz, th + 3.0), th + 1.5, z_cap))
                syn_wps.append([round(wx, 2), round(wy, 2), round(wz, 2)])
            updated_env = self.engine.env.model_copy(update={"waypoints": syn_wps})
            self.engine.env = updated_env
            self.engine._mission_targets = list(range(len(syn_wps)))
            self.engine.total_waypoints = len(syn_wps)
            self.engine.goal_index = 0
            self.engine._mission_cursor = 0
            self._active_env_snap = updated_env.model_copy(deep=True)
            warnings.append("Environment had no waypoints; auto-synthesized 3 waypoints relative to spawn.")

        sanitized = RLConfig.model_validate(data)
        if self.engine is not None:
            exec_mode = "remote_ssh" if self.is_remote_ssh_active() else "local"
            try:
                val = validate_hardware_model_realism(
                    robot=self.engine.robot,
                    rl_config=sanitized,
                    execution_mode=exec_mode,
                )
                warnings.extend(list(val.warnings or []))
                if val.fit_level == "not_fit" and val.reason:
                    warnings.append(val.reason)
            except Exception:
                pass
            try:
                readiness = validate_training_readiness(
                    robot=self.engine.robot,
                    env=self.engine.env,
                    rl_config=sanitized,
                    ssh_connected=self.is_remote_ssh_active(),
                    ssh_config=get_ssh_runner().get_active_config(),
                    real_world_scene=getattr(self.engine, "_rw_scene", None),
                    execution_mode=exec_mode,
                )
                for issue in readiness.blocking_issues:
                    warnings.append(str(issue.get("message", "")))
                warnings.extend(list(readiness.warnings or []))
            except Exception:
                pass

        dedup: List[str] = []
        for w in warnings:
            ws = str(w).strip()
            if ws and ws not in dedup:
                dedup.append(ws)
        return sanitized, dedup

    def start(self, override_cfg: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        was_stopped = self.mode == "stopped"
        resume_flag = bool((override_cfg or {}).get("resume", False))
        candidate_cfg = self.config
        if override_cfg:
            merged = self.config.model_dump()
            for k, v in override_cfg.items():
                if v is not None and k != "resume":
                    merged[k] = v
            if str(merged.get("algorithm") or "").strip().lower() not in ("ppo", "sac", "td3", "bc_dagger"):
                merged["algorithm"] = "ppo"
            if str(merged.get("execution_target") or "").strip() not in ("local", "remote_ssh"):
                merged["execution_target"] = "local"
            try:
                candidate_cfg = RLConfig.model_validate(merged)
            except Exception:
                candidate_cfg = self.config.model_copy(deep=True)

        # Req #10: NEVER reject Start Online RL — sanitize config & surface advisory warnings only
        candidate_cfg, advisory_warnings = self._sanitize_and_prepare_for_start(candidate_cfg)
        self.update_config(candidate_cfg)

        self._stop_event.clear()

        # Req #3: Pure Remote SSH Execution — ZERO local simulation/training when SSH mode is active
        if self.is_remote_ssh_active():
            ssh = get_ssh_runner()
            ssh_cfg = ssh.get_active_config()
            assert ssh_cfg is not None
            loop_task = self._loop_task
            if loop_task is not None and not loop_task.done():
                loop_task.cancel()
            remote_res = ssh.sync_and_run(
                ssh_cfg,
                self.config,
                robot=self.engine.robot if self.engine is not None else None,
                env=self.engine.env if self.engine is not None else None,
                enforce_realism=False,
            )
            self.mode = "training" if remote_res.get("ok") else "stopped"
            status = self.get_status()
            status["remote_job"] = remote_res
            status["advisory_warnings"] = advisory_warnings
            return status

        if was_stopped:
            if self._preserve_on_next_start:
                self._preserve_on_next_start = False
            elif not resume_flag and (self.step_count > 0 or bool(self.config.fresh_model_on_start)):
                if self.step_count > 0:
                    try:
                        self.archive_current_run(reason="new_start")
                    except Exception as exc:
                        logger.warning("History archive failed at start: %s", exc)
                with self._lock:
                    self.current_run_id = self._new_run_id()
                    self.eval_policy_active = False
                    self.loaded_policy_path = None
                    if self.engine is not None:
                        self._active_robot_snap = self.engine.robot.model_copy(deep=True)
                        self._active_env_snap = self.engine.env.model_copy(deep=True)
                        self._rebuild_networks(self.engine.obs_dim, self.engine.action_dim)
                    else:
                        self._rebuild_networks(self.obs_dim, self.action_dim)
                    self._reset_training_state(reset_engine=True, clear_human_bc=True)

        self.refresh_compute_budget(apply_quotas=True)
        if was_stopped and not resume_flag and self.engine is not None and self.engine.robot.category in ("auv_underwater", "usv_surface"):
            with self._lock:
                self._reset_engine_episode(training=True)
        self.mode = "training"
        self._ensure_loop()
        if self.policy is not None and not self._checkpoint_file_exists():
            try:
                self.save_checkpoint(tag="start")
            except Exception as exc:
                logger.warning("Checkpoint save failed at training start: %s", exc)
        status = self.get_status()
        status["advisory_warnings"] = advisory_warnings
        return status

    def start_preview(self) -> Dict[str, Any]:
        if self.is_remote_ssh_active():
            return self.get_status()
        self._stop_event.clear()
        if self.engine is not None and self.engine.marine_randomization:
            with self._lock:
                self._reset_engine_episode(training=False)
        self.mode = "preview"
        self._ensure_loop()
        return self.get_status()

    def pause(self) -> Dict[str, Any]:
        if self.mode in {"training", "preview"}:
            self.mode = "paused"
            self.dataset.flush()
        return self.get_status()

    def resume(self) -> Dict[str, Any]:
        if self.mode in ("paused", "preview", "stopped"):
            self._stop_event.clear()
            self.mode = "training"
            self._ensure_loop()
        return self.get_status()

    def save_checkpoint(self, tag: str = "manual", *, durable: bool = False) -> str:
        if self.policy is None:
            return ""
        ckpt_name = f"checkpoint_{self.config.algorithm}_{tag}_{int(time.time())}.pt"
        ckpt_path = MODELS_DIR / ckpt_name
        ckpt_payload = self._build_checkpoint_payload()
        if durable:
            pending = ckpt_path.with_suffix(".pt.tmp")
            try:
                with pending.open("xb") as stream:
                    torch.save(ckpt_payload, stream)
                    stream.flush()
                    os.fsync(stream.fileno())
                pending.replace(ckpt_path)
            finally:
                pending.unlink(missing_ok=True)
        else:
            torch.save(ckpt_payload, str(ckpt_path))
        self.last_checkpoint = str(ckpt_path)
        return self.last_checkpoint

    def resume_after_desktop_update(self, mode: str) -> None:
        self.mode = mode
        if mode in {"training", "preview"}:
            self._ensure_loop()

    async def prepare_desktop_update(self) -> str:
        """Drain the current step and persist progress without archiving or resetting the run."""
        previous_mode = self.mode
        if self.mode in {"training", "preview"}:
            self.mode = "paused"

        def persist() -> None:
            with self._lock:
                self.dataset.flush(strict=True)
                if self.policy is not None and self.step_count > 0:
                    self.save_checkpoint(tag=f"update_{uuid.uuid4().hex}", durable=True)

        try:
            if self._loop_task is not None and not self._loop_task.done():
                await asyncio.shield(self._loop_task)
            await asyncio.to_thread(persist)
        except (Exception, asyncio.CancelledError):
            self.resume_after_desktop_update(previous_mode)
            raise
        return previous_mode

    def stop(self, *, reset_simulation: bool = True) -> Dict[str, Any]:
        """Req #5: Immediately cancel local/remote training, halt playback, and reset simulation state."""
        self._stop_event.set()
        self.mode = "stopped"
        loop_task = self._loop_task
        if loop_task is not None and not loop_task.done():
            loop_task.cancel()

        cancelled_jobs: List[str] = []
        if self._cancel_jobs_cb is not None:
            try:
                cancelled_jobs = list(self._cancel_jobs_cb() or [])
            except Exception as exc:
                logger.warning("Background job cancellation failed on stop: %s", exc)

        remote_stopped: Optional[Dict[str, Any]] = None
        ssh = get_ssh_runner()
        if ssh.is_remote_mode_active() or ssh._remote_pid is not None:
            try:
                remote_stopped = ssh.stop_remote()
            except Exception as exc:
                logger.warning("Remote SSH stop failed: %s", exc)

        try:
            self.dataset.flush()
        except Exception as exc:
            logger.warning("Dataset flush failed on stop: %s", exc)
        if self.step_count > 0:
            try:
                self.save_checkpoint(tag="stop")
            except Exception as exc:
                logger.warning("Checkpoint save failed on stop: %s", exc)
            try:
                self.archive_current_run(reason="stop")
            except Exception as exc:
                logger.warning("History archive failed on stop: %s", exc)

        reset_res: Dict[str, Any] = {"reset": False, "state": {}, "frame": {}}
        if reset_simulation:
            with self._lock:
                reset_res = reset_simulation_state(self.engine, self, clear_manual=True)
            if reset_res.get("frame"):
                self._emit_frame(reset_res["frame"])

        status = self.get_status()
        status.update({
            "stopped": True,
            "reset": bool(reset_res.get("reset", False)),
            "state": reset_res.get("state") or {},
            "reset_state": reset_res.get("state") or {},
            "frame": reset_res.get("frame") or {},
            "cancelled_jobs": cancelled_jobs,
            "remote_stopped": remote_stopped,
        })
        return status

    def _latest_checkpoint_path(self) -> Optional[Path]:
        candidates: List[Path] = []
        if self.last_checkpoint:
            p = Path(self.last_checkpoint)
            if p.exists() and p.is_file():
                candidates.append(p)
        try:
            candidates.extend(MODELS_DIR.glob("checkpoint_*.pt"))
        except OSError:
            pass
        existing = [p for p in candidates if p.exists() and p.is_file()]
        if not existing:
            return None
        existing.sort(key=lambda p: p.stat().st_mtime, reverse=True)
        return existing[0]

    def _checkpoint_file_exists(self) -> bool:
        return self._latest_checkpoint_path() is not None

    def checkpoint_status(self) -> Dict[str, Any]:
        path = self._latest_checkpoint_path()
        available = path is not None
        if available and not self.last_checkpoint:
            self.last_checkpoint = str(path)
        return {
            "available": available,
            "filename": path.name if path is not None else None,
            "step": int(self.step_count),
            "episode": int(self.episode),
            "policy_ready": self.policy is not None,
        }

    def training_metrics_snapshot(self) -> Dict[str, Any]:
        state = self.engine.get_state_dict() if self.engine is not None else {}
        ep_stats = None
        try:
            episodes = self.dataset.list_episodes()
            if episodes:
                current_ep = int(self.episode)
                matching = [e for e in episodes if int(e.get("episode", -1)) == current_ep]
                ep_stats = matching[-1] if matching else episodes[-1]
        except Exception:
            ep_stats = None
        dist_goal = float(state.get("dist_goal_m", 0.0) or 0.0)
        total_wp = int(state.get("total_waypoints", 0) or 0)
        done_wp = int(state.get("waypoints_completed", 0) or 0)
        task_completed = bool(state.get("task_completed", False))
        start_dist = float((ep_stats or {}).get("start_dist_goal_m") or dist_goal or 0.0)
        local = 0.0
        if start_dist > 1e-3:
            local = max(0.0, min(0.99, 1.0 - dist_goal / start_dist))
        if task_completed:
            completion = 100.0
        elif total_wp > 0:
            completion = round(100.0 * min(1.0, (done_wp + local) / float(total_wp)), 1)
        else:
            completion = round(100.0 * local, 1)
        action_effort = 0.0
        if ep_stats is not None:
            action_effort = float(ep_stats.get("mean_control_effort") or 0.0)
        return {
            "mode": self.mode,
            "step": int(self.step_count),
            "episode": int(self.episode),
            "episode_step": int(self.episode_step),
            "episode_return": round(float(self.episode_reward), 4),
            "reward": round(float(self.last_reward), 4),
            "policy_loss": round(float(self.policy_loss), 6),
            "value_loss": round(float(self.value_loss), 6),
            "bc_loss": round(float(self.bc_loss), 6),
            "user_data_loss": round(float(self.user_data_loss), 6),
            "user_data_samples": int(self.user_data_samples),
            "active_user_datasets": int(self.active_user_datasets),
            "sim2real_latency_ms": float(self.sim2real_latency_ms),
            "fps": round(float(self.fps), 1),
            "completion_pct": completion,
            "task_completed": task_completed,
            "success": task_completed,
            "tracking_error_m": round(dist_goal, 3),
            "waypoints_completed": done_wp,
            "total_waypoints": total_wp,
            "control_effort": round(action_effort, 4),
            "power_w": round(float(state.get("power_w", 0.0) or 0.0), 2),
            "min_lidar_m": round(float(state.get("min_lidar_m", 0.0) or 0.0), 3),
            "violation": bool(state.get("crashed") or state.get("in_water") or float(state.get("min_lidar_m", 25.0) or 25.0) < 0.75),
            "crashed": bool(state.get("crashed", False)),
        }

    def export_edge(self, precision: str = "fp32") -> Dict[str, Any]:
        with self._lock:
            robot = self.engine.robot if self.engine is not None else None
            trained_here = self.local_train_updates > self._deployment_start_updates
            use_current = self.policy is not None and (trained_here or self.eval_policy_active or self._deployment_pretrained)
            if use_current:
                policy = copy.deepcopy(self.policy).to("cpu").eval()
                obs_rms = copy.deepcopy(self._obs_rms)
                manifest = {
                    "policy_type": self.config.policy_type,
                    "hidden_dims": list(self.config.hidden_dims),
                    "deployment": self._policy_deployment,
                    "deployment_trained": trained_here or self._deployment_pretrained,
                    "control_config": self.adaptive_ctrl.current_config.to_dict(),
                    "lidar_fov_deg": self._loaded_lidar_fov_deg,
                }
            else:
                checkpoint = self._latest_checkpoint_path()
                if checkpoint is None:
                    raise RuntimeError("No trained checkpoint is available to export yet.")
                policy, obs_rms, manifest = load_edge_policy(str(checkpoint))

            deployment = manifest.get("deployment") if manifest.get("deployment_trained") else None
            if robot is not None:
                expected = (self.engine.obs_dim, self.engine.action_dim)
                if (policy.obs_dim, policy.action_dim) != expected:
                    raise RuntimeError("The checkpoint input or action size does not match the active vehicle.")
                if deployment is not None:
                    verify_policy_target(deployment, policy_deployment(robot, *expected))
            target_device = robot.edge_target.device_name if robot is not None else "Jetson Orin Nano"
            prefix = f"{robot.id if robot is not None else 'dronelab'}_{manifest.get('policy_type', 'policy')}"
            lidar_fov = manifest.get("lidar_fov_deg") or (robot.sensors.lidar_fov_deg if robot is not None else None)

        return export_edge_model(
            policy,
            obs_dim=policy.obs_dim,
            output_dir=MODELS_DIR,
            filename_prefix=prefix,
            precision=precision,
            target_device=target_device,
            obs_mean=obs_rms["mean"] if obs_rms is not None else None,
            obs_std=obs_rms["std"] if obs_rms is not None else None,
            policy_type=manifest.get("policy_type"),
            hidden_dims=manifest.get("hidden_dims"),
            control_config=manifest.get("control_config"),
            lidar_fov_deg=lidar_fov,
            deployment=deployment,
        )

    # --- Adaptive Control & Model Selection Helpers (for API Router) ---

    def get_control_status_snapshot(self) -> Dict[str, Any]:
        with self._lock:
            snap = self.adaptive_ctrl.to_status_dict()
            snap["control_prior_active"] = bool(self.control_prior_active)
            snap["use_control_prior"] = bool(self.config.use_control_prior)
            snap["control_mode"] = self.engine.robot.control_mode if self.engine is not None else "ctbr"
            return snap

    def apply_control_override_nudge(
        self,
        *,
        throttle: float = 0.0,
        pitch: float = 0.0,
        roll: float = 0.0,
        yaw: float = 0.0,
        reset_to_context: bool = False,
    ) -> Dict[str, Any]:
        with self._lock:
            if reset_to_context:
                self.adaptive_ctrl.reset_to_context(policy=self.policy)
                return {"ok": True, "delta": {}, **self.get_control_status_snapshot()}
            sd = self.engine.get_state_dict() if self.engine is not None else None
            delta = self.adaptive_ctrl.apply_user_override_nudge(
                throttle=throttle,
                pitch=pitch,
                roll=roll,
                yaw=yaw,
                state_dict=sd,
                dt=None,
                policy=self.policy,
            )
            return {"ok": True, "delta": delta, **self.get_control_status_snapshot()}

    def reset_control_to_context(self) -> Dict[str, Any]:
        with self._lock:
            self.adaptive_ctrl.reset_to_context(policy=self.policy)
            return {"ok": True, **self.get_control_status_snapshot()}

    def apply_model_selection(
        self,
        *,
        selection_mode: str = "auto",
        model_id: Optional[str] = None,
        model_family: Optional[str] = None,
        device: str = "auto",
        activate: bool = True,
    ) -> Dict[str, Any]:
        with self._lock:
            decision = resolve_model_selection(
                selection_mode=selection_mode,  # type: ignore[arg-type]
                model_id=model_id,
                family_hint=model_family,  # type: ignore[arg-type]
                requested_device=device,
                target_sim_hz=int(self.config.target_sim_hz),
                robot=self.engine.robot if self.engine is not None else None,
                force_auto=(selection_mode == "auto" and not model_id),
            )
            self.active_model_decision = decision
            if activate:
                self.config.model_selection_mode = decision.selection_mode
                self.config.selected_model_id = decision.model_id if decision.selection_mode == "explicit" else None
                if device and device.lower() != "auto":
                    self.config.device = device
                if decision.family in ("neural_policy", "decision_model"):
                    self.config.policy_type = decision.model_id  # type: ignore[assignment]
                if self.engine is not None:
                    self.adaptive_ctrl.set_context(
                        robot=self.engine.robot,
                        env=self.engine.env,
                        task=self.config.task,
                        policy=None,
                    )
                    self._apply_config_control_overrides(self.config)
                    self._rebuild_networks(self.engine.obs_dim, self.engine.action_dim)
                    self._reset_training_state(reset_engine=True, clear_human_bc=True)
                else:
                    self._rebuild_networks(self.obs_dim, self.action_dim)
                    self._reset_training_state(reset_engine=False, clear_human_bc=True)
            return {
                "ok": True,
                "selection_mode": decision.selection_mode,
                "decision": decision.to_dict(),
                "hardware": decision.hardware.to_dict(),
                "rl_status": self.get_status(),
            }

    def get_status(self) -> Dict[str, Any]:
        profile = (
            estimate_edge_profile(
                self.policy,
                device_name=self.engine.robot.edge_target.device_name if self.engine else "Jetson Orin Nano",
                precision=self.engine.robot.edge_target.precision if self.engine else "fp16",
            )
            if self.policy is not None
            else {}
        )
        return {
            "mode": self.mode,
            "algorithm": self.config.algorithm,
            "policy_type": self.config.policy_type,
            "device": str(self.device),
            "obs_dim": self.obs_dim,
            "action_dim": self.action_dim,
            "step": self.step_count,
            "episode": self.episode,
            "episode_step": self.episode_step,
            "reward": round(self.last_reward, 4),
            "episode_reward": round(self.episode_reward, 4),
            "total_transitions": self.total_transitions,
            "human_transitions": self.human_transitions,
            "human_bc_buffer": len(self.human_bc),
            "replay_buffer": len(self.replay),
            "policy_loss": round(self.policy_loss, 6),
            "value_loss": round(self.value_loss, 6),
            "bc_loss": round(self.bc_loss, 6),
            "user_data_loss": round(self.user_data_loss, 6),
            "user_data_samples": int(self.user_data_samples),
            "active_user_datasets": int(self.active_user_datasets),
            "sim2real_latency_ms": float(self.sim2real_latency_ms),
            "current_run_id": self.current_run_id,
            "history_count": int(self._history_count),
            "fps": round(self.fps, 1),
            "last_checkpoint": self.last_checkpoint,
            "eval_policy_active": self.eval_policy_active,
            "loaded_policy_path": self.loaded_policy_path,
            "has_obs_rms": self._obs_rms is not None,
            "use_control_prior": bool(self.control_prior_active),
            "model_selection_mode": self.config.model_selection_mode,
            "selected_model_id": self.config.selected_model_id,
            "adaptive_control_enabled": bool(self.config.adaptive_control_enabled),
            "weight_generation": int(self._weight_generation),
            "edge_profile": profile,
            "execution_mode": "remote_ssh" if self.is_remote_ssh_active() else "local",
            "local_compute_pct": 0.0 if self.is_remote_ssh_active() else 100.0,
            "ssh_remote_active": self.is_remote_ssh_active(),
            "local_step_executions": int(self.local_step_executions),
            "local_train_updates": int(self.local_train_updates),
            "compute_budget": (
                self.compute_budget_enforcer.to_telemetry_dict()
                if self.compute_budget_enforcer is not None
                else None
            ),
        }


_rl_mgr_singleton: Optional[OnlineRLManager] = None


def get_rl_manager() -> OnlineRLManager:
    global _rl_mgr_singleton
    if _rl_mgr_singleton is None:
        _rl_mgr_singleton = OnlineRLManager()
    return _rl_mgr_singleton
