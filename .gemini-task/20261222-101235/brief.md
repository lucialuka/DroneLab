# Task: Control Engineering Module & Pre-Trained Local ~1B Flight Controller for DroneLab

## Context & Problem Statement
DroneLab is being built on Apple M4 (16 GB RAM, MPS available) in `/Users/lucasfang/Desktop/DroneLab`.
- **Active Python env**: `/Users/lucasfang/Desktop/DroneLab/backend/.venv/bin/python` (installed: `torch 2.13.0`, `transformers 5.20.1`, `peft 0.21.2`, `accelerate 1.15.0`, `scipy 1.15.3`, `trimesh 5.2.5`, `onnx 1.23.2`, `safetensors 0.8.0`, `fastapi 0.146.0`, `pytest 9.2.0`, `mps: True`; `onnxruntime` is NOT installed — do not depend on it).
- **Local ~1B model already cached**: `Qwen/Qwen2.5-1.5B-Instruct` in `~/.cache/huggingface/hub/`.
- **Why drones drop immediately right now**: Default `RobotSpec` uses `control_mode="ctbr"` (`[throttle, roll_rate, pitch_rate, yaw_rate]`). Raw untrained RL policies or raw zero-shot ~1B LLM text outputs emit arbitrary rates/throttles, causing the drone to flip and fall to the ground immediately on startup before completing basic flight.
- **Goal**: Embed a principled **dynamic-system control engineering module** with explicit structured state/control I/O directly inside the model/weights (zero ground-drop crashes even at step 0 before RL training) AND **pre-train `Qwen/Qwen2.5-1.5B-Instruct` locally with LoRA** on structured dynamic-system flight-control trajectories so the ~1B model ships with real basic flight/control capability inside DroneLab's fixed-`dt` physics engine.

## Strict File Isolation (CRITICAL)
Another agent team is actively editing existing files in `backend/` and `frontend/`.
- **DO NOT modify, delete, or reformat ANY existing file** in the repo (especially `backend/physics/engine.py`, `backend/physics/control_mixer.py`, `backend/rl/policies.py`, `backend/rl/trainer.py`, `backend/rl/headless_trainer.py`, `backend/rl/local_llm_experiment.py`, `backend/rl/router.py`, `backend/schemas/models.py`, `frontend/*`, etc.).
- You may **ONLY create/edit these 5 brand-new files** inside `/Users/lucasfang/Desktop/DroneLab`:
  1. `backend/control/__init__.py`
  2. `backend/control/dynamic_controller.py`
  3. `backend/rl/llm_control_trainer.py`
  4. `backend/scripts/train_local_1b_controller.py`
  5. `backend/tests/test_control_engineering_module.py`
- You may write trained model/eval artifacts under `~/.dronelab/models/` and `~/.dronelab/runs/` (respecting `DRONELAB_HOME` / `backend.config.MODELS_DIR` and `RUNS_DIR`), and report results in `result.md`.
- **First step**: Read `backend/physics/engine.py`, `backend/physics/control_mixer.py`, `backend/rl/policies.py`, `backend/rl/local_llm_experiment.py`, and `backend/physics/constants.py` to verify the EXACT ENU body-to-world rotation, roll/pitch/yaw sign conventions, observation vector layout (`get_obs()`), and `FIXED_CONTROL_DT` so your controller stabilizes rather than destabilizes!

## Technical Deliverables

### 1. `backend/control/__init__.py` and `backend/control/dynamic_controller.py`
Implement clean, typed, well-documented modules:
- **`ControlEngineeringConfig`** (dataclass): gains (`kp_pos`, `kd_pos`, `kp_vel`, `ki_vel`, `kd_vel`, `kp_att`, `kp_yaw`, `max_tilt_rad`, `max_speed_mps`, `max_accel_mps2`, `min_agl_m`, `cbf_safety_dist_m`, `cbf_gain`, `residual_scale`, `accel_lpf_alpha`, etc.) with serialization (`to_dict()` / `from_dict()`).
- **`StructuredDroneState`** (dataclass): explicit dynamic-system state I/O:
  - `position_m: np.ndarray` (3,)
  - `goal_position_m: np.ndarray` (3,)
  - `rel_goal_m: np.ndarray` (3,)
  - `velocity_mps: np.ndarray` (3,)
  - `acceleration_mps2: np.ndarray` (3,) — use `state_dict["acceleration"]` or `state_dict["linear_accel"]` or `sensors.imu_accel_mps2` (minus gravity if specific force; check `sensors.py`/`engine.py`!) or finite-differenced velocity with low-pass filter when absent.
  - `attitude_euler_rad: np.ndarray` (3,) `[roll, pitch, yaw]`
  - `quaternion: np.ndarray` (4,) `[w, x, y, z]`
  - `angular_velocity_radps: np.ndarray` (3,)
  - `wind_mps: np.ndarray` (3,)
  - `agl_m: float`
  - `battery_soc: float`
  - `lidar_8sector_m: List[float]` (8 sectors, min range per sector)
  - `min_lidar_m: float`
  - `last_action: np.ndarray` (4,)
  - `control_mode: str`
  - Helpers: `from_state_dict(...)` and `to_dict()` and `to_prompt_json()`.
- **`StructuredControlCommand`** (dataclass):
  - `mode`: `"hover" | "track_velocity" | "track_accel" | "avoid_obstacle" | "goto_waypoint"`
  - `vx`, `vy`, `vz` (desired ENU velocity m/s)
  - `ax_ff`, `ay_ff`, `az_ff` (feedforward ENU acceleration m/s^2)
  - `yaw_rate` (rad/s)
  - Helpers: `clamp(...)`, `to_dict()`, `to_json()`.
- **`CascadedDynamicController`**:
  - Analytical cascaded SE(3)/geometric controller: position error -> velocity setpoint -> desired ENU acceleration (with feedforward `a_ff`, wind/drag damping, gravity compensation `g_vec`, tilt compensation `1 / max(0.55, cos(roll)*cos(pitch))`) -> desired roll/pitch attitude & collective thrust -> body-rate (`ctbr`) or attitude (`attitude`) normalized action vector matching `ControlMixer`'s exact signs!
  - Hard **AGL ground-protection floor** (`min_agl_m >= 1.2`) that overrides downward thrust/velocity commands when approaching terrain so the drone climbs safely instead of dropping to the ground.
  - **LiDAR potential-field / Control Barrier Function (CBF)** obstacle repulsion derived from `lidar_ranges` (using body-frame ray angles rotated into ENU world frame) so obstacles trigger smooth lateral/vertical avoidance.
  - Method `compute_action(state: StructuredDroneState, command: Optional[StructuredControlCommand] = None, dt: float = FIXED_CONTROL_DT) -> np.ndarray` returning finite `np.float32` actions clipped to `[-1, 1]`. Also support `compute_reference_command(state: StructuredDroneState) -> StructuredControlCommand` (expert guidance generator for SFT/DAgger training data).
  - Verify exact `control_mode` support for BOTH `"ctbr"` and `"attitude"` (plus safe fallback for `"direct_motor"` / non-aerial modes).
- **`DifferentiableControlPrior(nn.Module)`**:
  - Embeds the dynamic-system control law directly inside PyTorch model weights using learnable `nn.Parameter` control gains (initialized to the analytical `CascadedDynamicController` gains, constrained positive via `softplus` or clamped exp during forward so gradients remain smooth and stable) and `register_buffer` for `obs_mean` and `obs_std` (so it automatically un-normalizes observations coming from `RunningMeanStd` or acts as identity when mean=0, std=1).
  - Operates purely with differentiable PyTorch tensor ops on DroneLab's exact `get_obs()` vector layout (verify indices in `engine.py`!).
  - Includes tilt-compensated hover/vertical stabilization, velocity damping, goal attraction, attitude PD stabilization (to `ctbr` rates or `attitude` targets), AGL floor protection, and LiDAR sector repulsion — all differentiable and **TorchScript-traceable** (no Python dicts/loops over dynamic tensors, no numpy inside `forward()`).
- **`ControlAugmentedActorCritic(BaseActorCritic)`**:
  - Subclasses `BaseActorCritic` from `backend.rl.policies`.
  - Wraps any `BaseActorCritic` backbone (`edge_mlp`, `edge_gru`, `lidar_cnn`, `hf_backbone_adapter`) built via `build_policy(...)` OR a passed backbone instance.
  - Embeds `self.control_prior = DifferentiableControlPrior(...)` directly inside its `nn.Module` parameters.
  - Zero-initializes the residual actor final linear layer (or applies a gated zero-init `residual_head` / `residual_scale` parameter) so at **step 0 (before any RL training)**, `action = torch.clamp(u_ctrl_prior + residual_scale * u_neural, -1.0, 1.0)` outputs pure stabilized flight control and achieves **0 ground-drop crashes** immediately!
  - Preserves finite gradients through BOTH the neural backbone weights AND the learnable control-prior gains during backprop (`loss.backward()`).
  - Works seamlessly with `safetensors` (`state_dict()` contains both `backbone.*` and `control_prior.*` tensors) and `torch.jit.trace` / `actor_only(obs)`. Provide `set_obs_normalization(mean, std)` helper so trainers can sync `RunningMeanStd` buffers.
- **`StructuredLLMControlBridge`**:
  - `format_prompt(state: StructuredDroneState, env_name: str = "arena", step_idx: int = 0, hazards: Sequence[str] = ()) -> str`: structured dynamic-system state prompt explicitly listing `position_m`, `goal_position_m`, `rel_goal_m`, `dist_goal_m`, `velocity_mps`, `acceleration_mps2`, `attitude_deg`, `angular_velocity_radps`, `wind_mps`, `agl_m`, `battery_soc`, `lidar_8sector_m`, `min_lidar_m`, `last_action`, `control_mode`, and the target JSON schema.
  - `parse_command(text: str) -> Tuple[StructuredControlCommand, bool, str, str]`: parses structured JSON guidance (`{"mode": ..., "vx": ..., "vy": ..., "vz": ..., "ax_ff": ..., "ay_ff": ..., "az_ff": ..., "yaw_rate": ...}`), supports code-fenced or embedded JSON spans, safely clamps velocities/accelerations/yaw rates, rejects NaN/Inf/bools; also detects legacy `{throttle, roll, pitch, yaw}` format as a clearly tagged fallback (`parse_kind="legacy_direct"`), otherwise returns safe `hover` (`parse_kind="fallback_hover"`).
  - `step_action(text: str, state: StructuredDroneState, dt: float = FIXED_CONTROL_DT) -> Tuple[np.ndarray, StructuredControlCommand, Dict[str, Any]]`: parses LLM text and converts via `CascadedDynamicController` into a stabilized normalized action vector clipped to `[-1, 1]`.

### 2. `backend/rl/llm_control_trainer.py`
Implement:
- `collect_structured_control_sft_dataset(...)`: runs `CascadedDynamicController` inside DroneLab's fixed-`dt` `PhysicsEngine` across diverse scenarios (hover, waypoint navigation, obstacle avoidance in `urban_corridor` and `default`/open arena presets, wind disturbances, and low-altitude recovery spawns) with domain-varied initial states to produce curated `(prompt, target_json, state_dict, command_dict)` SFT examples (clean valid JSON strings matching `StructuredLLMControlBridge`'s exact schema, no markdown fences).
- `train_qwen_lora_controller(...)`:
  - Uses `transformers` + `peft` (`LoraConfig`, `get_peft_model`, `r=8`, `lora_alpha=16`, `lora_dropout=0.05`, `target_modules=["q_proj","k_proj","v_proj","o_proj"]`, causal LM loss **masked to assistant completion tokens only**!).
  - Loads `Qwen/Qwen2.5-1.5B-Instruct` locally (preferring `~/.cache/huggingface/hub` / `local_files_only=True` if already cached so it never stalls on network).
  - Hardware-safe for Apple M4 16 GB RAM: MPS fp16/bf16 (verify stability — note MPS fp16 can produce NaN grads with AdamW on some models, so prefer `float32` or test bf16 vs fp32 with grad clipping `1.0`, `batch_size=1`, `grad_accum=4`, `max_seq_len=512`, and clean fallback to CPU fp32 if MPS errors or NaNs appear; log device, dtype, loss curve, peak RSS & MPS memory!).
  - Optional lightweight reward-weighted refinement (RWR / DAgger-style pass) over closed-loop rollouts of the LoRA model inside `PhysicsEngine` if time/memory permits.
  - Saves LoRA adapter + tokenizer config + `control_meta.json` (containing `base_model_id`, `control_config`, `prompt_schema`, `training_metrics`) to `output_dir` (default `MODELS_DIR / "qwen2.5-1.5b-flight-control-lora"`).
- `evaluate_llm_controller_comparison(...)`:
  - Reproducible closed-loop evaluation in DroneLab's fixed-`dt` `PhysicsEngine` (e.g. `urban_corridor`, fixed seeds, `max_steps=150`, `decision_stride=10`) comparing:
    1. `raw_zeroshot_direct`: raw zero-shot `Qwen/Qwen2.5-1.5B-Instruct` outputting `{throttle, roll, pitch, yaw}` directly (existing `format_telemetry_prompt` / `extract_action_from_text`).
    2. `zeroshot_with_controller`: zero-shot `Qwen/Qwen2.5-1.5B-Instruct` + `StructuredLLMControlBridge` (`CascadedDynamicController`).
    3. `lora_trained_with_controller`: LoRA-trained `Qwen/Qwen2.5-1.5B-Instruct` + `StructuredLLMControlBridge` (`CascadedDynamicController`).
  - Records for each mode: `survival_steps`, `crash_rate`, `min_agl_m`, `mean_agl_m`, `valid_json_rate`, `structured_json_rate`, `goal_progress_m`, `final_dist_goal_m`, `min_clearance_m`, `total_reward`, `mean_latency_ms`, `peak_rss_mb`, `mps_allocated_mb`, `device`, `dtype`.
  - Saves full JSON report to `RUNS_DIR / "local_1b_control_eval.json"` (or custom path).

### 3. `backend/scripts/train_local_1b_controller.py`
CLI script with flags (`--model-id`, `--output-dir`, `--report-path`, `--num-examples`, `--epochs`, `--eval-steps`, `--decision-stride`, `--device`, `--skip-eval`, `--seed`) that:
1. Generates the SFT dataset inside DroneLab's fixed-`dt` `PhysicsEngine`,
2. Runs LoRA fine-tuning and saves the adapter to `~/.dronelab/models/qwen2.5-1.5b-flight-control-lora`,
3. Runs the 3-way closed-loop comparison and prints/saves the JSON report to `~/.dronelab/runs/local_1b_control_eval.json`.

### 4. `backend/tests/test_control_engineering_module.py`
Comprehensive pytest suite verifying:
1. `CascadedDynamicController` holds stable flight (0 ground crashes, bounded altitude/attitude) and reduces goal distance across both `ctbr` and `attitude` modes, wind gusts (`[3.0, -2.0, 0.5]`), and `urban_corridor` obstacles.
2. `ControlAugmentedActorCritic` at **step 0 (zero RL training)** achieves 0 crashes and stable hover/flight in `PhysicsEngine` across both `ctbr` and `attitude` modes, and matches `CascadedDynamicController` stability behavior under normalized observations (`set_obs_normalization`).
3. `ControlAugmentedActorCritic` has finite, non-zero gradients through BOTH backbone neural parameters and `control_prior` learnable gain parameters.
4. `ControlAugmentedActorCritic` wraps `edge_mlp`, `edge_gru`, `lidar_cnn`, `hf_backbone_adapter` cleanly, roundtrips via `safetensors` (`state_dict`) with exact output equality, and traces cleanly with `torch.jit.trace` (`actor_only`).
5. `StructuredLLMControlBridge` prompt contains explicit dynamic-system fields (`position_m`, `goal_position_m`, `velocity_mps`, `acceleration_mps2`, `lidar_8sector_m`, `last_action`), parses valid structured JSON accurately, rejects NaN/bool/malformed JSON safely to hover, supports legacy `{throttle, roll, pitch, yaw}` fallback, and produces stabilized non-crashing actions.
6. `collect_structured_control_sft_dataset` produces valid, non-empty, schema-compliant examples inside fixed-`dt` `PhysicsEngine` (and `train_qwen_lora_controller` / `evaluate_llm_controller_comparison` helpers work cleanly with mocked runner/config tests without downloading anything).

## Verification & Acceptance Criteria
1. Run:
   `/Users/lucasfang/Desktop/DroneLab/backend/.venv/bin/python -m pytest backend/tests/test_control_engineering_module.py -v`
   All tests must pass with 0 failures.
2. Run actual local LoRA training + 3-way evaluation on this machine:
   `/Users/lucasfang/Desktop/DroneLab/backend/.venv/bin/python backend/scripts/train_local_1b_controller.py --num-examples 160 --epochs 2 --eval-steps 150 --decision-stride 10`
   (Tune `--num-examples` / `--epochs` modestly if needed so it finishes well within the 20-min timeout while showing real loss decrease and valid structured JSON rate improvement; verify the LoRA adapter directory exists and `~/.dronelab/runs/local_1b_control_eval.json` exists with real measured metrics!).
3. Verify `git status -s` confirms ONLY the 5 new files listed above were added (no existing files touched).
4. Write a concise summary with exact pytest output, training loss curve, LoRA artifact path, 3-way comparison table, and any hardware constraints into `result.md`, and end `result.md` with a final line containing solely:
`DONE`