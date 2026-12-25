# 04 — Bringing Your Own Data to RL: Native Schemas, Fresh Resets, and a 5-Run History

Every robotics lab already has data lying around: PX4 ULog conversions in CSV, ROS 2 bags dumped to JSONL, tabular Parquet logs from last summer's rover test, NumPy `.npz` archives from a university project, or Hugging Face **LeRobot ZIP** bundles. Most simulators greet you with the same chore: *"Please write a script to rename your columns, slice your arrays to 50 floats, convert quaternions, and drop your custom fields."*

DroneLab flips that contract around. You drop your file in **as-is**, we learn directly alongside live simulation through lightweight neural schema adapters, and when you export simulated rollouts back out, they come formatted in **your exact original schema and column pattern**.

At the same time, two subtle studio headaches ruin real workflows: accidentally resuming stale model weights when you thought you started a fresh experiment, and watching disk space fill up with forgotten runs. This post explains how DroneLab solves all three — BYOD co-training, clean resets, and a strict persistent 5-run History.

---

## 1. Preserving your native schema verbatim: `ExternalDatasetManager`

`ExternalDatasetManager` ([`backend/rl/external_data.py`](../../backend/rl/external_data.py), stored under `DATASETS_DIR / "user_datasets"`) accepts five real-world formats via `POST /api/dataset/user/upload`:

- **`.csv`**
- **`.jsonl` / `.json`**
- **`.parquet`**
- **`.npz`**
- **`.zip`** (LeRobot archives containing `data/*.parquet` or `data/*.jsonl`)

Every upload stores three things cleanly on disk:
1. **`raw/<filename>`** — your **exact uploaded file, untouched byte-for-byte**.
2. **`meta.json`** — original columns, `source_format`, row & episode counts, first 5 `sample_rows` in your native format, inferred key mappings, `obs_dim` / `action_dim`, `active`, `mix_weight`, and `training_mode`.
3. **`arrays.npz`** — cached float32 arrays (`obs`, `action`, optional `reward`, `next_obs`, `done`) plus per-feature mean/std so training loops sample fast without re-parsing CSV/Parquet on every step.

### Smart auto-inference (never silent rejection)
On upload, `ingest_file()` inspects your keys automatically:
- **Observations (`obs_keys`)**: vector keys like `obs`, `observation`, `observation.state`, `state` — or numeric state columns like `x, y, z, vx, vy, vz, roll, pitch, yaw, ...`.
- **Actions (`action_keys`)**: `action`, `actions`, `cmd`, `u`, `throttle, roll, pitch, yaw`, `motor_*`, etc.
- **Optional RL columns**: `reward_key`, `next_obs_key`, `done_key`, `episode_key`.

If your robot logs use unusual names (say `q_cmd_left`, `imu_gx`), DroneLab never rejects valid numeric data — it splits numeric columns gracefully as a fallback, and you can remap any key anytime via `PUT /api/dataset/user/{dataset_id}/config`.

---

## 2. Bridging mismatched dimensions: `UserSchemaCoTrainer`

Here is the real magic. Suppose your rover CSV has **12 observation columns and 2 action columns**, while the DroneLab simulation policy expects **66 observations and 4 actions**. Normally those shapes crash PyTorch with a `RuntimeError: mat1 and mat2 shapes cannot be multiplied`.

`UserSchemaCoTrainer(nn.Module)` ([`backend/rl/external_data.py`](../../backend/rl/external_data.py)) adapts transparently:

- **Exact dimension match** (`user_obs_dim == policy.obs_dim` and `user_act_dim == policy.action_dim`): your data flows straight through the shared policy with zero extra layers.
- **Mismatched dimensions**: it automatically attaches learnable neural schema adapters, jointly optimized alongside the shared policy:
  - Input adapter: `obs_proj = Sequential(Linear(u_obs, p_obs), LayerNorm(p_obs), Tanh())`
  - Output adapter: `act_proj = Linear(p_act, u_act)`

Think of `obs_proj` and `act_proj` as a tiny learned translator sitting beside your policy. The simulator keeps flying in its native ENU + LiDAR space, your dataset stays in its native sensor/command space, and gradient descent learns the bridge between them.

```mermaid
flowchart LR
    RAW["Uploaded File (.csv/.jsonl/.parquet/.npz/.zip)"] --> STORE["raw/ + meta.json + arrays.npz"]
    STORE --> SAMPLE["Weighted Batch Sampler (mix_weight)"]
    SAMPLE -->|"user_obs (u_obs)"| OP["obs_proj: Linear -> LayerNorm -> Tanh"]
    SIM["Live 240 Hz Sim (p_obs)"] --> POL["Shared Policy (+ Control Prior)"]
    OP -->|"p_obs"| POL
    POL -->|"p_act"| AP["act_proj: Linear"]
    AP -->|"u_act"| LOSS["bc_aux / offline_rl_cql / hybrid_bc_rl"]
    POL --> RLLOSS["Online PPO / SAC / TD3 / BC-DAgger Loss"]
    LOSS --> OPT["Joint Backward & Optimizer Step"]
    RLLOSS --> OPT
    POL --> EXP["export_in_user_schema() -> Native Columns"]
```

### Three co-training modes (selectable per dataset)
Each dataset picks its own `training_mode` and `mix_weight`, scaled globally by `RLConfig.user_data_weight`:

| `training_mode` | What it optimizes | Best when you have… |
| --- | --- | --- |
| `bc_aux` | Supervised imitation MSE against your logged actions | Expert demos, human flight logs (even without rewards) |
| `offline_rl_cql` | Conservative Q / value alignment using offline rewards and next states | Mixed-quality logs including mistakes or recovery attempts |
| `hybrid_bc_rl` | Combines both imitation anchoring and conservative offline RL | Large fleet logs with both good trajectories and reward labels |

Inside [`backend/rl/trainer.py`](../../backend/rl/trainer.py), this weighted `user_loss` is mixed cleanly into `update_ppo()`, `update_sac()`, `update_td3()`, and `update_bc_dagger()` — and also accepted inside `headless_trainer.py` for offline batch runs. Every checkpoint saves `user_data_schemas` alongside `user_adapter_state_dict`, and live frames report `user_data_loss`, `user_data_samples`, and `active_user_datasets`.

### Exporting simulation back in *your* pattern
Once the policy trains, `POST /api/dataset/user/{dataset_id}/export-sim` invokes `export_in_user_schema(id, sim_rows)`: DroneLab remaps fresh simulated rollouts right back into your exact column/key names and file format so your existing plotting scripts, evaluators, or firmware pipelines consume them with zero glue code.

---

## 3. Why every new simulation resets model weights cleanly

Have you ever changed a robot's battery or obstacle course, hit "Start", and wondered why the drone immediately behaved weirdly — only to realize the trainer quietly kept warm-starting weights, Adam momentum buffers, and a stale `RunningMeanStd` tracker from your previous run?

That ruins reproducibility. So DroneLab enforces a clean-slate contract (`RLConfig.fresh_model_on_start = True`):

- **`start_new_simulation()`** (`POST /api/rl/new-simulation`): stops the loop, archives the previous run into History if `step_count > 0`, rebuilds completely fresh networks, optimizers, replay/PPO buffers, and normalization trackers, clears `eval_policy_active`, `loaded_policy_path`, and `_metrics_curve`, increments `weight_generation`, and rotates `current_run_id`.
- **Starting from `stopped`**: when `step_count > 0` (or `fresh_model_on_start` is true) and you are *not* explicitly resuming or restoring from History, DroneLab archives the old run and resets weights cleanly.
- **Crucial safety guarantee**: clearing live simulation transitions (`clear_dataset=True`) **never deletes your uploaded user BYOD datasets** under `user_datasets/`. Your real-world files stay intact across experiments.

---

## 4. Persistent 5-run History: remember what matters, cap the rest

Research produces lots of throwaway runs. Keeping zero history loses your best accidental flight; keeping every checkpoint forever silently eats tens of gigabytes.

`SimulationHistoryStore` ([`backend/rl/history.py`](../../backend/rl/history.py), under `RUNS_DIR`) hits the sweet spot: **a persistent, strictly capped 5-slot ring of complete past runs.**

```mermaid
stateDiagram-v2
    [*] --> Stopped
    Stopped --> Training: start() - fresh weights unless resume or restored
    Training --> Archived: stop() / new_sim / robot or env change (step_count > 0)
    Archived --> HistoryRing: Save robot + env + rl_config + checkpoint bytes
    HistoryRing --> HistoryRing: Evict oldest slot when count > 5
    HistoryRing --> Restored: POST /api/history/{run_id}/restore
    Restored --> Stopped: Load weights, set _preserve_on_next_start = True
```

- **Automatic archival**: whenever `step_count > 0`, calling `stop()`, `start_new_simulation()`, `on_robot_changed()`, or `on_env_changed()` saves a complete snapshot — robot spec, environment spec, `rl_config`, metrics summary, and model checkpoint bytes.
- **Strict 5-run cap**: save 7 runs in a row and exactly the **5 newest** remain on disk and in `GET /api/history` — the oldest 2 are evicted cleanly so your SSD never bloats.
- **Safe restore**: calling `POST /api/history/{run_id}/restore` reloads the exact robot, environment, `rl_config`, and policy weights into `OnlineRLManager` and flips `_preserve_on_next_start = True`, so clicking Start immediately continues from that restored checkpoint instead of wiping it! You can also grab raw weights via `GET /api/history/{run_id}/checkpoint` or prune a slot with `DELETE /api/history/{run_id}`.

---

## 5. Keeping the UI buttery at 30 Hz: non-blocking loops & O(1) analytics

Two quiet infrastructure improvements tie everything together for daily usability:

1. **Non-blocking PyTorch training**: `step_once(dt, train_enabled)` runs off the FastAPI async event loop during training so heavier PPO/SAC/BYOD gradient updates never freeze WebSocket telemetry, button clicks, or `stop()` / `pause()` calls.
2. **Single O(1) analytics endpoint**: instead of scanning tens of thousands of JSONL lines on disk every time you switch to the Dataset tab, `GET /api/dataset/analytics` returns `{summary, training, checkpoint, chart_points, episodes, user_datasets, history_count}` in constant time from an in-memory rolling `_chart_ring` and incremental episode stats — while `GET /api/dataset/transitions?tail=true` streams just the newest rows instantly.

---

## Try it yourself

- Ready to explore the engine? Start with [`README.md`](../../README.md) and [`docs/ARCHITECTURE.md`](../ARCHITECTURE.md).
- Want to verify the exact math behind anything in this series? Jump straight into the referenced source modules:
  - [`backend/physics/engine.py`](../../backend/physics/engine.py) & [`backend/physics/control_mixer.py`](../../backend/physics/control_mixer.py)
  - [`backend/control/dynamic_controller.py`](../../backend/control/dynamic_controller.py) & [`backend/control/adaptive_control.py`](../../backend/control/adaptive_control.py)
  - [`backend/rl/domain_rand.py`](../../backend/rl/domain_rand.py) & `backend/rl/sysid.py`
  - `backend/rl/external_data.py` & `backend/rl/history.py`
  - [`backend/catalog/robot_catalog.py`](../../backend/catalog/robot_catalog.py)

*Happy flying — and may your sim2real residuals stay small.*
