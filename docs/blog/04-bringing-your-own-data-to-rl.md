# 04 — Bringing Your Own Data to RL: Native Schemas, Fresh Resets, and a 5-Run History

Every robotics lab already has data lying around: PX4 ULog conversions in CSV, ROS 2 bags dumped to JSONL, tabular Parquet logs from last summer's rover test, NumPy `.npz` archives from a university project, or Hugging Face **LeRobot ZIP** bundles. Most simulators greet you with the same chore: *"Please write a script to rename your columns, slice your arrays to 50 floats, convert quaternions, and drop your custom fields."*

DroneLab can ingest several common formats, infer candidate observation and action columns, and use schema adapters to co-train with simulation. It keeps the uploaded file and can export simulated rows using the original column names. Inspect the inferred mapping and exported values: matching names and dimensions does not establish matching units, coordinate frames, or semantics.

At the same time, two subtle studio headaches ruin real workflows: accidentally resuming stale model weights when you thought you started a fresh experiment, and watching disk space fill up with forgotten runs. This post explains how DroneLab solves all three — BYOD co-training, clean resets, and a strict persistent 5-run History.

---

## 1. Importing a dataset: `ExternalDatasetManager`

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

### Inspect the inferred mapping
On upload, `ingest_file()` inspects your keys automatically:
- **Observations (`obs_keys`)**: vector keys like `obs`, `observation`, `observation.state`, `state` — or numeric state columns like `x, y, z, vx, vy, vz, roll, pitch, yaw, ...`.
- **Actions (`action_keys`)**: `action`, `actions`, `cmd`, `u`, `throttle, roll, pitch, yaw`, `motor_*`, etc.
- **Optional RL columns**: `reward_key`, `next_obs_key`, `done_key`, `episode_key`.

If names are unfamiliar, the fallback may split numeric columns heuristically. That split can be wrong: inspect `obs_keys`, `action_keys`, dimensions, and sample rows in the upload response, then remap with `PUT /api/dataset/user/{dataset_id}/config` if needed. Empty, malformed, or unsuitable files can be rejected; for example, a single scalar column cannot supply both observations and actions.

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
| `offline_rl_cql` | Actor-side conservative Q margin when a critic is available, reward/value alignment when rewards exist, plus a smaller BC term | Logs with actions and, optionally, rewards |
| `hybrid_bc_rl` | BC plus a weighted version of those available auxiliary terms | Logs where imitation and auxiliary value information are useful |

Inside [`backend/rl/trainer.py`](../../backend/rl/trainer.py), this weighted `user_loss` is mixed cleanly into `update_ppo()`, `update_sac()`, `update_td3()`, and `update_bc_dagger()` — and also accepted inside `headless_trainer.py` for offline batch runs. Checkpoints can save `user_data_schemas` alongside `user_adapter_state_dict`, and live frames report `user_data_loss`, `user_data_samples`, and `active_user_datasets`.

The loss is a **weighted average across active datasets**: for dataset losses `Lᵢ` and nonnegative mix weights `wᵢ`, `L_user = Σ(wᵢ Lᵢ) / Σwᵢ`. The trainer then scales the user-data contribution by `user_data_weight`. Zero-weight datasets are skipped. The implementation's CQL-named modes are auxiliary objectives, not a claim of a complete offline CQL training pipeline; when no applicable RL terms are available, they fall back to BC. `next_obs` may be stored, but is not used in this auxiliary loss.

### Exporting simulation back in *your* pattern
The `POST /api/dataset/user/{dataset_id}/export-sim` endpoint maps recent stored transitions into the original column names and corresponding format. Scalar fields use semantic matching or positional fallback; vectors can be padded or truncated, and unavailable fields can be empty. ZIP export builds a new archive rather than reproducing the uploaded archive byte for byte. The route currently takes at most 1,000 recent transitions even if a larger limit is requested. Check units, values, and required metadata before using the result in downstream tools.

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

`SimulationHistoryStore` ([`backend/rl/history.py`](../../backend/rl/history.py), under `RUNS_DIR`) hits the sweet spot: **a persistent, history store with a default cap of five run snapshots.**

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

- **Automatic archival**: when `step_count > 0`, calling `stop()`, `start_new_simulation()`, `on_robot_changed()`, or `on_env_changed()` attempts to save a snapshot — robot spec, environment spec, `rl_config`, metrics summary, and model checkpoint bytes.
- **Strict 5-run cap**: save 7 runs in a row and exactly the **5 newest** remain on disk and in `GET /api/history` — the oldest 2 are evicted cleanly though individual checkpoints and other stored data can still consume disk space.
- **Safe restore**: calling `POST /api/history/{run_id}/restore` reloads the exact robot, environment, `rl_config`, and policy weights into `OnlineRLManager` and flips `_preserve_on_next_start = True`, so clicking Start immediately continues from that restored checkpoint instead of wiping it! You can also grab raw weights via `GET /api/history/{run_id}/checkpoint` or prune a slot with `DELETE /api/history/{run_id}`.

---

## 5. Keeping training and analytics responsive

Two quiet infrastructure improvements tie everything together for daily usability:

1. **Non-blocking PyTorch training**: `step_once(dt, train_enabled)` runs off the FastAPI async event loop during training so gradient updates do not run directly on the FastAPI event loop. Responsiveness still depends on workload and system resources.
2. **Rolling analytics endpoint**: instead of scanning tens of thousands of JSONL lines on disk every time you switch to the Dataset tab, `GET /api/dataset/analytics` returns `{summary, training, checkpoint, chart_points, episodes, user_datasets, history_count}` using a rolling `_chart_ring` and incremental episode stats, avoiding a full transition-file scan for the summary — while `GET /api/dataset/transitions?tail=true` streams just the newest rows without reading every transition into the response.

---

## Try it yourself

With the local backend running on port 8420, upload a small CSV in private mode and inspect the returned `dataset.id`, inferred keys, and dimensions:

```sh
curl -X POST http://127.0.0.1:8420/api/dataset/user/upload \
  -F 'file=@flight.csv'
```

For a CSV with `x`, `y`, `z`, `throttle`, `roll_cmd`, `pitch_cmd`, and `yaw_cmd` columns, replace `DATASET_ID` below with the returned ID and explicitly set the mapping:

```sh
curl -X PUT http://127.0.0.1:8420/api/dataset/user/DATASET_ID/config \
  -H 'Content-Type: application/json' \
  -d '{"obs_keys":["x","y","z"],"action_keys":["throttle","roll_cmd","pitch_cmd","yaw_cmd"],"training_mode":"bc_aux","mix_weight":1.0}'
```

Check the returned dimensions and samples against your log, especially units and action order. The example illustrates the API; its seven columns do not by themselves provide enough information for a flight-ready controller. Uploaded datasets require private mode.


- Ready to explore the engine? Start with [`README.md`](../../README.md) and [`docs/ARCHITECTURE.md`](../ARCHITECTURE.md).
- Want to verify the exact math behind anything in this series? Jump straight into the referenced source modules:
  - [`backend/physics/engine.py`](../../backend/physics/engine.py) & [`backend/physics/control_mixer.py`](../../backend/physics/control_mixer.py)
  - [`backend/control/dynamic_controller.py`](../../backend/control/dynamic_controller.py) & [`backend/control/adaptive_control.py`](../../backend/control/adaptive_control.py)
  - [`backend/rl/domain_rand.py`](../../backend/rl/domain_rand.py) & `backend/rl/sysid.py`
  - `backend/rl/external_data.py` & `backend/rl/history.py`
  - [`backend/catalog/robot_catalog.py`](../../backend/catalog/robot_catalog.py)

*Happy flying — and may your sim2real residuals stay small.*
