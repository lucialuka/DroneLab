# 02 — Control Engineering Inside RL: Teaching Neural Networks Not to Drop Like Rocks

Try training a brand-new, randomly initialized PPO policy directly on a 6-DoF quadrotor. What happens in the first thousand steps? It flips upside down, throttles straight into the ground, burns through episodes collecting `-35.0` crash penalties, and spends hours just rediscovering gravity and PID stabilization — knowledge control engineers solved decades ago.

DroneLab takes a hybrid stance: **do not throw classical control away — embed it directly inside the PyTorch policy graph.** When enabled for a supported policy, the prior supplies a structured initial action, and gradients can update both its learnable gains and the neural residual. Export support depends on the policy and export path. A prior is a starting point, not a stability or collision-avoidance guarantee.

This post walks through [`backend/control/dynamic_controller.py`](../../backend/control/dynamic_controller.py), [`backend/control/adaptive_control.py`](../../backend/control/adaptive_control.py), [`backend/physics/control_mixer.py`](../../backend/physics/control_mixer.py), and [`backend/rl/trainer.py`](../../backend/rl/trainer.py).

---

## 1. The foundation: `CascadedDynamicController`

Before anything gets wrapped in PyTorch, DroneLab defines a clean analytical controller in ENU coordinates: `CascadedDynamicController` ([`backend/control/dynamic_controller.py`](../../backend/control/dynamic_controller.py)).

Think of a cascaded controller like a relay team:
1. **Position loop** looks at `rel_goal_m` and chooses a gentle desired velocity (`kp_pos`, clamped to `max_speed_mps` and `max_vz_mps`).
2. **Obstacle safety layer** inspects LiDAR hits inside `cbf_safety_dist_m` and adds a smooth repulsive velocity vector (`cbf_gain`) — plus a lateral tangent bypass when an obstacle sits squarely between the drone and the goal, so it slides around pillars instead of stalling face-first into them.
3. **AGL floor command** requests a minimum upward velocity `floor_vz = agl_floor_gain * (min_agl_m - agl)` whenever altitude above ground dips below `min_agl_m` (default `1.6 m`).
4. **Velocity + wind feedforward loop** computes desired world-frame acceleration (`kp_vel`, `kd_z`, `-kd_acc * a`, and `-0.40 * k_wind * wind_mps`).
5. **Tilt-compensated attitude / rate loop** rotates acceleration into the drone's heading frame and solves `des_pitch = atan2(ax_b, g + az_w)` and `des_roll = atan2(-ay_b, g + az_w)`, clamped to `max_tilt_rad`. In `ctbr` mode it outputs collective throttle plus body-rate targets via PD feedback (`kp_att`, `kd_att`).

As a bonus, `StructuredLLMControlBridge` uses this exact same controller to turn slower, structured LLM JSON commands (`{mode, vx, vy, vz, ax_ff, ay_ff, az_ff, yaw_rate}`) into smooth 30 Hz flight — providing structured commands between slower language-model decisions. This does not establish a safety guarantee.

---

## 2. Turning gains into PyTorch parameters: `DifferentiableControlPrior`

Here is where things get interesting. `DifferentiableControlPrior` ([`backend/control/dynamic_controller.py`](../../backend/control/dynamic_controller.py)) re-implements that cascaded controller using **pure PyTorch tensor operations** — no Python `if` branches on batch elements, no NumPy detours, completely safe for autograd, TorchScript, and ONNX export.

Every physical gain lives inside `state_dict()` as an unconstrained raw `nn.Parameter`, mapped through a smooth constraint so gradient descent can never turn a gain negative or explode a tilt limit:

- **7 positive gains** parameterized with **`softplus`** (clamped cleanly to safe bands):
  - `raw_kp_pos` → `[0.05, 1.5]`
  - `raw_kp_vel` → `[0.40, 4.0]`
  - `raw_kp_z` → `[0.30, 3.0]`
  - `raw_kd_z` → `[0.40, 4.0]`
  - `raw_kp_att` → `[1.50, 10.0]`
  - `raw_kd_att` → `[0.10, 2.0]`
  - `raw_k_obs` → `[0.0, 5.0]`
- **6 authority & safety limits** parameterized with **bounded `sigmoid`** (`lo + (hi - lo) * sigmoid(raw)`):
  - `raw_max_speed` → `[1.0, 8.0] m/s`
  - `raw_max_vz` → `[0.8, 6.0] m/s`
  - `raw_max_tilt` → `[0.18, 0.70] rad`
  - `raw_cbf_dist` → `[1.5, 8.0] m`
  - `raw_agl_gain` → `[1.0, 5.0]`
  - `raw_k_wind` → `[0.0, 1.5]`

On top of those static-per-airframe gains sits a tiny **state-conditioned `gain_modulator`** (`Linear(8, 16) -> Tanh -> Linear(16, 6)`). It reads 8 normalized flight-context features `[dist_goal, speed, tilt, wind_mag, agl, min_lidar, battery_soc, omega_mag]` and outputs smooth multipliers `exp(0.35 * tanh(...))` (roughly `0.70x` to `1.42x`) on six key gains. Because its final layer is zero-initialized, every multiplier equals **exact `1.0` at step 0** — then learns to stiffen up in heavy wind or slow down around tight clutter.

And one subtle engineering fix that prevents silent bugs: `DifferentiableControlPrior` stores `obs_mean` and `obs_std` buffers so it **inverts `RunningMeanStd` normalization** before computing physical angles, velocities, and LiDAR distances in real meters and radians.

---

## 3. Starting with a control prior: `ControlAugmentedActorCritic`

`ControlAugmentedActorCritic` wraps supported backbones (`edge_mlp`, `edge_gru`, `lidar_cnn`, etc.) using residual action fusion. The online manager enables it only when configured and the robot is recognized as aerial:

$$u = \text{clip}\!\Big(\underbrace{u_{\text{prior}}(o)}_{\text{DifferentiableControlPrior}} \;+\; \underbrace{\text{clip}(\alpha_{\text{res}}, 0.05, 1.0)}_{\text{learnable residual\_scale}} \cdot \underbrace{u_{\text{neural}}(o)}_{\text{backbone}}, \; -1,\; 1\Big)$$

The magic trick is `_zero_init_backbone_actor_head()`. It looks for an `actor_net` or `actor_head` and zeros the final Linear layer’s weight and bias when found (leaving hidden layers at their initialization). Check the chosen backbone before assuming it has a recognized head.

Why does zeroing *only* the last layer matter?
- **At step 0 forward pass**: `u_neural = 0 · h + 0 = 0` identically. The deterministic backbone output starts at zero, so the fused mean action starts from the prior. Actual motion depends on the robot, environment, and initial state; stochastic policy sampling can also differ from the mean.
- **At step 0 backward pass**: The gradient with respect to that final layer's weight is `∂L/∂W = (∂L/∂u_neural) · hᵀ`, and `h` is *non-zero*! So neural learning wakes up immediately on the very first gradient update instead of getting stuck at a dead zero-gradient saddle point.

```mermaid
flowchart LR
    OBS["Normalized Obs"] --> UNORM["Invert RunningMeanStd (obs_mean, obs_std)"]
    UNORM --> PRIOR["DifferentiableControlPrior (softplus/sigmoid gains + gain_modulator)"]
    OBS --> BB["Backbone (MLP / GRU / CNN)"]
    BB --> ZERO["Final Actor Head (zero-init at step 0)"]
    PRIOR --> SUM["u_prior + residual_scale * u_neural"]
    ZERO --> SUM
    SUM --> CLIP["clip(-1, 1) -> ControlMixer"]
    BB --> VAL["Value Head V(s)"]
```

---

## 4. How PPO, SAC, TD3, and BC/DAgger co-adapt gains and neural weights together

Because every control gain is just another `nn.Parameter` inside `self.policy`, [`OnlineRLManager`](../../backend/rl/trainer.py) does not need a separate optimizer or black-box tuner. One single `loss.backward()` updates the neural residual *and* the PID/CBF gains simultaneously:

- **PPO** (`update_ppo()`): combines clipped surrogate objective (`clip_ratio = 0.2`), MSE value loss (`value_coef = 0.5`), entropy bonus (`entropy_coef = 0.01`), optional human-override BC loss (`bc_coef = 1.5`), and gradient clipping (`0.5`).
- **SAC** (`update_sac()`): twin Q-critics with soft targets (`τ = 0.005`), auto-tuned temperature `log_alpha`, squashed `tanh` policy sampling, optional human BC term, and gradient clipping (`1.0`).
- **TD3** (`update_td3()`): twin Q-critics, target policy smoothing noise, delayed actor update every 2 steps, and optional human BC term.
- **BC / DAgger** (`update_bc_dagger()`): direct supervised imitation on the `HumanBCBuffer`.

Right after each policy step, `AdaptiveControlSettingsManager.sync_from_policy()` ([`backend/control/adaptive_control.py`](../../backend/control/adaptive_control.py)) performs a **field-selective merge**: it copies *only* the 12 `PRIOR_LEARNABLE_CONFIG_FIELDS` plus `residual_scale` back to the studio readout, clamped against `CONTROL_SETTING_BOUNDS`. Context-owned and user-nudged non-prior fields (like `max_speed_mps`, `kp_yaw`, `cbf_gain`, `min_agl_m`) are never accidentally overwritten by the policy!

```mermaid
sequenceDiagram
    participant Human as Human Override (WASD)
    participant Mgr as OnlineRLManager (30 Hz)
    participant Ctrl as AdaptiveControlSettingsManager
    participant Pol as ControlAugmentedActorCritic
    participant Mix as ControlMixer (240 Hz)

    alt Manual Override Active
        Human->>Mgr: throttle, pitch, roll, yaw
        Mgr->>Mgr: Push (obs, action) to HumanBCBuffer
        Mgr->>Ctrl: apply_user_override_nudge (max delta 0.08/step)
        Ctrl->>Pol: Update clamped PID/CBF params
    else Autonomous Policy
        Mgr->>Pol: forward(obs) -> u_prior + scale * u_neural
    end
    Mgr->>Mix: 8x RK4 substeps (airmode + anti-windup)
    Mgr->>Pol: PPO / SAC / TD3 + bc_coef * BC loss -> backward()
    Pol->>Ctrl: sync_from_policy() (field-selective merge)
```

---

## 5. Bounded human-override nudges & context-aware initialization

Not every robot wants the same starting gains. A `27 g` Nano `crazyflie_21` reacts in milliseconds; a `25 kg` `agri_octocopter_25kg` turns like a cargo van. `derive_context_control_config(robot, env, task)` ([`backend/control/adaptive_control.py`](../../backend/control/adaptive_control.py)) initializes safe starting gains from:

- **Airframe class**: lightweight agile (`mass < 0.8 kg` or `hover_twr >= 3.0`), midweight balanced, or heavy-lift high damping (`mass >= 5.0 kg` or `wheelbase >= 0.85 m`), plus platform-specific `control_profile` and `structure_profile` fields (like `prop_guard`, `foldable`, `flight_stack`, `wind_rating_mps`, `max_tilt_rad`).
- **Environment**: strong wind/turbulence boosts `kp_vel`, `kd_z`, `k_wind`, and `max_tilt_rad`; dense obstacles widen `cbf_safety_dist_m`; thin mountain air (`air_density < 1.1 kg/m³`) lifts `kp_z` and `agl_floor_gain`; flying over water raises `min_agl_m` to at least `1.85 m`.
- **Task**: `obstacle_avoidance`, `flight_control`, `incident_recovery`, or `waypoint_nav`.

When a human pilot grabs the keyboard mid-training, two things happen simultaneously:
1. The raw `(obs, action)` goes into `HumanBCBuffer` for supervised imitation (`human_bc_weight = 1.5`).
2. `apply_user_override_nudge()` nudges the control parameters gently in the pilot's direction — e.g., pushing forward raises `max_speed_mps` and `max_tilt_rad` slightly; hovering calmly raises damping `kd_att` and `kd_z`; climbing near obstacles widens `cbf_safety_dist_m`. Every single nudge is hard-capped at **`_MAX_NUDGE_STEP_DELTA = 0.08`** per step and clamped inside `CONTROL_SETTING_BOUNDS`, but repeated nudges can accumulate within those bounds; bounded settings alone do not prove stability.

---

## 6. Down at the motors: PX4-style airmode desaturation & anti-windup

Suppose your neural policy and cascaded controller both do a great job and ask for a crisp climb *and* a hard bank right simultaneously. At the bottom of the stack sits `ControlMixer` ([`backend/physics/control_mixer.py`](../../backend/physics/control_mixer.py)), which builds the `6 × N` wrench allocation matrix `B` mapping each actuator's force and torque arm (`r × F + s_i · Q · axis`) into body wrench `[Fx, Fy, Fz, Tx, Ty, Tz]`, inverted with a weighted pseudoinverse `W = diag([0.2, 0.2, 1.0, 2.5, 2.5, 1.8])` that prioritizes altitude and attitude moments.

Now imagine a 4-rotor quad asking for normalized linear thrust requests `u_lin = [1.18, 0.58, 1.18, 0.58]` (collective `0.88` + roll differential `0.60`). Look at what happens when you naively clip to `[0, 1]` versus applying **PX4-style airmode desaturation**:

| Method | Motor thrust fractions `u_lin` | Total thrust sum | Roll differential preserved (`M1 − M2`) |
| --- | --- | --- | --- |
| Requested wrench | `[1.18, 0.58, 1.18, 0.58]` | `3.52` | **`0.60`** |
| Naive clip `[0, 1]` | `[1.00, 0.58, 1.00, 0.58]` | `3.16` | `0.42` *(30% of roll authority lost!)* |
| **Airmode shift (subtract `0.18`)** | **`[1.00, 0.40, 1.00, 0.40]`** | `2.80` | **`0.60` *(100% attitude authority preserved!)*** |

In real flight, losing attitude authority during full-throttle recovery is how drones tumble sideways and crash. Shifting collective uniformly inside feasible `[0, 1]` bounds *before* clipping differential roll/pitch/yaw preserves the requested differential in this example, while reducing collective thrust. Saturation, vehicle dynamics, and other constraints can still prevent the requested maneuver. (And converting back to RPM commands applies `sqrt(u_lin)` because rotor thrust is quadratic in speed: `sqrt(1.00) = 1.00`, `sqrt(0.40) = 0.632`.)

Alongside airmode, `_body_rate_pid()` loads platform-specific `rate_kp`, `rate_ki`, `rate_kd`, `max_rate_rads`, `max_tilt_rad`, `d_lpf_hz`, and `airmode_desat` from `robot.control_profile`, and applies **anti-windup clamping**: on saturated axes, the integrator stops accumulating further in the same direction but can still unwind.

---

## Where to next?

Even with modeled physics and embedded control, a policy trained on spotless observations with zero radio delay will still get ambushed by the real world. In [Post 03 — Narrowing the Sim2Real Gap](03-narrowing-the-sim2real-gap.md), we audit every flaw of DroneLab v1.0 and show all six engineering pillars closing that gap.
