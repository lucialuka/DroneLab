# 03 — Narrowing the Sim2Real Gap: An Honest Audit and Six Engineering Pillars

Every robotics simulator eventually gets humbled by reality. You train a gorgeous policy on your laptop, watch it weave cleanly through skyscrapers with smooth curves, flash it onto a Jetson Orin Nano, step outside… and the real quadrotor oscillates, drifts sideways, and drops short of the landing pad.

Instead of sweeping that gap under the rug, this post starts with an **honest audit** of why DroneLab v1.0 had a sim2real gap, then walks through the **six concrete pillars** built to close it — without fabricating a single benchmark number.

---

## Part 1: Honest audit of DroneLab v1.0

Here is what made early simulation runs overly optimistic compared to outdoor flight:

1. **Oracle observations**: `PhysicsEngine.get_obs()` originally handed the RL policy noiseless position, velocity, attitude, angular rates, AGL, *and* the exact ground-truth wind vector `current_wind`. Real drones do not have a wind oracle bolted to the mast — they infer wind indirectly through IMU acceleration, tilt angle, and drift.
2. **Zero transport latency**: The moment a policy computed an action, the motors received it on the very next substep, and the policy saw the resulting state immediately. On real hardware, sensor filtering + flight-controller UART/MAVLink + neural inference + ESC protocol (DShot/PWM) easily stack up **20–100 ms** of round-trip lag.
3. **Ideal sea-level rotor thrust**: Early propulsion calibration assumed standard sea-level density (`1.225 kg/m³`) regardless of altitude, heat, or humidity. Fly at 2,500 m and hover RPM jumps dramatically (we computed `+906 RPM` on an X500 V2 in [Post 01](01-physics-engine-under-the-hood.md)).
4. **Symmetric BLDC motor lag**: Spinning down used the same time constant as spinning up, masking real coast-down overshoot during snappy maneuvers.
5. **Missing second-order multi-domain effects**: No rotor gyroscopic precession, simplified flapping drag without pitch/roll flapping moments, no `0.84` coaxial downwash penalty, no rover lateral tire cornering grip or Ackermann yaw coupling, no quadruped torque-speed droop, no AUV anisotropic added-mass damping or `(r_cb - r_com) × F_buoy` righting torque, and missing fixed-wing rate damping / sideslip weathervane stability.
6. **Small, uniform catalog (25 robots)**: Twenty-five great starter robots covered the basics, but lacked multi-size families (micro whoops up to 50 kg agricultural octocopters) and rich per-platform `structure_profile` / `control_profile` metadata reflecting real frame stiffness, prop guards, flight stacks, and PID tuning.

---

## Part 2: Six pillars closing the gap

```mermaid
flowchart LR
    LOG["Real Flight Log (CSV/JSONL/Parquet/BYOD)"] --> SYSID["6. SysID Fit (backend/rl/sysid.py)"]
    SYSID --> PATCH["RobotSpec + DR Config Patch"]
    PATCH --> CAT["5. Multi-Size Catalog (60+ Robots, Profiles)"]
    PATCH --> DR["4. Expanded Domain Randomization"]
    CAT --> SIM["1. 240 Hz Fidelity Physics + Airmode"]
    DR --> SIM
    SIM --> BUF["3. Action & Obs Latency Ring Buffers"]
    SIM --> SENS["2. Noisy / Vibrating Sensors + Wind Mask"]
    SENS --> BUF
    BUF --> POL["Trained Edge Policy (ONNX / TorchScript)"]
    POL --> REAL["Real Flight -> Next Log"]
```

### Pillar 1 — Higher-fidelity physics & second-order smoothness
Every physical gap above is now modeled directly inside [`backend/physics/engine.py`](../../backend/physics/engine.py) and [`backend/physics/control_mixer.py`](../../backend/physics/control_mixer.py) behind explicit, backwards-compatible switches in `PhysicsParams` ([`backend/schemas/models.py`](../../backend/schemas/models.py)):

- `air_density_thrust_scaling` (default `True`)
- `asymmetric_motor_lag` (default `True`)
- `rotor_gyro_enabled` (default `True`)
- `sim2real_enabled` (default `False` so legacy deterministic tests stay 100% reproducible)

On the control/reward side, [`ControlMixer`](../../backend/physics/control_mixer.py) adds PX4-style airmode desaturation and anti-windup clamping, while `PhysicsEngine` tracks `prev_prev_action` so [`backend/rl/reward.py`](../../backend/rl/reward.py) can softly penalize **second-order action acceleration (`action_accel`)** inside `jerk_weight` — discouraging jittery bang-bang outputs that overheat real ESCs and shake cameras.

---

### Pillar 2 — Fused noisy sensors, rotor vibration, and wind masking
When `sim2real_enabled` or `use_noisy_obs` is enabled, `get_obs()` stops handing over oracle truth and instead reads fused measurements from [`SensorSuite`](../../backend/physics/sensors.py), while keeping clean ground truth inside `get_state_dict()` for logging, reward calculation, and debugging.

What does `SensorSuite.measure()` inject?
- **IMU accelerometer & gyroscope**: turn-on bias (`0.2x` noise std), slow per-step bias random walk, white measurement noise scaled by `noise_scale`, and **motor-speed-coupled vibration** proportional to the mean `(rpm / 10000.0) ** 2`! Spin hard to climb out of a dive and your IMU genuinely gets noisier — just like a real carbon frame buzzing at 20,000 RPM.
- **Barometer**: turn-on bias plus altitude noise (`baro_noise_m`).
- **GNSS / GPS**: Gaussian position jitter (`gps_noise_m`), and under `gps_jammed=True`, it holds the last valid fix while drifting via a random walk clamped to `±25.0 m`.
- **Optical flow**: body XY velocity normalized by AGL when below `15 m`.
- **LiDAR**: range noise (`0.015 m` std) clipped to `[0.05, max_range_m]`.
- **Wind masking (`_hide_wind_in_obs`)**: zeros/masks the wind channels in the observation vector so the policy must learn to *feel* and reject gusts from attitude, velocity, and IMU drift rather than cheating with an oracle anemometer.

---

### Pillar 3 — Action & observation latency ring buffers
Real transport pipelines are a conveyor belt. Even at a clean `30 Hz` control loop (`step_dt ≈ 33.33 ms`), a `33 ms` command delay means motors execute what the policy asked **1 step ago**; `66 ms` means **2 steps ago**; `100 ms` means **3 steps ago**.

```mermaid
sequenceDiagram
    participant Pol as 30 Hz Policy
    participant ABuf as Action Ring Buffer
    participant Eng as 240 Hz PhysicsEngine
    participant OBuf as Obs Ring Buffer

    Pol->>ABuf: push(action_t)
    ABuf->>Eng: pop(action_{t - d_act})
    Eng->>Eng: 8x RK4 substeps
    Eng->>OBuf: push(noisy_obs_t)
    OBuf->>Pol: pop(noisy_obs_{t - d_obs})
```

In `PhysicsEngine`, buffer depth is calculated directly from `delay_steps = round(action_delay_ms / (step_dt * 1000))` (and likewise for `obs_delay_ms`), reset cleanly on every `reset()`. When `sim2real_enabled=False` and both delays are `0.0`, the ring buffer is bypassed completely for full backwards compatibility. We also expose `_action_delay_ms_override` so vectorized domain randomization can sample a *different* radio/ESC delay on every episode.

---

### Pillar 4 — Expanded Sim2Real Domain Randomization
If you cannot measure every bolt, battery pack, and wind gust perfectly, train across a realistic distribution of worlds so the policy generalizes to the real one sitting inside that cloud.

[`DomainRandomizer`](../../backend/rl/domain_rand.py) already randomized wind, turbulence, mass, battery internal-resistance sag, initial SoC, spawn jitter, and obstacles — deterministically seeded via `np.random.SeedSequence([seed, env_id, episode_idx])` so parallel rollouts stay reproducible. The expanded `DomainRandomizationConfig` ([`backend/schemas/models.py`](../../backend/schemas/models.py)) adds **nine Sim2Real parameters**:

| Config field | Default | Real-world uncertainty it models |
| --- | --- | --- |
| `com_offset_jitter_m` | `0.0` | Off-center GoPro, LiDAR, or shifted battery strap |
| `inertia_scale_range` | `[1.0, 1.0]` | Payload mass distribution & cable/arm flexibility |
| `motor_kt_scale_range` | `[1.0, 1.0]` | Prop wear, manufacturing tolerances, warm magnets |
| `motor_tau_scale_range` | `[1.0, 1.0]` | ESC timing, bearing drag, slower/faster response |
| `drag_scale_range` | `[1.0, 1.0]` | Dirty frames, open wiring, different canopy shapes |
| `action_delay_ms_range` | `[0.0, 0.0]` | Variable RF link, flight-stack queue, inference jitter |
| `sensor_noise_scale_range` | `[1.0, 1.0]` | Loose soft-mounts, prop balance, GPS multipath |
| `friction_scale_range` | `[1.0, 1.0]` | Wet asphalt vs dry concrete vs gravel/grass |
| `hide_wind_in_obs` | `False` | Removing oracle wind so the policy infers disturbances |

Every sampled parameter is logged verbatim in the returned `params` dictionary for reproducibility, and `DomainRandomizer.sim2real_preset("standard" | "aggressive")` gives you ready-made starting distributions without hand-typing 17 fields.

---

### Pillar 5 — Multi-size family modeling across 60+ real-world robots
Scaling a controller from a 65 mm indoor whoop to a 50 kg agricultural octocopter is not a uniform resize. DroneLab preserves all **25 legacy robot IDs** verbatim while expanding [`backend/catalog/robot_catalog.py`](../../backend/catalog/robot_catalog.py) into **63 real-world robots neatly grouped into 23 multi-size families** (`list_robot_families()` sorted by `size_rank`, searchable via `search_robots()` across `family_name`, `size_label`, `family_id`, and `structure_profile`):

- **Micro & Freestyle**: `betafpv_meteor` (65 / 75 / 85), `bitcraze_crazyflie` (2.1 / 2.1 Brushless), `cinewhoop_ducted` (2.5" / 3.5"), `openfpv_quad` (3" / 5" / 7" / 10")
- **Autonomy & Consumer**: `holybro_px4` (S500 V2 / X500 V2 / X650), `modalai_starling` (2 / 2 Max), `dji_folding` (Mini 4 Pro / Air 3S / Mavic 3 Pro), `parrot_anafi` (USA / AI), `skydio_uav` (2+ / X10)
- **Enterprise, Heavy & Coaxial**: `dji_matrice` (30T / 350 RTK / 600 Pro), `dji_agras` (T25 / T50 coaxial octocopters with `coaxial_efficiency=0.84`), `freefly_systems` (Astro / Alta X), `research_multirotors`, `heavy_coaxial`
- **Winged & Hybrid**: `vtol_fleet` (Wingtra One Gen2, PX4 Standard VTOL, Quantum Trinity Pro, Tiltrotor Osprey), `fixed_wing_fleet` (senseFly eBee X, Mini Talon, Skywalker X8, Survey Cessna)
- **Legged, Ground & Marine**: `unitree_quadruped` (Go2 / B2), `industrial_quadruped` (MIT Mini Cheetah / Spot / ANYmal C), `humanoid_fleet` (Unitree G1 / H1 / Agility Digit), `turtlebot_ros2` (3 Waffle Pi / 4 Standard), `clearpath_ugv` (Jackal / Husky A200 / Warthog), `rover_fleet` (F1TENTH / AgileX Scout Mini), `marine_rov` (Chasing M2 Pro / BlueROV2 Standard / Heavy)

Every robot carries two structured engineering profiles:
- **`structure_profile`**: frame material, arm count, foldable/prop-guard/IP rating, coaxial stack, wing span & aspect ratio, wheel radius & track width, AUV `cb_offset_m` & `added_mass_ratio`, leg DoF, and wind rating.
- **`control_profile`**: flight stack (PX4, ArduPilot, Betaflight, ArduSub, ROS 2), inner-loop `rate_kp / rate_ki / rate_kd`, `max_rate_rads`, `max_tilt_rad`, `d_lpf_hz`, `airmode_desat`, and `motor_tau_down_ratio`.

---

### Pillar 6 — System Identification (SysID) from real flight logs
Domain randomization helps you survive uncertainty; **System Identification** shrinks that uncertainty using actual data from *your* robot.

`fit_sysid_from_transitions(robot, env, rows)` in [`backend/rl/sysid.py`](../../backend/rl/sysid.py) (exposed via `POST /api/rl/sysid/fit`) takes either DroneLab transitions or arbitrary uploaded BYOD flight logs (auto-inferring position, velocity, action, and `dt` keys) and runs deterministic coordinate search to estimate four real parameters minimizing **1-step physics velocity prediction RMSE**:

1. `drag_scale`
2. `thrust_scale`
3. `motor_tau_scale`
4. `action_delay_ms`

It returns a structured **Sim2Real Gap Audit** — computed straight from your uploaded log, never hardcoded:
- `sim2real_score` (0–100)
- `baseline_rmse_vel`, `fitted_rmse_vel`, and `improvement_pct`
- `estimated_delay_ms` and `fitted_params`
- `gap_breakdown` across five axes: `aerodynamics`, `actuator_lag`, `latency`, `sensor_noise`, and `control_authority`
- `recommended_robot_patch` (ready to apply to your `RobotSpec`) and `recommended_dr_config` (tightened around the real residuals!)

Studio uses the held-out velocity RMSE to decide whether the patch reduced error. See the [reproducible Crazyflie flight benchmark](../SIM2REAL.md) for the measured results, test split, and simulator profile.

> [!TIP]
> Notice the healthy loop: run a short hover/step flight outdoors, upload the CSV/Parquet log, run SysID to measure your real delay and drag, patch your `RobotSpec`, and narrow your DR ranges around the true hardware instead of training blindly across huge worst-case bounds.

---

## Where to next?

Speaking of uploading your own real flight logs: how do you co-train on a custom CSV, Parquet, NPZ, or LeRobot ZIP *without* throwing away your column names or corrupting your past runs? That is [Post 04 — Bringing Your Own Data to RL](04-bringing-your-own-data-to-rl.md).
