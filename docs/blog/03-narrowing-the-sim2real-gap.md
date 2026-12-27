# 03 — Narrowing the Sim2Real Gap: An Honest Audit and Six Engineering Pillars

Every robotics simulator eventually gets humbled by reality. You train a gorgeous policy on your laptop, watch it weave cleanly through skyscrapers with smooth curves, flash it onto a Jetson Orin Nano, step outside… and the real quadrotor oscillates, drifts sideways, and drops short of the landing pad.

This post describes common sources of sim-to-real mismatch and six mechanisms intended to reduce it. Their effect depends on the vehicle and experiment; models and training options alone do not demonstrate hardware transfer.

---

## Part 1: Where simulation can become optimistic

These are common sources of mismatch to check when configuring a simulator and comparing it with outdoor flight:

1. **Oracle observations**: a policy can be given noiseless position, velocity, attitude, angular rates, AGL, *and* the ground-truth wind vector `current_wind`. Real drones do not have a wind oracle bolted to the mast — they infer wind indirectly through IMU acceleration, tilt angle, and drift.
2. **Zero transport latency**: without configured delay, the next mixer substep can use the latest action. Real sensor filtering, transport, inference, and ESCs contribute delays that must be measured on the intended setup.
3. **Ideal sea-level rotor thrust**: a model that always assumes standard sea-level density (`1.225 kg/m³`) misses changes with pressure, temperature, and humidity. The illustrative X500 calculation in [Post 01](01-physics-engine-under-the-hood.md) predicts about `+906 RPM` under its chosen alpine conditions; actual hover RPM depends on the vehicle and surroundings.
4. **Symmetric BLDC motor lag**: using the same spin-up and spin-down time constant can miss coast-down effects during rapid maneuvers.
5. **Missing second-order effects**: an airframe model can omit rotor precession, flapping moments, or coaxial interference; a rover, legged robot, underwater vehicle, or wing has its own sources of mismatch. The engine includes approximations of these effects, but their parameters still need validation.
6. **An unsuitable catalog profile**: robot size, payload, propulsion, and controller settings affect dynamics. A catalog entry is a starting point, not a measurement of a specific vehicle.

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
    SIM --> BUF["3. Action Queue & Obs Delay Buffer"]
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
- `sim2real_enabled` (default `False`; reproducibility also depends on seeds and the rest of the configuration)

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

### Pillar 3 — Action and observation latency
The action and observation paths use different timing. Commands carry an arrival timestamp and are released to the mixer at the first physics substep at or after that timestamp. Observations are delayed by a rounded number of control steps. At the default 30 Hz control and 240 Hz physics settings, a 12 ms action delay first reaches the mixer at 12.5 ms, while a 33 ms observation delay rounds to one control step (about 33.3 ms).

```mermaid
sequenceDiagram
    participant Pol as 30 Hz Policy
    participant ABuf as Timestamped Action Queue
    participant Eng as 240 Hz PhysicsEngine
    participant OBuf as Obs Ring Buffer

    Pol->>ABuf: push(action_t)
    ABuf->>Eng: release when arrival time is reached
    Eng->>Eng: 8x RK4 substeps
    Eng->>OBuf: push(noisy_obs_t)
    OBuf->>Pol: pop(noisy_obs_{t - d_obs})
```

The observation buffer depth is `round(obs_delay_ms / (step_dt * 1000))`; rounding means short delays may map to zero whole observation steps. The action queue, in contrast, resolves delays at substep boundaries and preserves command order. `reset()` clears transport state, and `_action_delay_ms_override` lets domain randomization vary action delay across episodes. See [`PhysicsEngine.step`](../../backend/physics/engine.py) and the [timing validation](../SIM2REAL.md#changes-to-the-simulator).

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

### Pillar 5 — Multi-size family modeling
Scaling a controller from a 65 mm indoor whoop to a 50 kg agricultural octocopter is not a uniform resize. The catalog in [`backend/catalog/robot_catalog.py`](../../backend/catalog/robot_catalog.py) includes robot profiles and family groupings across domains. In this checkout, `list_robots()` returns **92 entries** and `list_robot_families()` returns **52 groupings**; counts may change as the catalog grows. Examples include:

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

When enough data is available, the fitter reserves separate segments or a chronological tail for validation. If it cannot make a valid split, it reports no held-out validation; do not interpret training error as independent evidence. Studio uses held-out velocity RMSE to assess whether a patch reduced error.

### What the measurements actually show

The [NanoDrone replay](../SIM2REAL.md#held-out-replay) evaluated 387 non-overlapping 500 ms windows from three held-out flights. At that horizon, position RMSE fell from **9.02 cm to 8.39 cm** (about **7.0%**) and velocity RMSE from **0.2208 to 0.2159 m/s** (about **2.2%**). At 100 ms, velocity RMSE increased from 0.0667 to 0.0700 m/s. The replay uses logged attitude and rotor speed to advance translation: it is not a full-state forecast or a closed-loop hardware flight. The [NanoBench experiments](../sim2real/NanoBench.md) investigate a different airframe and command-to-motion setup; their numbers should not be mixed with this benchmark.

> [!TIP]
> Use representative logs to fit a candidate model, validate it on separate segments or flights, and choose randomization ranges informed by measured variation. An estimated parameter is model-dependent and may not be uniquely identifiable from the available data.

---

## Where to next?

Speaking of uploading your own real flight logs: how do you co-train on a custom CSV, Parquet, NPZ, or LeRobot ZIP *without* throwing away your column names or corrupting your past runs? That is [Post 04 — Bringing Your Own Data to RL](04-bringing-your-own-data-to-rl.md).
