# Sim-to-real validation

Simulation can make a controller look convincing before it has faced a real vehicle. This page collects DroneLab's comparisons with recorded Crazyflie flights and explains what each comparison can—and cannot—establish. The results are evidence about the particular aircraft, logs, and protocols described below, not a guarantee of flight performance on another vehicle.

### Find the right experiment

| If you want to know… | Start here | What is supplied to the simulator? |
| --- | --- | --- |
| How accurately the force model predicts translation | [Held-out replay](#held-out-replay) | Initial position and velocity, plus recorded attitude and rotor speeds throughout each window. |
| How position **and** orientation evolve together | [Predicting brushless attitude](#predicting-brushless-attitude) | Initial state and recorded rotor speeds; the replay predicts the subsequent rigid-body state. |
| How a brushed vehicle responds to commands and firmware | [NanoBench experiments](sim2real/NanoBench.md) | The answer varies by experiment: recorded PWM and voltage for replay, or firmware-generated commands for closed-loop simulation. |
| How motor response and recording rate affect estimates | [High-rate experiments](sim2real/CrazyflieHighRate.md) | Recorded high-rate motor and sensor signals; see each experiment for its calibration and held-out split. |
| What changes when thrust is sampled throughout an integration step | [Rotor timing](#rotor-timing-under-recorded-inputs) | Recorded PWM and voltage with the same prefit vehicle model evaluated twice. |
| How to calibrate an underwater vehicle | [Marine vehicle calibration](#marine-vehicle-calibration) | Synchronized submerged motion, actuator commands, and RPM. |
| Whether a local supervisor can route around an obstacle | [Waypoint supervisor experiments](ONBOARD.md#closed-loop-simulator-experiment) | Simulator-supplied pose and map, wind and command delay, and the same flight controller in both arms. |

Each study has its own airframe, inputs, fit, test split, and metric. Read a result alongside its baseline and conditions; numbers from different rows or experiments are not automatically a ranking. In particular, “closed loop” here describes a simulated plant driven by a controller, not a physical aircraft flight.

## Marine vehicle calibration

The marine SysID path fits a reduced-order force model to velocity changes in submerged logs. It excludes surface and near-bottom intervals, uses logged signed thruster RPM to initialize motor state when available, and maps logged ENU current into the modeled water flow. For a separate test, reserve later passes or entire episode IDs and compare nominal versus fitted velocity error. The workflow applies a calibration only when the held-out replay improves.

Headless marine evaluation reports simulated mission success, bottom clearance, DVL lock, and energy under seeded perturbations. Values from the simulator describe those scenarios. Physical transfer for a specific AUV requires independent field telemetry. [Marine simulator guide](MARINE.md)

## Results at a glance

The v1.3.0 motor integration experiment used 457 held-out half-second windows across six NanoBench recordings. Sampling motor speed at the RK4 stages reduced 500 ms position RMSE from 10.10 to 10.08 cm with the same prefit profile and recorded inputs. [Rotor timing experiment](#rotor-timing-under-recorded-inputs)

DroneLab’s Crazyflie Brushless lab profile reduced 500 ms position RMSE from **9.02 cm to 8.39 cm** and velocity RMSE from **0.221 to 0.216 m/s** across three held-out flights. The benchmark replays translation with logged attitude and rotor speed. Full-state prediction and closed-loop hardware transfer require separate measurements.

The [NanoBench command-to-motion experiment](sim2real/NanoBench.md) advances position, velocity, attitude, and body rates together from flight PWM and battery telemetry on a separate brushed Crazyflie 2.1.

The same experiment runs the compiled Bitcraze PID against DroneLab’s calibrated dynamics. Matching the controller’s hover thrust to the instrumented mass improved agreement on several archived flights. Fitting propulsion from earlier airborne telemetry also recovered a 3.15 V tracking run and improved agreement on four fresh flights. Measurements from the intended vehicle are still needed to validate transfer.

A controller replay audit on 12 NanoBench flights reduced PWM error from 23.0 to 5.8 percentage points by supplying recorded attitude and thrust references to the inner loops. This identifies the outer-loop command reconstruction as a separate source of error in firmware-in-the-loop measurements. [Controller replay audit](sim2real/NanoBench.md#matching-the-recorded-pid-commands)

An eight-flight propulsion fit reduced six-second firmware tracking error from 18.08 to 16.64 cm across 12 flights using one duty-cycle profile. The private Studio deployment uses that profile. [Propulsion fit and deployment](sim2real/NanoBench.md#duty-cycle-and-voltage-across-flights)

Using a published yaw torque ratio raised twelve-second firmware completions from 10 to 12 out of 12 and twenty-second medium trefoil completions from one to four. The recorded-input yaw replay had higher heading error. [Yaw calibration results](sim2real/NanoBench.md#yaw-torque-in-longer-firmware-runs)

Predicting battery voltage from simulated motor demand completed all 12 twelve-second trials and all four twenty-second medium trials without future voltage samples. Voltage RMSE fell from 63 to 49 mV over a fixed-voltage baseline at twelve seconds. Position RMSE against motion capture was 12.67 cm with forecast voltage and 12.45 cm with recorded voltage. [Voltage forecasting results](sim2real/NanoBench.md#closed-loop-voltage-forecasting)

Restoring the firmware altitude integrators from pre-handoff telemetry reduced twelve-second position RMSE from 12.67 to 10.99 cm across twelve trefoils using forecast battery voltage. Altitude RMSE fell from 6.93 to 2.97 cm, and all twelve trials completed. The position gap is now concentrated in the horizontal plane. [Altitude state recovery](sim2real/NanoBench.md#restoring-altitude-controller-state)

Setting the roll and pitch damping terms to the fitted lower bound brought twelve-second position RMSE down to 8.35 cm and twenty-second medium trefoil RMSE to 5.35 cm. The closed-loop profile is deployed in the private Studio. The same profile raised half-second position RMSE in recorded-motor replay from 10.27 to 37.76 cm. [Damping experiment and deployment](sim2real/NanoBench.md#roll-and-pitch-damping-in-closed-loop)

Reconstructing differential moments from the sparse motor logs reduced the closed-loop profile's half-second replay error from 37.76 to 8.01 cm across 457 windows. In a simulated logging experiment, using 27 Hz interval means in place of snapshots reduced attitude RMSE from 62.20° to 2.64°. [Motor-log replay and capture setup](sim2real/NanoBench.md#reconstructing-sparse-motor-logs)

Two independent high-rate fits on brushed Crazyflies favored a motor response near 75 ms. It cut held-out RPM error from 398 to 304 RPM on four flights. One second of RPM calibration per flight reduced later 500 ms position RMSE from 4.01 to 2.90 cm when the replay used motion-capture attitude. The RPM-calibrated RobotSpec completed a 20-second hover in private Studio staging. [High-rate experiments and deployment](sim2real/CrazyflieHighRate.md)

On 195 held-out windows, correcting the Crazyflie yaw reaction directions and refitting yaw reduced 500 ms heading RMSE from 14.37° to 4.58° and total attitude RMSE from 19.00° to 12.61°. Position error stayed near 7.9 cm. Estimating torque trim from the preceding 400 ms brought position error to 6.09 cm and heading error to 2.70°. The fitted dynamics also completed three simulated yaw trials with Bitcraze’s compiled PID and passed private Studio checks through LucaGate. [Full-state experiments and deployment](sim2real/CrazyflieHighRate.md#predicting-attitude-and-position-together)

Fitting translational drag lowered 500 ms position RMSE from 7.89 to 7.61 cm on the same held-out paths. An audit of ten additional random flights found a half-speed reading on motor 1. Correcting that channel brought 100 ms attitude RMSE from 32.77° to 1.43° across 236 windows. With the audited RPM, fitted drag reduced 100 ms position RMSE from 3.04 to 2.76 mm. The drag-calibrated profile passed the private Studio checks through LucaGate. [Drag fit, RPM audit, and deployment](sim2real/CrazyflieHighRate.md#translational-drag-and-the-random-flight-rpm-audit)

Calibrating from recent RPM and gyro history let the PWM replay cover 201 half-second windows across the ten random flights. Position RMSE fell from 23.54 to 6.24 cm and attitude RMSE from 33.64° to 10.07° compared with the frozen Studio calibration. In a separate test on 195 path-following windows, deliberately withholding M1 during recent calibration gave 5.74 cm position RMSE, compared with 5.75 cm with all four channels. The startup calibration with M1 withheld passed private Studio checks through LucaGate. [Sparse-RPM forecasts and deployment](sim2real/CrazyflieHighRate.md#half-second-forecasts-with-rpm-dropouts)

Fitting thrust from the preceding 250 ms of accelerometer data and weighting recent roll and pitch residuals lowered half-second position RMSE from 6.24 to 4.43 cm on random flights and from 5.74 to 4.87 cm on the paths with M1 withheld. Position error fell on all fourteen flights. The recalibrated startup profile passed Studio checks through LucaGate and six simulated trials with Bitcraze’s compiled PID. [Thrust and torque calibration, firmware trials, and deployment](sim2real/CrazyflieHighRate.md#recent-thrust-and-torque-calibration)

Setting motor spin-down to 109 ms with a 75 ms rise time reduced RPM RMSE from 140 to 110 on path-following flights and from 189 to 170 on random flights. Position RMSE at 500 ms changed from 4.87 to 4.78 cm on the paths and from 4.43 to 4.44 cm on the random flights. Supplying measured attitude during replay brought those errors to 2.15 and 2.41 cm. The slower spin-down profile is available in private Studio. [Motor response, replay diagnostics, and deployment](sim2real/CrazyflieHighRate.md#motor-spin-down-and-residual-attitude-error)

Calibrating roll and pitch response from the preceding 750 ms lowered 500 ms attitude RMSE from 10.64° to 10.17° on the paths with M1 withheld and from 8.82° to 8.79° on random flights. Position RMSE fell on 12 of the 14 flights. A fixed startup profile passed Studio checks through hosted LucaGate and completed six simulated trials with Bitcraze’s compiled PID. [Tilt response, replay results, and deployment](sim2real/CrazyflieHighRate.md#recent-roll-and-pitch-response)

## Research and setup

- The NanoDrone benchmark provides 100 Hz data for a 45 g Crazyflie 2.1 Brushless. Its official split holds out every Melon flight. DroneLab used the published mass and inertia, fitted its shared thrust coefficient, lateral rotor drag, and vertical linear drag on the 12 training flights, and evaluated all three held-out flights. [Benchmark paper](https://arxiv.org/abs/2512.14450)
- Motor speed describes the output of the motor and ESC. Identifying command-to-motion delay and motor lag calls for synchronized pre-actuator commands and motion measurements. The NanoDrone exercise isolates aerodynamics by using the measured speeds directly. [Data-Driven System Identification of Quadrotors Subject to Motor Delays](https://arxiv.org/abs/2404.07837)
- Calibration and domain randomization address different parts of the transfer problem. The fitted model estimates nominal dynamics. Repeated experiments can estimate parameter variation for training around that model. DroneLab expresses recommended scale ranges relative to the calibrated robot. [BayesSim](https://arxiv.org/abs/1906.01728)

## Held-out replay

The fit minimizes velocity-change error over 100 ms intervals. The evaluation uses 387 non-overlapping 500 ms windows and measures position and velocity RMSE at three horizons. Each window starts from logged position and velocity. The replay then integrates DroneLab’s force model in still air with logged attitude and rotor speed. The test airframe had a measured total mass of 45 g. The stock catalog profile’s simulated mass is 56 g.

For this translation benchmark, position RMSE at a given horizon is the root mean squared **3D distance** between predicted and recorded positions across the windows:

$$\operatorname{RMSE}_{p}=\sqrt{\frac{1}{N}\sum_{i=1}^{N}\lVert\hat{\mathbf p}_i-\mathbf p_i\rVert_2^2}.$$

Here, $N$ is the number of evaluated windows, $\hat{\mathbf p}_i$ is the simulated position, and $\mathbf p_i$ is the recorded position at that horizon. Velocity RMSE is calculated the same way using velocity vectors, so its units are m/s. This is a 3D vector error, not a per-axis average; the implementation is in [`benchmark_nanodrone.py`](../backend/scripts/benchmark_nanodrone.py). RMSE is sensitive to large errors and does not by itself describe worst-case error or uncertainty across flights.

| Horizon | Catalog position RMSE | Calibrated position RMSE | Catalog velocity RMSE | Calibrated velocity RMSE |
| --- | ---: | ---: | ---: | ---: |
| 100 ms | 2.01 cm | 1.99 cm | 0.0667 m/s | 0.0700 m/s |
| 250 ms | 3.85 cm | 3.65 cm | 0.1254 m/s | 0.1282 m/s |
| 500 ms | 9.02 cm | 8.39 cm | 0.2208 m/s | 0.2159 m/s |

At 500 ms, the constant-velocity baseline scored 39.46 cm and 1.5795 m/s. Updating the mass alone increased error to 32.62 cm and 1.2609 m/s. Fitting thrust with the measured mass recovered 9.01 cm and 0.2202 m/s. Adding the drag fit produced the final results. Short-horizon velocity error rose by 4.8% at 100 ms and 2.2% at 250 ms.

For example, the 500 ms position result is approximately **7.0% lower** than the catalog result: $(9.02 - 8.39) / 9.02 \times 100$. This is a relative change in error on these windows, not a 7% increase in flight success. The shorter-horizon velocity regressions are a reminder to inspect every metric, not just the most favorable one.

The fit yielded a thrust coefficient of 3.745 × 10⁻⁸ N/(rad/s)² per rotor, a blade-flapping coefficient of 0.0315 s/m, and vertical linear drag of 0.0190 N/(m/s). Refitting after excluding each training trajectory family gave a thrust coefficient range of 3.736–3.755 × 10⁻⁸. The drag estimates varied more. Direct integration of the logged velocities differed from the logged positions by 4.46 cm RMSE at 500 ms, which gives a reference for consistency between the two motion signals.

## Predicting brushless attitude

This experiment starts each window from the logged pose, velocity, and body rate. It advances the full state from recorded rotor speeds using NanoDrone’s motor positions and yaw reaction signs, with the translation fit fixed. The angular fit uses nine Chirp, Random, and Square flights. The fourth run in each family supplies development data. All three Melon flights supply the final 387 test windows. The constant-body-rate reference follows the rotational approximation in the benchmark paper. [NanoDrone methods](https://arxiv.org/html/2512.14450v1#S6.SS3)

| Full-state model | 250 ms attitude RMSE | 500 ms attitude RMSE | 500 ms position RMSE | 500 ms body-rate RMSE |
| --- | ---: | ---: | ---: | ---: |
| Constant initial body rate | 7.74° | 21.45° | 13.00 cm | 1.231 rad/s |
| Fitted trim, damping, and yaw torque | 19.51° | 37.50° | 26.38 cm | 1.474 rad/s |
| Added roll and pitch moments proportional to thrust and body-frame airflow | 10.68° | 14.13° | 15.79 cm | 1.402 rad/s |
| Added airflow moments and fitted effective inertia | 10.00° | 18.57° | 16.19 cm | 1.218 rad/s |

The airflow fit lowered 500 ms attitude error and increased position error on all three held-out flights. Both effective inertia scales reached their 2.4× upper bounds. Integrating all logged gyro samples from the start of each window differed from the motion-capture attitude by 1.65° RMSE at 500 ms. [Per-flight results](sim2real/nanodrone-attitude.report.json)

```sh
backend/.venv/bin/python -m backend.scripts.benchmark_nanodrone_attitude \
  /path/to/data.zip --output /tmp/nanodrone-attitude.json
```

## Rotor timing under recorded inputs

The physics engine integrates the first-order actuator model at the start, midpoint, and end of each substep. Earlier code used the end speed during the whole substep. That leads the actuator during a rising command. The battery model now receives the average stage power over the substep.

We froze the existing NanoBench RobotSpec, PWM alignment, voltage inputs, initial motion-capture pose and rates, and 5 ms physics step. We replayed the same 457 non-overlapping airborne windows from six held-out flights with end-speed and stage-speed integration. The comparison changes rotor timing only, with no parameter refit. [NanoBench data and recording details](https://github.com/syediu/nanobench/tree/934a1ab92c458cad99c9278a5cb63bf68af6e56c)

| Horizon | Position RMSE, end speed | Position RMSE, stage speed | Attitude RMSE, end speed | Attitude RMSE, stage speed |
| --- | --- | --- | --- | --- |
| 100 ms | 2.041 mm | 2.040 mm | 2.974° | 2.964° |
| 250 ms | 15.227 mm | 15.202 mm | 7.458° | 7.448° |
| 500 ms | 100.954 mm | 100.840 mm | 14.156° | 14.151° |

The aggregate effect on these recordings is small. Bench tests verify the analytic thrust integral and observation delivery with varying loop periods. Contact tests check thin walls, an open mesh, a courtyard, and a small obstacle. The per-rotor ground-effect change is supported by a simulated restoring-moment regression and published experiments on partial ground effect. Geometric collision boundaries and controller transfer still require physical measurements. [Partial ground-effect study](https://doi.org/10.1155/2017/1823056)

```bash
python -m backend.scripts.benchmark_motor_stage_timing path/to/NanoBench/datasets/dataset \
  --output /tmp/dronelab-motor-stage-report.json
```

[Raw results by flight and horizon](sim2real/motor-stage-timing.report.json)

## Changes to the simulator

- The engine and mixer honor the mass of nano airframes, and the engine preserves valid small inertia tensors. CAD import and domain randomization preserve these values throughout the workflow.
- The collective-thrust and attitude modes use the simulated vehicle mass, local gravity, and rotor air density when converting forces and torques into motor commands.
- The optional body-frame linear drag coefficients supplement the existing quadratic drag model.
- Command transport now releases actions at physics ticks. With 30 Hz control and 240 Hz physics, a configured 12 ms delay first reaches the mixer at 12.5 ms.
- Studio’s **Runs & Hub → Sim2Real System Identification** validates fitted parameters on separate log segments or a chronological tail. **Apply Patch** appears when held-out velocity error improves. The calibration applies to the active simulator. Domain randomization remains a separate training setting.

In a synthetic calibration with two independent runs, system identification recovered a 12.5 ms delay from a configured 12 ms transport delay. Held-out one-step velocity RMSE dropped from 0.01443 to 0.00040 m/s. This verifies timing and application in the simulator.

## Hardware comparison inputs

Use synchronized timestamps for applied motor commands, terminal battery voltage, pose and body rates, controller setpoints, and controller outputs. Measured RPM helps distinguish motor response from aerodynamic error. Record vehicle mass and payload, firmware revision, controller settings, and setpoint modes. Reserve whole flights for comparison of command-to-motion error, closed-loop tracking error, and completion rate.

## Reproduce and load

Download `data.zip` from the [NanoDrone v1.0 release](https://github.com/idsia-robotics/nanodrone-sysid-benchmark/releases/tag/v1.0). The archive used here has SHA-256 `5561a4d90652fc64fbbbbe93e7cf4a8f8eb66984304f435eb507c29119d7dd43`.

```sh
backend/.venv/bin/python -m backend.scripts.benchmark_nanodrone /path/to/data.zip --output-dir /tmp/nanodrone-replay
```

The command writes per-flight and aggregate metrics to `report.json`, a simulator robot profile to `robot.json`, and the replay environment to `environment.json`. Studio can also import the [fitted Crazyflie profile](sim2real/nanodrone.robotspec.json).

```sh
curl --fail --json @/tmp/nanodrone-replay/robot.json \
  -X PUT http://127.0.0.1:8420/api/robots/active
curl --fail --json @/tmp/nanodrone-replay/environment.json \
  -X PUT http://127.0.0.1:8420/api/environments/active
```
