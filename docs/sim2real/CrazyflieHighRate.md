# High-rate brushed Crazyflie replay

Two independently recorded Crazyflie 2.1 datasets favored an effective motor time constant near 75 ms. A separate NanoBench firmware trial checked whether the slower actuator dynamics also improved closed-loop tracking on its 40.85 g airframe. [ARPL flight recordings](https://github.com/arplaboratory/data-driven-system-identification/tree/2d267dd07b4262f579ee223d20b26a6dc9d17147/logs_crazyflie) · [IMRCLab flight recordings](https://github.com/IMRCLab/crazyflie-data-collection/tree/4d777a5aef86ec45fb957f70dddb5b7fec2dfbe5/brushed_flights)

## ARPL 1 kHz motor and IMU logs

The three recordings use a 27 g Crazyflie. The first 15 seconds of the authors' collective excitation interval fit a first-order motor response and a shared quadratic thrust curve. The next 15 seconds supply the acceleration test. The roll, pitch, and yaw model fits the early parts of the two other recordings and scores later windows. The benchmark uses the onboard timestamps and integrates the held motor commands. Battery voltage and external pose are unavailable in these captures. [Published identification method and 72 ms estimate](https://arxiv.org/html/2404.07837#S4.SS1)

| Motor time constant | Held-out body Z specific-force RMSE | 100 ms attitude RMSE | 500 ms attitude RMSE |
| --- | ---: | ---: | ---: |
| Instantaneous response | 1.426 m/s² | | |
| 12 ms | 1.222 m/s² | 11.03° | 91.20° |
| 72 ms published estimate | 0.536 m/s² | | |
| 73.29 ms fitted estimate | 0.536 m/s² | 6.86° | 87.56° |

Specific force comes from the body accelerometer. Relative attitude comes from integrating the logged gyroscope from each window's initial sample. The constant-initial-rate reference scores 13.80° at 100 ms and 86.07° at 500 ms. The fitted dynamics improve brief rollouts. By half a second, the rigid-body replay still has substantial error even with the original motor stream. The quadratic thrust curve has an empirical offset and was used only for this replay. [Per-flight capture and replay results](crazyflie-high-rate.report.json)

At the same 27 Hz reporting rate, holding interval means gave **7.23°** at 100 ms and **87.55°** at 500 ms across four sampling phases. Holding point samples gave **8.21°** and **93.15°**. Interval means use commands from the full interval and are evaluated as an offline logging method. They recovered most of the model's full-rate result. [Decimation results and phase sensitivity](crazyflie-high-rate.report.json)

## IMRCLab 500 Hz motor speed and motion capture

The brushed Crazyflie with the RPM and microSD decks weighs 34.7 g. Its onboard telemetry includes applied PWM, battery voltage, and all four measured rotor speeds. The benchmark fits a steady-state RPM scale for each rotor on five recordings and tests four separate recordings. Each comparison uses the same PWM and voltage exponents and refits the RPM scales on the training flights. The later random flights have fixed battery readings and frequent RPM dropouts. The propulsion benchmark uses the nine path-following recordings. [Airframe, logs, and capture configuration](https://github.com/IMRCLab/crazyflie-data-collection/tree/4d777a5aef86ec45fb957f70dddb5b7fec2dfbe5/brushed_flights)

| Motor response | Held-out RPM RMSE | Differential RPM RMSE |
| --- | ---: | ---: |
| Instantaneous response | 1,908 RPM | 1,776 RPM |
| 12 ms | 398 RPM | 291 RPM |
| 73.3 ms from ARPL | 305 RPM | 178 RPM |
| 75.47 ms fitted to measured RPM | 304 RPM | 178 RPM |

The fitted lag lowered RPM error on all four held-out flights, with **23%** lower pooled RMSE across 54,952 samples. This comparison scores speed at the RPM measuring chain, which can contribute delay. The collective fit using training-flight body acceleration and measured RPM yielded a shared thrust coefficient of **1.9942 × 10⁻⁸ N/(rad/s)²** per rotor. [Fit and per-flight metrics](crazyflie-rpm.report.json)

The translation replay uses motion-capture attitude throughout each window and initial position and velocity from a smoothed motion-capture trace. Position at 500 ms came within **4.04 cm** using PWM and the fitted lag, compared with **4.07 cm** using the 12 ms fit. Supplying measured rotor speed gave **2.70 cm** across the same 215 windows. The constant-velocity baseline gave 13.11 cm. The measured-speed comparison isolates the effect of replacing predicted RPM under the same replay conditions. [Conditional translation results](crazyflie-rpm.report.json)

### One-second airborne calibration

The replay waits one second after the first usable airborne sample, fits each rotor's speed scale from the next second of PWM, voltage, and RPM, and freezes the scales. It then predicts RPM from PWM and voltage for the remainder of each recording. The fixed-lag comparison uses the same later samples and position windows for every model. [Prefix calibration and per-flight results](crazyflie-rpm.report.json)

| Rotor speed source | Later RPM RMSE | 500 ms position RMSE | 500 ms altitude RMSE |
| --- | ---: | ---: | ---: |
| Global fit | 307 RPM | 4.01 cm | 3.14 cm |
| One-second per-flight calibration | **148 RPM** | **2.90 cm** | **1.49 cm** |
| Measured RPM throughout | | 2.60 cm | 0.75 cm |

The calibration lowered pooled position error by 28% across 198 half-second windows, with better agreement on all four flights. The export can apply these gains to an IMRCLab-format capture using `--calibration-capture` together with `--robot-output`. The exported profile uses the measured mass of the IMRCLab test airframe. [RPM benchmark and export](../../backend/scripts/benchmark_crazyflie_rpm.py)

### Predicting attitude and position together

The full-state replay initializes position and attitude from the received motion-capture pose and velocity and body rate from the last onboard sample. DroneLab's rigid-body integrator then predicts position and attitude from recorded PWM and voltage. Each window uses a fixed motor-speed calibration fitted during seconds one through two of the airborne recording. Later pose and gyro samples supply the scoring reference. The five training flights fit the marker alignment, roll and pitch inertia, damping, and the moments caused by airflow across the rotors. The fit uses a small-rotor inertia prior and the catalog yaw inertia. [Rotor-drag dynamics](https://arxiv.org/abs/1712.02402) · [IMRCLab system identification study](https://imrclab.github.io/assets/pdf/schicke2023bsthesis.pdf)

| Replay over 195 windows from four held-out flights | 500 ms position RMSE | 500 ms attitude RMSE | 500 ms heading RMSE |
| --- | ---: | ---: | ---: |
| Constant initial velocity and body rate | 13.72 cm | 29.89° | 10.44° |
| Propulsion-calibrated profile | 17.97 cm | 61.80° | 59.15° |
| Previous fit with one-second torque trim | 7.84 cm | 19.00° | 14.37° |
| Previous fit with corrected yaw reaction directions | 7.87 cm | 13.99° | 7.27° |
| Corrected directions and refit, with default airflow moments | 19.37 cm | 43.51° | 28.29° |
| Corrected directions and refit, with fitted airflow moments | **7.89 cm** | **12.61°** | **4.58°** |
| Previous fit with torque trim from the preceding 400 ms | 6.09 cm | 12.28° | 3.29° |
| Corrected directions and refit, with torque trim from the preceding 400 ms | **6.09 cm** | **12.00°** | **2.70°** |
| Measured rotor speeds and torque trim from the preceding 400 ms | 6.22 cm | 12.16° | 2.72° |
| Integrated measured gyro | | 0.80° | 0.76° |

The physics model and flight mixer now use explicit yaw reaction directions. In firmware motor order M1 through M4, they are `−1, +1, −1, +1`. Propeller spin directions drive rotor angular momentum and visualization. The measured yaw response supports the corrected directions in all nine IMRCLab brushed captures and all 15 NanoDrone brushless captures. The effective yaw torque per unit thrust rose from the previous fit's 1.00 mm lower bound to 2.23 mm. [Bitcraze force–torque mixer](https://github.com/bitcraze/crazyflie-firmware/blob/2025.12.1/src/modules/src/power_distribution_quadrotor.c#L95-L104) · [Bitcraze propeller directions](https://www.bitcraze.io/products/propellers-47-17/) · [NanoDrone dataset](https://github.com/idsia-robotics/nanodrone-sysid-benchmark/)

The airflow coefficients scale body roll and pitch moments with rotor thrust and lateral airspeed. Each one-second trim uses the same early interval for each model. The 400 ms trim uses pose and gyro available by the start of each evaluation window. The measured-RPM comparison supplies the full rotor-speed stream. Correcting the directions improved heading on all four held-out flights with the previous coefficients. Refitting lowered pooled heading error further and raised heading error on `jana03` and `jana11` relative to the sign-only variant. Heading comes from the horizontal projection of the body forward axis. [Full-state replay report](crazyflie-dynamics.report.json)

The table uses 2.5 ms steps for all variants. A numerical check on 41 windows, selected to cover each recording and its highest initial angular rates, compared the propulsion-only profile against a 0.625 ms integration step. The 2.5 ms step differed from that reference by 0.54 mm and 0.024° RMSE. The 5 ms step diverged on some windows in `jana01`. [Production rigid-body integrator](../../backend/physics/engine.py)

The Studio rate controller uses the same validated inertia as the rigid-body integrator. In a matched simulated test on the calibrated model, a 0.4 s positive yaw pulse at 18% input left the vehicle 70.4 cm below hover after four seconds with the former inertia floor and 6.1 cm below hover with the corrected inertia.

Private Studio starts with the fit and the frozen gains and trim from the first two airborne seconds of `jana03`. The deployed profile held 2.50 m for 20 simulated seconds, turned 14.41° during the yaw pulse, and ended the four-second recovery at 2.44 m. REST and WebSocket telemetry agreed, and the authenticated LucaGate connection test passed. Physical closed-loop transfer remains unverified. [Calibrated RobotSpec](crazyflie-dynamics.robotspec.json) · [Private Studio](http://127.0.0.1:18432/)

### Heading steps with compiled firmware

Bitcraze’s 500 Hz PID holds a stationary position and tracks 0°, +20°, and −10° heading targets at seconds zero, two, and five. The controller receives the simulated plant state. Each eight-second run uses a fixed motor supply of 4.0, 3.6, or 3.3 V. Heading scores start one second after each change, and position scores cover the whole run. [Firmware source](https://github.com/bitcraze/crazyflie-firmware/tree/252b41341a078c29662ff7bd580985befce42a6c)

| Simulated plant | Completed runs | Settled heading RMSE | Position RMSE |
| --- | ---: | ---: | ---: |
| Propulsion-calibrated profile with corrected directions | 3 of 3 | 12.25–12.30° | 18.97–21.36 cm |
| Fitted dynamics with corrected directions | **3 of 3** | **0.91–0.92°** | **4.42–4.68 cm** |
| Fitted dynamics with reversed yaw reaction | 0 of 3 | | |

With reversed yaw reaction, the plant reached the floor 3.60–3.67 seconds into each run. [Results at each voltage](crazyflie-firmware-yaw.report.json)

Build the pinned host firmware, then run the heading test with the calibrated profiles. [Host firmware build instructions](NanoBench.md#reproduce-and-deploy)

```sh
PYTHONPATH=/path/to/crazyflie-firmware/build backend/.venv/bin/python \
  -m backend.scripts.benchmark_crazyflie_firmware_yaw \
  --output /tmp/crazyflie-firmware-yaw.report.json
```

### Translational drag and the random-flight RPM audit

Three motion-capture positions give a weighted acceleration measurement over 200, 300, or 500 ms without using initial velocity in the fit. The five training flights supplied pose, measured rotor speed, and body airspeed. The fit estimates the force proportional to thrust and lateral airspeed, plus linear drag along the three body axes. The coefficients are 0.0244 s/m for the thrust-dependent term and 0.00439 and 0.00631 N/(m/s) for longitudinal and lateral linear drag, with near-zero vertical drag. The profile uses the previously fitted airflow moments. [Rotor-drag dynamics](https://arxiv.org/abs/1712.02402)

| Held-out replay | Horizon | Windows | Previous position RMSE | Fitted drag position RMSE |
| --- | ---: | ---: | ---: | ---: |
| Path following, with PWM and voltage | 100 ms | 195 | 3.26 mm | 3.01 mm |
| Path following, with PWM and voltage | 250 ms | 195 | 1.21 cm | 1.09 cm |
| Path following, with PWM and voltage | 500 ms | 195 | 7.89 cm | 7.61 cm |
| Random flight, with audited RPM | 100 ms | 236 | 3.04 mm | 2.76 mm |
| Random flight, with audited RPM | 250 ms | 12 | 1.02 cm | 0.95 cm |

At 500 ms, position RMSE fell on three path-following flights and rose from 6.18 to 6.39 cm on `jana11`. Pooled heading RMSE rose from 4.58° to 4.63°. The path replay fits one second of torque trim and motor gains on each flight. The random-flight replay uses the gains and trim from the deployed profile. The drag fit uses only the five training flights. [Per-flight results and input hashes](crazyflie-aerodynamics.report.json)

Motor 1 in the random recordings showed roughly half the RPM implied by the recorded PWM and the other three motors. The audit uses those command estimates to identify the scale error and the onboard vertical specific force to check the correction. For every flight, doubling M1 reduced the error between measured specific force and total thrust divided by mass. On the same 236 windows, applying the correction reduced 100 ms attitude RMSE from 32.77° to 1.43° with the previous dynamics model. The RPM and pose coverage yielded 12 windows at 250 ms and zero at 500 ms. [Motor-by-motor audit and paired replays](crazyflie-aerodynamics.report.json)

The drag-calibrated profile is running in private Studio. It completed the 20-second hover, paired roll pulses, and yaw pulse. REST and WebSocket telemetry agreed, and the authenticated LucaGate check passed. The same profile completed all three compiled firmware yaw trials with under 1° settled heading RMSE. Physical closed-loop transfer remains unverified. [Drag-calibrated RobotSpec](crazyflie-aerodynamics.robotspec.json) · [Private Studio](http://127.0.0.1:18433/)

### Half-second forecasts with RPM dropouts

The replay advances motor speed from recorded PWM and voltage. Each motor with usable RPM samples gets a speed scale from those samples. A motor with missing RPM uses its training-flight scale adjusted by the median scale change of the observed motors. The startup calibration uses a one-second interval after a one-second airborne warmup. The recent calibration fits motor scales over the preceding second and torque trim over the preceding 400 ms. Both freeze their calibration at the start of each forecast. Pose and angular rate initialize the prediction, and motion capture supplies the scoring reference. [Motor lag model](https://arxiv.org/abs/2404.07837)

The controlled experiment hides motor 1 RPM on the four held-out path-following flights. Its paired comparison retains all four channels during calibration. The ten random flights use the M1 scale from the earlier audit and the observations that are available before each handoff. Their recorded voltage is fixed at 3.70 V, so the fitted speed scales are effective at that assumed voltage. The benchmark uses recorded commands throughout each forecast and reserves later RPM for scoring.

| Half-second forecast | Windows | Position RMSE | Attitude RMSE | Heading RMSE |
| --- | ---: | ---: | ---: | ---: |
| Random flights, frozen Studio calibration | 201 | 23.54 cm | 33.64° | 6.05° |
| Random flights, sparse startup calibration | 201 | 11.44 cm | 19.24° | 3.81° |
| Random flights, sparse recent calibration | 201 | **6.24 cm** | **10.07°** | **1.59°** |
| Path following, startup calibration with all four RPM channels | 195 | 7.61 cm | 12.51° | 4.63° |
| Path following, startup calibration with M1 withheld | 195 | 7.65 cm | 12.47° | 4.65° |
| Path following, recent calibration with all four RPM channels | 195 | 5.75 cm | 11.76° | 2.63° |
| Path following, recent calibration with M1 withheld | 195 | 5.74 cm | 11.69° | 2.63° |

Recent calibration reduced position error on all ten random flights. Its 500 ms M1 RPM error rose from 231 to 277 RPM relative to startup calibration, on the 86 endpoints with a usable M1 reading. In the controlled outage, withholding M1 during recent calibration raised M1 RPM RMSE from 157 to 233 RPM with comparable position error. [Forecast results and input hashes](crazyflie-sparse-rpm.report.json)

Private Studio loads the startup calibration from `jana05` with motor 1 RPM withheld. It held 2.50 m for 20 simulated seconds and turned 14.40° in a 0.4-second yaw pulse. REST and WebSocket telemetry matched, and the authenticated LucaGate check passed. The exported profile completed all three eight-second runs with Bitcraze’s compiled PID. Across the 3.3–4.0 V trials, position RMSE fell from 4.42–4.68 to 3.58–3.82 cm and settled heading RMSE rose from 0.91–0.92° to 1.07–1.08°. Physical closed-loop transfer remains unverified. [Sparse-calibrated RobotSpec](crazyflie-sparse-rpm.robotspec.json) · [Private Studio](http://127.0.0.1:18434/)

### Recent thrust and torque calibration

The thrust fit uses the preceding 250 ms of vertical specific force to scale predicted collective thrust divided by mass. It applies the same scale to thrust and drag torque coefficients. The torque fit weights angular impulses from the preceding 400 ms with a 120 ms exponential time constant. Both calibrations use the telemetry available at handoff. The position and attitude forecast then uses the logged PWM and voltage commands. The scale is an effective correction at the observed operating condition and can absorb error in the supply voltage or force model.

| Calibration at the handoff | 500 ms random-flight position RMSE, 201 windows | 500 ms random-flight attitude RMSE | 500 ms path-following position RMSE, 195 windows | 500 ms path-following attitude RMSE |
| --- | ---: | ---: | ---: | ---: |
| Uniform torque trim | 6.24 cm | 10.07° | 5.74 cm | 11.69° |
| Recency-weighted torque trim | 5.87 cm | 9.31° | 4.88 cm | 10.89° |
| Thrust from the accelerometer | 4.86 cm | 9.56° | 5.74 cm | 11.72° |
| Weighted trim and accelerometer thrust | 4.43 cm | 8.87° | 4.87 cm | 10.90° |
| Weighted roll and pitch trim with accelerometer thrust | **4.43 cm** | **8.87°** | **4.87 cm** | **10.79°** |

The random-flight thrust fit lowered altitude RMSE from 3.89 to 1.34 cm. Weighting torque helped most on the path-following flights, where horizontal RMSE fell from 5.50 to 4.61 cm. Weighting all three torque axes raised path-following heading RMSE from 2.63° to 3.34°. Keeping the uniform yaw estimate reduced it to 2.88°, with lower position RMSE on all fourteen flights. [Per-flight results, position components, and input hashes](crazyflie-force-trim.report.json)

The startup profile from `jana05` with M1 withheld uses a 1.019 thrust scale. Private Studio held 2.50 m for 20 simulated seconds and turned 14.40° during a 0.4-second yaw pulse. The REST, WebSocket, and authenticated LucaGate checks passed. With Bitcraze’s compiled PID at 3.3, 3.6, and 4.0 V, position RMSE for the heading-step trial fell from 3.58–3.82 to 3.09–3.32 cm compared with the previous startup calibration. The simulated 12-second figure-eight position RMSE fell from 11.78–11.84 to 11.66–11.72 cm. Physical closed-loop transfer remains unverified. [Calibrated RobotSpec](crazyflie-force-trim.robotspec.json) · [Firmware results](crazyflie-force-trim-firmware.report.json) · [Private Studio](http://127.0.0.1:18435/)

### Motor spin-down and residual attitude error

The replay now uses the specified fall time when the commanded speed is below the current rotor speed. A grid on the five training flights identified 65 ms rise and 135 ms fall as a candidate that fit RPM well. A second candidate used the existing 75.5 ms rise time and the simulator's standard 1.45× fall multiplier. All three comparisons used the same valid RPM observations, recent thrust and torque calibration, and recorded PWM and voltage. RPM observations inside the forecast windows were used for scoring. [Motor-delay identification research](https://arxiv.org/abs/2404.07837)

| Rise and fall times | Path-following RPM RMSE | Random-flight RPM RMSE | 500 ms path position RMSE | 500 ms random-flight position RMSE |
| --- | ---: | ---: | ---: | ---: |
| 75.5 ms each | 140 RPM | 189 RPM | 4.87 cm | 4.43 cm |
| 65 ms rise, 135 ms fall | 108 RPM | 164 RPM | 4.88 cm | 4.47 cm |
| 75.5 ms rise, 109.4 ms fall | 110 RPM | 170 RPM | 4.78 cm | 4.44 cm |

The 75.5/109.4 ms model scored 10.64° attitude and 2.88° heading RMSE across the 195 path windows with M1 withheld. Across the 201 random windows it scored 8.82° attitude and 1.54° heading RMSE. A diagnostic supplied motion-capture attitude at each of the 400 Hz integration ticks. Position RMSE then fell to 2.15 cm on the path windows and 2.41 cm on the random windows, showing how sensitive the remaining translation error is to attitude prediction. [Replay results, diagnostic, and capture hashes](crazyflie-motor-response.report.json)

Comparing gyro-integrated orientation with the received motion-capture poses on the five training flights favored an offset of about 2 ms. Applying that offset had little effect on position or attitude error. [Bitcraze localization protocol](https://www.bitcraze.io/documentation/repository/crazyflie-firmware/master/functional-areas/crtp/crtp_localization/)

The staged RobotSpec combines the previous startup trim with the 75.5/109.4 ms motor response. At 3.3, 3.6, and 4.0 V, Bitcraze's compiled PID reduced yaw-step position RMSE from 3.09–3.32 to 2.99–3.21 cm. Settled heading RMSE rose from about 0.98° to 1.09–1.10°. The 12-second figure-eight changed by less than 0.01 cm in position RMSE at each voltage. Refitting the startup trim with the 65/135 ms candidate produced 5.13–5.41 cm yaw-step position RMSE. [Firmware trial results](crazyflie-motor-response-firmware.report.json)

Private Studio held 2.50 m for 20 simulated seconds. A 0.4-second yaw pulse turned the model 14.01° and left it at 2.72 m after four seconds of recovery. REST and WebSocket telemetry agreed and the authenticated LucaGate check passed. Physical closed-loop transfer remains unverified. [Staged RobotSpec](crazyflie-motor-response.robotspec.json) · [Private Studio](http://127.0.0.1:18436/)

### Recent roll and pitch response

The calibration estimates how strongly changes in motor speed affect roll and pitch. It compares motor and gyroscope angular impulses in 35 ms intervals over the preceding 750 ms. Centering the moment per unit thrust removes the constant trim from the fit. A prior keeps the response near the nominal moment arms when there is little change in motor torque. Each replay fits the gains and trim before handoff and then advances the state with recorded PWM and voltage. [Motor and body dynamics identification](https://arxiv.org/abs/2404.07837)

| Held-out cohort | Windows | 500 ms position RMSE | 500 ms attitude RMSE | 500 ms heading RMSE |
| --- | ---: | ---: | ---: | ---: |
| Paths with M1 withheld | 195 | 4.78 → 4.72 cm | 10.64 → 10.17° | 2.883 → 2.821° |
| Random flights | 201 | 4.44 → 4.43 cm | 8.82 → 8.79° | 1.537 → 1.541° |

Position RMSE fell on all four paths and eight of the ten random flights. Attitude RMSE fell on two paths and seven random flights. The fixed-response comparison reproduces the 75.5/109.4 ms benchmark at all three horizons. [Replay results and capture hashes](crazyflie-tilt-response.report.json)

The staged RobotSpec applies the effective moment arms estimated at startup from `jana05` with M1 withheld. It uses fixed roll and pitch multipliers of 1.00388 and 1.00062. All six simulated trials with Bitcraze’s compiled PID completed, and position RMSE changed by less than 0.01 cm at 3.3, 3.6, and 4.0 V. Private Studio held 2.50 m for 20 simulated seconds and passed the telemetry and hosted LucaGate checks. Independent roll and pitch pulses from hover produced 8.33° and 6.72° of tilt, respectively. Physical closed-loop transfer remains unverified. [RobotSpec](crazyflie-tilt-response.robotspec.json) · [Firmware results](crazyflie-tilt-response-firmware.report.json) · [Private Studio](http://127.0.0.1:18437/)

## NanoBench transfer and Studio deployment

With the NanoBench closed-loop airframe, the 12 ms profile and a copy with 73.3 ms rise and fall constants both finished all twelve 12-second firmware trefoils. Position RMSE was **8.3495 cm** and **8.3490 cm**, respectively. Half-second raw motor replay position error was 37.76 cm and 37.54 cm. With the published sparse motor correction, it was 8.01 cm and 7.95 cm. Refitting the correction for the longer lag gave 8.10 cm. These tests support using the slower lag for the measured IMRCLab propulsion profile and show how little changing lag alone affected NanoBench. [NanoBench replay commands and reference deployment](NanoBench.md#roll-and-pitch-damping-in-closed-loop)

The [IMRCLab RobotSpec](crazyflie-rpm.robotspec.json) uses the measured 34.7 g mass, fitted thrust coefficient, fitted RPM scales, and 75.47 ms motor response. Inertia, yaw torque ratio, and aerodynamics use the Crazyflie catalog estimates. The [private Studio instance](http://127.0.0.1:18430/) loaded the profile, held 2.50 m for 20 simulated seconds, and reported matching REST and WebSocket telemetry. Its authenticated Lucia connection test completed through LucaGate. Closed-loop transfer to the physical airframe remains unverified.

## Reproduce the benchmarks

Check out the two revisions linked above. Use a trusted Bitcraze firmware checkout with `tools/usdlog/cfusdlog.py`. The benchmarks decode the original microSD files, verify their checksums, and record the input hashes in the reports.

```sh
backend/.venv/bin/python -m backend.scripts.benchmark_crazyflie_high_rate \
  "$arpl_checkout/logs_crazyflie" --firmware-dir "$firmware_dir" \
  --output /tmp/crazyflie-high-rate.report.json

backend/.venv/bin/python -m backend.scripts.benchmark_crazyflie_rpm \
  "$imrclab_checkout/brushed_flights/data" --firmware-dir "$firmware_dir" \
  --output /tmp/crazyflie-rpm.report.json --robot-output /tmp/crazyflie-rpm.robotspec.json

backend/.venv/bin/python -m backend.scripts.benchmark_crazyflie_dynamics \
  "$imrclab_checkout/brushed_flights/data" --firmware-dir "$firmware_dir" \
  --output /tmp/crazyflie-dynamics.report.json --robot-output /tmp/crazyflie-dynamics.robotspec.json \
  --calibration-capture "$imrclab_checkout/brushed_flights/data/jana03"

backend/.venv/bin/python -m backend.scripts.benchmark_crazyflie_aerodynamics \
  "$imrclab_checkout/brushed_flights/data" --firmware-dir "$firmware_dir" \
  --output /tmp/crazyflie-aerodynamics.report.json --robot-output /tmp/crazyflie-aerodynamics.robotspec.json

backend/.venv/bin/python -m backend.scripts.benchmark_crazyflie_sparse_rpm \
  "$imrclab_checkout/brushed_flights/data" --firmware-dir "$firmware_dir" \
  --output /tmp/crazyflie-sparse-rpm.report.json --robot-output /tmp/crazyflie-sparse-rpm.robotspec.json

backend/.venv/bin/python -m backend.scripts.benchmark_crazyflie_force_trim \
  "$imrclab_checkout/brushed_flights/data" --firmware-dir "$firmware_dir" \
  --output /tmp/crazyflie-force-trim.report.json --robot-output /tmp/crazyflie-force-trim.robotspec.json

backend/.venv/bin/python -m backend.scripts.benchmark_crazyflie_motor_response \
  "$imrclab_checkout/brushed_flights/data" --firmware-dir "$firmware_dir" \
  --measured-attitude-diagnostic --output /tmp/crazyflie-motor-response.report.json \
  --robot-output /tmp/crazyflie-motor-response.robotspec.json

backend/.venv/bin/python -m backend.scripts.benchmark_crazyflie_tilt_response \
  "$imrclab_checkout/brushed_flights/data" --firmware-dir "$firmware_dir" \
  --output /tmp/crazyflie-tilt-response.report.json --robot-output /tmp/crazyflie-tilt-response.robotspec.json
```

The firmware benchmark takes the exported RobotSpec through `--dynamics`. Its `--figure-eight` flag runs the 12-second position and heading trajectory.
