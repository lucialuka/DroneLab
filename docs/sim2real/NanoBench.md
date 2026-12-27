# NanoBench command-to-motion validation

DroneLab’s calibrated brushed Crazyflie 2.1 reduced 500 ms position RMSE from **70.34 cm to 10.10 cm** across 457 windows from six held-out NanoBench flights. Velocity RMSE fell from **2.839 to 0.575 m/s**. The simulator started each window from motion-capture state and predicted the ensuing motion using the recorded motor duty cycles and terminal voltage. [NanoBench paper](https://arxiv.org/abs/2603.09908) · [Per-flight results](nanobench.report.json)

## Experiment

The instrumented vehicle weighed 40.85 g. The fit uses the first multisine flight. The second multisine flight guides selection of the motor response and angular damping. The evaluation uses the fast circle, medium helix, medium oval, fast Lissajous, random waypoints, and battery-drain flights. Airborne evaluation samples cover 3.10–3.65 V. The split uses published flight recordings and reports DroneLab’s own windowed RMSE protocol. [Dataset and license](https://github.com/syediu/nanobench/tree/934a1ab92c458cad99c9278a5cb63bf68af6e56c)

Windows contain 500 ms of consecutive airborne samples at 100 Hz. A replay window starts above 0.38 m with each motor above 15% PWM. Those conditions must hold throughout the window, and the loader breaks segments at missing or invalid samples. The battery-drain recording contains out-of-range PWM samples after landing. The retained airborne data includes that flight’s low-voltage interval.

For a motor with the fitted PWM response, steady rotor speed scales with the product of duty cycle and terminal voltage raised to the fitted exponent of 0.85. Prediction uses a 12 ms first-order motor response and a 28 ms effective PWM alignment offset. The two timing values characterize this replay with the published sampling and synchronization. DroneLab uses the same voltage-dependent speed ceiling for speed requests in Studio and integrates all six rigid-body degrees of freedom with the production physics engine. [Bitcraze motor measurements](https://www.bitcraze.io/documentation/repository/crazyflie-firmware/master/functional-areas/pwm-to-thrust/)

The calibrated profile includes a fitted thrust coefficient, rotor flapping, vertical drag, roll and pitch inertia, center of mass, and yaw torque. The yaw inertia uses a mass-scaled catalog estimate. Effective angular damping was selected from multistep development runs and used unchanged for evaluation. The profile’s mass, geometry, and motor response apply to this specific brushed lab vehicle.

## Held-out results

| Horizon | Catalog position | Calibrated position | Catalog velocity | Calibrated velocity | Catalog attitude | Calibrated attitude | Catalog body rate | Calibrated body rate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 100 ms | 2.79 cm | 0.20 cm | 0.559 m/s | 0.039 m/s | 4.23° | 2.97° | 1.779 rad/s | 0.661 rad/s |
| 250 ms | 17.49 cm | 1.52 cm | 1.406 m/s | 0.163 m/s | 8.51° | 7.46° | 1.775 rad/s | 0.642 rad/s |
| 500 ms | 70.34 cm | 10.10 cm | 2.839 m/s | 0.575 m/s | 13.91° | 14.16° | 1.783 rad/s | 0.662 rad/s |

At 500 ms, the measured-mass and voltage-response ablation reached 25.04 cm position RMSE and 1.087 m/s velocity RMSE. Constant velocity and body rate reached 12.41 cm, 0.480 m/s, and 13.45° attitude RMSE at the same horizon. The calibrated simulator improved position across all six flights. Half-second attitude improved on three flights and worsened on three, with the largest increase on the battery-drain hover. The primary validation remaining is closed-loop performance on a physical test vehicle.

## Replication and attitude diagnosis

The same profile reduced 500 ms position RMSE from 59.32 cm to 12.25 cm and velocity RMSE from 2.409 to 0.657 m/s over 403 windows from six additional flights. Half-second attitude RMSE rose from 13.23° to 14.51°. Comparing the body up vectors gives 13.04° to 14.44° tilt RMSE, while heading RMSE fell from 2.44° to 1.95°. The remaining attitude error is concentrated in roll and pitch. [Replication results](nanobench.replication.json)

As a measurement consistency check, integrating the recorded IMU rates over the original 457 windows yielded 2.14° attitude RMSE against motion capture at 500 ms. Integrating the motion-capture rate channel yielded 0.15°. These checks use measured rates throughout each window. They give a reference for the size of the remaining command-to-attitude modeling error.

## Multi-step attitude calibration

A second fit minimized position, velocity, orientation, and body-rate error jointly at 100, 250, and 500 ms. It fitted lateral center-of-mass trim and angular damping, with roll and pitch inertia as a candidate extension. Both candidates used six training flights, including the battery-drain flight from the earlier evaluation. The four development flights favored including inertia. The six evaluation flights in this round are new, and the production RK4 engine measured the results after selection. The timing and propulsion parameters came from the previous fit. [Quadrotor simulation optimization](https://arxiv.org/abs/2201.01369) · [Split and per-flight results](nanobench-rollout.report.json)

| Horizon | Previous position | Refined position | Previous velocity | Refined velocity | Previous attitude | Refined attitude | Previous body rate | Refined body rate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 100 ms | 0.29 cm | 0.29 cm | 0.050 m/s | 0.046 m/s | 2.91° | 2.27° | 0.653 rad/s | 0.518 rad/s |
| 250 ms | 1.86 cm | 1.58 cm | 0.190 m/s | 0.147 m/s | 7.70° | 5.28° | 0.656 rad/s | 0.488 rad/s |
| 500 ms | 11.59 cm | 8.35 cm | 0.642 m/s | 0.430 m/s | 15.11° | 9.38° | 0.668 rad/s | 0.505 rad/s |

Both half-second metrics improved on all six evaluation flights, for 387 windows in total. Attitude RMSE fell 38% and position RMSE fell 28%. The lateral trim shifted by −0.33 mm and +0.61 mm. Roll and pitch inertia and damping reached their upper fit bounds. Treat these as effective parameters for this vehicle and replay protocol. Direct inertia measurement would help distinguish inertia from unmodeled actuator and airframe effects.

## Firmware-in-the-loop validation

The benchmark runs Bitcraze’s compiled 2025.12.1 PID controller and motor mixer around the DroneLab force model at 500 Hz. All profiles use the firmware’s default Crazyflie 2.1+ battery compensation curve. The simulated controller receives plant state directly. For the trefoil tests it receives two seconds of measured state and setpoints to initialize the integrators before switching to the simulated plant. The following 12 seconds use the recorded position targets, yaw-rate targets, and terminal voltage. The published recordings leave the controller parameters and other setpoint fields unspecified. [Bitcraze bindings](https://www.bitcraze.io/documentation/repository/crazyflie-simulation/main/functional_areas/controllers/) · [NanoBench PID flights](https://github.com/syediu/nanobench/tree/934a1ab92c458cad99c9278a5cb63bf68af6e56c/benchmarks/task3_stateEst/pid_trefoil)

| Test | Previous profile | Rollout fit |
| --- | ---: | ---: |
| 3.7 V perturbed hover | 9 cm final position error | 147 cm final position error |
| 3.2 V perturbed hover | 9 cm final position error | Reached floor after 3.31 s |
| Slow trefoil | Completed 12 s | Reached floor after 2.19 s |
| Medium trefoil | Reached floor after 7.67 s | Reached floor after 1.82 s |
| Fast trefoil | Reached floor after 1.21 s | Reached floor after 1.07 s |

The previous profile’s slow trefoil finished with 30.0 cm position RMSE against motion capture. Restarting the controllers with cleared integrators caused more failures for the previous profile, and the rollout fit fared worse under both initialization methods. The rollout profile is useful for command-to-motion replay. [Firmware benchmark results](nanobench-firmware.report.json)

Keeping the original damping and applying only the fitted trim and inertia lowered 500 ms position RMSE from 11.59 to 10.66 cm and attitude RMSE from 15.11° to 14.30°. This profile completed both perturbed hovers and the slow trefoil with the stock firmware. The previous profile held up slightly longer on the medium and fast trefoils. [Trim and inertia RobotSpec](nanobench-trim-inertia.robotspec.json) · [Held-out replay results](nanobench-trim-inertia.report.json)

### Hover thrust for the instrumented mass

The stock PID’s hover feed-forward value is 36,000. The calibrated motor model requires about 2.943 V effective motor voltage for level hover at the measured 40.85 g. Converting that voltage with the firmware’s thrust curve gives a feed-forward value of 58,956. A separate native binding build uses this value with the stock gains and mixer. Both firmware builds use the same simulator dynamics and measured voltage conditions. [Bitcraze thrust compensation](https://www.bitcraze.io/2025/10/keeping-thrust-consistent-as-the-battery-drains/)

On the previous dynamics profile, the mass-based value reduced the completed slow trefoil’s position RMSE from 30.0 cm to 11.5 cm. The medium trefoil lasted 9.59 s, up from 7.67 s. The fast trefoil completed all 12 seconds, up from 1.21 s. With the full rollout fit and mass-based feed-forward, all three trefoils still reached the floor. The previous dynamics profile remains the reference for controller comparison. Physical closed-loop transfer remains unverified. [Mass-based firmware benchmark](nanobench-firmware-thrust.report.json)

An independent comparison used five additional six-second intervals. Position RMSE against motion capture fell from 43.0 to 16.5 cm across the four intervals completed by both configurations. Stock firmware completed five out of five. The mass-based build completed four and reached the floor at 5.39 s on the remaining flight at 3.15 V. The published medium repetitions 2 and 5 contain identical bytes. The benchmark rejects duplicate recordings by file digest. [Firmware replication results](nanobench-firmware-thrust.replication.json)

### Thrust calibration before handoff

The 3.15 V recording showed a persistent vertical acceleration deficit in replay. Across the 6 s tracking interval, the reference profile underestimated vertical acceleration by about 0.61 m/s². A shared propulsion gain estimated from the preceding 2 s was 1.067. The fit uses applied PWM and terminal voltage to predict rotor speed, then matches the measured change in vertical velocity in four 500 ms windows. The simulator applies the gain to thrust and reaction torque and freezes it at handoff.

On that flight, held-out vertical acceleration RMSE fell from **0.61 to 0.069 m/s²**. With the mass-based firmware, the calibrated profile finished the **6 s** tracking interval with **10.5 cm** position RMSE against motion capture. It reproduced that result when loaded from the exported RobotSpec. The same fitting procedure completed all five replication intervals and cut position RMSE from **16.5 to 15.1 cm** on the four intervals both configurations finished.

Four additional flights at 3.56–3.70 V finished with both configurations. Position RMSE fell from **13.6 to 13.2 cm**, and all four improved individually. On one fast flight in the earlier replication, the gain improved position tracking and increased vertical acceleration RMSE. The gain estimates describe these recordings and depend on having comparable telemetry before handoff. [Thrust benchmark results](nanobench-thrust-calibration.report.json) · [Low-voltage RobotSpec](nanobench-low-voltage.robotspec.json)

In a rerun of the three original 12-second trajectories, thrust calibration raised completions from two to three. Position RMSE fell from 27.1 to 20.3 cm across the two trajectories both configurations completed. The medium trefoil finished with 15.8 cm position RMSE after the preceding configuration reached the floor at 9.59 s. [Twelve-second comparison](nanobench-thrust-calibration.report.json)

### Duty cycle and voltage across flights

The propulsion fit uses 713 airborne half-second windows from eight flights. It fits effective motor speed as a power of applied duty cycle and terminal voltage while matching measured changes in vertical velocity. The fit uses logged attitude, rotor geometry, and the existing 12 ms motor response. The test uses 1,113 windows from 21 separate flights, with another 437 windows across eight confirmation flights. This motor model estimates thrust from motion and PWM telemetry. [Bitcraze thrust measurements](https://www.bitcraze.io/2025/10/keeping-thrust-consistent-as-the-battery-drains/) · [Splits and fitted parameters](nanobench-voltage.report.json)

| Propulsion fit | Confirmation vertical acceleration RMSE | Six-second firmware position RMSE | Firmware completions |
| --- | ---: | ---: | ---: |
| Reference | 0.402 m/s² | 18.08 cm | 12 / 12 |
| Shared gain | 0.395 m/s² | 17.68 cm | 12 / 12 |
| Duty exponent and gain | 0.390 m/s² | 16.64 cm | 12 / 12 |
| Voltage exponent and gain | 0.351 m/s² | 17.75 cm | 12 / 12 |
| Both exponents and gain | 0.289 m/s² | — | 5 / 12 |

The firmware runs use the recorded absolute heading and a single propulsion fit across all 12 flights. The duty-cycle profile uses a 0.874 duty exponent, a 0.850 voltage exponent, and a 1.0084 rated thrust multiplier. With a separate pre-handoff calibration applied to both profiles, six-second position RMSE fell from **14.42 to 13.80 cm**, with an improvement on every flight. The 12-second absolute-heading rerun with pre-handoff calibration completed two of three flights for both profiles. The medium trefoil reached the floor at 7.68 s with the reference and 9.02 s with the duty-cycle fit. [Firmware and full-state replay results](nanobench-voltage-tracking.report.json)

With both exponents fitted, 500 ms full-state replay on 520 windows reduced position error from 14.04 to 12.59 cm and attitude error from 17.55° to 15.13°. The duty-cycle profile reached 14.25 cm and 17.93° on those same windows. Leaving out whole training trajectory families also favored the reference vertical-force model. These measurements show why the profile selection uses both replay and closed-loop tests.

The private Studio at [port 18427](http://127.0.0.1:18427/) loads the [duty-cycle profile](nanobench-duty-cycle.robotspec.json) in the NanoBench lab. It completed a 10-second simulated hover and an authenticated Lucia connection test through LucaGate.

### Yaw torque in longer firmware runs

In the original medium trefoil simulation, the yaw command increased for several seconds and the mixer began capping motor output at 6.64 s. The simulated heading reached 37.6° and the airframe reached the floor at 9.02 s. The existing profile's differential yaw torque-to-thrust ratio was 1.114 mm. The [yaw profile](nanobench-yaw.robotspec.json) uses a published Crazyflie value of 4.548 mm and preserves the yaw moment at balanced motor speed. Both profiles use the same thrust curve, lag, inertia, drag, firmware build, recorded absolute heading, and pre-handoff thrust calibration. [Published torque identification](https://arxiv.org/html/2404.07837#S4.SS1)

| Firmware comparison | Duty-cycle profile | Published yaw ratio |
| --- | ---: | ---: |
| Six-second position RMSE across 12 flights | 13.80 cm | 13.44 cm |
| Twelve-second completions | 10 / 12 | 12 / 12 |
| Twelve-second position RMSE on the 10 intervals both completed | 13.99 cm | 12.67 cm |
| Twelve-second attitude RMSE on the same intervals | 8.85° | 6.98° |
| Twenty-second medium trefoil completions | 1 / 4 | 4 / 4 |

In the diagnostic medium flight, peak heading fell from 37.62° to 2.73° in simulation. The corresponding recorded flight reached 3.19°. The revised profile also finished the full 20 seconds at 10.40 cm position RMSE. The other 11 twelve-second intervals went from 10 completions to 11. Two additional medium flights finished their 20-second windows after the reference simulation reached the floor. [Per-flight firmware results](nanobench-yaw.report.json)

The replay results show a tradeoff. In 1,024 half-second windows with logged PWM and measured roll and pitch, heading RMSE rose from 1.29° to 1.78°. In 437 full-state confirmation windows, position RMSE was 12.48 cm for both profiles and attitude RMSE rose from 13.98° to 14.08°. The published ratio is the profile selected for the closed-loop Studio experiment.

The private Studio at [port 18428](http://127.0.0.1:18428/) loads the yaw profile. It completed a 10-second simulated hover, a yaw pulse, and an authenticated Lucia connection test through LucaGate.

### Battery sag and Studio hover

The battery-discharge experiment estimated an effective resistance from 6–15 seconds after the first airborne sample in each NanoBench battery recording. It uses the nominal simulator hover load of 8.88 W because the recordings provide terminal voltage alone. The fitted resistance differed across the two recordings. Applying either recording’s estimate to the other produced 0.28–0.30 V RMSE, so each estimate describes its own voltage trace and load assumption. [Battery experiment results](nanobench-discharge.report.json)

In a 93-second Studio hover against the second recording, that recording’s fitted resistance cut later terminal voltage RMSE from **0.269 V to 0.114 V**. Test altitude held at 1.00 m in both runs after the collective-thrust allocator was updated to use the simulated air density and gravity. Before that change, the same 20°C hover scenario descended to the floor. The battery experiment used its own simulation configuration. [Studio verification results](nanobench-discharge.report.json)

### Closed-loop voltage forecasting

The voltage forecast estimates motor input power from PWM using the yaw profile’s propulsion curve and Bitcraze’s four-rotor stand measurements. It uses 0.9624 W of idle input power and a fitted power term proportional to the sum of each rotor’s thrust raised to the power of 1.5. The voltage loss has an immediate term proportional to estimated current and a gradual term proportional to cumulative charge drawn. The same two coefficients were fitted on eight development flights. Each forecast estimates its initial voltage reference from the last 0.4 seconds of PWM and voltage before handoff. The coefficients describe the combined load and battery model because the flight logs provide terminal voltage and PWM for electrical calibration. [Bitcraze stand measurements](https://www.bitcraze.io/documentation/repository/crazyflie-firmware/master/functional-areas/pwm-to-thrust/#old-measurements-2015)

With logged PWM driving the forecast, the load model cut 12-second voltage RMSE from **74 to 30 mV** across seven independent flights. A time-only discharge fit reached 67 mV. Across two discharge recordings, starting at 15 seconds into each recording and forecasting the following 35 and 82 seconds, the three methods reached 167, 40, and 35 mV respectively. In the longer of the two recordings the time-only fit reached 43 mV and the load model reached 45 mV. The confirmation split omits the full recording for the second fast firmware flight, whose motion-capture samples also appear in the trimmed firmware CSV. [Voltage forecast data and splits](nanobench-battery-forecast.report.json)

After handoff, the firmware-in-the-loop trial uses the controller’s own simulated PWM to predict voltage for the next step. Position targets and heading references come from the archived trajectories. The initial state, controller warmup, and per-flight thrust gain use the existing pre-handoff protocol.

| Firmware comparison | Recorded voltage | Constant voltage from handoff | Motor-load forecast |
| --- | ---: | ---: | ---: |
| Twelve-second completions | 12 / 12 | 12 / 12 | 12 / 12 |
| Twelve-second voltage RMSE | 0 mV | 63 mV | 49 mV |
| Twelve-second position RMSE | 12.45 cm | 12.51 cm | 12.67 cm |
| Twenty-second medium trefoil completions | 4 / 4 | 4 / 4 | 4 / 4 |
| Twenty-second voltage RMSE | 0 mV | 70 mV | 41 mV |
| Twenty-second position RMSE | 9.33 cm | 9.34 cm | 9.37 cm |

The forecast improves voltage accuracy over a fixed supply after handoff. Motion agreement was slightly worse, with an extra 0.22 cm of 12-second position RMSE against the recorded-voltage run. Physical closed-loop transfer and low-voltage failsafe behavior require separate validation. [Firmware trial results](nanobench-battery-forecast.report.json)

The same compiled controller also completed 33- and 80-second discharge hovers in all three voltage modes. Those recordings were resampled to 100 Hz for this closed-loop comparison. The longer run's voltage RMSE fell from **213 to 107 mV** with the load forecast, with position RMSE changing from 2.00 to 2.01 cm. Its forecast reached a minimum of 3.39 V while the recorded trace reached 3.21 V. [Discharge hover results](nanobench-battery-forecast.report.json)

### Restoring altitude controller state

The altitude cascade has two integrators that carry state into an airborne replay. Starting those integrators at zero produced a sustained thrust deficit under recorded feedback. Starting the replay at the first available takeoff sample produced excess thrust. The recovery fits the initial altitude and vertical-velocity integrals to the two seconds of onboard altitude, vertical velocity, and thrust commands before handoff. The compiled Crazyflie controller then advances both integrators with its stock gains. The host bindings expose the two state variables through a patch for the pinned firmware build. NanoBench specifies firmware 2025.12.1 in the recording metadata. [Bitcraze controller cascade](https://www.bitcraze.io/documentation/repository/crazyflie-firmware/master/functional-areas/sensor-to-control/controllers/) · [NanoBench recording metadata](https://raw.githubusercontent.com/syediu/nanobench/934a1ab92c458cad99c9278a5cb63bf68af6e56c/datasets/dataset/B9_trefoil_fast_rep2_metadata.yaml)

With recorded onboard feedback across the same twelve trefoils as the earlier eight-second controller audit, motor PWM RMSE fell from **23.0 to 6.3 percentage points**. Collective thrust command RMSE fell from 22,748 to 626 on the firmware's 0–65,535 command scale. The closed-loop comparison uses the per-flight thrust calibration and causal battery forecast and advances motion from the simulated plant after handoff.

| Closed-loop comparison | Reset integrators | Recovered integrators |
| --- | ---: | ---: |
| Twelve trefoils at 12 s, position RMSE | 12.67 cm | 10.99 cm |
| Twelve trefoils at 12 s, altitude RMSE | 6.93 cm | 2.97 cm |
| Four medium trefoils at 20 s, position RMSE | 9.37 cm | 8.25 cm |
| Four medium trefoils at 20 s, altitude RMSE | 4.47 cm | 1.19 cm |
| Five additional trajectories at 12 s, position RMSE | 10.58 cm | 9.02 cm |

Every interval completed. Position agreement improved on ten of twelve trefoils at twelve seconds and on all five additional trajectories. In the 80-second discharge hover, position RMSE fell from 2.01 to 1.72 cm. Horizontal error was about 10.6 cm across the twelve trefoils. Substituting the earlier trim and inertia fit raised position RMSE to 9.56 cm on the five additional trajectories. Including that fit's higher roll and pitch damping led all five simulations to reach the floor. [Replay, tracking, and dynamics comparisons](nanobench-altitude-state.report.json)

### Roll and pitch damping in closed loop

State-estimate timing and coordinate-frame correction explained little of the horizontal gap in the five mixed trajectories. Estimating a fixed tilt from pre-handoff motion raised position RMSE from 9.02 to 9.73 cm. The yaw profile also showed stronger roll and pitch oscillations below 2 Hz than the motion-capture recordings on several slow and medium tracks. Its rotational damping came from a 42 s⁻¹ floor. The bounded moment fit reached zero roll and pitch damping on both multisine flights. The closed-loop study swept five scales of the reference roll and pitch coefficients. Zero gave the lowest position RMSE on all four development flights. The selected profile uses those roll and pitch coefficients with the previously validated yaw dynamics. [Dataset timing and telemetry](https://arxiv.org/html/2603.09908v2#S3.SS3)

Both profiles ran the same compiled controller with recovered altitude state and forecast battery voltage. Position and attitude errors use the recorded motion-capture trajectory.

| Closed-loop comparison | Yaw profile | Closed-loop profile |
| --- | ---: | ---: |
| Twelve trefoils at 12 s, position RMSE | 10.99 cm | 8.35 cm |
| Twelve trefoils at 12 s, horizontal RMSE | 10.58 cm | 7.84 cm |
| Twelve trefoils at 12 s, attitude RMSE | 7.18° | 3.72° |
| Four medium trefoils at 20 s, position RMSE | 8.25 cm | 5.35 cm |
| Five mixed trajectories at 12 s, position RMSE | 9.02 cm | 6.80 cm |
| 80-second discharge hover, position RMSE | 1.72 cm | 1.18 cm |

Position RMSE improved on every evaluated closed-loop interval. The recorded-motor replay showed a large tradeoff. Across six evaluation flights, half-second position RMSE increased from 10.27 to 37.76 cm and attitude RMSE increased from 14.60° to 109.21°. A two-second torque-trim fit reduced some of this error, with 105.66° attitude RMSE across 144 later windows compared with 118.10° using the same low-damping model before trim. The yaw profile is the more accurate of the two when both replay the raw motor log. [Damping sweep and per-flight results](nanobench-closed-loop.report.json)

The [private Studio at port 18429](http://127.0.0.1:18429/) loads the [closed-loop RobotSpec](nanobench-closed-loop.robotspec.json). It held a simulated 2.50 m altitude for ten seconds, completed a roll pulse, and routed its Lucia connection test through the local LucaGate proxy. Physical flight validation remains open.

### Reconstructing sparse motor logs

The released CSVs place motor telemetry on the 100 Hz motion-capture grid. The radio delivers many fewer motor samples. In three simulated trefoils with gyro noise, replaying the full 500 Hz command stream reproduced the simulator trajectory. Sampling commands at 27 Hz and interpolating them onto the 100 Hz grid produced **62.20°** attitude RMSE at 500 ms. At the same 27 Hz reporting rate, recording the mean command within each interval reduced attitude RMSE to **2.64°**. The earlier noisy snapshots contain less information about the torque delivered over an interval than those means. [NanoBench data acquisition and synchronization](https://arxiv.org/html/2603.09908v2#S3.SS2)

The replay reconstructs rotor thrust from logged voltage and PWM, keeps the collective thrust, and corrects the differential moments. It fits separate gains for each moment's low-pass component and its residual on six development flights. The selected fit uses a 45 ms filter and a 70 ms effective command shift. The fitted gains suppress most of the slow roll and pitch moments and nearly all logged yaw moments. The correction uses the motor and voltage streams during evaluation. Measured pose and body rate initialize each window and supply the scoring reference.

| 500 ms recorded-motor replay | Six flights, position RMSE | Six flights, attitude RMSE | Five mixed flights, position RMSE | Five mixed flights, attitude RMSE |
| --- | ---: | ---: | ---: | ---: |
| Yaw profile with raw motor log | 10.27 cm | 14.60° | 11.56 cm | 13.17° |
| Closed-loop profile with raw motor log | 37.76 cm | 109.21° | 36.92 cm | 101.31° |
| Closed-loop profile with reconstructed motor log | **8.01 cm** | **14.23°** | **10.10 cm** | **14.69°** |

The six-flight comparison covers 457 windows. The five-flight comparison covers 307 windows. A torque-free replay with the same collective thrust reached 8.96 and 10.49 cm on the two groups. The reconstructed differential moments improve position prediction over that baseline. On the five mixed flights, the yaw profile with raw motor commands still has lower half-second attitude RMSE. [Sampling experiment, fit, and per-flight results](nanobench-motor-log.report.json)

Two separate high-rate datasets favored a 73–75 ms motor response on lighter airframes. Using 73.3 ms in the NanoBench closed-loop profile gave the same 8.35 cm position RMSE over twelve trefoils and completed every trial. [High-rate measurements and NanoBench comparison](CrazyflieHighRate.md#nanobench-transfer-and-studio-deployment)

## Reproduce and deploy

Check out NanoBench at revision `934a1ab92c458cad99c9278a5cb63bf68af6e56c`, then run the benchmark against its CSV directory. [NanoBench repository](https://github.com/syediu/nanobench)

```sh
backend/.venv/bin/python -m backend.scripts.benchmark_nanobench \
  /path/to/nanobench/datasets/dataset --output-dir /tmp/nanobench-replay
```

The benchmark writes `report.json`, `robot.json`, and `environment.json`. The [calibrated RobotSpec](nanobench.robotspec.json) can be imported in Studio. The local Docker lab accepted the profile and ran 10 simulated seconds of hover. Altitude changed from 2.500 m to 2.494 m, and live telemetry reported the final simulation state.

The refinement command uses the same pinned dataset and writes the same three output files.

```sh
backend/.venv/bin/python -m backend.scripts.refine_nanobench \
  /path/to/nanobench/datasets/dataset docs/sim2real/nanobench.robotspec.json \
  --output-dir /tmp/nanobench-rollout
```

Add `--preserve-angular-damping` to reproduce the trim and inertia profile.

To reproduce the firmware study, use the same Python interpreter for building the bindings and running DroneLab. Build with a host C compiler, SWIG and the firmware’s CMSIS submodule. The pinned release is 2025.12.1 at commit `252b41341a078c29662ff7bd580985befce42a6c`. [Bitcraze build instructions](https://github.com/bitcraze/crazyflie-firmware/blob/2025.12.1/docs/building-and-flashing/build.md)

```sh
dronelab_root=$PWD
firmware_dir=/tmp/crazyflie-firmware-2025.12.1
git clone --branch 2025.12.1 --depth 1 https://github.com/bitcraze/crazyflie-firmware.git "$firmware_dir"
git -C "$firmware_dir" submodule update --init vendor/CMSIS
mkdir -p "$firmware_dir/build/include/generated"
printf '%s\n' '#define CONFIG_PLATFORM_CF2 1' \
  '#define CONFIG_ENABLE_THRUST_BAT_COMPENSATED 1' '#define CONFIG_CRAZYFLIE_21_PLUS 1' \
  > "$firmware_dir/build/include/generated/autoconf.h"
make -C "$firmware_dir" bindings_python PYTHON="$dronelab_root/backend/.venv/bin/python"
PYTHONPATH="$firmware_dir/build" backend/.venv/bin/python -m backend.scripts.benchmark_nanobench_firmware \
  /path/to/nanobench/benchmarks/task3_stateEst/pid_trefoil \
  docs/sim2real/nanobench.robotspec.json docs/sim2real/nanobench-rollout.robotspec.json \
  docs/sim2real/nanobench-trim-inertia.robotspec.json \
  --output /tmp/nanobench-firmware.report.json
```

For the mass-based firmware run, set `PID_VEL_THRUST_BASE` to `58956.0f` in `src/platform/interface/platform_defaults_cf2.h` in a separate firmware checkout. Force a rebuild of the native extension with `python bindings/setup.py build_ext --inplace --force` from that checkout after generating the bindings. Run the same benchmark with that build directory on `PYTHONPATH`. The report records the feed-forward value read from the compiled controller.

To reproduce the independent six-second runs, pass only `nanobench.robotspec.json` as the profile with `--duration 6 --flights B9_trefoil_slow_rep4 B9_trefoil_slow_rep6 B9_trefoil_medium_rep2 B9_trefoil_medium_rep3 B9_trefoil_fast_rep1` to each firmware build.

Add `--calibrate-thrust` to fit from the 2 s of telemetry before handoff. To reproduce the second group, use flights `B9_trefoil_medium_rep1 B9_trefoil_slow_rep1 B9_trefoil_slow_rep2 B9_trefoil_slow_rep5` and the mass-based firmware. The benchmark prefers continuous recordings and can bridge a single missing frame when needed. It scores measured position and attitude samples at their recorded timestamps.

Export the low-voltage profile from exactly the same calibration interval.

```sh
backend/.venv/bin/python -m backend.scripts.calibrate_nanobench_thrust \
  /path/to/nanobench/benchmarks/task3_stateEst/pid_trefoil/B9_trefoil_medium_rep2.csv \
  docs/sim2real/nanobench.robotspec.json --end-s 11.50010871887207 \
  --output-dir /tmp/nanobench-low-voltage
```

Studio can load the [refined RobotSpec](nanobench-rollout.robotspec.json) and the [still-air environment](nanobench.environment.json) on startup. The two environment variables below point to JSON files readable by the backend. The backend validates both before accepting requests.

To reproduce the across-flight propulsion fit, pass the CSV sets in the [fit report](nanobench-voltage.report.json) to `benchmark_nanobench_voltage` with `--training`, `--test`, and `--confirmation`. Use `--profile-variant duty_only` to export the Studio profile and `--output-dir` to choose the output directory. The firmware comparison uses the exported profile with `benchmark_nanobench_firmware --absolute-yaw --duration 6` and the mass-based firmware build. Add `--calibrate-thrust` for the paired pre-handoff comparison.

To run the voltage study, use the mass-based firmware build and the published CSV files.

```sh
nanobench_dataset_dir=/path/to/nanobench/datasets/dataset
nanobench_pid_dir=/path/to/nanobench/benchmarks/task3_stateEst/pid_trefoil
backend/.venv/bin/python -m backend.scripts.benchmark_nanobench_battery \
  docs/sim2real/nanobench-yaw.robotspec.json \
  --fit "$nanobench_dataset_dir"/{B2_circle_fast_rep3,B2_circle_slow_rep3,B3_figure8_fast_rep2,B3_figure8_slow_rep3,B5_helix_fast_rep3,B6_linear_ramp_rep3,B7_oval_fast_rep2,B8_star_fast_rep3}.csv \
  --confirm "$nanobench_dataset_dir"/{B2_circle_medium_rep2,B3_figure8_medium_rep2,B5_helix_medium_rep3,B6_linear_ramp_rep4,B7_oval_fast_rep3,B8_star_medium_rep2,B9_trefoil_fast_rep10}.csv \
  --discharge "$nanobench_dataset_dir"/C4_battery_drain_rep{1,2}.csv \
  --discharge-durations 33 80 \
  --firmware "$nanobench_pid_dir"/B9_trefoil_{fast_rep1,fast_rep2,medium_rep1,medium_rep2,medium_rep3,medium_rep4,slow_rep1,slow_rep2,slow_rep3,slow_rep4,slow_rep5,slow_rep6}.csv \
  --extend B9_trefoil_medium_rep1 B9_trefoil_medium_rep2 B9_trefoil_medium_rep3 B9_trefoil_medium_rep4 \
  --output /tmp/nanobench-battery-forecast.report.json
```

For a single trial with the published fit, add `--battery-forecast docs/sim2real/nanobench-battery-forecast.report.json` to `benchmark_nanobench_firmware` with `--absolute-yaw` and `--calibrate-thrust`.

To reproduce altitude state recovery, apply the [host binding patch](crazyflie-altitude-state.patch) in the mass-based firmware checkout and regenerate the bindings.

```sh
git -C "$firmware_dir" apply "$dronelab_root/docs/sim2real/crazyflie-altitude-state.patch"
make -C "$firmware_dir" bindings_python PYTHON="$dronelab_root/backend/.venv/bin/python"
(
  cd "$firmware_dir" &&
  "$dronelab_root/backend/.venv/bin/python" bindings/setup.py build_ext --inplace --force
)
PYTHONPATH="$firmware_dir/build" backend/.venv/bin/python -m backend.scripts.benchmark_nanobench_controller \
  "$nanobench_pid_dir"/B9_trefoil_{fast_rep1,fast_rep2,medium_rep1,medium_rep2,medium_rep3,medium_rep4,slow_rep1,slow_rep2,slow_rep3,slow_rep4,slow_rep5,slow_rep6}.csv \
  --robot docs/sim2real/nanobench-yaw.robotspec.json --recover-altitude-state \
  --output /tmp/nanobench-altitude-replay.report.json
```

For the motion comparison, run `benchmark_nanobench_firmware` with the yaw profile, `--absolute-yaw --calibrate-thrust`, and the `--battery-forecast` argument above. Run once with reset integrators and again with `--recover-altitude-state`. The [altitude state report](nanobench-altitude-state.report.json) lists the flight names and durations for each comparison.

To compare the two damping profiles, run the same firmware benchmark with both RobotSpecs and restored altitude state.

```sh
PYTHONPATH="$firmware_dir/build" backend/.venv/bin/python -m backend.scripts.benchmark_nanobench_firmware \
  "$nanobench_pid_dir" docs/sim2real/nanobench-yaw.robotspec.json \
  docs/sim2real/nanobench-closed-loop.robotspec.json \
  --flights B9_trefoil_fast_rep1 B9_trefoil_fast_rep2 B9_trefoil_medium_rep1 B9_trefoil_medium_rep2 \
    B9_trefoil_medium_rep3 B9_trefoil_medium_rep4 B9_trefoil_slow_rep1 B9_trefoil_slow_rep2 \
    B9_trefoil_slow_rep3 B9_trefoil_slow_rep4 B9_trefoil_slow_rep5 B9_trefoil_slow_rep6 \
  --duration 12 --absolute-yaw --calibrate-thrust --recover-altitude-state \
  --battery-forecast docs/sim2real/nanobench-battery-forecast.report.json \
  --output /tmp/nanobench-damping-tracking.report.json
```

The development sweep multiplies the yaw profile's first two `angular_drag_nm_per_radps` coefficients by 0, 0.25, 0.5, 0.75, and 1. The [damping report](nanobench-closed-loop.report.json) records the development flights. For motor-command replay, call `benchmark_nanobench.evaluate` on the report's six flight recordings with a `PhysicsEngine` for each profile, motor order `(0, 1, 2, 3)`, and the 28 ms command offset.

The motor-log benchmark can fit the correction and evaluate both raw and reconstructed commands with the production physics engine.

```sh
backend/.venv/bin/python -m backend.scripts.calibrate_nanobench_motor_log \
  docs/sim2real/nanobench-closed-loop.robotspec.json \
  --training "$nanobench_dataset_dir"/{A1b_multisine_sysid_rep1,A1b_multisine_sysid_rep2,B2_circle_slow_rep3,B3_figure8_fast_rep2,B5_helix_fast_rep3,B7_oval_fast_rep2}.csv \
  --evaluation "$nanobench_dataset_dir"/{B2_circle_fast_rep1,B5_helix_medium_rep1,B7_oval_medium_rep1,B10_lissajous_fast_rep1,B11_random_waypoints_rep1,C4_battery_drain_rep1}.csv \
  --reference-profile docs/sim2real/nanobench-yaw.robotspec.json --collective-baseline \
  --output /tmp/nanobench-motor-log.report.json
```

Use `--calibration docs/sim2real/nanobench-motor-log.report.json` in place of `--training` to apply the published coefficients to another set of flights.

For a new Crazyflie measurement, the [microSD logging config](crazyflie-usd/config.txt) captures applied PWM, gyro, and terminal voltage together at 500 Hz on a supported deck. The export keeps the firmware timestamps, retains the recorded samples, and reports timing gaps. Pair the capture with synchronized motion-capture pose for six-degree-of-freedom validation. The decoder and export were checked using a synthetic firmware-format capture. [Bitcraze microSD logging](https://www.bitcraze.io/products/micro-sd-card-deck/#usage)

```sh
backend/.venv/bin/python -m backend.scripts.export_crazyflie_motor_capture \
  /path/to/motors00 --firmware-dir "$firmware_dir" --output /tmp/crazyflie-motors.csv
```

Export the yaw profile from the duty-cycle profile, then pass both profiles to the firmware benchmark with `--absolute-yaw --calibrate-thrust --duration 12`. The optional `--audit-flights` argument takes the CSVs for the recorded-input yaw comparison.

```sh
backend/.venv/bin/python -m backend.scripts.calibrate_nanobench_yaw \
  docs/sim2real/nanobench-duty-cycle.robotspec.json --output /tmp/nanobench-yaw.robotspec.json
```

```sh
docker build -t dronelab:nanobench-rollout .
docker run -d --name dronelab-nanobench-rollout --restart unless-stopped \
  --publish 127.0.0.1:18423:8420 --env DRONELAB_PUBLIC_MODE=0 \
  --mount "type=bind,src=$PWD/docs/sim2real/nanobench-rollout.robotspec.json,dst=/profiles/robot.json,readonly" \
  --mount "type=bind,src=$PWD/docs/sim2real/nanobench.environment.json,dst=/profiles/environment.json,readonly" \
  --env DRONELAB_STARTUP_ROBOT_SPEC=/profiles/robot.json \
  --env DRONELAB_STARTUP_ENVIRONMENT_SPEC=/profiles/environment.json \
  dronelab:nanobench-rollout
```

The trim and inertia instance uses the same environment and mounts `nanobench-trim-inertia.robotspec.json` at `/profiles/robot.json`. It runs on local port 18424. The deployed profile persisted through a restart and completed a 10-second Studio hover with matching REST and WebSocket telemetry.

The local thrust-calibrated instance on port 18425 mounts `nanobench-low-voltage.robotspec.json`. It restored the profile after restart and completed 10 seconds of Studio hover. The separate firmware benchmark supplies the recorded low-voltage trace.

## Matching the recorded PID commands

The controller audit feeds the compiled 500 Hz PID the logged setpoints and feedback. It measures normalized motor PWM error without advancing the simulated airframe. Twelve unique PID trefoil flights contribute 9,611 samples across eight-second windows, following two seconds of controller warmup. The third configuration supplies the recorded desired roll, pitch, yaw, and collective thrust to isolate the inner attitude loops and mixer. [NanoBench data acquisition](https://arxiv.org/html/2603.09908v2#S3.SS2) · [Bitcraze controller cascade](https://www.bitcraze.io/documentation/repository/crazyflie-firmware/master/functional-areas/sensor-to-control/controllers/)

| Replay inputs | Motor PWM RMSE | Collective PWM RMSE | Differential PWM RMSE |
| --- | ---: | ---: | ---: |
| Motion-capture state and position reference | 29.5 pp | 23.8 pp | 17.3 pp |
| Onboard EKF and gyro with position reference | 23.0 pp | 20.5 pp | 10.4 pp |
| Onboard EKF and gyro with recorded inner-loop references | 5.8 pp | 1.2 pp | 5.7 pp |

PWM error is in percentage points of full duty. Feeding the inner loops their recorded references lowered motor error on every flight. The experiment localizes much of the remaining discrepancy to the inputs, parameters, or state of the position and velocity controllers. The differential error measures the remaining mismatch in how the four motors share the command. [Per-flight controller audit](nanobench-controller.report.json)

The NanoBench position command carries an absolute heading. The `--absolute-yaw` option replays the logged PID heading reference. Across all 12 six-second closed-loop intervals, the heading replay gave **14.42 cm** position RMSE against motion capture and the yaw-rate replay gave **14.24 cm**. Both completed every interval. [Bitcraze commander protocol](https://www.bitcraze.io/documentation/repository/crazyflie-firmware/master/functional-areas/crtp/crtp_commander/)

Fitting a position-feedback delay on the three original flights favored 30 ms. Inserting that delay into the absolute-heading simulation raised position RMSE from 13.78 to 14.05 cm and attitude RMSE from 9.36° to 10.33° on nine other flights. A separate fit used the recorded collective command and the onboard altitude error and vertical velocity on the three original flights. That fit raised position RMSE from 13.85 to 16.35 cm on the nine-flight comparison using yaw-rate replay. Both experiments completed every interval.

Run the PWM audit and the paired heading comparison with the mass-based firmware build described above.

```sh
nanobench_pid_dir=/path/to/nanobench/benchmarks/task3_stateEst/pid_trefoil
backend/.venv/bin/python -m backend.scripts.benchmark_nanobench_controller \
  "$nanobench_pid_dir"/B9_trefoil_{fast_rep1,fast_rep2,medium_rep1,medium_rep2,medium_rep3,medium_rep4,slow_rep1,slow_rep2,slow_rep3,slow_rep4,slow_rep5,slow_rep6}.csv \
  --compare-heading --output /tmp/nanobench-controller.report.json
```
