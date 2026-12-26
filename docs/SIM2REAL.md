# Sim-to-real validation

DroneLab’s Crazyflie Brushless lab profile reduced 500 ms position RMSE from **9.02 cm to 8.39 cm** and velocity RMSE from **0.221 to 0.216 m/s** across three held-out flights. The benchmark replays translation with logged attitude and rotor speed. Full-state prediction and closed-loop hardware transfer require separate measurements.

The [NanoBench command-to-motion experiment](sim2real/NanoBench.md) advances position, velocity, attitude, and body rates together from flight PWM and battery telemetry on a separate brushed Crazyflie 2.1.

## Research and setup

- The NanoDrone benchmark provides 100 Hz data for a 45 g Crazyflie 2.1 Brushless. Its official split holds out every Melon flight. DroneLab used the published mass and inertia, fitted its shared thrust coefficient, lateral rotor drag, and vertical linear drag on the 12 training flights, and evaluated all three held-out flights. [Benchmark paper](https://arxiv.org/abs/2512.14450)
- Motor speed describes the output of the motor and ESC. Identifying command-to-motion delay and motor lag calls for synchronized pre-actuator commands and motion measurements. The NanoDrone exercise isolates aerodynamics by using the measured speeds directly. [Data-Driven System Identification of Quadrotors Subject to Motor Delays](https://arxiv.org/abs/2404.07837)
- Calibration and domain randomization address different parts of the transfer problem. The fitted model estimates nominal dynamics. Repeated experiments can estimate parameter variation for training around that model. DroneLab expresses recommended scale ranges relative to the calibrated robot. [BayesSim](https://arxiv.org/abs/1906.01728)

## Held-out replay

The fit minimizes velocity-change error over 100 ms intervals. The evaluation uses 387 non-overlapping 500 ms windows and measures position and velocity RMSE at three horizons. Each window starts from logged position and velocity. The replay then integrates DroneLab’s force model in still air with logged attitude and rotor speed. The test airframe had a measured total mass of 45 g. The stock catalog profile’s simulated mass is 56 g.

| Horizon | Catalog position RMSE | Calibrated position RMSE | Catalog velocity RMSE | Calibrated velocity RMSE |
| --- | ---: | ---: | ---: | ---: |
| 100 ms | 2.01 cm | 1.99 cm | 0.0667 m/s | 0.0700 m/s |
| 250 ms | 3.85 cm | 3.65 cm | 0.1254 m/s | 0.1282 m/s |
| 500 ms | 9.02 cm | 8.39 cm | 0.2208 m/s | 0.2159 m/s |

At 500 ms, the constant-velocity baseline scored 39.46 cm and 1.5795 m/s. Updating the mass alone increased error to 32.62 cm and 1.2609 m/s. Fitting thrust with the measured mass recovered 9.01 cm and 0.2202 m/s. Adding the drag fit produced the final results. Short-horizon velocity error rose by 4.8% at 100 ms and 2.2% at 250 ms.

The fit yielded a thrust coefficient of 3.745 × 10⁻⁸ N/(rad/s)² per rotor, a blade-flapping coefficient of 0.0315 s/m, and vertical linear drag of 0.0190 N/(m/s). Refitting after excluding each training trajectory family gave a thrust coefficient range of 3.736–3.755 × 10⁻⁸. The drag estimates varied more. Direct integration of the logged velocities differed from the logged positions by 4.46 cm RMSE at 500 ms, which gives a reference for consistency between the two motion signals.

## Changes to the simulator

- The engine and mixer honor the mass of nano airframes, and the engine preserves valid small inertia tensors. CAD import and domain randomization preserve these values throughout the workflow.
- The optional body-frame linear drag coefficients supplement the existing quadratic drag model.
- Command transport now releases actions at physics ticks. With 30 Hz control and 240 Hz physics, a configured 12 ms delay first reaches the mixer at 12.5 ms.
- Studio’s **Runs & Hub → Sim2Real System Identification** validates fitted parameters on separate log segments or a chronological tail. **Apply Patch** appears when held-out velocity error improves. The calibration applies to the active simulator. Domain randomization remains a separate training setting.

In a synthetic calibration with two independent runs, system identification recovered a 12.5 ms delay from a configured 12 ms transport delay. Held-out one-step velocity RMSE dropped from 0.01443 to 0.00040 m/s. This verifies timing and application in the simulator.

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
