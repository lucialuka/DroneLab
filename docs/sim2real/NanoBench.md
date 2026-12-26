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

The benchmark runs Bitcraze’s compiled 2025.12.1 PID controller and motor mixer around the DroneLab force model at 500 Hz. Both profiles use the firmware’s default Crazyflie 2.1+ battery compensation curve. The simulated controller receives plant state directly. For the trefoil tests it receives two seconds of measured state and setpoints to initialize the integrators before switching to the simulated plant. The following 12 seconds use the recorded position targets, yaw-rate targets, and terminal voltage. The logs do not contain the original controller parameter dump or all setpoint fields. [Bitcraze bindings](https://www.bitcraze.io/documentation/repository/crazyflie-simulation/main/functional_areas/controllers/) · [NanoBench PID flights](https://github.com/syediu/nanobench/tree/934a1ab92c458cad99c9278a5cb63bf68af6e56c/benchmarks/task3_stateEst/pid_trefoil)

| Test | Previous profile | Rollout fit |
| --- | ---: | ---: |
| 3.7 V perturbed hover | 9 cm final position error | 147 cm final position error |
| 3.2 V perturbed hover | 9 cm final position error | Reached floor after 3.31 s |
| Slow trefoil | Completed 12 s | Reached floor after 2.19 s |
| Medium trefoil | Reached floor after 7.67 s | Reached floor after 1.82 s |
| Fast trefoil | Reached floor after 1.21 s | Reached floor after 1.07 s |

The previous profile’s slow trefoil finished with 30.0 cm position RMSE against motion capture. Restarting the controllers with cleared integrators caused more failures for the previous profile, and the rollout fit fared worse under both initialization methods. Use the rollout profile for command-to-motion replay. A controller comparison should account for the onboard gains and setpoint modes, and physical closed-loop transfer remains unverified. [Firmware benchmark results](nanobench-firmware.report.json)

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
  --output /tmp/nanobench-firmware.report.json
```

Studio can load the [refined RobotSpec](nanobench-rollout.robotspec.json) and the [still-air environment](nanobench.environment.json) on startup. The two environment variables below point to JSON files readable by the backend. The backend validates both before accepting requests.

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
