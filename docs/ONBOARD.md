# Onboard waypoint supervisor

DroneLab Onboard is a dependency-free Python package for companion computers. It tracks an ordered mission of up to 128 waypoints. It follows a direct route when the map clears the leg, tries verified routes around or over obstacles, and temporarily avoids legs that resulted in contact or a stall. A local model can choose among the proposed alternatives. State and recent failed legs live in memory for the current mission.

## Run a trained policy on a companion computer

1. In **Device → Compute**, configure the onboard hardware, matching flight stack or controller, and 64-bit Linux companion platform. Apply the profile before training. Auto-detection picks ARM64 for Jetson, Raspberry Pi, and RK3588 boards. Select the platform explicitly for another supported host.
2. In **Model**, check the deployment target and model fit, then train. The checkpoint records the exact vehicle, observation order, range beam directions, action order, and 30 Hz policy rate. Restore the original vehicle from **Runs & Hub** if the active setup has changed.
3. Use **Export Policy** in **Runs & Hub** or **Export Model** in **Dataset**. A matching ONNX export includes the trained FP32 graph, normalization, vehicle profile, standalone runner, and sample replay in a deployment ZIP. Earlier checkpoints without a recorded target can still export a standalone policy.
4. Unzip the deployment package on the companion computer and check it against the real host.

```bash
python3 -m pip install -r requirements.txt
python3 run_policy.py --check-target
```

The replay tests the exported graph and measures inference latency. Connect a telemetry and command adapter for your firmware using the inputs and outputs in `deployment.json`. Test with recorded telemetry or software-in-the-loop before connecting actuators. Use the flight controller's own mixer, command limits, and failsafes. The bundled runner performs inference on the CPU. Coral, Hailo, TensorRT, and microcontroller conversion require their own toolchains.


## Install and try it offline

Use Python 3.10 or later. From the v1.4.2 source checkout, run `python3 -m pip install ./backend/onboard`. Alternatively, download the [v1.4.2 wheel](https://github.com/lucialuka/DroneLab/releases/download/v1.4.2/dronelab_onboard-1.4.2-py3-none-any.whl) and install it with `python3 -m pip install --no-deps ./dronelab_onboard-1.4.2-py3-none-any.whl`.

Run `dronelab-onboard` or import `Box`, `Limits`, `MapFrame`, `MissionSupervisor`, and `Telemetry` from `dronelab_onboard`. The command accepts one JSON message per line and responds on standard output. This example uses simulated time and a wall between the start and the goal.

```bash
dronelab-onboard <<'EOF'
{"type":"mission","limits":{"geofence":{"lower":[-6,-5,0],"upper":[6,5,3.2]},"vehicle_radius_m":0.35},"waypoints":[[3,0,2]]}
{"type":"map","time_s":1.0,"verified_free":[{"lower":[-6,-5,0],"upper":[6,5,3.2]}],"occupied":[{"lower":[-0.25,-2,0],"upper":[0.25,2,3.4]}]}
{"type":"telemetry","now_s":1.0,"sample":{"time_s":1.0,"position":[-3,0,2],"velocity":[0,0,0],"battery":0.85,"healthy":true}}
EOF
```

The final response contains the first detour waypoint and a speed limit. When it offers alternatives, an optional local-model process can get the numbered `choices` and submit `{"type":"select_route","plan_id":1,"choice":1}`. Use the ID from the actual response and a zero-based index. Give the model named choices when the mission has semantic requirements such as north-side inspection. Keep model inference outside the telemetry loop. The supervisor proceeds with the shortest available route while a model is thinking. It can take a preference near the plan's starting position after rechecking the leg.

## Adapter contract

| Input or output | Meaning |
| --- | --- |
| `mission` | Ordered ENU waypoints in metres, an axis-aligned geofence, and the airframe's enclosing radius. A new mission starts fresh progress and retry memory. |
| `map` | A timestamped snapshot with up to 64 axis-aligned free and occupied boxes in total. Verified free boxes can overlap. The supervisor shrinks them for vehicle radius and map error, so adjacent boxes need enough overlap to retain continuity. |
| `telemetry` | ENU pose and velocity, a battery fraction from 0 to 1, a health flag, and an optional `contact` flag. Use timestamps from the same monotonic clock as the supervisor or explicitly provide `now_s` for replay. |
| `track` | A waypoint and speed limit. Use a constrained local position or velocity controller and recheck the latest output every control cycle. |
| `hold` | The adapter should request its controller's configured hold or failsafe behavior. Typical reasons include stale telemetry, low battery, unverified braking space, or the absence of a route. |
| `complete` | The final waypoint has been reached. The adapter decides how to finish the flight under its configured flight rules. |

The supervisor uses recent verified free space to check each segment and the measured velocity's stopping path. It can request a slow retreat from a newly discovered clearance buffer when movement away from the solid is verified. A stall excludes a nearby failed leg for up to 60 seconds. The bounded visibility graph may return `hold` in geometries it cannot solve. The adapter owns perception, state estimation, clock synchronization, and the connection to the flight controller.

Use simulation or supervised hardware-in-the-loop testing to validate braking, geometry inflation, sensor age, and failsafe behavior for the intended vehicle. The flight controller retains arming, geofencing, manual override, and offboard-loss handling. Verify ENU-to-controller frame conversion and independently configure the controller's heartbeat and failsafes before integrating it. [PX4 Offboard documentation](https://docs.px4.io/main/en/flight_modes/offboard)

## Closed-loop simulator experiment

The benchmark flew the same attitude controller through a 3.4 m wall course, with and without the supervisor. Both arms used the 6-DoF engine, a 25 Hz control loop, 100 Hz physics, wind and turbulence, and 36 ms action delay. The supervisor received simulator-supplied occupancy and free space. Two seeds were tested per case.

| Case | With supervisor | Direct waypoint baseline |
| --- | --- | --- |
| Low ceiling, side route open | Both missions reached 2/2 waypoints in 10.04–10.08 s | Both hit the wall |
| Narrow geofence, rooftop route open | Both reached 2/2 waypoints in 8.96 s, climbing to about 4.49 m | Both hit the wall |
| Side and rooftop routes blocked | Both held for 24 s without contact | Both hit the wall |
| First control request stalled | Both replanned and reached 2/2 waypoints in 13.48 s | Both hit the wall |
| Survey with repeated wall crossings | Both reached 5/5 waypoints in 25.76–25.88 s | Both hit the wall |

All eight traversable supervised trials completed without contact. The slowest per-trial 95th percentile for a supervisor update was 0.19 ms on the development Mac, excluding model inference. In a separate loopback smoke test, the installed Nemotron Mini 4B selected a labeled north-side route and the supervisor accepted it. The simulator trial does not measure perception or on-aircraft performance.

```bash
python -m backend.scripts.benchmark_onboard_mission --output /tmp/dronelab-onboard-report.json
```

[Raw mission results](sim2real/onboard-mission.report.json) · [Physics replay results](SIM2REAL.md#rotor-timing-under-recorded-inputs) · [Research on planning with a known-free fallback](https://arxiv.org/abs/2001.04420)
