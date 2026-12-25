# DroneLab Engineering Blog

Welcome to the DroneLab engineering blog — a plain-English, under-the-hood tour of how we simulate flying, driving, walking, and diving robots, wire classical control theory directly into neural networks, close the gap between simulation and real hardware, and let you train with your own real-world flight logs without rewriting your data pipeline.

Whether you are a robotics student building your first quadrotor controller, a controls engineer skeptical of black-box reinforcement learning, or a builder curious why a drone hovers in a browser and drifts outdoors, these four posts walk through the exact equations, code paths, and real hardware constants running inside DroneLab.

## Reading order

| # | Article | What you will learn | Best for |
| --- | --- | --- | --- |
| 01 | [Physics Engine Under the Hood](01-physics-engine-under-the-hood.md) | Why we step RK4 at 240 Hz behind a 30 Hz RL policy, ENU coordinates, moist air density, coaxial downwash (`0.84`), asymmetric BLDC lag, gyroscopic precession, blade flapping, ground effect, vortex ring state, rover tires, quadruped droop, AUV buoyancy & added mass, fixed-wing stall, and swept continuous collision detection. | Robotics engineers, physics curious builders |
| 02 | [Control Engineering Inside RL](02-control-engineering-inside-rl.md) | How `ControlAugmentedActorCritic` embeds a differentiable cascaded PID/CBF controller directly inside PPO, SAC, TD3, and BC/DAgger — so drones hover cleanly at step 0, learnable gains evolve alongside neural weights, PX4-style airmode keeps roll/pitch authority alive near saturation, and human nudges stay strictly bounded. | RL practitioners, control engineers |
| 03 | [Narrowing the Sim2Real Gap](03-narrowing-the-sim2real-gap.md) | An honest audit of why DroneLab v1.0 behaved too cleanly, and the six pillars closing the gap: richer physics, noisy/vibrating sensors with wind masking, action/observation latency ring buffers, expanded domain randomization, 60+ robots across multi-size families, and System Identification from real flight logs. | Sim2Real researchers, flight-test teams |
| 04 | [Bringing Your Own Data to RL](04-bringing-your-own-data-to-rl.md) | How to drop in CSV, JSONL, Parquet, NPZ, or LeRobot ZIP logs and co-train alongside live simulation while preserving your exact native schema via learnable neural adapters — plus why every new simulation starts with fresh weights and how our capped 5-run History lets you jump back anytime. | Data/ML engineers, fleet operators |

## How the four pieces connect

```mermaid
flowchart LR
    P1["01 Physics Engine (240 Hz RK4)"] --> P2["02 Control Inside RL (30 Hz Policy)"]
    P2 --> P3["03 Sim2Real Gap (Noise, Delay, DR, SysID)"]
    P3 --> P4["04 Your Data & History (BYOD + 5-Run Store)"]
    P4 --> P3
```

1. **Start with [Post 01](01-physics-engine-under-the-hood.md)** if you want to know what forces actually push, spin, slow down, and stop a robot inside DroneLab.
2. **Read [Post 02](02-control-engineering-inside-rl.md)** next to see why we refused to let a raw random neural network drop a $10,000 simulated drone straight into the dirt on step 0.
3. **Jump to [Post 03](03-narrowing-the-sim2real-gap.md)** when you care about moving a policy from your laptop to a real airframe fighting thin mountain air, vibrating IMUs, and radio latency.
4. **Finish with [Post 04](04-bringing-your-own-data-to-rl.md)** if you already have flight logs, rover telemetry, or LeRobot archives and want simulation to speak *your* schema instead of forcing you to reformat everything.

## Companion architecture docs

If you want concise reference specs alongside these deep dives:

- [Architecture overview](../ARCHITECTURE.md) — runtime layout, studio columns, local ports, and backend package map.
- [Real-world environment contract](../REALWORLD_CONTRACT.md) — local ENU tangent-plane projection, GIS tile proxies, and `RealWorldScene` JSON format.
- [Deployment guide](../DEPLOYMENT.md) — hosting and container setup.
- [Desktop app guide](../DESKTOP.md) — Electron + bundled Python engine details for macOS.

> [!NOTE]
> Every formula, gain, bound, and robot parameter in this series comes directly from DroneLab's Python source code. We never cite invented benchmark numbers — when we illustrate behavior with numbers, we show the exact parameters and calculate the output straight from the implemented equations.
