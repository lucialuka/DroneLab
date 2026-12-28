# DroneLab documentation

DroneLab brings a robot, a world, and a controller together in one simulation workspace. Use this guide to find the right starting point, then follow the links to the implementation and experimental evidence when you need more detail.

## Choose a path

| Your goal | Start here |
| --- | --- |
| Install the macOS app or build a release | [Desktop guide](DESKTOP.md) |
| Understand how the studio, engine, and training fit together | [Architecture](ARCHITECTURE.md) |
| Deploy a backend and browser UI | [Deployment](DEPLOYMENT.md) |
| Connect an MCP-compatible client | [MCP server](MCP.md) |
| Build or integrate a real-world scene | [Real-world contract](REALWORLD_CONTRACT.md) |
| Build and train an underwater mission | [Marine simulator guide](MARINE.md) |
| Evaluate simulator-to-hardware agreement | [Sim-to-real validation](SIM2REAL.md) |
| Run a local model with waypoint supervision | [Onboard supervisor](ONBOARD.md) |
| Read a guided explanation of the engineering | [Engineering blog](blog/README.md) |
| See what shipped in a particular version | [v1.4.0 release notes](releases/v1.4.0.md) |

For installation from source and a first launch, see the [project README](../README.md). For contribution and testing conventions, see [CONTRIBUTING](../CONTRIBUTING.md).

## A practical research workflow

1. **Choose a vehicle and world.** Start with a catalog robot and a preset world. Record any changes to mass, battery, environment, or control settings alongside your experiment.
2. **Establish a baseline.** Run the same task more than once and record success rate, episode duration, tracking error, and failures. Compare like-for-like settings and seeds; a single successful flight is not a performance estimate.
3. **Change one question at a time.** Tune a controller or reward, then evaluate on conditions and trajectories that were not used for tuning. Domain randomization samples variations around a model; it does not by itself show that the model matches a physical vehicle.
4. **Inspect and export evidence.** Use the Dataset view and save the configuration, telemetry, and model checkpoint together. The [dataset article](blog/04-bringing-your-own-data-to-rl.md) explains how external data fits into this workflow.
5. **Measure transfer separately.** The checked-in [sim-to-real results](SIM2REAL.md) describe their own hardware, input signals, horizon, split, and error metrics. They are examples of validation under those conditions, not a guarantee for another robot.

```mermaid
flowchart LR
  Setup["Select a robot and a world"] --> Run["Run simulated trials"]
  Run --> Evidence["Inspect and export telemetry"]
  Evidence --> Replay["Compare against recorded flights"]
  Run --> Mission["Evaluate the onboard waypoint supervisor"]
```

## Reading measurements

An RMSE summarizes errors over the samples in a particular evaluation: `RMSE = sqrt(mean(error²))`. Its units match the quantity being measured. When comparing results, check the number of flights or windows, the forecast horizon, what measured inputs were supplied to the simulator, and whether the evaluation data was held out. For example, replaying logged rotor speeds answers a different question from predicting a vehicle's response to control commands.

The JSON reports and RobotSpecs in [`sim2real/`](sim2real/) are experiment artifacts. Their numerical results and fitted parameters belong to the associated experiment and should be read with its methodology, not treated as universal defaults.
