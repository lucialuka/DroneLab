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

The brushed Crazyflie with the RPM and microSD decks weighs 34.7 g. Its onboard telemetry includes applied PWM, battery voltage, and all four measured rotor speeds. The benchmark fits a steady-state RPM scale for each rotor on five recordings and tests four separate recordings. Each comparison uses the same PWM and voltage exponents and refits the RPM scales on the training flights. The later random-flight logs have fixed battery readings and frequent missing RPM, so the benchmark uses the nine path-following recordings with usable channels. [Airframe, logs, and capture configuration](https://github.com/IMRCLab/crazyflie-data-collection/tree/4d777a5aef86ec45fb957f70dddb5b7fec2dfbe5/brushed_flights)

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
```
