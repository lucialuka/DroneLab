# 01 — Physics Engine Under the Hood: 240 Hz Reality Behind a 30 Hz Policy

When a reinforcement learning policy outputs four numbers — throttle, roll rate, pitch rate, yaw rate — it is easy to imagine a video-game avatar sliding effortlessly through empty space. Real robots do not work like that. Motors lag when spinning up and may respond differently when slowing down. Air density changes with altitude, pressure, temperature, and humidity. One spinning propeller pushes sideways like a gyroscope when you pitch the nose. A submerged ROV resists sideways motion differently than vertical motion because it has to drag seawater along for the ride.

DroneLab's `PhysicsEngine` ([`backend/physics/engine.py`](../../backend/physics/engine.py)) models aerial, ground, legged, and underwater platforms inside one unified 6-DoF rigid-body simulator. This post walks through every major piece of physics under the hood — using plain analogies, exact constants from [`backend/physics/constants.py`](../../backend/physics/constants.py), and worked calculations on real DroneLab robots.

---

## 1. Two clocks: why 240 Hz RK4 sits behind a 30 Hz policy

Think of driving a car. Your brain decides where to turn the wheel maybe a few times a second, while the springs, tires, and engine react continuously hundreds of times per second. If you froze the tires and suspension for an entire third of a second between decisions, the car would bounce wildly off the road.

DroneLab splits time the same way in [`backend/physics/constants.py`](../../backend/physics/constants.py):

- **Control / RL step rate**: `FIXED_CONTROL_HZ = 30` (`FIXED_CONTROL_DT = 1/30 s ≈ 33.33 ms`)
- **Inner physics rate**: `FIXED_PHYSICS_HZ = 240` (`FIXED_SUBSTEP_DT = 1/240 s ≈ 4.17 ms`)
- **Substeps per control step**: `SUBSTEPS_PER_CONTROL_STEP = 8` (`240 / 30`)

With the default 30 Hz control interval and 240 Hz physics setting, `PhysicsEngine.step()` runs **8 inner substeps**. A configured transport delay can cause a previously queued command to be applied during part of that interval. Each substep includes:

1. Mixing body-rate / attitude targets into per-actuator commands (`ControlMixer.mix()`).
2. Advancing motor speeds via first-order BLDC lag.
3. Integrating position, velocity, orientation quaternion, and angular velocity with **4th-order Runge-Kutta (RK4)**.
4. Resolving terrain, building, tree, water, and custom mesh contacts.

```mermaid
flowchart LR
    ACT["30 Hz RL Action (dt = 33.3 ms)"] --> MIX["ControlMixer (sub_dt = 4.17 ms)"]
    subgraph LOOP["8x Inner Substeps at 240 Hz"]
        MIX --> LAG["Asymmetric BLDC Motor Lag"]
        LAG --> F["Multi-Domain Forces & Torques"]
        F --> RK4["RK4 Rigid-Body Integrator"]
        RK4 --> COL["Terrain, OBB, Tree, Mesh Contacts"]
    end
    COL --> CCD["Swept Incident Hazards"]
    CCD --> SENS["LiDAR + SensorSuite (IMU, GPS, Baro)"]
    SENS --> OBS["Next 30 Hz Observation"]
```

The rates above are defaults, not a fixed runtime guarantee. The engine clamps `physics_hz` to 60–480 Hz and calculates the substep count from the requested `dt`; see `PhysicsEngine.step()` for the fixed and variable-step paths. Wall-clock training speed also depends on hardware and workload.

Why RK4 instead of simple Euler (`x += v * dt`)? Euler assumes forces and angular rates stay frozen over the whole substep, which can accumulate integration error in fast-changing systems such as a 27 g `crazyflie_21` (`max_rpm = 26,000`, `tau_m = 0.018 s`) or a 5-inch FPV quad (`fpv_5in_6s`, `tau_m = 0.014 s`). RK4 evaluates the derivative four times per substep (start, two midpoints, and end) and blends them with `(k1 + 2*k2 + 2*k3 + k4) / 6`, keeping rotational dynamics tight and predictable. We also normalize quaternions after each midpoint and guard with `MAX_LIN_VEL_MPS = 80.0` and `MAX_ANG_VEL_RADS = 25.0` to limit extreme velocities. These guards help numerical robustness; they are not a guarantee that every imported model will remain stable.

---

## 2. Coordinates and sign conventions (no mystery flips)

Nothing wastes a robotics engineer's afternoon faster than discovering the simulator thinks "up" is `-Z` while the 3D viewer thinks "up" is `+Y`. DroneLab locks a single right-handed **ENU (East-North-Up)** convention across physics, controllers, and real-world GIS scenes (see [`docs/REALWORLD_CONTRACT.md`](../REALWORLD_CONTRACT.md)):

- **`+X`**: East / Forward (at identity quaternion `[1, 0, 0, 0]`)
- **`+Y`**: North / Left
- **`+Z`**: Up (gravity acts along `-Z` with `G0 = 9.80665 m/s²`)
- **Quaternion**: scalar-first `[w, x, y, z]`
- **Sign conventions** (verified between `ControlMixer` and `CascadedDynamicController`):
  - Positive **pitch** tilts the nose down and accelerates along **`+X` (forward)**
  - Positive **roll** banks the right wing down and accelerates along **`-Y` (right)**
  - Positive **yaw** turns counter-clockwise toward **`+Y` (left)**

Only the Three.js browser viewport swaps axes at render time, mapping physics `[x, y, z]` to Three.js `[x, z, -y]`. All equations, datasets, and RL rewards stay strictly in ENU.

---

## 3. Air is not constant: ISA moist air density thrust scaling

Propellers do not push against magic — they grab air molecules and throw them downward. Fewer molecules per cubic meter means less thrust at the exact same RPM.

`compute_air_density(temp_c, pressure_hpa, humidity_pct)` in [`backend/physics/engine.py`](../../backend/physics/engine.py) uses the Tetens saturation vapor pressure formula plus the ideal gas law for dry air (`R_d = 287.058 J/(kg·K)`) and water vapor (`R_v = 461.495 J/(kg·K)`):

```python
p_sat = 610.78 * math.exp((17.27 * temp_c) / max(1.0, temp_c + 237.3))
p_v = rh * p_sat
p_d = max(100.0, p_pa - p_v)
rho = p_d / (287.058 * T_k) + p_v / (461.495 * T_k)
```

When `air_density_thrust_scaling` is enabled, both rotor `thrust` and aerodynamic drag torque `drag_q` are scaled by `rho / RHO_STD` (`RHO_STD = 1.225 kg/m³`). At dry sea-level standard conditions (`15 °C`, `1013.25 hPa`, `0% RH`), `rho / RHO_STD = 1.000`, so sea-level calibration is untouched.

Let's plug a real **Holybro X500 V2** (`mass = 1.65 kg + 0.65 kg payload = 2.30 kg`, weight `22.555 N`, 4 rotors, `max_rpm = 10,500`, `hover_twr = 2.6`, `kT ≈ 1.2126e-5 N/(rad/s)²`) into those exact numbers:

| Condition | Air density `ρ` (kg/m³) | Ratio `ρ / 1.225` | Hover RPM per rotor | Hover throttle ratio |
| --- | --- | --- | --- | --- |
| ISA Sea Level (`15 °C`, `1013.25 hPa`, `0% RH`) | `1.2250` | `1.000` | `6,512 RPM` | `0.620` |
| Hot Desert (`35 °C`, `1013.25 hPa`, `10% RH`) | `1.1431` | `0.933` | `6,741 RPM` | `0.642` |
| High City (`25 °C`, `835 hPa`, `30% RH`) | `0.9714` | `0.793` | `7,313 RPM` | `0.696` |
| Alpine Ridge (`2 °C`, `747 hPa`, `50% RH`) | `0.9441` | `0.771` | `7,418 RPM` | `0.706` |

Same drone, same payload, same battery — yet moving from the beach to a 2,500 m ridge costs almost **+900 RPM** just to hold altitude, chewing straight into your control headroom and battery endurance.

---

## 4. Stacked rotors lose punch: coaxial interference (`0.84`)

Heavy agricultural drones (`dji_agras_t25`, `dji_agras_t50`) and compact `coaxial_bicopter` frames stack two counter-rotating propellers on the same arm to keep the footprint compact while doubling disk thrust. The catch is simple: the bottom rotor spins inside the messy, already-moving downwash of the top rotor.

Instead of pretending two stacked rotors produce `2.0x` clean thrust, DroneLab multiplies each actuator's thrust by `act.coaxial_efficiency` (`1.0` for isolated single rotors, **`0.84`** on lower coaxial rotors). That mirrors real momentum-theory interference losses and forces both the `ControlMixer` and RL policy to respect the reduced efficiency of the bottom disk.

---

## 5. Spinning up is faster than slowing down: asymmetric BLDC lag

A brushless motor with a good ESC slams current into the copper windings to speed up fast. When you *reduce* throttle — unless active regenerative braking is aggressive — aerodynamic drag and friction have to coast the propeller down.

DroneLab models rotor speed as a first-order lag inside `_rk4_substep()` with `MIN_MOTOR_TAU_S = 0.005 s`:

```python
alpha = 1.0 - math.exp(-dt / tau_m)
self.motor_omegas[i] += alpha * (target_w - self.motor_omegas[i])
```

When `asymmetric_motor_lag` is enabled and `abs(target_w) < abs(self.motor_omegas[i])`, the engine switches to:

```python
tau_down = act.motor_tau_down_s or (1.45 * act.motor_time_constant_s)
```

For a standard `tau_up = 30 ms` motor (like the `holybro_x500_v2`), that default `1.45x` ratio gives `tau_down = 43.5 ms`. Look at how differently a symmetrical model vs an asymmetric model behaves after commanding a step change:

```mermaid
xychart-beta
    title "BLDC Step Response: Spin-Up (30 ms) vs Coast-Down (43.5 ms)"
    x-axis "Time (ms)" [0, 10, 20, 30, 45, 60, 90, 120, 150]
    y-axis "Normalized Rotor Speed" 0.0 --> 1.0
    line [0.000, 0.283, 0.487, 0.632, 0.777, 0.865, 0.950, 0.982, 0.993]
    line [1.000, 0.717, 0.513, 0.368, 0.223, 0.135, 0.050, 0.018, 0.007]
    line [1.000, 0.795, 0.631, 0.502, 0.355, 0.252, 0.126, 0.063, 0.032]
```

*Curves above: rising line = active spin-up (`τ = 30 ms`); lower falling line = symmetric coast-down (`τ = 30 ms`); higher falling line = asymmetric coast-down (`τ = 43.5 ms`).*

At `60 ms`, a naive symmetric simulator thinks the rotor has already dropped to `13.5%` speed; the asymmetric model predicts it is still spinning at `25.2%`, producing extra unwanted thrust that makes rapid flips and stops overshoot. The motor target also depends on battery voltage and thermal limits. The default voltage path clamps the nominal-voltage ratio to `[0.65, 1.0]`; motors with a configured voltage exponent use a different full-voltage-based curve. See [`propulsion.py`](../../backend/physics/propulsion.py).

---

## 6. Subtle rotor aerodynamics: gyroscopic precession, blade flapping, ground effect, and VRS

### Rotor gyroscopic precession
Hold a spinning bicycle wheel by its axle and try to tilt it forward — it kicks sideways instead. Every spinning propeller behaves like a tiny flywheel. When `rotor_gyro_enabled` is `True`, DroneLab adds:

```python
tau_gyro = -np.cross(omega, act.rotor_inertia_kgm2 * float(act.spin_direction) * w_m * axis)
```

Notice the `spin_direction` (`+1` or `-1`). On a healthy symmetric quadrotor hovering level, counter-rotating pairs mostly cancel each other out. The moment a motor fails or a controller commands fast yaw+pitch coupling at high RPM (especially on agile FPV rigs), that residual gyroscopic cross-torque shows up immediately.

### Advance-ratio drag & blade-flapping moments
When a multirotor flies sideways, the blade advancing into the oncoming air sees higher airspeed than the blade retreating away from it. That imbalance creates two effects:
1. A horizontal **induced translational drag** opposing body airflow `v_air_body`, scaled by `act.blade_flapping_coeff` (default `0.015`).
2. A **blade-flapping pitch-up / roll moment** proportional to `|thrust| * prop_diameter_m * v_air_body` perpendicular to airflow — why real drones naturally resist accelerating sideways and feel slightly stiffer at cruise speed.

### Cheeseman-Bennett ground effect
Hover close to a table and the air pushed downward gets trapped into a cushion between the rotor and the surface. Inside `4 * prop_diameter_m` above ground (`agl`), DroneLab scales upward thrust using the classic Cheeseman-Bennett approximation (clamped to `[1.0, 1.45]`):

$$d = 1 - \left(\frac{R}{\max(1.15R, 4\,\text{AGL})}\right)^2, \qquad \text{GE} = \operatorname{clip}\!\left(\frac{1}{\max(0.65,d)}, 1, 1.45\right)$$

On a `0.254 m` (10-inch) X500 propeller (`R = 0.127 m`), thrust picks up gently as the skids approach the ground: `+1.6%` at `1.0x` diameter (`0.25 m`), `+6.7%` at `0.5x` diameter (`0.13 m`), and `+14.6%` at `0.35x` diameter (`0.09 m`). The model approximates one reason a landing drone may feel extra lift near the ground; real ground effect depends on the vehicle and surface.

### Vortex Ring State (VRS)
Drop straight down fast enough and a multirotor falls directly into its own turbulent swirling wake — the helicopter pilot's nightmare known as **vortex ring state**. When `vortex_ring_enabled` is `True`, `vel[2] < -1.5 m/s`, and horizontal speed stays low (`|vx|, |vy| < 3.0 m/s`), DroneLab computes induced hover velocity `v_i` from momentum theory and checks `ratio = -vel[2] / v_i`:

- Outside `0.4 < ratio < 1.8`: full thrust (`1.00`).
- Inside `0.4 < ratio < 1.8`: sinusoidal lift loss `vrs_loss = 0.22 * sin(π * (ratio - 0.4) / 1.4)` — up to **22% thrust loss** right around `ratio = 1.1`!

```mermaid
xychart-beta
    title "Vortex Ring State Thrust Multiplier vs Descent Ratio (-vz / vi)"
    x-axis "Descent Ratio (-vz / vi)" [0.2, 0.4, 0.6, 0.8, 1.0, 1.1, 1.3, 1.5, 1.8, 2.0]
    y-axis "Thrust Multiplier" 0.70 --> 1.05
    line [1.000, 1.000, 0.905, 0.828, 0.786, 0.780, 0.802, 0.863, 1.000, 1.000]
```

This is a simplified model of a complex aerodynamic regime, not a flight procedure or proof of safe descent behavior.

---

## 7. One engine, five physical worlds

Multirotors get most of the headlines, but DroneLab's catalog spans ground rovers, legged robots, underwater ROVs, and fixed-wing aircraft. Each domain gets its own real physical law inside `_compute_forces_and_torques()`:

| Domain | Example robot (real spec) | Key physical effects modeled |
| --- | --- | --- |
| **UGV Rover** | `f1tenth_ackermann` (`3.6 kg`, `0.54 × 0.28 × 0.18 m`) | Lateral cornering tire grip `f_lat = -min(μ_s · m · g, C_α · \|v_lat\|) · sign(v_lat)` resisting sideways skidding, kinematic Ackermann yaw-rate coupling `r_des = v_fwd · tan(δ) / L`, plus upright roll/pitch stabilization. |
| **Quadruped / Humanoid** | `unitree_go2` (`15 kg`, 12 joints), `unitree_g1` (`35 kg`) | Actuator torque-speed droop `max(0.25, 1.0 - \|v_fwd\| / v_max)` so motors cannot deliver stall torque at top sprint, terrain slope scaling `max(0.4, n_terrain[2])`, and virtual spring-damper attitude stabilization (`(-22·roll - 6·ω_x) * mass_scale()`). |
| **AUV / ROV** | `bluerov2_heavy` (`11.5 kg + 1.2 kg` payload, `V = 0.0124 m³`) | Look at that real buoyancy balance: weight is `124.54 N` vs seawater buoyancy `1025 × 0.0124 × 9.80665 = 124.64 N` (**+0.10 N slightly positively buoyant!**). Plus anisotropic **added-mass damping** from `structure_profile["added_mass_ratio"]` (default `[0.25, 0.55, 0.75]`) and an explicit hydrostatic righting torque `(r_cb - r_com) × F_buoy` using `cb_offset_m` (default `[0.0, 0.0, 0.03]`). |
| **Fixed-Wing / VTOL** | `skywalker_x8` (`3.4 kg`, `2.12 m` span), `px4_standard_vtol` | Smooth logistic **stall polar** blending linear lift (`0.25 + 4.8·α`) into post-stall separated flow (`0.8·sin(2α)`) around `α ≈ 0.28 rad (~16°)`, induced drag `CL² / (π · 6.5 · 0.82)`, aerodynamic rate damping (`C_lp`, `C_mq`, `C_nr`), and sideslip weathervane yaw moment `-C_nβ · β · q̄ · S · b`. |

Notice the fixed-wing lift curve directly from our implemented polar:

```mermaid
xychart-beta
    title "Fixed-Wing Lift Coefficient (CL) vs Angle of Attack (deg)"
    x-axis "Angle of Attack (deg)" [0, 5, 10, 14, 16, 18, 22, 28, 35]
    y-axis "CL" 0.0 --> 1.2
    line [0.236, 0.602, 0.877, 0.992, 1.009, 1.005, 0.957, 0.877, 0.837]
```

Lift climbs steadily to `~1.01` near `16°`, then rolls smoothly over into stall instead of snapping discontinuously — giving fixed-wing policies a realistic warning before losing altitude.

---

## 8. Collision detection: swept hazards and substepped contacts

At `30 m/s`, a fast drone moves **1.0 meter** in a single `33.3 ms` control frame — wider than a bird, a wire, or a dropped wrench! Checking only the start and end positions lets fast objects teleport right through each other ("tunneling").

DroneLab reduces missed interactions using several different checks. These are approximations and do not guarantee detection of every fast or small object:

1. **Dynamic hazards (`backend/physics/incidents.py`)**: `_swept_relative_closest_approach()` computes the exact continuous closest point between the moving incident segment `[inc_p0, inc_p1]` and the moving drone segment `[drone_p0, drone_p1]`:
   ```python
   r0 = inc_p0 - drone_p0
   r1 = inc_p1 - drone_p1
   dr = r1 - r0
   t_star = np.clip(-np.dot(r0, dr) / np.dot(dr, dr), 0.0, 1.0)
   ```
   This finds the closest distance and its time for the **linear relative-motion approximation** used over that control step.
2. **Waypoint gate capture (`backend/physics/engine.py`)**: `_destination_reached()` runs the same swept segment check against each ellipsoidal waypoint ring (`capture_xy >= 2.35 m`), so a fast pass is evaluated along the segment instead of only at its endpoints.
3. **Environment geometry (`backend/physics/collision_mesh.py`, `engine.py`)**: Substepped sphere contacts run against bilinear terrain heightfields (or `RealWorldScene` bicubic terrain), rotated OBB buildings, tapered pine cones / deciduous tree ellipsoids, and a BVH-accelerated triangle mesh collider for custom `.glb` / `.obj` / `.stl` worlds — with Coulomb static/dynamic ground friction and impulse clamping (`<= 35 m/s`) to prevent glitchy pinball ejections.

---

## Where to next?

Now that we have a 240 Hz multi-domain world that pushes back like real air, water, dirt, and asphalt, the next question is how a neural network learns to fly it *without* slamming into the ground on step 0. That is [Post 02 — Control Engineering Inside RL](02-control-engineering-inside-rl.md).
