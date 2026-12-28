# Marine simulation and training

## Open a dive

1. Choose a marine robot in **Device → Warehouse**. Use the robot's depth rating when choosing a site.
2. For an offline run, choose **Deep Sea Submarine Canyon & Reef** in **World**. For a geographic scene, open the globe picker, choose **Marine**, and select a site. **Use marine survey data** is selected for marine places. You can also select it for a custom offshore box.
3. Use **Seafloor** to orbit the reconstructed bathymetry with the water surface hidden. Use **Orbit**, **Chase**, or **FPV** to inspect the vehicle and water column. The offline canyon has synthetic structures and relief for local trials. Real-world bathymetry represents elevation samples, with coverage and detail varying by source.
4. Start **Marine Bathymetry Navigation** in **Model**. The HUD reports pressure depth, bottom-lock clearance, and sonar returns. A dash for clearance indicates loss of bottom lock. W/S commands surge, A/D commands sway, Space/Shift commands heave, and Q/E commands yaw.

## Bathymetry and geographic coverage

A marine build checks GMRT's masked multibeam GeoTIFF for WGS84 georeferencing, samples it onto the scene grid, and fills gaps from the AWS Terrarium bathymetry available for the bounds. The pipeline preserves terrestrial elevations, blends overlapping sources at seams, and keeps the raster aligned in local east, north, up coordinates. The viewport, contact solver, and simulated acoustic rays read that raster. Rebuild earlier cached areas to request the new data. [GMRT GridServer](https://www.gmrt.org/services/gridserverinfo.php) · [Scene contract](REALWORLD_CONTRACT.md)

The **Marine Bathymetry** card reports regional coverage and source spacing where available. A 2 m simulation grid can sample a 50 m survey raster. That spacing still limits which features the scene can resolve. Open-ocean chart imagery serves as visual context. Water temperature, current and optical attenuation are modeled from scene settings. Import surveyed obstacle geometry separately if a mission depends on small structures.

Space below marine vehicles can extend much farther than their depth rating or acoustic range. Geographic episodes choose a nearby navigable water column and lay out local waypoints within the modeled hull limit. A deeper-rated vehicle or a shallower site is needed to practise bottom tracking where the seabed is beyond DVL range.

## Vehicle and sensor model

The rigid-body solver integrates position, attitude and motor response with RK4. The AUV branch samples depth, current and partial hull immersion. It includes body-axis damping relative to water velocity, translational and rotational added inertia, hydrostatic righting from the center of buoyancy, and reversible thrusters with inflow and immersion effects. The model treats the flow as locally steady within each integration stage. Contacts and the configured depth rating constrain the dive. This is a reduced-order maneuvering model. [Fossen's marine craft model](https://www.fossen.biz/html/marineCraftModel.html)

Underwater observations use an 8 Hz pressure-depth and acoustic update. The DVL model gates bottom lock by clearance, attitude and occasional dropouts. Position dead reckoning starts at the known spawn and integrates DVL velocity while locked. Submerged GNSS and barometric altitude are unavailable. Sonar observations use noisy, finite-range intersections with the scene and mask rays that would exit the water. The model approximates sensing and does not model acoustic multipath, a full navigation filter, or optical reconstruction.

The six AUV actions remain normalized body wrench commands in surge, sway, heave, roll, pitch and yaw order. Catalog thruster layouts determine which axes can be controlled. Observation dimensionality remains compatible with the configured sonar ray count. Marine observations now encode pressure depth, sensor validity, and acoustic ranges in channels that carried aerial information in previous versions. Train and export a v1.4.0 marine policy for the new observation semantics.

## Train and measure transfer

Live and vector training share the marine reward, sensor inputs and seeded perturbations. Current, drag, added mass, buoyancy, reverse-thruster authority, sensor noise and transport latency vary over a 12-episode ramp. Set `domain_randomization.marine_enabled` to `false` to disable the marine curriculum for a nominal comparison. The existing general randomization switch controls additional robot and world variation in headless training. AUV training ends an episode when the route finishes, the vehicle crashes, or the step budget expires.

Headless evaluation uses a separate seed stream at full curriculum strength. It reports mission completion, clearance, DVL lock, and energy for baseline and trained policies under matching conditions. The result measures performance on simulated distributions. See **Model → Runs & Hub → SysID** to fit hydrodynamic drag, thruster gain, response time, and command delay against synchronized vehicle logs. [Sim-to-real validation](SIM2REAL.md#marine-vehicle-calibration)

Use submerged maneuvers with time-aligned ENU position, velocity, attitude, signed thruster RPM, normalized commands, and current when measured. Include runs with thrust changes and coast-down, and reserve complete passes for validation. The fitter checks lower velocity-prediction error on held-out telemetry before applying a calibration. A physical trial remains necessary to measure transfer for a specific vehicle, site, and control stack.
