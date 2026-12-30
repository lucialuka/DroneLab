# Marine simulation and training

## Run a survey

1. In **Device → Warehouse → Marine**, choose **BlueBoat** for a surface survey or **Hadal Survey ROV** for a full-ocean-depth inspection. Slocum G3 and the smaller inspection vehicles have their own depth limits. Open **Marine** to set displacement, payload, drag, added mass and the controls available to the vehicle. **Apply marine settings** updates the engine.
2. In **World**, open the 3D globe, choose **Marine → Monterey Canyon Head**, select a local season and keep **Use marine survey data** enabled. The default 1.4 km selection covers a shelf and canyon wall at roughly 25–96 m depth. Choose **Mariana Trench Challenger Deep** for the eastern basin, where the bundled grid reaches about 10,925 m below sea level.
3. **Seafloor** opens a cutaway. Drag to rotate and scroll to zoom. The outline marks sea level, the depth scale is in metres and the sides show the edge of the sampled terrain. **Orbit** returns to the vehicle. Camera changes leave the physics unchanged.
4. In **World → Location**, change the local season to reload regional defaults. To run a controlled experiment, edit east and north flow, upwelling, surface temperature, salinity and wave settings, then choose **Apply sea state**. A later season change recalculates those defaults.
5. Open **World → Mission** to set a start and ordered destinations, or ask Lucia to set them. The last waypoint is the finish. **Pick in 3D** places points relative to the visible terrain. Use local east, north, and up coordinates to set an exact depth.
6. Start a preview or run **Marine Bathymetry Navigation** in **Model**. Use **M** for manual control and **World → Hazards** to configure disturbances.

![Monterey Canyon Head in Seafloor view with USGS contours, a depth scale, and the waterline](assets/monterey-canyon-head.png)

## Vehicles and controls

The catalog has 16 marine vehicles. The models approximate each platform's geometry and control layout. Mass, usable energy, thrust and hydrodynamic coefficients are editable engineering estimates. Check them against the specific vehicle before comparing simulations with field logs.

| Type | Catalog entries | Manual control |
| --- | --- | --- |
| Twin-hull surface vessel | BlueBoat, Heron, Otter, WAM-V 16 | W/S for surge, A/D or Q/E for differential steering |
| Single-hull surface vessel | SL40, Z-Boat 1800 | Same twin-screw mixer and waterline controls |
| Inspection ROV | BlueROV2 Standard and Heavy, CHASING M2 Pro, Blueye X3, FIFISH V6 | W/S for surge, A/D for sway, Space/Shift for heave, Q/E for yaw |
| Survey AUV | REMUS 100, Iver3 | W/S for the stern screw, Space/Shift for pitch planes, A/D or Q/E for the rudder |
| Full-ocean-depth simulator ROV | Hadal Survey ROV, a generic DroneLab model rated for 11,000 m | Same ROV controls |
| Buoyancy glider | Slocum G3, Seaglider | Space/Shift for pump and trim, A/D or Q/E for steering. Build speed before turning |

Surface vessels use GNSS, speed over ground, range rays and a downward depth sounder. The HUD shows immersed volume. Adjust displacement or reduce payload if the fully immersed hull cannot support its mass. For submersibles, **Trim for neutral buoyancy** balances weight and lift at the configured surface density. Density changes with temperature and depth.

The input vector retains six normalized channels in surge, sway, heave, roll, pitch, yaw order. Each mixer uses the channels its actuators can realize. ROVs use reversible thrusters. Survey AUVs turn through fluid loads on the fins. Gliders vary displacement and shift trim to move along a glide path. The glider has no propeller.

Platform references include [Blue Robotics](https://bluerobotics.com/store/boat/blueboat/blueboat/), [Ocean Power Technologies](https://oceanpowertechnologies.com/products/unmanned-surface-vehicles/wam-v-16/), [WHOI](https://www.whoi.edu/oceanrobots/robots/remus-phone.html), [L3Harris](https://www.l3harris.com/sites/default/files/2025-10/l3harris-30250-iver-3-spec-sheet.pdf), [Teledyne Webb](https://www.teledynemarine.com/brands/webb-research/slocum-glider) and [Blueye](https://www.blueyerobotics.com/rov/x3). The editable presets are defined in [marine_fleet.py](../backend/catalog/marine_fleet.py) and [robot_catalog.py](../backend/catalog/robot_catalog.py).

## Terrain, seasons and encounters

The builder checks the WGS84 georeference and mask of each survey GeoTIFF. The bundled Monterey Canyon Head crop comes from the USGS and California State University, Monterey Bay 2 m survey and has about 2.3 m sample spacing after reprojection. Its elevations remain in NAVD88. The simulator treats 0 m in that datum as a static water level. Outside the bundled surveys, the builder combines masked GMRT soundings, NOAA ETOPO 2022 global relief, and AWS Terrarium land elevations. AWS global bathymetry supplies a fallback when NOAA relief is unavailable. Coverage, source spacing and any fallback appear in the bathymetry card. An interpolated 2 m cell still carries the source survey's resolution limit. Open-ocean selections without usable depth data report a build error.

The separate GMRT Monterey sample covers the default 3.2 km selection centred on 36.77° N, 121.98° W at roughly 50 m source spacing. A fully covered offshore selection can build its terrain and depth preview offline. The Challenger Deep crop reprojects the 75 m Five Deeps Expedition grid to WGS84 with approximately 82 m spacing. It covers the eastern and western depressions. The globe map and locations outside the bundled surveys may require network access. The renderer, contact solver, and acoustic ray queries sample the same terrain triangles at every display quality. The transparent walls and display base have no contact geometry.

Surface flow and temperature come from monthly drifter climatology. Local winter, spring, summer and autumn use January, April, July and October in the northern hemisphere and shift by six months in the south. Longitude wraps at the date line. The sampler weights nearby valid cells by distance. Where data is missing, **Seasonal estimate** identifies an analytic fallback. These are representative seasonal conditions. Live tide, surf and weather forecasts require additional observations.

The simulation derives salinity, swell and encounter frequency from the scenario. Fish names represent regional and temperature-based examples. Schools swim with the current, avoid the hull and produce range contacts. A current surge perturbs water velocity independently of wind. Fish populations and individual encounters are simulated. The builder places labeled simulation obstacles using local depth and latitude. Tropical reefs appear only in shallow water. Wreckage, fishing gear, and cable or pipeline segments are survey exercises. Rocks and inert debris also appear in deep scenes. These objects share geometry with the seabed collision and ranging systems.

## Dynamics and navigation

The solver integrates six-degree-of-freedom motion and actuator lag with RK4. It accounts for water-relative linear and quadratic damping, diagonal translational and rotational added inertia, buoyancy and hydrostatic restoring moments. The submerged fraction follows an ellipsoidal hull approximation. Surface vessels use metacentric stability, differential thrust and wind on their exposed area. The visible swell and wave orbital velocities share a phase derived from wave height, period and heading. Heading is measured counterclockwise from east. The model approximates the flow as locally steady during each integration stage. [Marine craft equations](https://www.fossen.biz/html/marineCraftModel.html)

The automatic start uses local water depth and the vehicle's depth rating. A shallow-rated craft starts below the surface within its operating envelope, even over a deep trench. It may be too far from the bottom for DVL lock. The Hadal Survey ROV can start near Challenger Deep's floor. For an authored start and destinations, the planner checks hull clearance and the reachable water column. A mission that crosses land, exceeds the depth rating, or has a blocked leg reports the offending stop.

Submerged navigation uses a pressure sensor and finite-rate sonar. DVL measures bottom-relative velocity when clearance, attitude, and signal allow it. Dead reckoning drifts during loss of bottom lock. Submerged vehicles lose GNSS and barometric altitude. Sonar pings model travel time, clutter, missed returns, and false echoes. Seabed slope, shallow surface reflections, and the vehicle's own thruster noise affect reliability. The model approximates reverberation and uses simplified propagation.

**World → Location** exposes water clarity, acoustic clutter, and marine snow. Available light fades with depth. The camera and viewport model attenuation and backscatter, and a vehicle's light reach sets its local illuminated range. This is an engineering approximation for simulation and data collection.

## Training and validation

Train a fresh policy for each control layout. Surface observations include horizontal current and GNSS validity. Dive observations include pressure depth and bottom lock. Both retain the configured range-ray count. Live and vector training share seeded variations in current, drag, added mass, buoyancy, reverse thrust, sensor noise and command delay over a 12-episode ramp. Set `domain_randomization.marine_enabled` to `false` for a nominal comparison. General headless domain randomization has a separate switch.

Use held-out seeds for route completion, energy, and clearance comparisons. Above the hull depth limit the episode terminates. Near the limit the reward penalizes continued descent. Recorded transition events distinguish pressure, seabed, and obstacle contacts. For a thruster-driven submersible, use **Model → Runs & Hub → SysID** with time-aligned position, velocity, attitude, signed RPM, normalized commands and measured current. Include coast-down intervals and reserve complete passes for validation. See [marine calibration](SIM2REAL.md#marine-vehicle-calibration).

## Data credits

- Canyon Head elevations from [USGS and the CSUMB Seafloor Mapping Lab, BathymetryA (2 m), Data Series 781](https://cmgds.marine.usgs.gov/data/csmp/MontereyCanyon/data_catalog_MontereyCanyon.html). The [crop script](../backend/scripts/build_monterey_canyon_head.py) resamples the public-domain elevation grid into geographic coordinates.
- Challenger Deep terrain from the Five Deeps Expedition 75 m Challenger CUBE grid, archived by [NOAA NCEI, survey PD19MT02](https://www.ngdc.noaa.gov/ships/pressure_drop/PD19MT02_mb.html). The bundled GeoTIFF is a reprojected regional crop of the elevation data.
- Global relief from [NOAA NCEI ETOPO 2022 at 15 arc-seconds](https://doi.org/10.25921/fd45-gt74), WGS84 coordinates with EGM2008 elevations. [Data and license](https://www.ncei.noaa.gov/products/etopo-global-relief-model)
- Bathymetry from the [Global Multi-Resolution Topography Synthesis](https://www.gmrt.org/services/gridserverinfo.php), Ryan et al. (2009), [doi:10.1029/2008GC002332](https://doi.org/10.1029/2008GC002332). The bundled GeoTIFF is a regional extract of the masked survey layer. [GMRT terms](https://gmrt.org/about/terms_of_use.php) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
- This study used data collected and made freely available by the NOAA Global Drifter Program. [NOAA/AOML and University of Miami monthly means](https://erddap.aoml.noaa.gov/gdp/erddap/griddap/drifter_monthlymeans.html) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). [The conversion script](../backend/scripts/build_drifter_grid.py) samples every fourth grid location on each axis, quantizes east/north speed to mm/s and temperature to 0.01 °C, and retains missing samples as a sentinel. Run `python backend/scripts/build_drifter_grid.py` from the repository root to rebuild the bundled climatology.
- [Real-world scene contract](REALWORLD_CONTRACT.md) describes local coordinates, source metadata and terrain buffers.
