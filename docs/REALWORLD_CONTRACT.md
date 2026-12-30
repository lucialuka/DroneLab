# DroneLab Real-World Environment Contract (v1)

Single source of truth shared by the backend (`backend/gis/realworld/**`, `backend/main.py` routes, physics) and the
frontend (`frontend/src/realworld/**`, picker, 3D renderer). Do NOT drift from this; if you must extend it, add fields
(never rename/remove) and update this file.

## Coordinate system ("local ENU")
- Origin = bbox centre (lat0, lon0) at the terrain elevation of that point (`origin.alt_m` = absolute metres above sea level).
- +x = East (m), +y = North (m), +z = Up (m, relative to `origin.alt_m`). Same convention as `backend/physics/engine.py`.
- Three.js mapping used by the frontend is already `[x, z_up, -y]` (see `Viewport3D/Shaders.ts` helpers).
- lat/lon -> local: equirectangular is NOT good enough for >1 km; use a proper local tangent-plane
  (e.g. WGS84 ENU via ECEF, or `pyproj`-free closed form). Error must be < 0.1 m inside 5 km.

## Capabilities
`GET /api/geo/capabilities` ->
```json
{ "google_photorealistic_3d": true|false,      // true iff GOOGLE_MAPS_API_KEY present in backend env
  "imagery": ["esri_world_imagery"], "ocean_imagery": "esri_world_ocean_base",
  "terrain": "aws_terrarium", "bathymetry": "aws_terrarium_global_bathy",
  "vector": "openstreetmap_overpass", "geocoder": "nominatim", "max_area_km2": 25 }
```
The Google key is NEVER sent to the browser. The browser only ever talks to our proxy.

## Search / geocoding (backend proxies Nominatim: UA header, 1 req/s limiter, LRU+disk cache, 8s timeout)
- `GET /api/geo/search?q=<text>&limit=8` -> `[{ "display_name", "lat", "lon", "type", "class", "importance", "bbox":[south,west,north,east], "place_id" }]`
  Must also accept raw coordinates (`37.7749,-122.4194`, `37.7749 -122.4194`, DMS, plus-codes optional, Google/OSM map URLs) and return them as a result without calling Nominatim.
- `GET /api/geo/reverse?lat=&lon=` -> `{ "display_name", "address":{...} }`

## Tiles (cached same-origin proxies, disk cache under `DRONELAB_HOME/cache/tiles`, `Cache-Control: public, max-age=86400`)
- `GET /api/geo/tiles/imagery/{z}/{x}/{y}` -> Esri World Imagery JPEG (`https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}`)
- `GET /api/geo/tiles/ocean_base/{z}/{x}/{y}` -> Esri World Ocean Base JPEG (`https://server.arcgisonline.com/ArcGIS/rest/services/Ocean/World_Ocean_Base/MapServer/tile/{z}/{y}/{x}`, `max_zoom=13`, used automatically by the builder when `ocean_fraction >= 0.85` with fallback to `imagery`)
- `GET /api/geo/tiles/osm/{z}/{x}/{y}` -> OSM standard PNG (set a real User-Agent; respect OSM tile policy)
- `GET /api/geo/tiles/terrain/{z}/{x}/{y}` -> AWS Terrarium PNG (z15..z12 high-res land DEM fused with z10/z9/z8 global bathymetry)
- `ANY /api/geo/google3d/{path:path}` -> reverse proxy to `https://tile.googleapis.com/` appending `key=<GOOGLE_MAPS_API_KEY>`
  (and forwarding the `session` query param Google returns). Streams bytes + content-type, no buffering of whole tiles in RAM
  beyond one response. 404 JSON `{"error":"google_3d_not_configured"}` if no key.

## Build a real-world scene (async job)
`POST /api/environments/realworld/build`
```json
{ "south":..., "west":..., "north":..., "east":..., "name":"Shibuya Crossing",
  "terrain_cell_m": 2.0,            // optional, default adaptive: finest AWS zoom available (z15 ~4.8m/px at equator, resample/bicubic to terrain_cell_m)
  "imagery_zoom": 18,               // optional, default adaptive so mosaic <= 8192 px on the long side
  "features": {"buildings":true,"roads":true,"water":true,"vegetation":true,"landcover":true,"furniture":true,"marine_obstacles":true} }
```
-> `202 {"job_id":"..."}`; area > `max_area_km2` -> `422` with a clear message.

`GET /api/environments/realworld/jobs/{job_id}` ->
`{ "status":"queued|running|done|error", "stage":"terrain|imagery|buildings|roads|water|vegetation|collision|finalize",
   "progress":0..1, "message":"Fetching 3x3 terrain tiles...", "error":null|"human readable reason", "scene_id":null|"..." }`
`GET /api/environments/realworld/jobs/{job_id}/events` -> SSE stream of the same object.
Real-world mode uses source data and cached data where available. If required data cannot be obtained, the job reports an error. Open-ocean scenes are an explicit exception: an empty or unavailable Overpass response may be represented by a synthetic ocean surface, as described below. Overpass mirrors
(try in order, rotate on 429/504/timeouts, jittered retry, real User-Agent, `[timeout:60]`):
`overpass-api.de`, `overpass.kumi.systems`, `overpass.private.coffee`.

`GET /api/environments/realworld/{scene_id}` -> **RealWorldScene** JSON below. Binary assets sit beside it:
`GET /api/environments/realworld/{scene_id}/terrain.f32` (little-endian float32, `rows*cols`, row 0 = SOUTH edge, col 0 = WEST edge, metres relative to origin.alt_m)
`GET /api/environments/realworld/{scene_id}/imagery.jpg` (stitched satellite mosaic of exactly the bbox, north-up).
`GET /api/environments/realworld/scenes` -> list of cached scenes (id, name, bbox, created_at) so users can reload offline.

### RealWorldScene
```jsonc
{
  "version": 2, "id": "rw_xxx", "name": "...", "created_at": "ISO8601",
  "bbox": {"south":0,"west":0,"north":0,"east":0},
  "origin": {"lat":0,"lon":0,"alt_m":0},
  "size_m": [width_east_west, height_north_south],
  "terrain": {"cols":513,"rows":513,"cell_m":[dx,dy],"min_z":0,"max_z":0,"heights_url":".../terrain.f32","source":"aws_terrarium z15 + bicubic",
    "bathymetry": {"has_marine":false,"sea_level_z":0.0,"min_depth_m":0.0,"max_depth_m":0.0,"mean_depth_m":0.0,"ocean_fraction":0.0,"domain":"land","source":"aws_terrarium_global_bathy","seabed_slope_max_deg":0.0,"water_temp_c":15.0,"salinity_psu":0.0,"current_mps":[0.0,0.0,0.0]}
  },
  "imagery": {"url":".../imagery.jpg","width":0,"height":0,"zoom":18,"source":"Esri World Imagery"},
  "bathymetry": {
    "has_marine": false, "sea_level_z": 0.0, "min_depth_m": 0.0, "max_depth_m": 0.0, "mean_depth_m": 0.0,
    "ocean_fraction": 0.0, "domain": "marine|coastal|land", "source": "aws_terrarium_global_bathy",
    "seabed_slope_max_deg": 0.0, "water_temp_c": 15.0, "salinity_psu": 0.0, "current_mps": [0.0, 0.0, 0.0]
  },
  "urban_profile": {
    "building_count": 0, "max_building_height_m": 0.0, "density_per_km2": 0.0,
    "has_bridges": false, "bridge_count": 0, "drivable_road_km": 0.0, "walkable_path_km": 0.0,
    "complexity_tier": "sparse|suburban|dense_urban|megacity"
  },
  "buildings": [{
     "id":"w123","osm":"way/123","name":null,"kind":"apartments|commercial|house|industrial|church|...",
     "footprint":[[x,y],...],            // outer ring, CCW, local metres, NOT closed (first != last)
     "holes":[[[x,y],...]],
     "base_z": 12.3,                     // min terrain z under footprint (or sampled at centroid)
     "min_height": 0,                    // building:min_height (floating parts / bridges)
     "height": 24.0,                     // from height / building:levels*3.2(+roof) / sensible kind default
     "levels": 7, "roof": {"shape":"flat|gabled|hipped|pyramidal|skillion|dome|gambrel|mansard|round","height":3.0,"angle":null,"direction":null,"colour":"#aa5544","material":"tile"},
     "colour":"#c9b8a6","material":"brick|concrete|glass|metal|stone|wood|plaster",
     "parts":[ /* building:part children with the same shape of fields minus id/osm */ ]
  }],
  "roads": [{"id":"w9","class":"motorway|trunk|primary|secondary|tertiary|residential|service|pedestrian|footway|cycleway|path|track|rail|tram",
     "name":"Main St","width_m":7.0,"lanes":2,"oneway":false,"surface":"asphalt","bridge":false,"tunnel":false,"layer":0,
     "points":[[x,y,z],...],"speed_kph":50,
     "walkable":true,"drivable":true,"deck_thickness_m":0.0,"sidewalk":"none|both|left|right|yes|separate","is_sidewalk":false,"crosswalk":false,"is_steps":false}],
  "water": [{"id":"..","kind":"sea|lake|river|canal|pond|stream","rings":[[[x,y],...]],"holes":[],"level_z":0.0,"line":null|[[x,y,z]..],"width_m":null|12}],
  "landcover": [{"id":"..","kind":"forest|grass|park|farmland|sand|rock|wetland|residential|industrial|commercial|cemetery|beach","rings":[...],"holes":[...]}],
  "trees": [{"x":0,"y":0,"z":0,"height":9.0,"crown_r":2.6,"species":"deciduous|conifer|palm|unknown","source":"osm_node|osm_row|scatter"}],
  "furniture": [{"kind":"street_lamp|traffic_signal|bench|power_pole|tower|wind_turbine|...","x":0,"y":0,"z":0,"height":6.0}],
  "attribution": ["© OpenStreetMap contributors (ODbL)","Imagery © Esri","Terrain: AWS Terrain Tiles (Mapzen/USGS/NASA/etc.)"],
  "stats": {"buildings":0,"roads_km":0.0,"trees":0,"build_seconds":0.0},
  "source_status": {"terrain":"live|cache","imagery":"live|cache","vector":"live:<mirror>|cache|ocean_empty_osm"}
}
```

### Elevation tiles and bathymetry

- The builder repairs isolated elevation peaks and pits in the stitched source tiles. It compares a sample with its neighbors at two scales and bases the cutoff on the source pixel spacing. Bicubic sampling stays within the elevation range of the surrounding source pixels.
- Roads, bridge approaches, buildings, and vegetation sample the repaired grid. The renderer and collision engine load that same grid from `terrain.f32`.
- The builder looks for regional surveys, NOAA ETOPO 2022 global relief, and AWS Terrarium land elevation. AWS zooms 10, 9, and 8 provide fallback bathymetry. The blend preserves dry land and samples ocean depth in the provider datum.
- In deep ocean basins (e.g., Mariana Trench), `origin.alt_m` is centered on the seabed (`≈ -10800 m`), keeping local `z ≈ 0` for float32 ENU precision while `bathymetry.sea_level_z = round(-origin.alt_m, 3)`.
- For open-ocean bboxes (`ocean_fraction >= 0.90`), Overpass failures or empty vector payloads do **not** fail the build (`source_status.vector = "ocean_empty_osm"`); the builder synthesizes a `global_ocean_surface` polygon in `scene.water` at `level_z = sea_level_z`.
- For coastal/marine bboxes with `bathymetry.has_marine == true` and `ocean_fraction > 0.05`, `global_ocean_surface` is appended if no OSM `"sea"` ring is present.
- `scene_to_environment_spec()` propagates `bathymetry` and `urban_profile` into `source_metadata`, enables physics water parameters (`water_enabled`, `water_level_m`, `water_current_mps`), and expands `bounds_m[2]` to cover `max(120, max_z + 80, max_bldg_z + 60, sea_level_z + 60)`.

## Environment / physics integration
- `EnvironmentSpec` (backend `schemas/models.py` + frontend `types/dronelab.ts`) gains optional `real_world_scene_id: string|null`
  and `source` keeps `"real_world_map"`. `PUT /api/environments/active` with a real-world env makes the physics engine load
  the RealWorldScene (terrain triangles from `terrain.f32`, extruded building prisms with
  point-in-polygon + roof height profile, tree trunks/crowns as cylinders/spheres, water surface = buoyancy zone, LiDAR rays
  hit all of the above). The preset fixtures retain the 65×65 heightfield and box colliders for benchmarks.
- The engine resolves a default start using the selected vehicle, terrain, water depth, and nearby geometry. Surface vessels use their displacement to locate the waterline. AUVs use their pressure rating and hull clearance to choose a start depth.
- Mission inputs use local ENU metres. Set `spawn_position` with `spawn_user_defined: true` for an authored start and provide an ordered `waypoints` array. The final item is the finish. An empty array yields an empty route. The active environment response includes `resolved_mission` with the resolved start, accepted stops, navigation path, and any validation error. Live frames include that episode's `mission_plan`.
- Mapped inland water polygons and waterway widths participate in collision checks. A modeled lake bed is marked `bed_source: "modeled_shoreline"`. Bridge decks can support ground vehicles above water. The `marine_obstacles` array uses `BuildingSpec` geometry for simulated physical obstacles.

## Frontend render modes (user can toggle in the HUD / env panel)
1. `photorealistic` (only when capabilities.google_photorealistic_3d): Google Photorealistic 3D Tiles streamed through our proxy
   with `3d-tiles-renderer` (`TilesRenderer`, `GLTFExtensionsPlugin` with DRACO, `TilesFadePlugin`, `UpdateOnChangePlugin`, `ReorientationPlugin`/manual
   ENU re-centre at `origin`), Google attribution shown in the HUD (required by the Google Maps Platform ToS).
2. `reconstructed` (always available, keyless): satellite-textured terrain, extruded buildings, textured roads, water, land cover, and instanced trees and furniture. Solar lighting uses the scene's latitude, longitude, and local time.

The viewport uses the Studio theme above water and water-column fog below the surface. Marine scenes use reconstructed terrain. **Seafloor** hides the surface and frames the regional terrain for inspection. [Marine simulator guide](MARINE.md)

## Working with the scene artifacts

A successful job returns a `scene_id`; use it to fetch the scene JSON and its terrain and imagery assets. The terrain buffer has `rows × cols` float32 values, so its expected length is `rows × cols × 4` bytes. Its first row is the southern edge; this differs from the north-up imagery. Heights are relative to `origin.alt_m`, so an absolute elevation is `origin.alt_m + local_z`. In marine scenes, the water surface may therefore have a positive local z even though its absolute elevation is near sea level.

Set `prefer_marine: true` when building a coastal or offshore area. DroneLab uses bundled USGS, GMRT, or NOAA multibeam data where available and requests the GMRT masked layer elsewhere. `bathymetry.source` records the provider, `regional_cell_m` gives the sample spacing, and `regional_coverage` gives the measured fraction of wet cells. `regional_status` distinguishes used data, absent coverage, and provider failures. `fallback_source` identifies the provider in gaps and `vertical_datum` records the datum of bundled elevations. The simulator builds the water surface and acoustic collision queries from the same grid.

The build request accepts `season` and defaults to `summer`. Change the season of the active scene with `{"real_world_scene_id":"<id>","ocean_season":"winter"}` via `PUT /api/environments/active`. The active environment records the representative month and source of surface temperature, current, salinity, and waves in `source_metadata.bathymetry`. Changes to `physics` with the season unchanged retain manual values. [Marine sources and sampling](MARINE.md#terrain-seasons-and-encounters)

To refresh a scene built with an earlier elevation pipeline, build the same geographic bounds again. Updated builds receive a separate scene ID, so the original cache remains available for offline experiments.

The scene's source status and attribution explain where its data came from. Building heights, vegetation, terrain resolution, and coverage depend on the source data and the reconstruction pipeline; visual fidelity is not a survey or a collision-accuracy guarantee. For implementation details and edge cases, see [`builder.py`](../backend/gis/realworld/builder.py), [`geo.py`](../backend/gis/realworld/geo.py), and [`collision.py`](../backend/gis/realworld/collision.py).
