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
  "imagery": ["esri_world_imagery"], "terrain": "aws_terrarium", "vector": "openstreetmap_overpass",
  "geocoder": "nominatim", "max_area_km2": 25 }
```
The Google key is NEVER sent to the browser. The browser only ever talks to our proxy.

## Search / geocoding (backend proxies Nominatim: UA header, 1 req/s limiter, LRU+disk cache, 8s timeout)
- `GET /api/geo/search?q=<text>&limit=8` -> `[{ "display_name", "lat", "lon", "type", "class", "importance", "bbox":[south,west,north,east], "place_id" }]`
  Must also accept raw coordinates (`37.7749,-122.4194`, `37.7749 -122.4194`, DMS, plus-codes optional, Google/OSM map URLs) and return them as a result without calling Nominatim.
- `GET /api/geo/reverse?lat=&lon=` -> `{ "display_name", "address":{...} }`

## Tiles (cached same-origin proxies, disk cache under `DRONELAB_HOME/cache/tiles`, `Cache-Control: public, max-age=86400`)
- `GET /api/geo/tiles/imagery/{z}/{x}/{y}` -> Esri World Imagery JPEG (`https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}`)
- `GET /api/geo/tiles/osm/{z}/{x}/{y}` -> OSM standard PNG (set a real User-Agent; respect OSM tile policy)
- `GET /api/geo/tiles/terrain/{z}/{x}/{y}` -> AWS Terrarium PNG
- `ANY /api/geo/google3d/{path:path}` -> reverse proxy to `https://tile.googleapis.com/` appending `key=<GOOGLE_MAPS_API_KEY>`
  (and forwarding the `session` query param Google returns). Streams bytes + content-type, no buffering of whole tiles in RAM
  beyond one response. 404 JSON `{"error":"google_3d_not_configured"}` if no key.

## Build a real-world scene (async job)
`POST /api/environments/realworld/build`
```json
{ "south":..., "west":..., "north":..., "east":..., "name":"Shibuya Crossing",
  "terrain_cell_m": 2.0,            // optional, default adaptive: finest AWS zoom available (z15 ~4.8m/px at equator, resample/bicubic to terrain_cell_m)
  "imagery_zoom": 18,               // optional, default adaptive so mosaic <= 8192 px on the long side
  "features": {"buildings":true,"roads":true,"water":true,"vegetation":true,"landcover":true,"furniture":true} }
```
-> `202 {"job_id":"..."}`; area > `max_area_km2` -> `422` with a clear message.

`GET /api/environments/realworld/jobs/{job_id}` ->
`{ "status":"queued|running|done|error", "stage":"terrain|imagery|buildings|roads|water|vegetation|collision|finalize",
   "progress":0..1, "message":"Fetching 3x3 terrain tiles...", "error":null|"human readable reason", "scene_id":null|"..." }`
`GET /api/environments/realworld/jobs/{job_id}/events` -> SSE stream of the same object.
There is NO synthetic / random fallback for real-world mode. If Overpass or tiles are unreachable after retries over all
mirrors, the job ends `error` with an honest message (and uses the on-disk cache when it has the data). Overpass mirrors
(try in order, rotate on 429/504/timeouts, jittered retry, real User-Agent, `[timeout:60]`):
`overpass-api.de`, `overpass.kumi.systems`, `overpass.private.coffee`.

`GET /api/environments/realworld/{scene_id}` -> **RealWorldScene** JSON below. Binary assets sit beside it:
`GET /api/environments/realworld/{scene_id}/terrain.f32` (little-endian float32, `rows*cols`, row 0 = SOUTH edge, col 0 = WEST edge, metres relative to origin.alt_m)
`GET /api/environments/realworld/{scene_id}/imagery.jpg` (stitched satellite mosaic of exactly the bbox, north-up).
`GET /api/environments/realworld/scenes` -> list of cached scenes (id, name, bbox, created_at) so users can reload offline.

### RealWorldScene
```jsonc
{
  "version": 1, "id": "rw_xxx", "name": "...", "created_at": "ISO8601",
  "bbox": {"south":0,"west":0,"north":0,"east":0},
  "origin": {"lat":0,"lon":0,"alt_m":0},
  "size_m": [width_east_west, height_north_south],
  "terrain": {"cols":513,"rows":513,"cell_m":[dx,dy],"min_z":0,"max_z":0,"heights_url":".../terrain.f32","source":"aws_terrarium z15 + bicubic"},
  "imagery": {"url":".../imagery.jpg","width":0,"height":0,"zoom":18,"source":"Esri World Imagery"},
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
     "points":[[x,y,z],...],"speed_kph":50}],
  "water": [{"id":"..","kind":"sea|lake|river|canal|pond|stream","rings":[[[x,y],...]],"holes":[],"level_z":0.0,"line":null|[[x,y,z]..],"width_m":null|12}],
  "landcover": [{"id":"..","kind":"forest|grass|park|farmland|sand|rock|wetland|residential|industrial|commercial|cemetery|beach","rings":[...],"holes":[...]}],
  "trees": [{"x":0,"y":0,"z":0,"height":9.0,"crown_r":2.6,"species":"deciduous|conifer|palm|unknown","source":"osm_node|osm_row|scatter"}],
  "furniture": [{"kind":"street_lamp|traffic_signal|bench|power_pole|tower|wind_turbine|...","x":0,"y":0,"z":0,"height":6.0}],
  "attribution": ["© OpenStreetMap contributors (ODbL)","Imagery © Esri","Terrain: AWS Terrain Tiles (Mapzen/USGS/NASA/etc.)"],
  "stats": {"buildings":0,"roads_km":0.0,"trees":0,"build_seconds":0.0},
  "source_status": {"terrain":"live|cache","imagery":"live|cache","vector":"live:<mirror>|cache"}
}
```

## Environment / physics integration
- `EnvironmentSpec` (backend `schemas/models.py` + frontend `types/dronelab.ts`) gains optional `real_world_scene_id: string|null`
  and `source` keeps `"real_world_map"`. `PUT /api/environments/active` with a real-world env makes the physics engine load
  the RealWorldScene (terrain heightfield from `terrain.f32` with bicubic/bilinear sampling, extruded building prisms with
  point-in-polygon + roof height profile, tree trunks/crowns as cylinders/spheres, water surface = buoyancy zone, LiDAR rays
  hit all of the above). The old 65x65 / box-building path stays ONLY for the synthetic test arenas.
- Spawn: default at origin, 30 m above terrain; waypoints are local ENU `[x,y,z_agl_or_abs]` + optional `lat/lon`.

## Frontend render modes (user can toggle in the HUD / env panel)
1. `photorealistic` (only when capabilities.google_photorealistic_3d): Google Photorealistic 3D Tiles streamed through our proxy
   with `3d-tiles-renderer` (`TilesRenderer`, `GLTFExtensionsPlugin` with DRACO, `TilesFadePlugin`, `UpdateOnChangePlugin`, `ReorientationPlugin`/manual
   ENU re-centre at `origin`), Google attribution shown in the HUD (required by the Google Maps Platform ToS).
2. `reconstructed` (always available, keyless): satellite-textured high-res terrain + footprint-accurate extruded buildings with real roofs and
   façades + textured roads + water + landcover + instanced trees/furniture, sun/sky lighting from the real lat/lon + local time.
