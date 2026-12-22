# TASK A2 (BACKEND COMPLETION): Wire real-world GIS pipeline into FastAPI + PhysicsEngine + Tests

Repo: `/Users/lucasfang/Desktop/DroneLab` (venv: `backend/.venv`, tests: `backend/.venv/bin/python -m pytest -v backend/tests`).
DO NOT edit anything under `frontend/` or `.env` (never print secrets). Read `docs/REALWORLD_CONTRACT.md` first.

## Already Done on Disk (keep & verify — all compile cleanly!)
`backend/gis/realworld/` already contains:
- `__init__.py`, `geo.py`, `geocode.py`, `tiles.py`, `terrain.py`, `imagery.py`, `vector.py`, `collision.py`, `builder.py`, `router.py`
- `backend/config.py`, `backend/schemas/models.py`, `.env.example` already updated.

## Remaining Work (Finish All & Verify)
1. **Audit & wire `backend/gis/realworld/router.py` into `backend/main.py`**:
   - Mount the real-world router cleanly at root (`app.include_router(realworld_router)`) with ZERO double prefixes so every endpoint in `docs/REALWORLD_CONTRACT.md` works:
     - `GET /api/geo/capabilities`
     - `GET /api/geo/search?q=&limit=8`, `GET /api/geo/reverse?lat=&lon=`
     - `GET /api/geo/tiles/imagery/{z}/{x}/{y}`, `/osm/{z}/{x}/{y}`, `/terrain/{z}/{x}/{y}`
     - `ANY /api/geo/google3d/{path:path}` (never leak `GOOGLE_MAPS_API_KEY`; return 404 `{"error":"google_3d_not_configured"}` if unset)
     - `POST /api/environments/realworld/build` (returns `202 {"job_id": ...}`; `422` if area > `max_area_km2` = 25)
     - `GET /api/environments/realworld/jobs/{job_id}` & `/jobs/{job_id}/events` (SSE)
     - `GET /api/environments/realworld/scenes` (cached scenes list — note route ordering so `/scenes` is registered BEFORE `/{scene_id}`!)
     - `GET /api/environments/realworld/{scene_id}`, `/{scene_id}/terrain.f32`, `/{scene_id}/imagery.jpg`
   - Update `PUT /api/environments/active` and `POST /api/environments/fetch-geo` in `backend/main.py` (and `backend/gis/world_fetcher.py`) so:
     - When `env.real_world_scene_id` is set, the active environment loads the real-world collision world cleanly into `PhysicsEngine` (and `rl_manager`).
     - **NO silent synthetic fallback** for `real_world_map` mode! If real data cannot be fetched after retries/mirrors, return an honest error instead of generating fake random terrain/boxes. Keep `backend/gis/presets.py` strictly for synthetic test arenas.
2. **Physics Engine Integration (`backend/physics/engine.py`)**:
   - Inspect `backend/gis/realworld/collision.py` and integrate it cleanly into `PhysicsEngine.set_environment(env)`:
     - When `env.real_world_scene_id` is present, load the persisted `RealWorldScene` + `terrain.f32` via `collision.py` (replacing the 65×65 heightfield + axis-box building collision path for real-world envs!).
     - Ground height & surface normals use `TerrainSampler` (high-res `terrain.f32`).
     - Building collisions use extruded footprint prisms + spatial grid index + roof height profile.
     - Tree collisions use trunk cylinder + crown sphere; water polygons apply buoyancy/drag; street furniture uses thin cylinders.
     - 32-ray 3D LiDAR raycaster hits terrain, buildings, trees, furniture, and dynamic incidents — verify fast vectorized performance (>= 25 FPS at 100 Hz physics substepping).
     - Keep synthetic preset arenas (`real_world_scene_id is None`) working untouched so all 32 existing tests stay 100% green!
   - Also check `backend/gis/realworld/vector.py` & `builder.py` for any subtle bugs (route order `/scenes` vs `/{scene_id}`, `httpx` proxy/timeout handling, Overpass mirror rotation, CORS/headers on `terrain.f32` and `imagery.jpg`, `Cache-Control`).
3. **Comprehensive Offline Tests (`backend/tests/test_realworld_pipeline.py`)**:
   - Create small deterministic fixtures (no network required for pytest!) testing:
     - WGS84 <-> ENU round-trip accuracy (< 0.01 m at 3 km) & bbox area calculation
     - Geocoder raw coordinate parsing (`35.6595,139.7005`, space-separated, DMS, Google Maps `@lat,lon` URL, OSM `#map=` URL) without network calls
     - Tile proxy caching & `google3d` proxy 404 when unconfigured + NEVER leaking key when configured (monkeypatched)
     - Terrain Terrarium PNG decoding, bicubic resampling, `terrain.f32` row0=south / col0=west orientation, `TerrainSampler` interpolation
     - Overpass vector parsing (multipolygon with hole, CCW orientation, `building:part`, roof tags, bridge road, tree rows + deterministic forest scatter)
     - Async build job flow (`POST /build` -> `GET /jobs/{id}` -> `GET /{scene_id}` + `terrain.f32` + `imagery.jpg` + `GET /scenes`) with mocked `httpx`, plus `422` for area > 25 km², plus honest error status (no synthetic fallback!) when all Overpass mirrors fail
     - `PhysicsEngine` collision + LiDAR raycasting against a loaded `RealWorldScene` (terrain height, building prism hit, water buoyancy, LiDAR distance accuracy, perf check)
4. **Live Smoke Verification**:
   - Run full pytest: `backend/.venv/bin/python -m pytest -v backend/tests/` — ALL existing + new tests must pass 100%.
   - Start uvicorn briefly on a free port (e.g. `8421`, stop it before finishing!) and curl:
     - `GET /api/geo/capabilities`
     - `GET /api/geo/search?q=35.6595,139.7005`
     - `GET /api/geo/search?q=Shibuya`
     - Run ONE real live build job on a compact 300m×300m bbox around Shibuya Crossing (`35.6581, 139.6988, 35.6609, 139.7022`) and report real counts (`buildings`, `roads_km`, `trees`, `terrain` cols×rows, `imagery` dims, `build_seconds`, `source_status`). Stop the temporary uvicorn process cleanly afterward.

Write your complete report to `result.md` in your task directory with files changed, pytest output, and live smoke stats. End `result.md` with `DONE` on the last line.