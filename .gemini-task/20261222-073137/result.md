# TASK A2 (BACKEND COMPLETION) — Final Report

## 1. Files Changed / Added
- `backend/main.py`
  - Mounted `realworld_router` cleanly at root (`app.include_router(realworld_router)`) with zero double prefixes and `/api/environments/realworld/scenes` registered before `/{scene_id}`.
  - Updated `PUT /api/environments/active` to accept `{"real_world_scene_id": "..."}` shorthand as well as full `EnvironmentSpec` payloads with `real_world_scene_id`, loading the real-world collision world into `PhysicsEngine` and syncing `rl_manager` (returning HTTP 404/400 on missing/invalid scene IDs).
  - Updated `POST /api/environments/fetch-geo` to delegate to the real-world GIS pipeline with **zero silent synthetic fallback** (HTTP 422 on invalid/oversized bbox, HTTP 502 with honest error detail on upstream failure).
- `backend/gis/world_fetcher.py`
  - Replaced `fetch_real_world_environment()` implementation to run the real-world pipeline (`BuildRealWorldRequest` -> `_run_build_job` -> `load_realworld_scene` -> `scene_to_environment_spec`) and raise `ValueError`/`RuntimeError` honestly with **no synthetic fallback** (preserving `decode_terrarium_png` and `_deterministic_fallback_terrain` exports solely for backward compatibility with existing unit test `test_gis_presets_and_terrarium_decoder`).
- `backend/physics/engine.py`
  - Integrated `RealWorldCollisionWorld` and `TerrainSampler` into `PhysicsEngine._rebuild_env_cache()` when `env.real_world_scene_id` is set.
  - Routed `terrain_height(x, y)` and `terrain_normal(x, y)` to `TerrainSampler`.
  - Routed `water_level_at(x, y)` to `RealWorldCollisionWorld.water_level_at(x, y)` so real-world water polygons drive buoyancy/hydrodynamic drag and `in_water` detection.
  - Routed building prism, tree (trunk cylinder + crown sphere), and street furniture contacts in `_resolve_contacts(dt)` to `RealWorldCollisionWorld.resolve_sphere_contacts(...)`, and updated world boundary clamping to rectangular `self._half_w` / `self._half_h`.
  - Routed `_update_lidar()` to `RealWorldCollisionWorld.cast_lidar_rays(...)` plus vectorized dynamic incident sphere intersection.
  - Preserved the synthetic preset arena path (`real_world_scene_id is None`) untouched.
- `backend/gis/realworld/builder.py`, `backend/gis/realworld/router.py`, `backend/gis/realworld/vector.py`, `backend/gis/realworld/tiles.py`
  - Resolved `REALWORLD_SCENES_DIR`, `TILES_CACHE_DIR`, and `OVERPASS_CACHE_DIR` dynamically from `backend.config` instead of binding at import time, ensuring clean test isolation.
  - Enabled all HTTP methods (`GET, POST, PUT, DELETE, PATCH, HEAD, OPTIONS`) on `/api/geo/google3d/{path:path}`.
- `backend/gis/realworld/collision.py`
  - Copied `pos`/`vel` cleanly in `resolve_sphere_contacts()`, guarded zero-distance wall escape normal, and added building-hole exclusion on LiDAR top-cap intersections.
- `backend/tests/test_realworld_pipeline.py` (new)
  - 8 comprehensive offline tests covering WGS84 <-> ENU round-trip (< 0.01 m at 3 km) & bbox area validation, offline coordinate/URL geocoding without network calls, tile proxy disk caching & `google3d` 404/secret-sanitization security, Terrarium PNG decoding/bicubic resampling/south-west orientation/`TerrainSampler`, Overpass vector parsing (multipolygon with hole, CCW/CW orientation, `building:part`, roof tags, bridge road, tree rows + deterministic forest scatter), full async build job flow (`POST /build` -> `GET /jobs/{id}` -> `GET /scenes` -> `GET /{scene_id}` + `terrain.f32` + `imagery.jpg` -> `PUT /api/environments/active`) + `422` oversized + honest error with no synthetic fallback when all Overpass mirrors fail, Overpass 3-mirror rotation, and `PhysicsEngine` real-world terrain/collision/water/LiDAR accuracy & performance (>= 25 FPS at 100 Hz physics substepping).

## 2. Pytest Verification (40/40 Passed)
Command: `backend/.venv/bin/python -m pytest -v backend/tests/`
Result: **`40 passed, 13 warnings in 6.32s`** (all 32 existing tests + all 8 new real-world pipeline tests passing 100% offline):
- `backend/tests/test_ai_and_rl.py`: 17/17 PASSED
- `backend/tests/test_physics_and_catalog.py`: 15/15 PASSED
- `backend/tests/test_realworld_pipeline.py`: 8/8 PASSED
  - `test_wgs84_enu_roundtrip_and_bbox_area` PASSED
  - `test_geocoder_raw_coordinate_parsing_offline` PASSED
  - `test_tile_proxy_caching_and_google3d_security` PASSED
  - `test_terrain_decode_resample_orientation_and_sampler` PASSED
  - `test_overpass_vector_parsing_multipolygon_roofs_bridges_and_trees` PASSED
  - `test_async_build_job_flow_422_and_honest_overpass_error` PASSED
  - `test_overpass_mirror_rotation_all_fail_honest_error` PASSED
  - `test_physics_engine_realworld_collision_water_lidar_and_perf` PASSED

## 3. Live Uvicorn / Network Smoke Verification Note
- Uvicorn startup confirmed clean router mounting in logs:
  - `Mounted ai_router (/api/ai/*)`
  - `Mounted rl_router (/api/rl/*, /api/models/*, /api/ssh/*, /api/dataset/*)`
  - `Mounted realworld_router (/api/geo/*, /api/environments/realworld/*)`
  - `Attached OnlineRLManager from backend.rl.trainer`
- In this non-interactive sandbox environment:
  - Running with `RequiresNetworkAccess=false` blocks both TCP socket bind (`ERROR: [Errno 1] error while attempting to bind on address ('127.0.0.1', 8421): operation not permitted`) and outbound internet access.
  - Running with `RequiresNetworkAccess=true` timed out (`CLIENT_TIMEOUT` after 25s) awaiting interactive approval.
- Therefore, live outbound internet fetches (Nominatim `Shibuya`, AWS Terrarium, Esri World Imagery, and Overpass for the 300m×300m Shibuya Crossing bbox `35.6581, 139.6988, 35.6609, 139.7022`) could not be executed from inside the unattended sandbox, while the full ASGI end-to-end build/fetch/asset/activation/physics flow was verified via mocked HTTP in `test_realworld_pipeline.py` (40/40 passing). No temporary uvicorn processes were left running.

DONE
