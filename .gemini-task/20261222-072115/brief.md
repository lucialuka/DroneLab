# TASK B2 (FRONTEND COMPLETION): Wire RealWorldRenderer, Build Interactive Globe+MapLibre Picker, Navigation HUD & Fix Dead Controls

Repo: `/Users/lucasfang/Desktop/DroneLab/frontend` (React 19, Vite, Tailwind v4, Three.js 0.174, Zustand, `globe.gl`, `maplibre-gl`, `terra-draw`, `terra-draw-maplibre-gl-adapter`, `3d-tiles-renderer`).
DO NOT edit anything under `backend/` or `frontend/src/components/liquid-glass/` (use verbatim Liquid Glass controls; remember `GlassButton material="tinted"` ignores alpha so ALWAYS use opaque dark/jewel hex colors like `#1e2636`, `#0891b2`, `#047857`; NEVER use `GlassBadge` for static labels since it marquees — use crisp static pill `<span>`s).
Read `docs/REALWORLD_CONTRACT.md` first.

## Already Done on Disk (all pass `tsc --noEmit`!)
- `frontend/src/types/realworld.ts` & updated `frontend/src/types/dronelab.ts`
- `frontend/src/lib/realworldApi.ts` (includes `?rwfixture=1` dev fixture interception)
- `frontend/src/realworld/`: `geo.ts`, `solar.ts`, `routing.ts`, `featuredPlaces.ts` (66 places), `fixtures/demoScene.ts`, `terrainMesh.ts`, `buildingBuilder.ts`, `roadBuilder.ts`, `waterAndLand.ts`, `vegetationBuilder.ts`, `tiles3dLayer.ts`, `RealWorldRenderer.ts`
- `frontend/public/draco/*` & `frontend/public/textures/*` (earth-blue-marble.jpg, earth-day.jpg, earth-topology.png, night-sky.png)

## Remaining Work (Finish All & Verify)
1. **Store Integration (`frontend/src/store/useDroneLabStore.ts`)**:
   - Add real-world state & actions:
     - `geoCapabilities: GeoCapabilities | null`, `realWorldScene: RealWorldScene | null`, `realWorldTerrain: Float32Array | null`, `recentRealWorldScenes: CachedSceneSummary[]`
     - `realWorldRenderMode: 'reconstructed' | 'photorealistic'` (default `'reconstructed'`)
     - `realWorldQuality: 'low' | 'medium' | 'high' | 'ultra'` (default `'high'`)
     - `timeOfDayHours: number` (default `14.5`, 0..24 solar lighting slider)
     - `showCollisionOverlay: boolean` (default `false`), `showRoadLabels: boolean` (default `false`)
     - `navToolActive: boolean`, `navSnapToRoads: boolean`, `navWaypointAglM: number` (default `25`)
     - `realWorldBuildJob: { jobId: string | null; status: string; stage: string; progress: number; message: string; error: string | null } | null`
     - Actions: `loadGeoCapabilities()`, `loadRecentRealWorldScenes()`, `loadRealWorldScene(sceneId)` (fetches scene JSON + `terrain.f32`, updates `env` with `source: 'real_world_map'`, `real_world_scene_id: scene.id`, `geo_bbox`, `bounds_m`, `spawn_position`, `waypoints`, and persists via `saveEnv()` so backend PhysicsEngine loads the same RealWorldScene!), `buildRealWorldFromBbox(bbox, name)` (calls `POST /api/environments/realworld/build`, streams SSE `/jobs/{id}/events` with polling fallback, on `done` calls `loadRealWorldScene`, closes picker, switches to `world` stage!), `setRealWorldRenderMode`, `setRealWorldQuality`, `setTimeOfDayHours`, `toggleCollisionOverlay`, `toggleRoadLabels`, `setNavToolActive`, `addWaypoint`, `moveWaypoint`, `removeWaypoint`, `planRoadRoute` (uses `routing.ts` A* over scene roads and saves waypoints to backend!).
   - Support `?rwfixture=1` query param on app boot (auto-loads the demo fixture RealWorldScene cleanly for offline testing!).
2. **Full-Center Interactive World Picker (`frontend/src/components/Viewport3D/GlobeMapPicker.tsx` + `App.tsx`)**:
   - When `mapPickerOpen` is true, take over the **FULL center workspace column** (not a tiny cramped modal!) with clean back/close header.
   - **Top Search Bar (48px)**: debounced autocomplete dropdown querying `GET /api/geo/search` (via `realworldApi`), keyboard Up/Down/Enter/Esc, recent searches persisted in `localStorage`, supports raw coordinates (`35.6595, 139.7005`, DMS, Google/OSM URLs).
   - **Left Curated Sidebar** (collapsible at narrower widths): searchable/filterable list of all 66 featured places from `featuredPlaces.ts` with region filter chips (`All`, `Asia`, `Europe`, `Americas`, `Nature`, `Landmarks`) AND a `Recent Cached Scenes` section from `GET /api/environments/realworld/scenes` for instant 1-click reload!
   - **Main Interactive Stage (Two Seamless Modes: `3D Globe` <-> `Satellite Area Map`)**:
     - **3D Globe (`globe.gl`)**: real interactive WebGL Earth using local `/textures/earth-blue-marble.jpg`, `/textures/earth-topology.png`, `/textures/night-sky.png` (zero external texture failures!), drag inertia, wheel zoom, glowing atmosphere, hover tooltip on all 66 featured pins, **CLICK ANYWHERE ON THE GLOBE** -> drops a pin, reverse-geocodes (`GET /api/geo/reverse`) to display real place name + lat/lon, flies camera smoothly, with one-click `Select Area Here` (and clicking any featured pin or search result flies the globe in and transitions smoothly into the Satellite Map!).
     - **Satellite Map (`maplibre-gl` + `terra-draw`)**: raster satellite layer from `/api/geo/tiles/imagery/{z}/{x}/{y}` + toggleable street labels overlay from `/api/geo/tiles/osm/{z}/{x}/{y}` (import `maplibre-gl/dist/maplibre-gl.css`), pitch/rotate/zoom controls, scale bar, live cursor lat/lon readout, `Back to 3D Globe` button.
     - **Area Selection**: draggable/resizable bbox rectangle (`terra-draw` rectangle mode + instant preset size buttons `250m`, `500m`, `1km`, `2km`, `4km` centered on map view), live readout of `width × height m`, area `km²` (turns red + disables build button if > `capabilities.max_area_km2`), estimated build size.
     - **Primary Button `Load Real-World 3D Environment`**: starts async build job, renders live stage progress overlay (`terrain`, `imagery`, `buildings`, `roads`, `water`, `vegetation`, `collision`, `finalize`) driven by SSE, shows honest errors + `Retry` button on failure (never fake data), and transitions straight to the loaded 3D scene on `done`. Include OSM / Esri / AWS data attribution footer.
   - Ensure clean disposal of both `globe.gl` and `maplibre-gl` instances on unmount/mode switch!
3. **Integrate `RealWorldRenderer` + Navigation + Free-Fly Camera into `SceneEngine.ts`, `Viewport3D.tsx`, `HudOverlay.tsx`**:
   - `SceneEngine.ts`:
     - When `realWorldScene` & `realWorldTerrain` are present and `activeStage !== 'device'`, mount/render `RealWorldRenderer` (replacing the old synthetic 65×65 `WorldBuilder3D` terrain/boxes while keeping robot mesh, LiDAR rays, incidents, waypoints, trajectory trail working in exact ENU->Three `[x, z_up, -y]` coordinates!).
     - Support render mode switching (`reconstructed` vs `photorealistic` Google 3D Tiles via `tiles3dLayer.ts`), `collisionOverlay`, `quality`, `timeOfDayHours`, `showRoadLabels`, large-scene camera near/far planes (up to 5 km cleanly!), and **`freefly` camera mode** (WASD + mouse look when `cameraMode === 'freefly'` and manual drone control is NOT locked on; remember `useKeyboardControl.ts` must yield WASD to free-fly when `cameraMode === 'freefly'` and `!manualControlState.active`!).
     - Support raycasting clicks onto the real-world terrain/buildings when `navToolActive` is true to drop waypoints at `hit + navWaypointAglM`, plus drag/delete and drawing the planned A* road route polyline!
     - Keep synthetic preset arenas (`WorldBuilder3D`) working cleanly when a preset is selected.
     - Cleanly dispose GPU resources on scene swap/unmount; keep `ViewportErrorBoundary`.
   - `HudOverlay.tsx`:
     - Keep the clean 3-row non-overlapping top toolbar layout at 1440×900 (and 1024px wide).
     - Add Real-World controls when a real-world scene is loaded: `Free-Fly` camera button, `Reconstructed | Photorealistic` toggle (Photorealistic disabled with clear tooltip `Add GOOGLE_MAPS_API_KEY to .env (Map Tiles API enabled) and restart backend` when `!capabilities.google_photorealistic_3d`), `Collision` wireframe overlay toggle, `Time of Day` slider, `Quality` (`Low|Med|High|Ultra`), `Navigation` drawer/popover (click-to-add waypoints, AGL height slider, Snap-to-Roads A* route planner, address-to-waypoint search box, waypoint list w/ lat/lon + total distance + clear/delete), and crisp bottom-right data attribution bar (including Google copyright string when in Photorealistic mode).
4. **Overhaul `EnvironmentPanel.tsx` & Audit/Fix ALL Dead Controls**:
   - Make **Real-World 3D Environment** the primary top workflow in `EnvironmentPanel.tsx` (inline quick place search -> opens/jumps picker, prominent `Open 3D Globe & Map Picker` button, active real-world scene stats card `[buildings, roads km, trees, terrain res, source_status]`, Recent Cached Real-World Scenes list, Render Mode / Time-of-Day / Quality / Attribution controls).
   - Move old synthetic preset biomes into a **collapsed** `<details>` / collapsible section labeled `Synthetic Test Arenas (Legacy)`.
   - Audit EVERY button/slider/select/input across `EnvironmentPanel.tsx`, `HudOverlay.tsx`, `TopBar.tsx`, `useDroneLabStore.ts`, `lib/api.ts`, and `useKeyboardControl.ts` — fix any dead/no-op handlers, stale endpoint paths, or UI state that doesn't propagate to the backend or 3D scene (physics sliders, wind vector, weather, incident add/edit/toggle/delete/trigger, 3D world upload, env save). Document every broken wiring you found & fixed in `result.md`.
5. **Verification**:
   - Run `cd /Users/lucasfang/Desktop/DroneLab/frontend && npx tsc --noEmit && npm run build` — MUST pass with **0 errors**.
   - Run pure-TS verification (via `node` / `npx tsx` or small script) asserting:
     - `solar.ts`: 2024-06-21 12:00 UTC at (0°N, 0°E) -> elevation ~66–67°
     - `geo.ts`: WGS84 <-> ENU round-trip < 0.01 m at 3 km + raw coordinate parsing
     - `routing.ts`: A* road graph finds shortest path across demoScene roads
     - `buildingBuilder.ts` / `demoScene.ts`: triangulates courtyard hole & pitched roofs without NaN vertices.

Write your complete report to `result.md` in your task directory summarizing files created/modified, dead controls fixed, self-check results, and `tsc`/`vite build` output. End `result.md` with `DONE` on the last line.