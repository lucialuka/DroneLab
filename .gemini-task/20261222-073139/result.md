# TASK B2 (FRONTEND COMPLETION) — Final Report

## 1. Files Created & Modified
- **Created**:
  - `frontend/src/shims/three-compat.js`: Re-exports `three-core` (`three/build/three.module.js`) alongside `Timer` from `three/examples/jsm/misc/Timer.js` so `globe.gl` (`three-render-objects`) builds cleanly with `three@0.174.0`.
- **Modified**:
  - `frontend/vite.config.ts`: Added exact alias `^three$` -> `src/shims/three-compat.js` and `^three-core$` -> `node_modules/three/build/three.module.js`.
  - `frontend/src/realworld/geo.ts`: Added DMS (`35°39'34.2"N 139°42'01.8"E`) coordinate parsing to `parseRawCoordinates` alongside decimal pairs, Google Maps `@lat,lon`, and OSM `#map=z/lat/lon`.
  - `frontend/src/store/useDroneLabStore.ts`: Added full Real-World state (`geoCapabilities`, `realWorldScene`, `realWorldTerrain`, `recentRealWorldScenes`, `realWorldRenderMode`, `realWorldQuality`, `timeOfDayHours`, `showCollisionOverlay`, `showRoadLabels`, `navToolActive`, `navSnapToRoads`, `navWaypointAglM`, `plannedRoadRoute`, `googleAttributions`, `pickerInitialQuery`, `realWorldBuildJob`) and actions (`loadGeoCapabilities`, `loadRecentRealWorldScenes`, `loadRealWorldScene`, `clearRealWorldScene`, `buildRealWorldFromBbox` with SSE + polling fallback, `cancelRealWorldBuildJob`, `addWaypoint`, `moveWaypoint`, `removeWaypoint`, `clearWaypoints`, `planRoadRoute` via `routing.ts` A*, and `?rwfixture=1` auto-boot hydration).
  - `frontend/src/App.tsx`: Wired `GlobeMapPicker` to take over the **full center workspace column** when `mapPickerOpen` is true (cleanly unmounting `Viewport3D` while picking).
  - `frontend/src/components/Viewport3D/GlobeMapPicker.tsx`: Rebuilt from scratch with:
    - 48px top header with debounced autocomplete search (`/api/geo/search`), Up/Down/Enter/Esc keyboard navigation, `localStorage` recent searches, and raw coordinate support.
    - Collapsible left sidebar with all 66 curated places (`featuredPlaces.ts`), filter chips (`All`, `Asia`, `Europe`, `Americas`, `Nature`, `Landmarks`), and `Recent Cached Scenes` 1-click reload.
    - Seamless `3D Globe` (`globe.gl` with local `/textures/earth-blue-marble.jpg`, `/textures/earth-topology.png`, `/textures/night-sky.png`, hover tooltips, click-anywhere pin drop + `/api/geo/reverse` geocoding + `Select Area Here`) <-> `Satellite Map` (`maplibre-gl` + `terra-draw` draggable/resizable rectangle + `250m`/`500m`/`1km`/`2km`/`4km` preset size buttons + toggleable OSM street labels + scale bar + cursor lat/lon + live `width × height m`, area `km²`, and max-area guard).
    - Live SSE build progress overlay across all 8 stages with honest error state + `Retry` button and clean `globe._destructor()` / `draw.stop()` / `map.remove()` disposal.
  - `frontend/src/components/Viewport3D/SceneEngine.ts`: Integrated `RealWorldRenderer` (Reconstructed + Google Photorealistic 3D Tiles), dynamic camera near/far planes up to 5 km+ scenes, `freefly` camera mode (WASD + Space/Shift/Q/E + mouse look), click-to-place navigation waypoint raycasting (`navToolActive`), A* planned road route polyline overlay, and full GPU resource disposal while preserving robot mesh, LiDAR rays, dynamic incidents, waypoints, trajectory trail, and legacy synthetic arenas.
  - `frontend/src/components/Viewport3D/Viewport3D.tsx`: Connected all real-world, navigation, and Google attribution store slices to `SceneEngine`.
  - `frontend/src/components/Viewport3D/HudOverlay.tsx`: Kept clean 3-row non-overlapping top toolbar; added `Free-Fly` camera mode, Row 3 real-world bar (`Reconstructed | Photorealistic` with exact disabled tooltip when `!google_photorealistic_3d`, `Collision` toggle, `Roads` labels toggle, `Time of Day` slider, `Quality` selector, `Navigation` popover drawer with click-to-add, AGL slider, A* route planner, address-to-waypoint search, waypoint list w/ lat/lon & total distance), and bottom-right data attribution bar (including Google copyright in Photorealistic mode).
  - `frontend/src/components/LeftPanel/EnvironmentPanel.tsx`: Made **Real-World 3D Environment** the primary top workflow (inline quick place search -> picker, `Open 3D Globe & Map Picker` button, active scene stats card, Recent Cached Scenes, render mode / time-of-day / quality / attribution controls); moved legacy synthetic presets into a collapsed `<details>` (`Synthetic Test Arenas (Legacy)`).
  - `frontend/src/hooks/useKeyboardControl.ts`: Fixed manual override state sync and yielded WASD/flight keys to Free-Fly camera and GlobeMapPicker.

## 2. Dead Controls & Broken Wiring Audited and Fixed
1. **`useDroneLabStore.ts` — Duplicate Incident Trigger**: `triggerIncidentLive()` previously sent BOTH a WebSocket `trigger_incident` AND a REST `POST /api/environments/incidents/trigger` when WebSocket was connected, spawning duplicate incidents. Fixed to fall back to REST only when WS is not open.
2. **`useKeyboardControl.ts` + `TopBar.tsx` — Manual Override Desync**: `TopBar` toggled `store.manualControlState.sticky`, while `useKeyboardControl` kept private `stickyRef`/`hoverHoldRef` refs that overwrote the store on the next tick/keypress. Unified both to read/write `useDroneLabStore` as single source of truth.
3. **`useKeyboardControl.ts` — Free-Fly & Picker Hotkey Hijack**: Flight keys (`WASD`, `Space`, `Shift`, `Q/E`, arrows) previously triggered manual drone override even in `freefly` camera mode or while `GlobeMapPicker` was open. Now yields to Free-Fly when `cameraMode === 'freefly' && !sticky && !hoverHold` and ignores hotkeys while `mapPickerOpen` is true.
4. **`useDroneLabStore.ts` — Stage Tab Blocked by Open Picker**: Clicking a TopBar stage tab (`Device`/`World`/`Train`/`Dataset`) while `mapPickerOpen` was true left the picker open over the center column. `setActiveStage` now automatically sets `mapPickerOpen: false`.
5. **`EnvironmentPanel.tsx` — Dead Environment Source Dropdown**: Changing `Environment Source` previously mutated local state without saving or changing the world. Replaced with the Real-World primary workflow, 3D mesh import, and collapsed legacy presets, all persisting cleanly to backend.
6. **`EnvironmentPanel.tsx` — Missing Physics Controls & Unsaved State**: Added missing `water_current_mps` (X/Y) and `physics_hz` controls, plus `physicsDirty` tracking so unsaved physics edits are clearly highlighted until applied via `PUT /api/environments/active`.
7. **`EnvironmentPanel.tsx` — Unpersisted Incident Edits**: Toggling an incident's `enabled` switch or changing `trigger_mode` / `trigger_value` previously only updated local state without syncing to `PhysicsEngine`. Now commits `enabled` and `trigger_mode` immediately and commits `trigger_value` on blur.
8. **`EnvironmentPanel.tsx` — Stale Real-World Overlay After 3D Upload / Preset Switch**: Uploading a custom 3D mesh or switching to a legacy preset now calls `clearRealWorldScene()` so `RealWorldRenderer` does not mask the newly loaded world.

## 3. Verification Results
- **TypeScript & Production Build**:
  - Command: `cd /Users/lucasfang/Desktop/DroneLab/frontend && npx tsc --noEmit && npm run build`
  - Result: **0 errors** (`✓ 824 modules transformed`, `✓ built in 3.88s`).
- **Pure-TS Self-Checks** (bundled via `esbuild` and executed in `node`):
  - `solar.ts`: 2024-06-21 12:00 UTC at `(0°N, 0°E)` -> `elevationDeg = 66.565°`, `azimuthDeg = 1.11°` (PASS, within 66–67°).
  - `geo.ts`: WGS84 <-> ENU round-trip error at 3 km = `7.476e-10 m` (< 0.01 m); 1 km bbox = `1000.00m × 1000.00m`; raw coordinate parsing (decimal, DMS, `@lat,lon`, `#map=z/lat/lon`) = PASS.
  - `routing.ts`: `buildRoadGraph` (28 nodes) + `findRoadRouteAStar` on `demoScene` roads -> `snapped = true`, `points = 5`, `distM = 300.0m` via `Observatory Way, Central Avenue, Scramble Boulevard` (PASS).
  - `buildingBuilder.ts` / `demoScene.ts`: 13 meshes, 1,356 vertices, `nanCount = 0` across courtyard holes, setback `building:part` tower, and all roof shapes (PASS).

DONE
