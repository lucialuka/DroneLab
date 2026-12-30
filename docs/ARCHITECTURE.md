<!-- readme-skill:begin hero -->
# DroneLab architecture

This page holds the engine, studio, and runtime map that used to sit in the root README. For a first flight, start with [`../README.md`](../README.md) or [`../README.zh.md`](../README.zh.md).
<!-- readme-skill:end hero -->

<!-- readme-skill:begin runtime -->
## Runtime pieces

- **`desktop/`** — Electron + TypeScript macOS app. The packaged app starts and stops its bundled engine. See [`DESKTOP.md`](DESKTOP.md). The desktop package source is at `1.4.3`. Minimum macOS version in the packager config: `12.0.0`.
- **`backend/`** — FastAPI service. Local `./start.sh` binds it to `127.0.0.1:8420`. The desktop app uses `backend.desktop_server` on loopback, preferring port `47821`.
- **`frontend/`** — Vite + React 19 + TypeScript + Three.js studio. Local `./start.sh` serves it at `127.0.0.1:5173` and proxies `/api` and `/ws` to port `8420`.
- **Project Page (`lucialuka/dronelab.lucaf.me`)** — Standalone project showcase site deployed from its own repository to GitHub Pages at `https://dronelab.lucaf.me/` (with Mac auto-download at `/download/`).
- **Hosted Web Studio** — `https://dronelab-web.lucaf.me/` serves the `frontend/` UI and `backend/` API from the same origin on Railway. See [`DEPLOYMENT.md`](DEPLOYMENT.md).
- **`backend/onboard/`** — Standalone Python waypoint supervisor. It consumes fresh local ENU telemetry and observed free space from a companion adapter. Optional local-model advice selects among checked routes. [Onboard integration](ONBOARD.md)

```mermaid
flowchart LR
    UI[Studio UI] --> API[FastAPI backend]
    API --> PHY[Physics engine]
    API --> CAT[Robot catalog]
    API --> GIS[World and GIS]
    API --> RL[RL trainer]
    API --> LUCIA[Lucia agent]
    UI --> WS[WebSocket /ws/sim]
    WS --> API
    Adapter[Companion adapter] --> NAV[Onboard supervisor]
    NAV --> FC[Flight controller waypoint interface]
```
<!-- readme-skill:end runtime -->

<!-- readme-skill:begin studio -->
## Studio layout

`frontend/src/App.tsx` builds a three-column studio:

- Top bar stages: `Device`, `World`, `Model`, `Dataset`
- Center: 3D viewport, globe/map picker, or dataset explorer
- Right: Lucia panel

The default robot is `holybro_x500_v2` and the default environment is `alpine_canyon`.

The workspace, viewport, and globe use a pure black canvas (`#000000`) in the default dark theme and a light beige canvas (`#f3eee3`) in light mode. The theme control applies immediately to the 3D backdrop. Solar lighting, weather, and fog still shade the scene geometry. The [desktop guide](DESKTOP.md#appearance-and-menu-bar) describes the macOS menu bar icon.

Keyboard flight lives in `frontend/src/hooks/useKeyboardControl.ts`: `WASD` or arrows, `Q`/`E`, `Space`/`Shift`, plus `M`, `H`, `R`, and `B`.
<!-- readme-skill:end studio -->

<!-- readme-skill:begin backend -->
## Backend map

| Area | Role |
| --- | --- |
| `backend/physics/` | 6-DoF RK4 with stage-timed rotor speeds, timestamped observation delivery, swept obstacle contact, mixer, sensors, and per-rotor ground effect |
| `backend/catalog/` | Robot catalog and Warehouse, CAD/robotics importer, URDF export, PDF/TXT manual extraction |
| `backend/gis/` | Eight curated presets (including bathymetry/marine worlds) plus real-world terrain, imagery, and OSM features |
| `backend/rl/` | PPO / SAC / TD3 / BC+DAgger, dataset export, SSH runner |
| `backend/ai/` | Lucia tools, provider routing, optional hosted relay |

Health check: `GET /api/health`. Local telemetry socket: `ws://127.0.0.1:8420/ws/sim`.
<!-- readme-skill:end backend -->

<!-- readme-skill:begin catalog -->
## Catalog and import

`backend/catalog/robot_catalog.py` defines robots across air, ground, legged, and marine categories. Catalog and Warehouse counts can change; use `GET /api/robots/catalog` for the current list. The importer in `backend/catalog/cad_importer.py` accepts `.urdf`, `.xacro`, `.sdf`, `.xml` (MJCF), mesh formats, `.step` / `.stp` / `.igs` / `.iges`, `.usd` / `.usda`, `.json`, and `.param`.
<!-- readme-skill:end catalog -->

<!-- readme-skill:begin worlds -->
## Worlds

`backend/gis/presets.py` retains eight fixtures for startup and programmatic benchmarks. The World panel focuses on geographic scenes, imported worlds, and course editing.

1. Alpine Canyon and River
2. Urban Skyscraper Corridor
3. Dense Pine Forest and Wind
4. Industrial Warehouse Course
5. Coastal Harbor (Water + Wind)
6. Mojave Desert Test Range
7. Deep Sea Submarine Canyon & Reef (Monterey Submarine Canyon, CA)
8. Smart City AV & Humanoid District (Metropolitan AV District, Tokyo)

Real-world builds follow [`REALWORLD_CONTRACT.md`](REALWORLD_CONTRACT.md). The backend repairs locally unsupported peaks and pits in elevation tiles before it resamples the terrain and drapes roads. The renderer, ground support, seabed contacts, and range rays sample the same saved terrain triangles. The backend resolves ordered mission points into a route and publishes it through the environment API and live frames. The backend proxies photorealistic 3D tiles when `GOOGLE_MAPS_API_KEY` is configured and keeps that key on the server.
<!-- readme-skill:end worlds -->

<!-- readme-skill:begin training -->
## Training and datasets

`backend/rl/trainer.py` implements PPO, SAC, TD3, and BC / DAgger, including a human-override BC term. Dataset export formats in `backend/rl/dataset.py`: JSONL, CSV, Parquet, NPZ, and LeRobot ZIP. Workspace files default to `~/DroneLab_Workspace`.
<!-- readme-skill:end training -->

<!-- readme-skill:begin lucia -->
## Lucia

Lucia is a tool-using agent. Modes in `frontend/src/lib/lucia.ts`: Plan, Auto, Without permission. Connection kinds in `backend/ai/lucia/llm.py` include LucaGate, provider keys (BYOK), local providers, and offline direct commands. The default free connection uses LucaGate; availability and provider configuration can change.

Local `.env.example` lists optional keys such as `NVIDIA_API_KEY` and `OPENROUTER_API_KEY`. Do not commit `.env`.
<!-- readme-skill:end lucia -->

<!-- readme-skill:begin coordinates -->
## Coordinates

Backend physics uses ENU right-handed coordinates (`+X` East/Forward, `+Y` North/Left, `+Z` Up, scalar-first quaternion `[w, x, y, z]`). The Three.js viewport maps physics `[x, y, z]` to Three.js `[x, z, -y]`.
<!-- readme-skill:end coordinates -->

<!-- readme-skill:begin local-start -->
## Local ports and process start

`start.sh` requires `backend/.venv/bin/python`, then starts:

```bash
backend/.venv/bin/python -m uvicorn backend.main:app --host 127.0.0.1 --port 8420
```

and, from `frontend/`:

```bash
npm run dev -- --host 127.0.0.1 --port 5173
```

The container image in `Dockerfile` uses Python 3.10 and serves UI + API on port `8420`. The desktop engine builder currently stages CPython `3.12.16`.
<!-- readme-skill:end local-start -->

<!-- readme-skill:begin tests -->
## Tests named in the previous README

```bash
backend/.venv/bin/pytest -v backend/tests/
cd frontend && npx tsc --noEmit && npm run build
```

Desktop typecheck and unit tests live in `desktop/package.json`. See [`../CONTRIBUTING.md`](../CONTRIBUTING.md).
<!-- readme-skill:end tests -->

## From a command to a recorded transition

1. The Studio sends configuration and control requests to FastAPI; `/ws/sim` carries live simulation messages and telemetry. The backend owns the active simulator state.
2. The control mixer converts an action into actuator commands. The physics engine advances the state in RK4 substeps, applying modeled forces, wind, battery, thermal behavior, sensors, and contacts as configured.
3. A training run can collect observations, actions, rewards, and episode outcomes. The dataset pipeline persists and exports transitions; training and evaluation results depend on both the selected reward and environment.
4. The UI displays telemetry and results. The MCP server offers an additional interface to a running backend or an embedded instance. See [MCP](MCP.md) and the [data article](blog/04-bringing-your-own-data-to-rl.md).

The fixed-step engine computes `substeps = max(2, round(control_dt × physics_hz))`, then uses `sub_dt = control_dt / substeps`. For example, a 30 Hz control step with 240 Hz physics uses eight substeps of approximately 4.17 ms each. The engine clamps the configured physics frequency to 60–480 Hz, and its other stepping mode uses a different substep calculation. See [`PhysicsEngine.step`](../backend/physics/engine.py). A smaller numerical step is not, on its own, evidence that a model matches hardware.

## Where data lives

By default, [`backend/config.py`](../backend/config.py) creates `~/DroneLab_Workspace`, with `models/`, `datasets/`, `runs/`, `assets/`, `cache/`, and `auth/` subdirectories. Set `DRONELAB_HOME` before starting the backend to choose a different location. The project-root `.env` and the workspace `.env` are loaded without overriding existing environment variables. Keep credentials out of source control and back up the workspace when preserving experiments.

## What the simulation result means

The engine is a numerical model with configurable assumptions. Visual detail, a high integration rate, or a successful simulated episode does not establish real-world accuracy. For a concrete example of the difference between measured-rotor replay, full-state prediction, and closed-loop controller evaluation, see [Sim-to-real validation](SIM2REAL.md).
