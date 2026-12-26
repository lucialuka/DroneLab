<!-- readme-skill:begin hero -->
# DroneLab architecture

This page holds the engine, studio, and runtime map that used to sit in the root README. For a first flight, start with [`../README.md`](../README.md) or [`../README.zh.md`](../README.zh.md).
<!-- readme-skill:end hero -->

<!-- readme-skill:begin runtime -->
## Runtime pieces

- **`desktop/`** — Electron + TypeScript macOS app. The packaged app starts and stops its bundled engine. See [`DESKTOP.md`](DESKTOP.md). Current desktop package version: `1.2.1`. Minimum macOS version in the packager config: `12.0.0`.
- **`backend/`** — FastAPI service. Local `./start.sh` binds it to `127.0.0.1:8420`. The desktop app uses `backend.desktop_server` on loopback, preferring port `47821`.
- **`frontend/`** — Vite + React 19 + TypeScript + Three.js studio. Local `./start.sh` serves it at `127.0.0.1:5173` and proxies `/api` and `/ws` to port `8420`.
- **Hosted studio** — `https://dronelab-web.lucaf.me` serves the UI and API from the same origin. See [`DEPLOYMENT.md`](DEPLOYMENT.md).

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
```
<!-- readme-skill:end runtime -->

<!-- readme-skill:begin studio -->
## Studio layout

`frontend/src/App.tsx` builds a three-column studio:

- Top bar stages: `Device`, `World`, `Train`, `Dataset`
- Center: 3D viewport, globe/map picker, or dataset explorer
- Right: Lucia panel

Default robot: `holybro_x500_v2`. Default environment: `alpine_canyon`. Dark theme is the default; light theme uses a beige background.

Keyboard flight lives in `frontend/src/hooks/useKeyboardControl.ts`: `WASD` or arrows, `Q`/`E`, `Space`/`Shift`, plus `M`, `H`, `R`, and `B`.
<!-- readme-skill:end studio -->

<!-- readme-skill:begin backend -->
## Backend map

| Area | Role |
| --- | --- |
| `backend/physics/` | 6-DoF RK4 engine, mixer, sensors, incidents, ground effect, vortex-ring damping, ISA air density, Dryden wind, buoyancy |
| `backend/catalog/` | 25 catalog robots, CAD/robotics importer, URDF export, PDF/TXT manual extract |
| `backend/gis/` | Six curated presets plus real-world terrain, imagery, and OSM features |
| `backend/rl/` | PPO / SAC / TD3 / BC+DAgger, dataset export, SSH runner |
| `backend/ai/` | Lucia tools, provider routing, optional hosted relay |

Health check: `GET /api/health`. Local telemetry socket: `ws://127.0.0.1:8420/ws/sim`.
<!-- readme-skill:end backend -->

<!-- readme-skill:begin catalog -->
## Catalog and import

`backend/catalog/robot_catalog.py` builds 25 robots across air, ground, legged, and marine categories. The importer in `backend/catalog/cad_importer.py` accepts `.urdf`, `.xacro`, `.sdf`, `.xml` (MJCF), mesh formats, `.step` / `.stp` / `.igs` / `.iges`, `.usd` / `.usda`, `.json`, and `.param`.
<!-- readme-skill:end catalog -->

<!-- readme-skill:begin worlds -->
## Worlds

`backend/gis/presets.py` ships six presets:

1. Alpine Canyon and River
2. Urban Skyscraper Corridor
3. Dense Pine Forest and Wind
4. Industrial Warehouse Course
5. Coastal Harbor (Water + Wind)
6. Mojave Desert Test Range

Real-world builds follow [`REALWORLD_CONTRACT.md`](REALWORLD_CONTRACT.md). The browser never receives `GOOGLE_MAPS_API_KEY`; photorealistic 3D tiles go through the backend proxy when that key is present.
<!-- readme-skill:end worlds -->

<!-- readme-skill:begin training -->
## Training and datasets

`backend/rl/trainer.py` implements PPO, SAC, TD3, and BC / DAgger, including a human-override BC term. Dataset export formats in `backend/rl/dataset.py`: JSONL, CSV, Parquet, NPZ, and LeRobot ZIP. Workspace files default to `~/DroneLab_Workspace`.
<!-- readme-skill:end training -->

<!-- readme-skill:begin lucia -->
## Lucia

Lucia is a tool-using agent. Modes in `frontend/src/lib/lucia.ts`: Plan, Auto, Without permission. Connection kinds in `backend/ai/lucia/llm.py`: triad keys, BYOK, OAuth, hosted relay, or offline direct commands. Relay default host: `https://dronelab-web.lucaf.me`.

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
