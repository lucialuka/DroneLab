# DroneLab

DroneLab (`v1.0.1`) is a full-stack robotics and drone RL simulation studio featuring a 6-DoF RK4 multi-domain physics engine, 25+ real-world robot models, CAD/URDF/SDF/MJCF/manual import, AWS Terrarium + OpenStreetMap 3D terrain loading, dynamic physical incidents, online PyTorch RL training with live human-in-the-loop keyboard override (BC/DAgger), remote SSH training, and a collaborative AI triad copilot wrapped in a pure black Liquid Glass workbench with unified Anthropic series typography (`Anthropic Serif`, `Anthropic Sans`, `Anthropic Mono`).

## Download Desktop App (macOS — v1.0.1)

DroneLab ships as a native macOS desktop app (`v1.0.1`) for both **Apple Silicon (`arm64`)** and **Mac Intel (`x64`)** (macOS 12+). Download, drag to *Applications*, open — it has its own window, native menu, Anthropic series typography matching the local server studio, and stays in sync with the local DroneLab server.

| Mac | Latest Download (`v1.0.1`) |
| --- | --- |
| Apple Silicon (M1/M2/M3/M4, `arm64`) | [**DroneLab-macOS-arm64.dmg**](https://github.com/lucialuka/DroneLab/releases/latest/download/DroneLab-macOS-arm64.dmg) |
| Mac Intel (`x64`) | [**DroneLab-macOS-x64.dmg**](https://github.com/lucialuka/DroneLab/releases/latest/download/DroneLab-macOS-x64.dmg) |

All versions (`desktop-v1.0.1`), checksums (`SHA256SUMS.txt`), and release notes: [GitHub Releases](https://github.com/lucialuka/DroneLab/releases).

- **Attach, managed or cloud**: attach to a server you already started with `./start.sh`, let the app set up and run its own local workspace, or open the hosted studio.
- **Live status**: the unified top bar and launcher show UI/API health, latency and logs, and auto-load the studio as soon as the server is up.
- **Easy updates**: the studio content updates with a `git pull` from the app (no new `.dmg`); the app shell itself updates via GitHub Releases (`desktop-v1.0.1`).
- First launch of an unsigned build: right-click the app → **Open**, or run `xattr -dr com.apple.quarantine /Applications/DroneLab.app`.

Details: [`docs/DESKTOP.md`](docs/DESKTOP.md). Source: [`desktop/`](desktop/).

## Quick Start

```bash
cp .env.example .env   # add NVIDIA_API_KEY and/or OPENROUTER_API_KEY (optional)
chmod +x start.sh
./start.sh
```

- **Studio UI**: http://127.0.0.1:5173
- **Backend API**: http://127.0.0.1:8420/api/health
- **WebSocket Telemetry**: `ws://127.0.0.1:8420/ws/sim`

## Architecture

- **`desktop/`** (Electron + TypeScript, macOS `.dmg` for arm64 + x64): native shell with its own control panel that attaches to / manages the local server above. See [`docs/DESKTOP.md`](docs/DESKTOP.md).
- **`backend/`** (FastAPI + Python 3.10 + PyTorch MPS/CUDA/CPU)
  - `physics/`: 6-DoF RK4 engine, full 3x3 inertia tensor, automatic wrench allocation matrix mixer, BLDC motor lag, ground effect, vortex ring damping, ISA air density, Dryden wind turbulence, fixed-wing polars, water buoyancy, heightfield terrain friction, 3D LiDAR raycaster, and 7 physical incident types.
  - `catalog/`: 25 open-source/real-world robots across multirotors, VTOL, fixed-wing, UGV rovers, quadrupeds, humanoids, and underwater AUVs; CAD/mesh/URDF/SDF/MJCF/STEP/USD/AirSim/PX4 importer; URDF exporter; PDF/TXT manual extractor.
  - `gis/`: 6 curated presets + live AWS Terrarium PNG elevation decoder + Overpass OSM building/tree/water fetcher with caching and deterministic offline fallback.
  - `ai/`: Free collaborative triad (Nemotron Ultra + Meta Muse Ember 1.1 + DeepSeek-V4.1-Flash), BYOK providers, and OAuth 2.0 PKCE loopback sign-in (OpenAI Codex / Google Gemini).
  - `rl/`: Online PPO / SAC / TD3 / BC+DAgger trainer, human-override BC loss, live dataset pipeline (JSONL/CSV/Parquet/NPZ/LeRobot ZIP), Hugging Face Hub downloader, ONNX/TorchScript edge export, and Paramiko SSH remote runner.
- **`frontend/`** (Vite + React 19 + TypeScript + Three.js + Tailwind CSS v4 + Liquid Glass UI)
  - 3-column black studio (`Device`, `World`, `Train`, `Dataset`), single-renderer 3D viewport with FPV scissor PiP, custom GLSL shaders, interactive 3D Globe & 2D bounding-box map picker, Cline-style AI Copilot panel, and live keyboard override (`WASD`, `Space/Shift`, `Q/E`, `H`, `M`, `R`, `B`).

## Testing

```bash
backend/.venv/bin/pytest -v backend/tests/
cd frontend && npx tsc --noEmit && npm run build
```

## Coordinate Convention

Backend physics uses ENU right-handed coordinates (`+X` East/Forward, `+Y` North/Left, `+Z` Up, scalar-first quaternion `[w, x, y, z]`). The Three.js viewport maps physics `[x, y, z]` to Three.js `[x, z, -y]`.
