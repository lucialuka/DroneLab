# DroneLab

DroneLab is a robotics and drone RL simulation studio: 6-DoF physics, CAD and URDF import, real-world terrain, online PyTorch training, and Lucia, an agent that edits the robot, the 3D world, and the control settings.

## Download Desktop App (macOS)

DroneLab ships as a native macOS app for **Apple Silicon (`arm64`)** and **Mac Intel (`x64`)** (macOS 12+). Download it, drag it to Applications, and open it. The app starts its own engine. You do not start a server or type a command.

| Mac | Latest download |
| --- | --- |
| Apple Silicon (M1/M2/M3/M4, `arm64`) | [**DroneLab-macOS-arm64.dmg**](https://github.com/lucialuka/DroneLab/releases/latest/download/DroneLab-macOS-arm64.dmg) |
| Mac Intel (`x64`) | [**DroneLab-macOS-x64.dmg**](https://github.com/lucialuka/DroneLab/releases/latest/download/DroneLab-macOS-x64.dmg) |

Checksums and release notes: [GitHub Releases](https://github.com/lucialuka/DroneLab/releases).

- Dark is the default. Light mode uses a beige background.
- Lucia is free without a key. Requests go through the DroneLab relay, and the owner's API keys stay on the server. You can also bring your own key.
- First launch of an unsigned build: right-click the app and choose **Open**, or run `xattr -dr com.apple.quarantine /Applications/DroneLab.app`.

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

- **`desktop/`** (Electron + TypeScript, macOS `.dmg` for arm64 + x64): self-contained app that starts and stops its bundled engine. See [`docs/DESKTOP.md`](docs/DESKTOP.md).
- **`backend/`** (FastAPI + Python 3.10 + PyTorch MPS/CUDA/CPU)
  - `physics/`: 6-DoF RK4 engine, full 3x3 inertia tensor, automatic wrench allocation matrix mixer, BLDC motor lag, ground effect, vortex ring damping, ISA air density, Dryden wind turbulence, fixed-wing polars, water buoyancy, heightfield terrain friction, 3D LiDAR raycaster, and 7 physical incident types.
  - `catalog/`: 25 open-source/real-world robots across multirotors, VTOL, fixed-wing, UGV rovers, quadrupeds, humanoids, and underwater AUVs; CAD/mesh/URDF/SDF/MJCF/STEP/USD/AirSim/PX4 importer; URDF exporter; PDF/TXT manual extractor.
  - `gis/`: 6 curated presets + live AWS Terrarium PNG elevation decoder + Overpass OSM building/tree/water fetcher with caching and deterministic offline fallback.
  - `ai/`: Lucia, a tool-using agent. Without a user key she uses Nemotron Ultra, Muse Ember 1.1, and DeepSeek through the owner's relay. BYOK and OAuth sign-in stay available.
  - `rl/`: Online PPO / SAC / TD3 / BC+DAgger trainer, human-override BC loss, live dataset pipeline (JSONL/CSV/Parquet/NPZ/LeRobot ZIP), Hugging Face Hub downloader, ONNX/TorchScript edge export, and Paramiko SSH remote runner.
- **`frontend/`** (Vite + React 19 + TypeScript + Three.js + Tailwind CSS v4 + Liquid Glass UI)
  - 3-column studio (`Device`, `World`, `Train`, `Dataset`) with a dark theme and a beige light theme, a 3D viewport, a globe and map picker, the Lucia panel, and live keyboard override (`WASD`, `Space/Shift`, `Q/E`, `H`, `M`, `R`, `B`).

## Testing

```bash
backend/.venv/bin/pytest -v backend/tests/
cd frontend && npx tsc --noEmit && npm run build
```

## Coordinate Convention

Backend physics uses ENU right-handed coordinates (`+X` East/Forward, `+Y` North/Left, `+Z` Up, scalar-first quaternion `[w, x, y, z]`). The Three.js viewport maps physics `[x, y, z]` to Three.js `[x, z, -y]`.
