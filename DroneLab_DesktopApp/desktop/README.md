# DroneLab Desktop for macOS (v1.2.1)

Native macOS desktop wrapper (`.dmg`) for **Apple Silicon (`arm64`)** and **Mac Intel (`x64`)** hosting the local web panel of [`github.com/lucialuka/DroneLab`](https://github.com/lucialuka/DroneLab).

## Architecture

- **Thin, Scalable Local-Port Shell**: Loads `http://127.0.0.1:5173` (DroneLab Studio UI) and monitors `http://127.0.0.1:8420/api/health` (FastAPI physics & RL engine).
- **Zero-Rebuild Repo Updates**: Pulls new `lucialuka/DroneLab` commits directly from the Launcher (`Pull GitHub Updates`) so future robotics models, shaders, and RL updates appear immediately without rebuilding the `.dmg`.
- **Automatic Shell Releases**: Configured with `electron-updater` against GitHub Releases (`lucialuka/DroneLab`) with `stable` and `beta` channels and forward-compatible `schemaVersion` config migrations.

```mermaid
flowchart LR
  Shell[Electron shell] --> Studio[Local Studio UI]
  Engine[Local physics engine] --> Studio
  Release[GitHub Releases] --> Shell
```

## Build `.dmg` Locally on macOS

```bash
npm install
chmod +x scripts/build-dmg.sh
./scripts/build-dmg.sh          # builds BOTH arm64 (Apple Silicon) and x64 (Intel) .dmg
./scripts/build-dmg.sh arm64    # Apple Silicon only
./scripts/build-dmg.sh x64      # Mac Intel only
./scripts/build-dmg.sh universal
```

Output installers are written to `release/`:
- `DroneLab-1.2.1-arm64.dmg` (Apple Silicon M1/M2/M3/M4)
- `DroneLab-1.2.1-x64.dmg` (Mac Intel)
- `DroneLab-1.2.1-arm64-mac.zip` & `DroneLab-1.2.1-x64-mac.zip` (used by `electron-updater`)
