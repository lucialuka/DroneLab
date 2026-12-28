# DroneLab Desktop (`v1.3.0` — Developer Docs)

Native macOS desktop shell for **Apple Silicon (`arm64`)** and **Mac Intel (`x64`)** using unified **Anthropic series typography** (`Anthropic Serif`, `Anthropic Sans`, `Anthropic Mono`) matching the local DroneLab server studio.

Latest published downloads for [Apple Silicon (`arm64`)](https://github.com/lucialuka/DroneLab/releases/latest/download/DroneLab-macOS-arm64.dmg), [Mac Intel (`x64`)](https://github.com/lucialuka/DroneLab/releases/latest/download/DroneLab-macOS-x64.dmg), and [universal](https://github.com/lucialuka/DroneLab/releases/latest/download/DroneLab-macOS-universal.dmg). See the [desktop guide](../docs/DESKTOP.md) and [v1.3.0 release notes](../docs/releases/v1.3.0.md).

```bash
npm install
npm run typecheck && npm test
npm run dev                      # build + launch Electron
./scripts/build-dmg.sh arm64     # or x64 | universal | all  → release/
bash scripts/release.sh patch    # bump version, local commit + desktop-v tag (never pushes)
```

```mermaid
flowchart LR
  Source[Desktop and Studio source] --> Engine[Bundle the Python engine and UI]
  Engine --> Package[Package DMG and ZIP]
  Package --> Launch[Launch DroneLab]
```

Layout: `src/main` (main process; `services/`, `ipc/`), `src/shared` (IPC channels + types), `src/preload`, `src/renderer` (Anthropic-styled control panel + launcher), `test/` (zero-dependency `node:test`).
