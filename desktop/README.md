# DroneLab Desktop (`v1.0.1` — Developer Docs)

Native macOS desktop shell for **Apple Silicon (`arm64`)** and **Mac Intel (`x64`)** using unified **Anthropic series typography** (`Anthropic Serif`, `Anthropic Sans`, `Anthropic Mono`) matching the local DroneLab server studio.

Download for users (`v1.0.1` / `desktop-v1.0.1`): [Apple Silicon (`arm64`)](https://github.com/lucialuka/DroneLab/releases/latest/download/DroneLab-macOS-arm64.dmg) · [Mac Intel (`x64`)](https://github.com/lucialuka/DroneLab/releases/latest/download/DroneLab-macOS-x64.dmg) · [all releases](https://github.com/lucialuka/DroneLab/releases). Full guide: [`../docs/DESKTOP.md`](../docs/DESKTOP.md).

```bash
npm install
npm run typecheck && npm test
npm run dev                      # build + launch Electron
./scripts/build-dmg.sh arm64     # or x64 | universal | all  → release/
bash scripts/release.sh patch    # bump version, local commit + desktop-v tag (never pushes)
```

Layout: `src/main` (main process; `services/`, `ipc/`), `src/shared` (IPC channels + types), `src/preload`, `src/renderer` (Anthropic-styled control panel + launcher), `test/` (zero-dependency `node:test`).
