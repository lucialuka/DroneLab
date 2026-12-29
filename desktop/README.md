# DroneLab Desktop (`v1.4.1` — Developer Docs)

Native macOS desktop shell for **Apple Silicon (`arm64`)** and **Mac Intel (`x64`)** using unified **Anthropic series typography** (`Anthropic Serif`, `Anthropic Sans`, `Anthropic Mono`) matching the local DroneLab server studio.

[Download the v1.4.1 community DMG](https://github.com/lucialuka/DroneLab/releases/download/v1.4.1/DroneLab-macOS-universal.dmg). This build is ad-hoc signed and has not been notarized by Apple. See the [desktop guide](../docs/DESKTOP.md) and [v1.4.1 release notes](../docs/releases/v1.4.1.md).

```bash
npm install
npm run typecheck && npm test
npm run dev                      # build + launch Electron
./scripts/build-dmg.sh arm64     # or x64 | universal | all  → release/
bash scripts/release.sh patch    # bump version, local commit + desktop-v tag (never pushes)
```

Layout: `src/main` (main process; `services/`, `ipc/`), `src/shared` (IPC channels + types), `src/preload`, `src/renderer` (Anthropic-styled control panel + launcher), `test/` (zero-dependency `node:test`).
