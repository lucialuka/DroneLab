# DroneLab Desktop (macOS — v1.0.1)

Native Electron app (`v1.0.1`, release tag `desktop-v1.0.1`) for both **Apple Silicon (`arm64`)** and **Mac Intel (`x64`)**, macOS 12+. It is a thin shell: the studio itself is always served by the DroneLab server (`frontend/` on `:5173`, `backend/` on `:8420`), so the local serving stack (`start.sh`) keeps working exactly as before.

**Download (`v1.0.1`)**
- Apple Silicon (`arm64`): <https://github.com/lucialuka/DroneLab/releases/latest/download/DroneLab-macOS-arm64.dmg>
- Mac Intel (`x64`): <https://github.com/lucialuka/DroneLab/releases/latest/download/DroneLab-macOS-x64.dmg>
- All releases + `SHA256SUMS.txt`: <https://github.com/lucialuka/DroneLab/releases>

## Install

1. Open the `.dmg`, drag **DroneLab** into *Applications*.
2. Unsigned builds: first time, right-click → **Open**, or `xattr -dr com.apple.quarantine /Applications/DroneLab.app`.

## Modes (profiles)

| Profile | What it does |
| --- | --- |
| **Local Running Service** (`local-default`) | Attach to a server you started yourself (`./start.sh`). The app never stops processes it did not start. |
| **Managed Local Workspace** (`local-managed`) | The app starts/stops backend + frontend from a local repo. First run offers a setup wizard that clones the repo into the app's user-data folder, creates `backend/.venv`, and installs pip + npm dependencies (needs `git`, `python3 ≥ 3.10`, `node`/`npm`). |
| **DroneLab Cloud** (`cloud-hosted`) | Opens the hosted studio; no local dependencies. |

Layout & Typography: pure black (`#000000`) with warm ivory (`#F5F4F0`) neutrals, unified **Anthropic series typography** (`Anthropic Serif` for headings/wordmark, `Anthropic Sans` for UI text & controls, `Anthropic Mono` for telemetry/logs — matching the local server studio), and a minimal 42 px unified macOS top toolbar (wordmark, centered `Studio / Launcher / Setup / Settings` segmented control, live UI/API status dots, profile switcher, reload & logs — no left sidebar). In Studio mode the embedded `WebContentsView` fills 100% of the window width below the toolbar. The main process polls UI and `/api/health` every ~2 s, auto-loads the studio when it comes up, falls back to the launcher when it goes down, and recovers on restart without interrupting Setup or Settings. Menu: `Cmd+1` studio, `Cmd+2` launcher, `Cmd+3` setup wizard, `Cmd+Shift+T` toggle compact toolbar, `Cmd+Shift+S` start stack, `Cmd+,` settings.

## Updates (two layers)

1. **Content (no new .dmg)** – *Pull GitHub Updates* runs `git pull --ff-only`, refreshes pip/npm dependencies only if `requirements.txt` / `package-lock.json` hashes changed, and refuses on a dirty tree.
2. **Shell (new .dmg)** – `electron-updater` against GitHub Releases, `stable` / `beta` channels. Automatic install on macOS requires a Developer ID–signed + notarized build; otherwise the app shows "new version available" and opens the Release page.

### Compatibility contract
`desktop/src/main/compat.ts` reads an optional `desktop-compat.json` in the workspace root (sample: `desktop/desktop-compat.example.json`) and `/api/health`:
```json
{ "minShellVersion": "1.0.0", "recommendedShellVersion": "1.0.1", "apiHealthPath": "/api/health", "uiPort": 5173, "apiPort": 8420 }
```
If the shell is older than `minShellVersion` the panel asks the user to upgrade. Missing file ⇒ defaults. Add the file to the repo root only when upstream needs to force a shell upgrade.

## Releasing

```bash
bash desktop/scripts/release.sh patch      # or minor | major | x.y.z[-beta.1]
git push --follow-tags                     # triggers .github/workflows/release-desktop.yml
```
`release.sh` requires a clean tree, runs typecheck + tests, bumps `desktop/package.json` (single source of the version), and creates a local commit + `desktop-v<version>` tag (it never pushes). CI builds arm64 + x64 on one `macos-14` runner (one merged `latest-mac.yml`), and publishes `.dmg`, `.zip`, `.blockmap`, `latest-mac.yml`, `SHA256SUMS.txt` and the stable aliases `DroneLab-macOS-arm64.dmg` / `DroneLab-macOS-x64.dmg` that the README links to. Versions with a suffix (`-beta.1`) are marked pre-release and are the beta channel.

Local build: `cd desktop && ./scripts/build-dmg.sh [arm64|x64|universal|all]` → `desktop/release/`.

### Signing & notarization (optional)
Set repository secrets `MAC_CERTS` (base64 `.p12`), `MAC_CERTS_PASSWORD`, `APPLE_ID`, `APPLE_APP_SPECIFIC_PASSWORD`, `APPLE_TEAM_ID`. Without them CI produces unsigned builds.

## Architecture

```mermaid
flowchart LR
  Main[main.ts] --> IPC[ipc/register-all.ts]
  IPC --> PM[services/process-manager]
  IPC --> WS[services/workspace-setup]
  IPC --> UP[services/updater]
  Main --> CFG[config-store: ordered migrations]
  Main --> CMP[compat.ts]
  Main --> View[WebContentsView: studio]
  Main --> Shell[renderer/shell.*: control panel]
  Shell -- preload bridge --> IPC
  PM --> Local[(backend :8420, frontend :5173)]
```

**Adding a feature**: add a channel to `src/shared/ipc-channels.ts`, types to `src/shared/types.ts`, a service in `src/main/services/`, register its handlers in `src/main/ipc/register-all.ts`, expose it in `src/preload/preload.ts`.
**Adding a config field**: bump `schemaVersion` and add one function to the ordered `migrations` table in `config-store.ts`; add a test in `desktop/test/`.

## Troubleshooting
- *Port 5173/8420 in use*: stop the other process or use another profile/port.
- *"command not found" in managed mode*: Finder-launched apps get a minimal `PATH`; the app adds Homebrew, nvm, volta, pyenv paths — make sure `node`, `python3`, `git` are installed.
- *Gatekeeper blocks launch*: see Install above.
- Logs: *Help → Open Logs Folder*.
