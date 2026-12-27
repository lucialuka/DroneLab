# DroneLab Desktop (macOS — v1.2.1)

Native Electron app for **Apple Silicon (`arm64`)** and **Mac Intel (`x64`)**, macOS 12+. Open the app and the studio is ready. The app starts its own local engine and stops it on quit. There is no separate server to launch and no command to type.

**Download**
- Apple Silicon (`arm64`): <https://github.com/lucialuka/DroneLab/releases/latest/download/DroneLab-macOS-arm64.dmg>
- Mac Intel (`x64`): <https://github.com/lucialuka/DroneLab/releases/latest/download/DroneLab-macOS-x64.dmg>
- All releases and `SHA256SUMS.txt`: <https://github.com/lucialuka/DroneLab/releases>

## Install

1. Open the `.dmg` and drag **DroneLab** into Applications.
2. Unsigned builds: the first time, right-click the app and choose **Open**, or run `xattr -dr com.apple.quarantine /Applications/DroneLab.app`.

## What the app does

- Starts a private Python engine on this Mac, bound to loopback, and loads the studio from it.
- Keeps the engine off the network. Each launch uses a fresh access token, and requests from other sites are rejected.
- Quits the engine when you quit the app. Closing the window on a Mac leaves the app running, as other Mac apps do.
- Checks GitHub Releases for a newer app about 15 seconds after launch.
- Remembers dark or light appearance. Dark is the default. Light uses a beige background.

Logs are in **Help → Open Logs Folder**.

## Lucia

Lucia is the agent in the right panel. She can import CAD files, edit the robot and the 3D world, and change control, training, and dataset settings.

| Mode | What Lucia does |
| --- | --- |
| Plan | Proposes steps. Nothing changes until you run the plan. |
| Auto | Makes edits, and asks before training or deleting data. |
| Without permission | Runs every action without asking. |

Reasoning effort is Medium, High, Extra high, or Max.

Without your own key, Lucia is free and requests go through the DroneLab relay. The relay keeps the owner's provider keys on the server. You can still add your own key, or sign in, from the connection settings in the Lucia panel.

The relay address is baked in at release time from the repository variable `DRONELAB_LUCIA_RELAY_URL`. Until that service is deployed, free Lucia falls back to direct commands.

To use LucaGate, open Lucia’s connection settings, choose **My key**, and select **LucaGate**. Enter your gateway key, select **Save and use**, and then **Test**. DroneLab sends chat requests to the `lucia` alias at `https://lucialuka-lucagate.hf.space/v1` by default. For a self-hosted gateway, enter its API base URL ending in `/v1`. [LucaGate API](https://lucialuka-lucagate.hf.space/)

## Releasing

```bash
bash desktop/scripts/release.sh patch      # or minor | major | x.y.z[-beta.1]
git push --follow-tags                     # triggers .github/workflows/release-desktop.yml
```

`release.sh` uses a clean tree, runs typecheck and tests, bumps the desktop package, and creates a local commit and `desktop-v<version>` tag. The GitHub workflow builds both architectures on `macos-15` and publishes DMGs, ZIPs, checksums, and stable download aliases. It reads the matching notes from `docs/releases/` when they exist. [v1.2.1 release notes](releases/v1.2.1.md)

Local build: `cd desktop && ./scripts/build-dmg.sh [arm64|x64|all]` writes `desktop/release/`. Packaging rebuilds `build/icon.icns` from `build/icon.png`, then signs and builds the DMG in a temp folder so an iCloud Desktop checkout cannot stamp Finder metadata onto the signed app. The engine bundle is produced by `node scripts/build-engine.mjs`.

### Signing and notarization

Set repository secrets `MAC_CERTS` (base64 `.p12`), `MAC_CERTS_PASSWORD`, `APPLE_ID`, `APPLE_APP_SPECIFIC_PASSWORD`, and `APPLE_TEAM_ID`. Without them CI produces ad-hoc signed builds. Empty signing secrets are ignored so packaging can finish.

## Architecture

```mermaid
flowchart LR
  App[Electron main] --> Engine[Bundled Python engine]
  App --> UI[Studio window]
  Engine --> UI
  App --> Updater[GitHub Releases]
```

The packaged app carries `resources/engine/{python,app,ui}`. Development uses `desktop/engine/<arch>`, or `backend/.venv` plus `frontend/dist`.

## Troubleshooting

- *The studio stays on the splash screen*: use **Retry** on the splash screen, then open the logs folder.
- *Gatekeeper blocks launch*: see Install above.
- *`codesign --verify --deep --strict` fails on a copy sitting in iCloud Desktop*: File Provider can put `com.apple.FinderInfo` back on that copy. Check the app inside the DMG, or copy the app to `/tmp` and verify that copy.
- *Lucia says the free service is unreachable*: add your own key, or wait until the relay host is deployed.
