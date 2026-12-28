# DroneLab Desktop for macOS

DroneLab Desktop runs the Studio and its simulation engine on your Mac. The source package currently identifies itself as **v1.3.0**; the version actually available to download depends on the published releases. The app supports Apple Silicon (`arm64`) and Intel (`x64`) Macs running macOS 12 or later.

- [Download for this device](https://lucaf.me/DroneLab/download/)
- [Download for Apple Silicon](https://github.com/lucialuka/DroneLab/releases/latest/download/DroneLab-macOS-arm64.dmg)
- [Download for Intel](https://github.com/lucialuka/DroneLab/releases/latest/download/DroneLab-macOS-x64.dmg)
- [Browse releases and checksums](https://github.com/lucialuka/DroneLab/releases)

## Install and launch

1. Open the download page for the universal installer. For a smaller download, select the Apple silicon or Intel installer for your Mac.
2. Open the `.dmg` and drag **DroneLab** to **Applications**.
3. Open DroneLab from Applications. The app starts its bundled engine; a separate terminal or server is not needed.
4. If macOS blocks a build, review the release and signature information, then use the macOS security prompt to open it if you trust the download.

Release assets include `SHA256SUMS.txt`. To verify an installer, download it and the checksum file from the same release, then run the command from their folder:

```bash
shasum -a 256 -c SHA256SUMS.txt --ignore-missing
```

The output should report `OK` for the installer you downloaded. A checksum detects a mismatch with the published file; it is not by itself proof of the publisher's identity.

## How it runs

The Electron app launches a bundled Python engine and opens the Studio from that engine. The engine listens on `127.0.0.1`, preferring port **47821** and choosing an available port if that is occupied. Protected API and WebSocket paths require a fresh per-launch token; host and origin checks reject requests from other websites. The local server is separate from optional external connections such as weather, Lucia, updates, and SSH training.

Closing the window leaves the macOS app running. Quit the app to stop its engine. The default workspace is `~/DroneLab_Workspace`; set `DRONELAB_HOME` before launch to choose another location. Use **Help → Open Logs Folder** when troubleshooting.

## In-app updates

Choose **Check for Updates** from the DroneLab menu. When an update is available, select **Update and Restart**. DroneLab downloads and verifies the full macOS release for your installed architecture, then replaces the app, Studio, and bundled engine together.

Your workspace and app profile stay in place, including datasets, saved run history, trained models, and preferences. DroneLab waits for active training jobs to finish and checkpoints any live online training before restarting. You can monitor progress from the menu bar.

Run DroneLab from a writable Applications folder. The first release that includes this updater requires a one-time install from its DMG. Following releases can be installed from within DroneLab.

## Appearance and menu bar

Use the theme control in the Studio toolbar to switch between a pure black dark canvas and a light beige light canvas. The same palette applies to the launch screen and the background around the robot, world, and globe.

The DroneLab symbol in the macOS menu bar uses the bar's appearance. It is light against a dark bar and dark against a light bar. Click it to show or hide the Studio window, choose a stage, or access simulator controls.

## Lucia

Lucia is the assistant in the right-hand panel. It can help edit robots and worlds, configure training, and work with datasets. Review its actions before using them in a workflow where the outcome matters.

| Mode | Behavior |
| --- | --- |
| Plan | Proposes a plan for you to review. |
| Auto | Applies ordinary edits and asks before actions such as starting training or deleting data. |
| Without permission | Allows actions without those prompts. |

Free default requests use [LucaGate](https://lucialuka-lucagate.hf.space/); availability and provider limits depend on that service. In Lucia's connection settings, you can instead configure a BYOK provider API key (or local Ollama). Some direct commands and guidance can work offline, but open-ended model responses need an available provider.

## Build and release

The desktop package requires Node.js 20 or newer. On macOS, build an installer from the repository root:

```bash
cd desktop
./scripts/build-dmg.sh arm64   # or x64, universal, or all
```

The script installs desktop dependencies if needed, stages the Python engine and built UI, and writes DMG, ZIP, and checksum files under `desktop/release/`. Building Intel binaries on Apple Silicon requires Rosetta. The local engine builder is `desktop/scripts/build-engine.mjs`; its staged `python`, `app`, and `ui` directories become bundled resources.

For a release, the repository helper requires a clean working tree, runs the desktop typecheck and tests, synchronizes the runtime and package versions, then creates a local commit and annotated tag. Update the README editions and release notes before publishing the tag.

```bash
bash desktop/scripts/release.sh patch  # alternatively minor, major, or an explicit version
git push --follow-tags
```

The push triggers `.github/workflows/release-desktop.yml`. The workflow publishes Apple Silicon, Intel, and universal DMGs, auto-update ZIP archives, stable aliases, and checksums. The release also includes the separately built and checked companion wheel and source archive. [v1.3.0 release notes](releases/v1.3.0.md) · [v1.2.4 release notes](releases/v1.2.4.md) · [Onboard package guide](ONBOARD.md)

### Signing and notarization

The release workflow accepts `MAC_CERTS`, `MAC_CERTS_PASSWORD`, `APPLE_ID`, `APPLE_APP_SPECIFIC_PASSWORD`, and `APPLE_TEAM_ID` as repository secrets. Without a certificate, the workflow can produce ad-hoc signed builds; signing and notarization status should be checked for each published release.

## Troubleshooting

- **The splash screen does not finish:** choose **Retry**, then open the logs folder to inspect the engine error. If the bundled engine is missing, reinstall the app.
- **macOS blocks the app:** check the release's signature and macOS security prompt before opening it.
- **Signature verification fails on a copy in iCloud Desktop:** Finder metadata can affect the copied bundle. Verify the app inside the DMG or a copy in `/tmp` using `codesign --verify --deep --strict`.
- **Lucia's free service is unavailable:** check the connection settings or use a configured provider. Offline guidance may still be available.
- **SSH training is running but the Mac is busy:** the remote host runs the training worker, while the local app still renders the Studio and processes telemetry.
