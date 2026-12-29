# DroneLab Desktop for macOS

DroneLab Desktop runs the Studio and its simulation engine on Apple Silicon (`arm64`) and Intel (`x64`) Macs running macOS 12 or later.

- [Download for this device](https://lucaf.me/DroneLab/download/)
- [Download for Apple Silicon](https://github.com/lucialuka/DroneLab/releases/latest/download/DroneLab-macOS-arm64.dmg)
- [Download for Intel](https://github.com/lucialuka/DroneLab/releases/latest/download/DroneLab-macOS-x64.dmg)
- [Browse releases and checksums](https://github.com/lucialuka/DroneLab/releases)

## Install and launch

1. Open the download page for the universal installer. For a smaller download, select the Apple silicon or Intel installer for your Mac.
2. Open the `.dmg` and drag **DroneLab** to **Applications**.
3. Open DroneLab from Applications. The app starts its bundled engine; a separate terminal or server is not needed.

The published v1.4.0 installers use ad-hoc signatures. Gatekeeper can reject these builds on macOS. [Apple’s guide to notarizing software for direct distribution](https://developer.apple.com/documentation/security/notarizing-macos-software-before-distribution/)

Release assets include `SHA256SUMS.txt`. To verify an installer, download it and the checksum file from the same release, then run the command from their folder:

```bash
shasum -a 256 -c SHA256SUMS.txt --ignore-missing
```

The output should report `OK` for the installer you downloaded. A checksum detects a mismatch with the published file; it is not by itself proof of the publisher's identity.

## How it runs

The Electron app launches a bundled Python engine and opens the Studio from that engine. The engine listens on `127.0.0.1`, preferring port **47821** and choosing an available port if that is occupied. Protected API and WebSocket paths require a fresh per-launch token; host and origin checks reject requests from other websites. The local server is separate from optional external connections such as weather, Lucia, updates, and SSH training.

Closing the window leaves the macOS app running. Quit the app to stop its engine. The default workspace is `~/DroneLab_Workspace`; set `DRONELAB_HOME` before launch to choose another location. Use **Help → Open Logs Folder** when troubleshooting.

## In-app updates

Choose **DroneLab → Check for Updates**. Select **Update and Restart** when a new version is available. DroneLab downloads the installer from GitHub inside the app, verifies the checksum and app signature, and restarts with the updated Studio and engine. Download and installation progress appear in the menu bar.

Your workspace and app profile stay in place, including datasets, saved run history, trained models, and preferences. DroneLab waits for active training jobs to finish and checkpoints any live online training before restarting.

Run DroneLab from a writable Applications folder. Ad-hoc builds of v1.3.0 open GitHub when you choose to update. Moving from those builds to the native updater requires one installation from a verified DMG. After that, use **Update and Restart** for subsequent releases.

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

The push triggers `.github/workflows/release-desktop.yml`. The workflow verifies the packaged app in the Apple Silicon, Intel, and universal DMGs and both updater ZIPs before publishing them with aliases and checksums. Build and check the companion wheel and source archive separately. After publishing, compare the files in `desktop/release/` with the GitHub release and remove superseded packages from the local release directory. [v1.4.0 release notes](releases/v1.4.0.md) · [Onboard package guide](ONBOARD.md)

### Signing and notarization

For public GitHub downloads, configure an Apple Developer ID Application certificate and notarization in the repository's Actions secrets. Set `MAC_CERTS` to the exported certificate and private key in a base64-encoded `.p12`, and set its password in `MAC_CERTS_PASSWORD`. Set `APPLE_ID`, `APPLE_APP_SPECIFIC_PASSWORD`, and `APPLE_TEAM_ID` for notarization. Apple notarization supports distribution directly from GitHub. [Apple Developer ID certificates](https://developer.apple.com/help/account/certificates/create-developer-id-certificates/)

Use the workflow's default manual run to verify source without signing credentials. To publish, select **Build and publish a notarized GitHub release** and enter a tag that matches the package version. Publication requires a stapled notarization ticket and a passed Gatekeeper assessment for the app inside each DMG and ZIP. Local development builds can use ad-hoc signing.

## Troubleshooting

- **The splash screen does not finish:** choose **Retry**, then open the logs folder to inspect the engine error. If the bundled engine is missing, reinstall the app.
- **macOS blocks the app:** check the release notes for its signing status and verify your download against the published checksum.
- **Signature verification fails on a copy in iCloud Desktop:** Finder metadata can affect the copied bundle. Verify the app inside the DMG or a copy in `/tmp` using `codesign --verify --deep --strict`.
- **Lucia's free service is unavailable:** check the connection settings or use a configured provider. Offline guidance may still be available.
- **SSH training is running but the Mac is busy:** the remote host runs the training worker, while the local app still renders the Studio and processes telemetry.
