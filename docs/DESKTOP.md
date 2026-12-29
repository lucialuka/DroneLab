# DroneLab Desktop for macOS

DroneLab Desktop runs the Studio and its simulation engine on Apple Silicon (`arm64`) and Intel (`x64`) Macs running macOS 12 or later.

## Install v1.4.2

The **community build** uses an ad-hoc signature. Apple has not notarized this version. Gatekeeper can block it, including when you use Homebrew or curl. If your Mac requires notarized apps, [open Web Studio](https://dronelab-web.lucaf.me/) instead.

Choose one installation method.

- **Download the DMG** for [both architectures](https://github.com/lucialuka/DroneLab/releases/download/v1.4.2/DroneLab-macOS-universal.dmg), [Apple silicon](https://github.com/lucialuka/DroneLab/releases/download/v1.4.2/DroneLab-macOS-arm64.dmg) or [Intel](https://github.com/lucialuka/DroneLab/releases/download/v1.4.2/DroneLab-macOS-x64.dmg) (or use the [Mac auto-download page](https://dronelab.lucaf.me/download/) / [latest universal permalink](https://github.com/lucialuka/DroneLab/releases/latest/download/DroneLab-macOS-universal.dmg)). Open the image and drag DroneLab to Applications.
- **Homebrew** uses the project's [cask](../Casks/dronelab.rb). It checks the architecture-specific DMG against the recorded SHA-256 hash. Review the cask before you install it. The fully qualified name selects just DroneLab from the tap. If Homebrew asks for [tap trust](https://docs.brew.sh/Tap-Trust), approve only this cask with `brew trust --cask lucialuka/dronelab/dronelab`.

```bash
brew tap lucialuka/dronelab https://github.com/lucialuka/DroneLab.git
brew install --cask lucialuka/dronelab/dronelab
```

- **curl** installs the native app in `~/Applications`. The [installer](../scripts/install-macos.sh) checks SHA-256 before mounting the disk image, verifies the bundle identifier, version and code signature, and refuses to overwrite an installed copy. Download and review the script before running it.

```bash
curl -fsSL https://raw.githubusercontent.com/lucialuka/DroneLab/v1.4.2/scripts/install-macos.sh -o install-macos.sh
less install-macos.sh
/bin/bash install-macos.sh
```

### Verify and open the app

If you downloaded a DMG manually, run the following in the folder containing the download. A matching checksum verifies the file against the release. It does not authenticate the developer.

```bash
curl -fsSL https://github.com/lucialuka/DroneLab/releases/download/v1.4.2/SHA256SUMS.txt -o SHA256SUMS.txt
shasum -a 256 -c SHA256SUMS.txt --ignore-missing
```

Confirm that the exact file you downloaded reports `OK`. Open DroneLab from Finder. If Apple cannot verify the developer and you trust the verified download, follow [Apple's instructions for approving a specific app](https://support.apple.com/en-us/102445) in System Settings → Privacy & Security. If the Mac reports malware, damage or a checksum mismatch, stop. On a managed Mac, follow the administrator's policy.

## How it runs

The Electron app launches a bundled Python engine and opens the Studio from that engine. The engine listens on `127.0.0.1`, preferring port **47821** and choosing an available port if that is occupied. Protected API and WebSocket paths require a fresh per-launch token; host and origin checks reject requests from other websites. The local server is separate from optional external connections such as weather, Lucia, updates, and SSH training.

Closing the window leaves the macOS app running. Quit the app to stop its engine. The default workspace is `~/DroneLab_Workspace`; set `DRONELAB_HOME` before launch to choose another location. Use **Help → Open Logs Folder** when troubleshooting.

## In-app updates

Choose **DroneLab → Check for Updates**. Select **Update and Restart** when a new version is available. DroneLab downloads the installer from GitHub inside the app, verifies the checksum and app signature, and restarts with the updated Studio and engine. Interrupted downloads retry automatically and resume when GitHub supports byte ranges. Download and installation progress appear in the menu bar. If a transfer still fails, choose **Try Again** in the update dialog.

Your workspace and app profile stay in place, including datasets, saved run history, trained models, and preferences. DroneLab waits for active training jobs to finish and checkpoints any live online training before restarting.

Run DroneLab from a writable Applications folder. Early v1.3.0 builds require one manual installation before native updates are available. Homebrew users can also use `brew upgrade --cask --greedy lucialuka/dronelab/dronelab`.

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

The push triggers `.github/workflows/release-desktop.yml`. The workflow verifies the packaged app in the Apple Silicon, Intel, and universal DMGs and both updater ZIPs before publishing them with aliases and checksums. The same workflow builds the matching Onboard wheel and source archive, checks the import, and publishes both with the desktop checksums. After publishing, compare the files in `desktop/release/` with the GitHub release and remove superseded packages from the local release directory. [v1.4.2 release notes](releases/v1.4.2.md) · [Onboard package guide](ONBOARD.md)

### Distribution channels

The `v1.4.2` community release contains ad-hoc signed installers. The [release notes](releases/v1.4.2.md) disclose the Gatekeeper result. The cask and curl installer pin the native DMG hashes from `SHA256SUMS.txt`. For a new community release, update both sets of hashes, smoke-test each bundled engine, and compare every published asset digest against its local file before replacing the previous packages. Keep the tag and these URLs versioned together.

Automatic publication of **notarized releases** uses the `desktop-v*` tag pattern and requires the following credentials.

For notarized GitHub downloads, configure an Apple Developer ID Application certificate and notarization in the repository's Actions secrets. Set `MAC_CERTS` to the exported certificate and private key in a base64-encoded `.p12`, and set its password in `MAC_CERTS_PASSWORD`. Set `APPLE_ID`, `APPLE_APP_SPECIFIC_PASSWORD`, and `APPLE_TEAM_ID` for notarization. Apple notarization supports distribution directly from GitHub. [Apple Developer ID certificates](https://developer.apple.com/help/account/certificates/create-developer-id-certificates/)

Use the workflow's default manual run to verify source without signing credentials. To publish, select **Build and publish a notarized GitHub release** and enter a tag that matches the package version. Publication through this workflow requires a stapled notarization ticket and a passed Gatekeeper assessment for the app inside each DMG and ZIP. Local development builds can use ad-hoc signing.

To sign an existing `v*` release draft, run the workflow with `stage=true` and its exact `release_tag`, such as `v1.4.2`. The workflow checks out the verified commit and places the signed files on the draft with `notarized-` filename prefixes. Download those files, strip the prefixes locally, and verify `SHA256SUMS.txt`. Update the cask and curl installer with the verified native DMG hashes and update the release notes and download pages with the signing result before replacing the final assets and publishing the draft.

## Troubleshooting

- **The splash screen does not finish:** choose **Retry**, then open the logs folder to inspect the engine error. If the bundled engine is missing, reinstall the app.
- **macOS blocks the app:** check the release notes for its signing status and verify your download against the published checksum.
- **Signature verification fails on a copy in iCloud Desktop:** Finder metadata can affect the copied bundle. Verify the app inside the DMG or a copy in `/tmp` using `codesign --verify --deep --strict`.
- **Lucia's free service is unavailable:** check the connection settings or use a configured provider. Offline guidance may still be available.
- **SSH training is running but the Mac is busy:** the remote host runs the training worker, while the local app still renders the Studio and processes telemetry.
