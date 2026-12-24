<!-- readme-skill:begin hero -->
# DroneLab

[English](README.md) · [中文](README.zh.md)

Fly, train, and reshape robots in a 3D studio. Pick a machine, drop it into a world, and watch it move.

![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white)
![React](https://img.shields.io/badge/React-20232A?style=flat-square&logo=react&logoColor=61DAFB)
![Three.js](https://img.shields.io/badge/Three.js-000000?style=flat-square&logo=three.js&logoColor=white)
![Electron](https://img.shields.io/badge/Electron-47848F?style=flat-square&logo=electron&logoColor=white)

Jump to Try the studio, First flight, or Where next.
<!-- readme-skill:end hero -->

<!-- readme-skill:begin showcase -->
## Showcase

Open the [hosted studio](https://dronelab-web.lucaf.me) to fly the default X500 in the browser, or download the Mac app below. The desktop installers stay on [GitHub Releases](https://github.com/lucialuka/DroneLab/releases).
<!-- readme-skill:end showcase -->

<!-- readme-skill:begin audience -->
## Is this for you?

Yes, if you want to fly a robot, try a world, train a policy, or ask Lucia to edit the scene. You can start in the browser or with the Mac app. You do not need to read the engine internals first.

Skip the local source setup unless you want to run the studio from this repository.
<!-- readme-skill:end audience -->

<!-- readme-skill:begin try-the-studio -->
## Try the studio

Pick the path that matches your machine.

### Hosted studio

Open [https://dronelab-web.lucaf.me](https://dronelab-web.lucaf.me). That hosted studio is the browser path. No install, no local server.

### Mac app

DroneLab ships a native macOS app for Apple Silicon (`arm64`) and Intel (`x64`), on macOS 12 or later. Download it, drag it to Applications, and open it. The app starts its own engine.

| Mac | Download |
| --- | --- |
| Apple Silicon (`arm64`) | [DroneLab-macOS-arm64.dmg](https://github.com/lucialuka/DroneLab/releases/latest/download/DroneLab-macOS-arm64.dmg) |
| Intel (`x64`) | [DroneLab-macOS-x64.dmg](https://github.com/lucialuka/DroneLab/releases/latest/download/DroneLab-macOS-x64.dmg) |

Checksums and notes live on [GitHub Releases](https://github.com/lucialuka/DroneLab/releases). If Gatekeeper blocks an unsigned build, right-click the app and choose **Open**, or run:

```bash
xattr -dr com.apple.quarantine /Applications/DroneLab.app
```

More Mac details: [`docs/DESKTOP.md`](docs/DESKTOP.md).
<!-- readme-skill:end try-the-studio -->

<!-- readme-skill:begin first-flight -->
## First flight

The studio opens on the **Device** tab. The default robot is the Holybro X500 V2. The default world is Alpine Canyon and River.

1. Stay on **Device** and keep the default robot, or pick another machine from the catalog.
2. Open **World**. Keep Alpine Canyon, choose another preset, or open the 3D globe and map picker.
3. Click **Start Preview** in the top bar, or press `M` to take manual control.
4. Fly. Press `R` to reset the episode.

| Key | Action |
| --- | --- |
| `W` `A` `S` `D` or arrows | Pitch and roll |
| `Q` `E` | Yaw |
| `Space` / `Shift` | Climb / descend |
| `M` | Toggle manual control |
| `H` | Hover hold |
| `R` | Reset episode |
| `B` | Trigger an incident |

The 3D viewport sits in the center of the studio. Live telemetry appears after the studio connects.
<!-- readme-skill:end first-flight -->

<!-- readme-skill:begin capabilities -->
## What you can do

- **Fly real machines.** Start from 25 catalog robots: multirotors, VTOL, fixed-wing, rovers, quadrupeds, a humanoid, and an underwater ROV.
- **Change the world.** Use six built-in arenas, or build a real place from the globe picker.
- **Import your own model.** Drop URDF, SDF, MJCF, mesh, STEP, USD, or PX4 files onto Device, or hand them to Lucia.
- **Train in the studio.** Run PPO, SAC, TD3, or BC / DAgger, then inspect the live dataset.
- **Ask Lucia.** She can edit the robot, the world, and the control or training settings from the right-hand panel.
<!-- readme-skill:end capabilities -->

<!-- readme-skill:begin workflow -->
## How a session flows

Open the studio, choose a robot and a world, then fly, train, or ask Lucia to change the scene.

```mermaid
flowchart TD
    A[Open the studio] --> B[Pick a robot in Device]
    B --> C[Pick a world]
    C --> D[Fly with the keyboard]
    D --> E[Train in the Train tab]
    E --> F[Inspect Dataset]
    C --> G[Ask Lucia to edit]
    G --> D
```
<!-- readme-skill:end workflow -->

<!-- readme-skill:begin lucia -->
## Ask Lucia

Lucia sits in the right panel. Try a prompt such as "Make it foggy with 8 m/s wind" or "Build a slalom course with 20 obstacles."

| Mode | What happens |
| --- | --- |
| Plan | She proposes steps. Nothing changes until you run the plan. |
| Auto | She makes edits, and asks before training or deleting data. |
| Without permission | She runs every action without asking. |

Without your own key, Lucia can use the free DroneLab relay. You can also add a key or sign in from the connection settings. If no model is reachable, she falls back to direct commands.
<!-- readme-skill:end lucia -->

<!-- readme-skill:begin local-run -->
## Run from source

Use this path when you cloned the repository and want the studio on your machine.

From the repository root, after the local environment is ready:

```bash
cp .env.example .env
chmod +x start.sh
./start.sh
```

Keys in `.env` are optional. Then open:

- Studio: [http://127.0.0.1:5173](http://127.0.0.1:5173)
- Health check: [http://127.0.0.1:8420/api/health](http://127.0.0.1:8420/api/health)

`start.sh` expects `backend/.venv` and a frontend install. Full setup, tests, and contributor rules are in [`CONTRIBUTING.md`](CONTRIBUTING.md) and [`CONTRIBUTING.zh.md`](CONTRIBUTING.zh.md).
<!-- readme-skill:end local-run -->

<!-- readme-skill:begin where-next -->
## Where next

- Mac app notes: [`docs/DESKTOP.md`](docs/DESKTOP.md)
- Hosted deploy notes: [`docs/DEPLOYMENT.md`](docs/DEPLOYMENT.md)
- Engine and studio map: [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)
- Real-world scene contract: [`docs/REALWORLD_CONTRACT.md`](docs/REALWORLD_CONTRACT.md)
- Contribute: [`CONTRIBUTING.md`](CONTRIBUTING.md) · [`CONTRIBUTING.zh.md`](CONTRIBUTING.zh.md)
<!-- readme-skill:end where-next -->
