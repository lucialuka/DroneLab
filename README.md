<div align="center">

<img src="desktop/build/icon.png" alt="DroneLab Logo" width="180" height="180" />

# DroneLab

## Fly, train, and reshape robots in a living 3D studio — right in your Mac.

<p>
  <a href="README.md"><strong>English</strong></a> ·
  <a href="README.zh.md">简体中文</a>
</p>

<p>
  <a href="https://dronelab-web.lucaf.me/"><img src="docs/assets/badges/studio-en.svg" alt="Live Studio: dronelab-web.lucaf.me" /></a>
  <a href="https://github.com/lucialuka/DroneLab/releases/download/v1.4.2/DroneLab-macOS-universal.dmg"><img src="docs/assets/badges/macos-en.svg" alt="macOS App: Apple Silicon & Intel" /></a>
  <img src="docs/assets/badges/robots-en.svg" alt="Robots: 105 designs" />
  <img src="docs/assets/badges/earth-en.svg" alt="Worlds: 3D Real Earth" />
  <img src="docs/assets/badges/lucia-en.svg" alt="AI Co-Pilot: Lucia" />
</p>

<p>
  <a href="https://dronelab.lucaf.me/"><strong>🌐 Project Page</strong></a> &nbsp;·&nbsp;
  <a href="https://dronelab-web.lucaf.me/"><strong>🚀 Launch Web Studio</strong></a> &nbsp;·&nbsp;
  <a href="https://dronelab.lucaf.me/download/"><strong>🍎 Download for Mac</strong></a> &nbsp;·&nbsp;
  <a href="docs/assets/dronelab-showcase.gif"><strong>🎬 Watch the Studio Demo</strong></a>
</p>

<br />

<a href="docs/assets/dronelab-showcase.gif">
  <img src="docs/assets/dronelab-showcase.gif" alt="DroneLab 3D Studio Showcase" width="100%" />
</a>

<sub><i>Pick a robot, spin the 3D Earth to a real-world location, fly live, and train autonomous policies. Click the preview to open the showcase.</i></sub>

</div>

---

## 🔥 Why You'll Love DroneLab

- ***105 robots and aircraft*** — Start with the **Holybro X500 V2** or filter 58 families by operating environment, vehicle type, and motor or thruster count in **Device → Warehouse**. The catalog includes 36 sourced 3D meshes. Select parts in the viewport to adjust a design or import your own.

- ***Real-World 3D Playgrounds*** — Load real terrain, local atmospheric conditions, and closed 3D buildings with roofs and courtyards. A shared terrain surface drives rendering, collision, and ranging. Ground robots stop at shorelines and can cross mapped bridge decks.

- ***Marine surveys and training*** — Choose from 6 surface vessels and 10 underwater vehicles. Explore measured Monterey Canyon and Challenger Deep bathymetry in **Seafloor** view. Dive training models hull pressure limits, sonar clutter, reduced visibility, and marine snow. [Marine simulator guide](docs/MARINE.md)

- ***Meet Lucia, Your AI Co-Pilot*** — Skip tedious menus. Tell Lucia what you want in plain English (or Chinese), and she reshapes your robot, weather, obstacles, or training setup right beside the viewport.

- ***Bring Your Own 3D Models*** — Drag and drop URDF, SDF, MJCF, STEP, USD, mesh, or PX4 files straight into the studio to see your own creations come alive.

- ***Local and SSH Training & Export*** — Train on your Mac or an SSH host and check metrics in **Dataset** while the run continues. Export datasets or an ONNX bundle for your configured companion computer. [Policy deployment](docs/ONBOARD.md#run-a-trained-policy-on-a-companion-computer)

- ***Onboard Waypoint Missions*** — Run a lightweight Python supervisor on a companion computer. It tracks progress, remembers recent failed legs, and offers verified routes around or above obstacles to a local model.

---

## ✨ Inside the Studio

<table>
  <tr>
    <td width="50%">
      <img src="docs/assets/studio-device.png" alt="Device Studio and Lucia AI" width="100%" />
      <br />
      <strong>Customize Your Machine</strong><br />
      <sub>Choose from 105 designs, click a part in the 3D Device Stage to customize it, or ask Lucia to edit your airframe.</sub>
    </td>
    <td width="50%">
      <img src="docs/assets/studio-globe.png" alt="3D Interactive Earth Globe" width="100%" />
      <br />
      <strong>Drop Into Anywhere on Earth</strong><br />
      <sub>Pick a city or ocean scene from the 3D globe, or drop a pin to load terrain, seafloor depth, and local conditions.</sub>
    </td>
  </tr>
  <tr>
    <td width="50%">
      <img src="docs/assets/studio-flight.png" alt="Live 3D Flight and Online RL" width="100%" />
      <br />
      <strong>Fly Live & Train in Real Time</strong><br />
      <sub>Take manual control or use the training readiness checks to choose a policy and reward profile for your robot and scene.</sub>
    </td>
    <td width="50%">
      <img src="docs/assets/studio-analytics.png" alt="Live Dataset and RL Analytics" width="100%" />
      <br />
      <strong>Track Progress & Export Data</strong><br />
      <sub>Watch reward curves climb live, inspect every flight step, and export ready-to-use datasets or models in one click.</sub>
    </td>
  </tr>
</table>


---

## 🚀 Get started

[Open Web Studio](https://dronelab-web.lucaf.me/) in your browser, browse the [Project Page](https://dronelab.lucaf.me/), or install the desktop app for a local simulation engine.

In **World → Mission**, use the 3D picker, enter local coordinates, or ask Lucia to set a start and ordered stops. The last waypoint is the finish. Training and dataset collection use the same checked route.

### Install DroneLab for Mac

**v1.4.3 source** · [Release notes](docs/releases/v1.4.3.md)

**v1.4.2 published Mac build** · macOS 12 or later · [Release notes](docs/releases/v1.4.2.md)

**Direct download** &nbsp; [Auto-download latest](https://dronelab.lucaf.me/download/) · [Universal DMG](https://github.com/lucialuka/DroneLab/releases/download/v1.4.2/DroneLab-macOS-universal.dmg) · [Apple silicon](https://github.com/lucialuka/DroneLab/releases/download/v1.4.2/DroneLab-macOS-arm64.dmg) · [Intel](https://github.com/lucialuka/DroneLab/releases/download/v1.4.2/DroneLab-macOS-x64.dmg)

Open the DMG, drag **DroneLab** to **Applications**, then open it from Finder. All three installation methods use the same ad-hoc signed app. Apple has not notarized it, so macOS may block first launch. See the [verification and first-launch guide](docs/DESKTOP.md).

**Homebrew**

```bash
brew tap lucialuka/dronelab https://github.com/lucialuka/DroneLab.git
brew install --cask lucialuka/dronelab/dronelab
```

**curl** · Installs in `~/Applications` without administrator privileges. [Review the installer](scripts/install-macos.sh).

```bash
curl -fsSL https://raw.githubusercontent.com/lucialuka/DroneLab/v1.4.2/scripts/install-macos.sh | /bin/bash
```

Already installed? Choose **DroneLab → Check for Updates → Update and Restart** to keep your workspace in place.

---

## 🎮 Quick Flight Controls

Open the studio, hit **Start Preview** (or press `M`), and take the sticks:

| Keys | Action | Keys | Action |
| :--- | :--- | :--- | :--- |
| `W` `A` `S` `D` / Arrows | Pitch & roll | `M` | Toggle manual control |
| `Q` / `E` | Yaw left / right | `H` | Hover hold |
| `Space` / `Shift` | Climb / descend | `R` | Reset flight |
| `B` | Trigger a mid-flight incident | — | — |

---

## 🤖 Ask Lucia Anything

Lucia lives in the right-hand panel. She handles common workspace commands locally. Free default requests go through LucaGate; you can also use your own API key for open-ended help. Try asking her:

> *"Design a light 5-inch racing quad with a 4S pack."*  
> *"Make it foggy with 8 m/s crosswind."*  
> *"Build a slalom course with 20 obstacles."*

Pick how much autonomy you want to give her:
- **Plan** — Lucia outlines every step first and waits for your go-ahead.
- **Auto** — Lucia applies scene & robot edits right away, and checks before training or clearing data.
- **Full Auto** — Lucia executes every action immediately with zero interruptions.

---

## 📚 Explore More & Contribute

Want to run DroneLab from source, run the test suite, or contribute features and bug fixes? We'd love to have you!

- **Contributor Guide & Local Source Setup:** [`CONTRIBUTING.md`](CONTRIBUTING.md) · [`CONTRIBUTING.zh.md`](CONTRIBUTING.zh.md)
- **Mac Desktop Guide:** [`docs/DESKTOP.md`](docs/DESKTOP.md)
- **Deployment Guide:** [`docs/DEPLOYMENT.md`](docs/DEPLOYMENT.md)
- **Sim-to-Real Benchmarks:** [`docs/SIM2REAL.md`](docs/SIM2REAL.md)
- **Onboard Supervisor:** [Install and integrate](docs/ONBOARD.md)
- **MCP Setup:** [`docs/MCP.md`](docs/MCP.md)
- **Architecture Overview:** [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)

<div align="center">
  <br />
  <sub>Enjoying DroneLab? Drop a ⭐ on <a href="https://github.com/lucialuka/DroneLab">GitHub</a> and share what you fly!</sub>
</div>

## Star History

<a href="https://www.star-history.com/?repos=lucialuka%2Fdronelab&type=date&legend=top-left">
 <picture>
   <source media="(prefers-color-scheme: dark)" srcset="https://api.star-history.com/chart?repos=lucialuka/dronelab&type=date&theme=dark&legend=top-left" />
   <source media="(prefers-color-scheme: light)" srcset="https://api.star-history.com/chart?repos=lucialuka/dronelab&type=date&legend=top-left" />
   <img alt="Star History Chart" src="https://api.star-history.com/chart?repos=lucialuka/dronelab&type=date&legend=top-left" />
 </picture>
</a>
