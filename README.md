<div align="center">

<img src="desktop/build/icon.svg" alt="DroneLab Logo" width="92" height="92" />

# DroneLab

### Fly, train, and reshape robots in a living 3D studio — right in your browser or on Mac.

<p>
  <a href="README.md"><strong>English</strong></a> ·
  <a href="README.zh.md">简体中文</a>
</p>

<p>
  <a href="https://dronelab-web.lucaf.me"><img src="docs/assets/badges/studio-en.svg" alt="Live Studio: dronelab-web.lucaf.me" /></a>
  <a href="https://github.com/lucialuka/DroneLab/releases"><img src="docs/assets/badges/macos-en.svg" alt="macOS App: Apple Silicon & Intel" /></a>
  <img src="docs/assets/badges/robots-en.svg" alt="Robots: 25+ Ready to Fly" />
  <img src="docs/assets/badges/earth-en.svg" alt="Worlds: 3D Real Earth" />
  <img src="docs/assets/badges/lucia-en.svg" alt="AI Co-Pilot: Lucia" />
</p>

<p>
  <a href="https://dronelab-web.lucaf.me"><strong>🚀 Launch Web Studio</strong></a> &nbsp;·&nbsp;
  <a href="https://github.com/lucialuka/DroneLab/releases"><strong>🍎 Download for Mac</strong></a> &nbsp;·&nbsp;
  <a href="docs/dronelab_demo.mp4"><strong>🎬 Watch Full HD Demo</strong></a>
</p>

<br />

<a href="docs/dronelab_demo.mp4">
  <img src="docs/assets/dronelab-showcase.gif" alt="DroneLab 3D Studio Showcase" width="100%" />
</a>

<sub><i>Pick a robot, spin the 3D Earth to any real-world location, fly live, and train autonomous policies — click the preview to watch the full HD showcase (<a href="docs/dronelab_demo.mp4"><code>docs/dronelab_demo.mp4</code></a>).</i></sub>

</div>

---

## ✨ Inside the Studio

<table>
  <tr>
    <td width="50%">
      <img src="docs/assets/studio-device.png" alt="Device Studio and Lucia AI" width="100%" />
      <br />
      <strong>1. Customize Your Machine</strong><br />
      <sub>Swap between 25+ robots, tune batteries and 3D LiDAR sensors, or ask Lucia to redesign your craft on the spot.</sub>
    </td>
    <td width="50%">
      <img src="docs/assets/studio-globe.png" alt="3D Interactive Earth Globe" width="100%" />
      <br />
      <strong>2. Drop Into Anywhere on Earth</strong><br />
      <sub>Spin the 3D globe, pick from 60+ curated landmarks—from Hangzhou West Lake to Tokyo—or drop a pin anywhere.</sub>
    </td>
  </tr>
  <tr>
    <td width="50%">
      <img src="docs/assets/studio-flight.png" alt="Live 3D Flight and Online RL" width="100%" />
      <br />
      <strong>3. Fly Live & Train in Real Time</strong><br />
      <sub>Take manual stick control anytime or kick off live autonomous training with real-time LiDAR rays and flight trails.</sub>
    </td>
    <td width="50%">
      <img src="docs/assets/studio-analytics.png" alt="Live Dataset and RL Analytics" width="100%" />
      <br />
      <strong>4. Track Progress & Export Data</strong><br />
      <sub>Watch reward curves climb live, inspect every flight step, and export ready-to-use datasets or models in one click.</sub>
    </td>
  </tr>
</table>

---

## 🔥 Why You'll Love DroneLab

- **25+ Ready-to-Fly Robots** — Start instantly with the **Holybro X500 V2**, or switch to racing quads, VTOLs, fixed-wing aircraft, rovers, quadrupeds, humanoids, and underwater ROVs.
- **Real-World 3D Playgrounds** — Fly through 6 handcrafted arenas like *Alpine Canyon & River*, or generate real terrain and city skylines straight from the interactive 3D Earth picker.
- **Meet Lucia, Your AI Co-Pilot** — Skip tedious menus. Tell Lucia what you want in plain English (or Chinese), and she reshapes your robot, weather, obstacles, or training setup right beside the viewport.
- **Bring Your Own 3D Models** — Drag and drop URDF, SDF, MJCF, STEP, USD, mesh, or PX4 files straight into the studio to see your own creations come alive.
- **Zero-Friction Training & Export** — Train autonomous flight policies live in the studio, take over mid-flight to teach by example, and export clean datasets (JSONL, CSV, Parquet, NPZ, LeRobot) or ONNX models.

---

## 🚀 Get Flying in 60 Seconds

Choose whichever way fits you best — no complicated setup required.

### Option 1: Open in Your Browser *(Fastest)*

Head straight to **[dronelab-web.lucaf.me](https://dronelab-web.lucaf.me)** and start flying the default X500 immediately. Nothing to install.

### Option 2: Native Mac App *(Recommended for Local Power)*

Runs natively on macOS 12+ with its own built-in simulation engine — download, drag to **Applications**, and launch.

| Mac Architecture | Direct Download |
| :--- | :--- |
| **Apple Silicon** (`M1 / M2 / M3 / M4`) | [![Download arm64](docs/assets/badges/dmg-arm64.svg)](https://github.com/lucialuka/DroneLab/releases/latest/download/DroneLab-macOS-arm64.dmg) |
| **Intel** (`x64`) | [![Download x64](docs/assets/badges/dmg-x64.svg)](https://github.com/lucialuka/DroneLab/releases/latest/download/DroneLab-macOS-x64.dmg) |

<details>
<summary><strong>macOS Gatekeeper tip</strong> (if macOS blocks the first launch)</summary>

Right-click `DroneLab.app` in Applications and choose **Open**, or run once in Terminal:

```bash
xattr -dr com.apple.quarantine /Applications/DroneLab.app
```

See [`docs/DESKTOP.md`](docs/DESKTOP.md) for full Mac app details and release checksums.
</details>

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

Lucia lives in the right-hand panel and works out of the box via the free DroneLab relay (or connect your own API key anytime). Try asking her:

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
- **Architecture Overview:** [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)

<div align="center">
  <br />
  <sub>Enjoying DroneLab? Drop a ⭐ on <a href="https://github.com/lucialuka/DroneLab">GitHub</a> and share what you fly!</sub>
</div>
