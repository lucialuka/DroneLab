export const STUDIO_URL = 'https://dronelab-web.lucaf.me/'
export const PROJECT_URL = 'https://lucaf.me/DroneLab/'
export const REPO_URL = 'https://github.com/lucialuka/DroneLab'

export interface ShowcaseItem {
  id: 'demo' | 'device' | 'globe' | 'flight' | 'seafloor' | 'analytics'
  label: string
  title: string
  caption: string
  src: string
  alt: string
}

export const SHOWCASE_ITEMS: ShowcaseItem[] = [
  {
    id: 'demo',
    label: 'Demo',
    title: 'End-to-end 3D studio workflow',
    caption:
      'Pick a robot, spin the 3D Earth to a real-world location, fly live, and train autonomous policies inside a single studio.',
    src: 'assets/dronelab-showcase.gif',
    alt: 'DroneLab 3D Studio showcase animation walking through device customization, globe selection, flight, and training.',
  },
  {
    id: 'device',
    label: 'Device',
    title: 'Airframe studio and Lucia AI',
    caption:
      'Choose from 104 designs in 57 families, select parts directly on the 3D Device Stage, or ask Lucia to reshape your airframe.',
    src: 'assets/studio-device.png',
    alt: 'DroneLab Device Studio showing a 3D quadrotor stage with the Lucia AI co-pilot panel alongside.',
  },
  {
    id: 'globe',
    label: 'Globe',
    title: 'Interactive 3D Earth picker',
    caption:
      'Choose a city or ocean site from the 3D globe, or drop a pin to load terrain, seafloor bathymetry, and local seasonal conditions.',
    src: 'assets/studio-globe.png',
    alt: 'DroneLab 3D interactive Earth globe highlighting real-world flying and marine survey locations.',
  },
  {
    id: 'flight',
    label: 'Flight',
    title: 'Live 3D flight and online RL',
    caption:
      'Take manual sticks with W/A/S/D or run training readiness checks to pair a policy and reward profile with your robot and scene.',
    src: 'assets/studio-flight.png',
    alt: 'DroneLab live 3D flight viewport with obstacle terrain, telemetry, and online reinforcement learning controls.',
  },
  {
    id: 'seafloor',
    label: 'Seafloor',
    title: 'Monterey Canyon bathymetry cutaway',
    caption:
      'Inspect the bundled GMRT multibeam survey of Monterey Submarine Canyon with a metre depth scale and sea-level outline before diving.',
    src: 'assets/monterey-seafloor.png',
    alt: 'Monterey Submarine Canyon in DroneLab Seafloor cutaway view with measured bathymetry, depth scale, and sea-level outline.',
  },
  {
    id: 'analytics',
    label: 'Analytics',
    title: 'Live dataset and RL curves',
    caption:
      'Track reward curves in real time, inspect recorded flight transitions, and export datasets or trained models in one click.',
    src: 'assets/studio-analytics.png',
    alt: 'DroneLab analytics workspace displaying live reinforcement learning reward curves and dataset inspection tools.',
  },
]

export interface MetricItem {
  value: string
  label: string
  detail: string
}

export const METRICS: MetricItem[] = [
  {
    value: '104',
    label: 'Robot designs',
    detail: 'Air, ground, legged, and marine platforms',
  },
  {
    value: '57',
    label: 'Families',
    detail: 'Organized inside Device → Warehouse',
  },
  {
    value: '36',
    label: 'Sourced 3D meshes',
    detail: 'Meter-scale Y-up GLB airframes',
  },
  {
    value: '15',
    label: 'Marine vehicles',
    detail: '6 surface vessels & 9 underwater craft',
  },
  {
    value: '8',
    label: 'Curated arenas',
    detail: 'Canyon, urban, forest, harbor & reef',
  },
  {
    value: '4',
    label: 'RL algorithms',
    detail: 'PPO, SAC, TD3, and BC / DAgger',
  },
]

export interface CapabilityItem {
  id: string
  title: string
  summary: string
  detail: string
}

export const CAPABILITIES: CapabilityItem[] = [
  {
    id: 'airframe-studio',
    title: 'Airframe Studio',
    summary: 'Start with the Holybro X500 V2 or inspect 104 designs across 57 families.',
    detail:
      'Click parts right in the 3D Device Stage to adjust geometry, propulsion, center-of-mass overlays, or import URDF, XACRO, SDF, MJCF, STEP, IGES, USD, mesh, JSON, and PX4 param files.',
  },
  {
    id: 'real-world-playgrounds',
    title: 'Real-World 3D Playgrounds',
    summary: 'Fly eight curated arenas or drop a pin anywhere on the 3D Earth.',
    detail:
      'The backend repairs unsupported elevation peaks and pits before resampling terrain and draping roads, sharing the same saved heightfield between rendering and physics.',
  },
  {
    id: 'marine-surveys',
    title: 'Marine Surveys & Bathymetry',
    summary: 'Simulate twin-hull USVs, single-hull vessels, ROVs, AUVs, and buoyancy gliders.',
    detail:
      'Load the bundled GMRT Monterey Submarine Canyon survey (3.2 km centered on 36.77° N, 121.98° W), toggle NOAA seasonal drifter currents, and switch between Seafloor and Orbit views.',
  },
  {
    id: 'lucia-copilot',
    title: 'Lucia AI Co-Pilot',
    summary: 'Reshape robots, weather, obstacles, and training setups in English or Chinese.',
    detail:
      'Choose Plan, Auto, or Without permission (Full Auto) autonomy. Common workspace commands run locally; free default requests route through LucaGate, with optional BYOK keys or Ollama.',
  },
  {
    id: 'rl-training',
    title: 'Local & SSH RL Training',
    summary: 'Train PPO, SAC, TD3, and BC / DAgger policies on your Mac or a remote SSH host.',
    detail:
      'Tune eight reward profiles, take over mid-flight for human-override BC, inspect live reward curves, and export JSONL, CSV, Parquet, NPZ, LeRobot ZIP datasets, or ONNX models.',
  },
  {
    id: 'onboard-supervisor',
    title: 'Onboard Waypoint Supervisor',
    summary: 'Run a lightweight Python supervisor on a companion computer.',
    detail:
      'Consumes fresh local ENU telemetry and observed free space from a companion adapter, tracks failed legs, and offers verified routes around or above obstacles to an optional local model.',
  },
]

export interface ArchitectureItem {
  id: string
  title: string
  subtitle: string
  body: string
  highlights: string[]
}

export const ARCHITECTURE_ITEMS: ArchitectureItem[] = [
  {
    id: 'physics',
    title: 'Physics & Contact Solver',
    subtitle: '6-DoF RK4 · ENU coordinates · swept obstacle checks',
    body: 'The fixed-step engine computes substeps = max(2, round(control_dt × physics_hz)) and clamps physics frequency to 60–480 Hz. For example, a 30 Hz control step at 240 Hz runs eight substeps of roughly 4.17 ms each, modeling stage-timed rotor speeds, timestamped observation delivery, per-rotor ground effect, and swept contact with thin obstacles.',
    highlights: [
      'ENU right-handed backend frame (+X East/Forward, +Y North/Left, +Z Up) mapped to Three.js [x, z, -y]',
      'Marine 6-DoF model adds linear/quadratic damping, added inertia, buoyancy, and wave orbital velocities',
      'Submerged craft use 8 Hz pressure and acoustic updates with DVL bottom-lock when in range',
    ],
  },
  {
    id: 'catalog',
    title: 'Multi-Domain Catalog & CAD Importer',
    subtitle: '104 designs · 57 families · 36 sourced meshes',
    body: 'backend/catalog/robot_catalog.py covers air, ground, legged, and marine platforms, including 6 surface vessels and 9 underwater vehicles with editable hydrodynamic presets in marine_fleet.py. Upstream airframes are converted to meter-scale Y-up GLBs with animated propulsion built from the active RobotSpec.',
    highlights: [
      'Accepts .urdf, .xacro, .sdf, .xml (MJCF), mesh formats, .step/.stp/.igs/.iges, .usd/.usda, .json, and .param',
      'Includes airframe alignment fixes for CTU MRS RoboFly, T-Drones M690B, PX4 Vision, and Skydio X2',
      'Exports URDF and supports PDF/TXT manual extraction',
    ],
  },
  {
    id: 'gis',
    title: 'Real-World GIS & Monterey Bathymetry',
    subtitle: '8 curated presets · GMRT multibeam · NOAA drifter climatology',
    body: 'Choose from Alpine Canyon, Urban Skyscraper Corridor, Dense Pine Forest, Industrial Warehouse, Coastal Harbor, Mojave Desert, Monterey Submarine Canyon & Reef, and Metropolitan AV District (Tokyo). For offshore selections, GMRT GeoTIFF multibeam cells blend with AWS Terrarium terrain outside complete survey coverage.',
    highlights: [
      'Bundled Monterey sample spans 3.2 km at 36.77° N, 121.98° W (~50 m source spacing)',
      'Renderer, contact solver, and acoustic ray queries share the exact same south-to-north heightfield',
      'Server-side proxy serves photorealistic 3D tiles when GOOGLE_MAPS_API_KEY is configured',
    ],
  },
  {
    id: 'rl',
    title: 'Online RL & Dataset Export',
    subtitle: 'PPO · SAC · TD3 · BC / DAgger',
    body: 'backend/rl/trainer.py supports live online training, headless vector runs, and SSH remote workers with eight reward profiles. Marine live and vector training share seeded domain randomization over current, drag, added mass, buoyancy, reverse thrust, sensor noise, and command delay across a 12-episode ramp.',
    highlights: [
      'Exports JSONL, CSV, Parquet, NPZ, and LeRobot ZIP datasets plus ONNX models',
      'Default workspace lives at ~/DroneLab_Workspace (override with DRONELAB_HOME)',
      'Model → Runs & Hub → SysID supports time-aligned thruster calibration passes',
    ],
  },
  {
    id: 'lucia',
    title: 'Lucia Co-Pilot & LucaGate',
    subtitle: 'Tool-using agent · Plan, Auto, and Without permission modes',
    body: 'Lucia lives in the right-hand Studio panel and handles common workspace edits locally. Free default requests route through LucaGate (availability and limits depend on that service). Connection settings also accept your own provider API key (BYOK) or local Ollama.',
    highlights: [
      'Plan outlines every step before waiting for confirmation',
      'Auto applies robot and scene edits while prompting before training or deleting data',
      'Without permission (Full Auto) executes actions immediately without prompts',
    ],
  },
  {
    id: 'signing',
    title: 'Signing & Verification',
    subtitle: 'Ad-hoc community build · macOS 12+ · SHA-256 verified',
    body: 'The desktop app packages Electron and a bundled CPython 3.12.16 engine communicating over loopback (preferring port 47821) with per-launch token checks. Community builds are ad-hoc signed and not notarized by Apple, so Gatekeeper may block first launch until you verify the SHA-256 digest and approve the app in System Settings.',
    highlights: [
      'Homebrew cask and scripts/install-macos.sh both verify SHA-256 hashes before installing',
      'In-app updater checks SHA-256 and signature integrity while keeping ~/DroneLab_Workspace intact',
      'No Apple Developer notarization required to run Web Studio at dronelab-web.lucaf.me',
    ],
  },
]

export interface FlightControlItem {
  keys: string[]
  action: string
  note?: string
}

export const FLIGHT_CONTROLS: FlightControlItem[] = [
  { keys: ['W', 'A', 'S', 'D'], action: 'Pitch & roll', note: 'Arrow keys also work; surge & steer on marine craft' },
  { keys: ['Q', 'E'], action: 'Yaw left / right', note: 'Differential steering on surface vessels' },
  { keys: ['Space', 'Shift'], action: 'Climb / descend', note: 'Heave for ROVs; pump & trim for gliders' },
  { keys: ['M'], action: 'Toggle manual control' },
  { keys: ['H'], action: 'Hover hold' },
  { keys: ['R'], action: 'Reset flight' },
  { keys: ['B'], action: 'Trigger a mid-flight incident' },
]

export const INSTALL_COMMANDS = {
  homebrew: `brew tap lucialuka/dronelab https://github.com/lucialuka/DroneLab.git
brew install --cask lucialuka/dronelab/dronelab`,
  curlForTag(tag: string): string {
    const safeTag = /^v?\d+\.\d+\.\d+(-[\w.]+)?$/.test(tag.trim())
      ? tag.trim().startsWith('v')
        ? tag.trim()
        : `v${tag.trim()}`
      : 'v1.4.1'
    return `curl -fsSL https://raw.githubusercontent.com/lucialuka/DroneLab/${safeTag}/scripts/install-macos.sh | /bin/bash`
  },
} as const
