export const GUIDE_SEEN_STORAGE_KEY = 'dronelab_guide_seen_v2'

export type GuideChapterId =
  | 'quick-start'
  | 'drone-catalog'
  | 'battery-thermal'
  | 'world-earth'
  | 'rl-compute'
  | 'reward-models'
  | 'remote-ssh'
  | 'lucia-mcp'

export type GuideActionTarget = 'device' | 'world' | 'train' | 'dataset' | 'lucia' | 'map'

export interface GuideStepItem {
  title: string
  detail: string
  badge?: string
}

export interface GuideCardItem {
  title: string
  body: string
  tag?: string
  tone?: 'default' | 'emerald' | 'amber' | 'rose' | 'cyan' | 'accent'
}

export interface GuideShortcutItem {
  keys: string
  action: string
  note?: string
}

export interface GuideTableRow {
  col1: string
  col2: string
  col3: string
  tone?: 'default' | 'emerald' | 'amber' | 'rose' | 'cyan'
}

export interface GuideCodeTab {
  id: string
  label: string
  filename: string
  code: string
  note?: string
}

export interface GuideCallout {
  tone: 'tip' | 'sim2real' | 'warning'
  title: string
  body: string
}

export interface GuideChapter {
  id: GuideChapterId
  number: number
  shortTitle: string
  title: string
  subtitle: string
  readTime: string
  category: string
  highlights: string[]
  steps?: GuideStepItem[]
  cards?: GuideCardItem[]
  shortcuts?: GuideShortcutItem[]
  table?: {
    caption: string
    headers: [string, string, string]
    rows: GuideTableRow[]
  }
  codeTabs?: {
    caption: string
    tabs: GuideCodeTab[]
  }
  callout?: GuideCallout
  action?: {
    label: string
    description: string
    target: GuideActionTarget
  }
}

export const GUIDE_CHAPTERS: GuideChapter[] = [
  {
    id: 'quick-start',
    number: 1,
    shortTitle: 'Quick Start',
    title: 'Welcome & Quick Start (3-Minute First Flight)',
    subtitle:
      'Go from zero to a physics-accurate flight and live RL training run in three steps: pick a Drone, configure a World, and launch Train.',
    readTime: '2 min',
    category: 'Foundations',
    highlights: ['3-Step Pipeline', 'Live 3D Viewport', 'Keyboard Flight', 'Instant Reset'],
    steps: [
      {
        title: '1. Choose or Import a Drone (Device)',
        badge: '30 sec',
        detail:
          'Open the Device tab on the top bar to pick a calibrated real-world drone (multirotor, FPV, heavy-lift, VTOL, or custom CAD/URDF). Its mass, inertia, battery pack, and onboard NPU/GPU chip load automatically.',
      },
      {
        title: '2. Select a World & Earth Location (World)',
        badge: '45 sec',
        detail:
          'Switch to World to pick a physics testbed, build a procedural obstacle course, or enter any latitude/longitude on Earth to hydrate real elevation, ambient temperature, wind, solar heating, and 3D buildings.',
      },
      {
        title: '3. Pick a Reward Profile & Start RL (Train)',
        badge: '60 sec',
        detail:
          'Open Train, choose a tailored reward profile (Hover, Racing, Waypoint, Delivery, Inspection, Avoidance, Recovery, or Endurance), pick a hardware-compatible RL model, and press Start Online RL in the top bar.',
      },
    ],
    shortcuts: [
      { keys: 'WASD / Arrows', action: 'Pitch & Roll', note: 'Or Free-Fly camera movement' },
      { keys: 'Space / Shift', action: 'Throttle Up / Down', note: 'Climb & descend' },
      { keys: 'Q / E', action: 'Yaw Left / Right', note: 'Rotate heading' },
      { keys: 'M', action: 'Manual Override', note: 'Locks human flight & records BC demos' },
      { keys: 'H', action: 'Hover Hold', note: 'Stabilizes altitude & attitude' },
      { keys: 'R', action: 'Reset Episode', note: 'Returns drone to spawn immediately' },
      { keys: 'B', action: 'Trigger Incident', note: 'Injects wind gust, bird strike, or fault' },
      { keys: '?', action: 'Open User Guide', note: 'Jump back to this guide anytime' },
    ],
    cards: [
      {
        title: 'Viewport Camera Modes',
        tag: 'Top-Left HUD',
        tone: 'cyan',
        body: 'Switch seamlessly between Orbit (inspect airframe), Chase (follow flight), FPV (onboard camera view), Top (tactical map), and Free-Fly (WASD + mouse look). Toggle PIP for a live FPV picture-in-picture.',
      },
      {
        title: 'Shaders & Physics Gizmos',
        tag: 'Visual Inspection',
        tone: 'accent',
        body: 'Swap between PBR, Wireframe, Contour, and Thermal shaders. Enable CoM, Inertia, Thrust vectors, Velocity, LiDAR rays, Trajectory Trail, and Caliper overlays without pausing simulation.',
      },
    ],
    callout: {
      tone: 'tip',
      title: 'Human-in-the-Loop Teaching',
      body: 'Press M during RL training to take over flight with your keyboard. DroneLab records your corrective maneuvers as Behavioral Cloning (BC) demonstrations and blends them straight into the policy.',
    },
    action: {
      label: 'Start Step 1: Open Device',
      description: 'Browse calibrated drones or drop in your own CAD/URDF model.',
      target: 'device',
    },
  },
  {
    id: 'drone-catalog',
    number: 2,
    shortTitle: 'Drone & CAD',
    title: 'Choosing or Importing a Drone',
    subtitle:
      'Start from real-world open-source drones with authentic 3D shapes and calibrated flight physics, or import your own CAD and robotics files.',
    readTime: '2 min',
    category: 'Vehicle Setup',
    highlights: ['Open-Source Catalog', 'URDF / SDF / MJCF / STEP / USD', 'Propulsion Tuning'],
    cards: [
      {
        title: 'Real 3D Shapes + Calibrated Physics',
        tag: 'Built-in Catalog',
        tone: 'cyan',
        body: 'Search and filter platforms across Multirotor (nano, 3"–7" FPV, cinewhoop, enterprise, coaxial heavy-lift), VTOL & Fixed-Wing, Legged, Rover, and Marine. Every vehicle ships with matched mass, inertia tensor, rotor layout, drag, and flight-stack control defaults.',
      },
      {
        title: 'Import Custom CAD & Robotics Models',
        tag: 'Universal Importer',
        tone: 'accent',
        body: 'Click Import CAD / Model in the Device panel to load URDF, SDF, MJCF, STL, OBJ, GLB/GLTF, STEP, USD, or PX4 airframe specs. DroneLab automatically infers bounding geometry, mass properties, and actuator placement.',
      },
      {
        title: 'Flight Manual Parameter Extraction',
        tag: 'PDF & Specs',
        tone: 'emerald',
        body: 'Upload a PDF datasheet or spec sheet to extract mass, wheelbase, battery chemistry, motor KV, and endurance ratings directly into the active drone model with source citations.',
      },
      {
        title: 'Propulsion & Control Mode Tuning',
        tag: 'Airframe Physics',
        tone: 'default',
        body: 'Adjust total mass, payload, CoM offset, motor KV, winding resistance, asymmetric motor spin-up/down lag, and prop diameter/pitch. Choose CTBR (thrust + body rates), Direct Motor, or Attitude control and verify live Hover TWR in the HUD.',
      },
    ],
    steps: [
      {
        title: 'Check Hover TWR before flying',
        badge: 'Target ≥ 2.0',
        detail:
          'A Hover Thrust-to-Weight Ratio (TWR) around 2.0–2.5 gives crisp authority for outdoor wind rejection and incident recovery. Heavy payload configurations below 1.6 TWR will feel sluggish and draw high battery current.',
      },
      {
        title: 'Match the onboard compute chip to your airframe',
        badge: 'Hardware Realism',
        detail:
          'Select your drone’s realistic onboard NPU/GPU (e.g., Jetson Orin Nano 40 TOPS, Orin NX 100 TOPS, Hailo-8 26 TOPS, Qualcomm RB5, or STM32H7 MCU). This sets compute power draw, thermal load, and RL model eligibility.',
      },
    ],
    callout: {
      tone: 'sim2real',
      title: 'Export Back to URDF Anytime',
      body: 'Once you tune your airframe, propulsion, and battery pack, export the full vehicle back to standard URDF directly from the Device panel for downstream Gazebo, Isaac, or PX4 workflows.',
    },
    action: {
      label: 'Open Device Catalog & Importer',
      description: 'Pick a drone family or import URDF, SDF, MJCF, GLB, STEP, or USD.',
      target: 'device',
    },
  },
  {
    id: 'battery-thermal',
    number: 3,
    shortTitle: 'Battery & Thermal',
    title: 'Battery Management & Thermal Physics (Sim2Real)',
    subtitle:
      'Bridge the sim2real gap with realistic LiPo/Li-ion voltage sag, Peukert discharge, cold/hot derating, and a coupled 3-node thermal network.',
    readTime: '3 min',
    category: 'Sim2Real Physics',
    highlights: ['BMS Voltage Sag', 'Peukert Discharge', '3-Node Thermal RC', 'Compute Throttling'],
    cards: [
      {
        title: 'High-Fidelity Battery Management (BMS)',
        tag: 'LiPo · LiHV · Li-ion · LiFePO4',
        tone: 'emerald',
        body: 'Models non-linear Open-Circuit Voltage OCV(SoC), temperature & State-of-Health dependent internal resistance R_int(T, SoC, SoH), Peukert high-C capacity drop, and real terminal voltage sag (V_term = OCV − I·R_int) that directly reduces peak rotor RPM and thrust.',
      },
      {
        title: 'Node 1: Motor Windings & ESC',
        tag: 'Copper I²R + Propwash',
        tone: 'amber',
        body: 'Tracks copper winding and ESC switching losses cooled by rotor propwash and forward airspeed. Sustained high-current hovers or thin high-altitude air push winding temps up, triggering torque derating and burnout risk.',
      },
      {
        title: 'Node 2: Battery Pack Thermal State',
        tag: 'Cold & Hot Derating',
        tone: 'cyan',
        body: 'Couples internal I²R Joule heating with ambient air and solar irradiance. Below 10°C, internal resistance spikes and usable capacity shrinks; above 55–65°C, BMS thermal protection caps discharge current.',
      },
      {
        title: 'Node 3: Onboard Compute (NPU / GPU / SoC)',
        tag: 'Thermal Throttling',
        tone: 'rose',
        body: 'Computes junction temperature Tj from active RL model size, FLOPs, quantization (FP16/INT8), inference Hz, camera/LiDAR load, and heatsink cooling. Crossing the throttle threshold drops effective TOPS and injects real latency into the control loop.',
      },
    ],
    table: {
      caption: 'Live Viewport HUD Battery & Thermal Indicators',
      headers: ['Telemetry Signal', 'Nominal Range', 'Warning / Failsafe Action'],
      rows: [
        {
          col1: 'Battery SoC & Failsafe',
          col2: 'Nominal (> 30% SoC)',
          col3: 'LOW (≤30%) → RTL (≤20%) → CRITICAL / Cutoff (≤10%)',
          tone: 'emerald',
        },
        {
          col1: 'Motor Winding Temp',
          col2: '< 75 °C nominal',
          col3: '75–95 °C warm warning · > 95 °C thrust derating',
          tone: 'amber',
        },
        {
          col1: 'Battery Pack Temp',
          col2: '15–45 °C optimal',
          col3: '< 10 °C cold sag · > 55 °C hot current limit',
          tone: 'cyan',
        },
        {
          col1: 'Compute SoC / NPU Tj',
          col2: '< 75 °C full TOPS',
          col3: 'THROTTLED badge → effective TOPS drops, latency rises',
          tone: 'rose',
        },
      ],
    },
    callout: {
      tone: 'sim2real',
      title: 'Why Thermal Throttling Matters for RL Policies',
      body: 'A policy trained only at 0 ms latency can oscillate or crash on a real drone when hot desert air throttles its Jetson NPU mid-flight. Training with coupled thermal + BMS physics teaches policies to conserve energy and stay stable under rising inference delay.',
    },
    action: {
      label: 'Inspect Power & Thermal Settings',
      description: 'Configure battery chemistry, cells (S/P), C-rating, and cooling profile.',
      target: 'device',
    },
  },
  {
    id: 'world-earth',
    number: 4,
    shortTitle: 'World & Earth',
    title: 'World & Global Earth Thermal Conditions',
    subtitle:
      'Fly anywhere on Earth with location-accurate elevation, air density, real weather, solar irradiance, wind shear, hazards, and 3D terrain.',
    readTime: '2 min',
    category: 'Environment',
    highlights: ['Any Lat/Lon on Earth', 'Air Density & Solar Load', '3D Cities & Terrain', 'Dynamic Incidents'],
    steps: [
      {
        title: 'Pick a Preset, Build a Course, or Choose Any Coordinate on Earth',
        badge: 'Global Coverage',
        detail:
          'In the World tab, load a curated environment preset, generate a procedural Pillars/Slalom/Corridor/Urban Canyon course, or launch the 3D Globe Picker to select any bounding box or latitude/longitude on Earth.',
      },
      {
        title: 'Hydrate Live Earth Thermal & Atmospheric Conditions',
        badge: 'Online + Offline Physics',
        detail:
          'DroneLab resolves elevation, ISA lapse-rate air density (kg/m³), ambient temperature (°C), humidity, wind vector, surface albedo, and solar zenith irradiance — using live Open-Meteo data when online and a physics-grade global climate fallback offline.',
      },
      {
        title: 'Configure Weather, Solar Time & Dynamic Hazards',
        badge: 'Stress Testing',
        detail:
          'Toggle Clear, Overcast, Fog, Rain, or Night ops, scrub solar time-of-day in the HUD, and arm dynamic incidents (wind microbursts, bird strikes, dropped objects, motor failure, GPS jamming) triggered on schedule or on-demand via key B.',
      },
    ],
    cards: [
      {
        title: 'High-Altitude & Climate Effects',
        tag: 'Physics Coupled',
        tone: 'cyan',
        body: 'Flying in Denver or the Alps lowers air density ρ, demanding higher rotor RPM and more battery amps just to hover. Desert noon sunlight adds radiative heat directly to the battery and compute enclosure.',
      },
      {
        title: 'Real-World 3D Scenes & A* Routing',
        tag: 'OSM + Photorealistic 3D',
        tone: 'emerald',
        body: 'Switch between Reconstructed 3D (OSM buildings + elevation DEM) and Google Photorealistic 3D Tiles. Open the HUD Navigation drawer to click-add waypoints on the 3D map and compute A* road-snapped flight corridors.',
      },
    ],
    callout: {
      tone: 'tip',
      title: 'Check the Collision & Road Overlays',
      body: 'In any real-world scene, toggle Collision in the top viewport bar to visualize the exact 3D obstacle envelopes your LiDAR and physics engine collide against.',
    },
    action: {
      label: 'Open World & Globe Picker',
      description: 'Select Earth coordinates, thermal weather conditions, or 3D courses.',
      target: 'world',
    },
  },
  {
    id: 'rl-compute',
    number: 5,
    shortTitle: 'RL & Compute',
    title: 'RL Training, Hardware Realism & Onboard Compute Budget',
    subtitle:
      'Pick from models ranked largest to smallest, stay protected by strict hardware realism validation, and enforce realistic per-task NPU/GPU budgets.',
    readTime: '3 min',
    category: 'Training & Realism',
    highlights: ['Largest → Smallest Models', 'Realism Rejection', 'Per-Task Compute Cap', 'Instant Stop & Reset'],
    cards: [
      {
        title: 'Models Ranked Largest → Smallest',
        tag: 'Clear Selection',
        tone: 'cyan',
        body: 'Every available RL architecture and foundation adapter (from 1.5B–1.7B edge LLMs down to compact sub-1M TCN, LiDAR CNN, GRU, and ultra-low-latency Edge MLP policies) is listed strictly from largest parameter count to smallest with a plain 1-line summary.',
      },
      {
        title: 'Strict Hardware Realism Validation',
        tag: 'Zero Fake Sim2Real',
        tone: 'rose',
        body: 'DroneLab blocks unrealistic combinations before training starts — for example, trying to run a 1.5B model on a low-TOPS MCU or insufficient VRAM, exceeding your control-loop period, or blowing the drone’s compute power budget. Each rejection explains the exact bottleneck and compatible models.',
      },
      {
        title: 'Per-Task Onboard NPU/GPU Compute Budget',
        tag: 'Local & Remote SSH',
        tone: 'amber',
        body: 'Even when parallelizing many training environments on a workstation or remote GPU cluster, each individual drone task is strictly capped to the effective TOPS, memory, and inference latency floor of its onboard chip — dynamically scaled by thermal throttling.',
      },
      {
        title: 'Immediate Stop Training & Clean Reset',
        tag: 'Predictable Control',
        tone: 'emerald',
        body: 'Pressing Stop Training in the top bar or Train panel immediately cancels the active local or remote SSH training loop, halts playback, and resets the drone pose and live episode telemetry cleanly back to ready state.',
      },
    ],
    steps: [
      {
        title: 'Verify green realism compatibility',
        badge: 'Before Start',
        detail:
          'Check the onboard compute budget card in Train (and the live TOPS/ms line in the Viewport HUD). If a model is flagged incompatible, either choose a leaner policy (like Edge MLP / LiDAR CNN / SmolLM2) or upgrade the drone’s onboard chip in Device.',
      },
      {
        title: 'Use Domain Randomization for real-world transfer',
        badge: 'Sim2Real Boost',
        detail:
          'Enable Standard or Aggressive Domain Randomization in Train to vary wind, mass, battery sag, motor lag, and action delay across episodes — producing policies that hold steady outdoors.',
      },
    ],
    callout: {
      tone: 'warning',
      title: 'Why Realistic Rejection Saves Weeks of Field Crashes',
      body: 'A 1.5B parameter policy on a 0.05 TOPS flight controller can never run at 50 Hz in reality. Catching VRAM, TOPS, latency, and TDP mismatches inside DroneLab guarantees every policy you train is deployable on your target drone.',
    },
    action: {
      label: 'Open Train & Model Selector',
      description: 'Compare ranked RL models, onboard compute budgets, and launch training.',
      target: 'train',
    },
  },
  {
    id: 'reward-models',
    number: 6,
    shortTitle: 'Reward Models',
    title: 'Tailored Reward Models for Every Mission',
    subtitle:
      'Select a physics-grounded reward profile tailored to your exact training case, tune named component weights, and inspect live per-term breakdowns.',
    readTime: '2 min',
    category: 'Reward Shaping',
    highlights: ['8 Mission Profiles', 'Battery & Thermal Terms', 'Component Weights', 'Live Breakdown'],
    table: {
      caption: 'Built-in Tailored Reward Profiles',
      headers: ['Training Case', 'Primary Objective', 'Sim2Real Guardrails'],
      rows: [
        {
          col1: 'Precision Hover',
          col2: 'Tight position & attitude station-keeping',
          col3: 'Low-jerk control + hover battery efficiency',
          tone: 'emerald',
        },
        {
          col1: 'High-Speed Racing',
          col2: 'Forward track velocity & slalom gate traversal',
          col3: 'Gate clearance + motor/ESC thermal headroom',
          tone: 'amber',
        },
        {
          col1: 'Waypoint Navigation',
          col2: 'Autonomous path tracking & arrival precision',
          col3: 'Energy-per-meter efficiency + obstacle clearance',
          tone: 'cyan',
        },
        {
          col1: 'Payload Delivery',
          col2: 'Smooth transport & gentle precision touchdown',
          col3: 'Sway damping, accel caps & battery reserve margin',
          tone: 'default',
        },
        {
          col1: 'Infrastructure Inspection',
          col2: 'Standoff radius lock & camera yaw on target',
          col3: 'Wind rejection + steady angular rates',
          tone: 'cyan',
        },
        {
          col1: 'Obstacle Avoidance',
          col2: 'Cluttered urban/forest navigation',
          col3: 'LiDAR clearance barrier + compute-latency stability',
          tone: 'amber',
        },
        {
          col1: 'Fault & Wind Recovery',
          col2: 'Emergency upright recovery & survival',
          col3: 'Degraded landing under motor/battery faults',
          tone: 'rose',
        },
        {
          col1: 'Long-Range Endurance',
          col2: 'Wh/km range optimization',
          col3: 'C-rate smoothing, voltage-sag & thermal safety',
          tone: 'emerald',
        },
      ],
    },
    steps: [
      {
        title: 'Choose the mission profile that matches your task',
        badge: 'One Click',
        detail:
          'Each profile pre-configures sensible defaults across Task, Safety, Energy, Thermal, and Smoothness categories — plus shaping targets like target speed, minimum clearance, SoC reserve %, and max temperature °C.',
      },
      {
        title: 'Fine-tune component weights & preview before running',
        badge: 'Transparent Math',
        detail:
          'Adjust any component slider to shift policy priorities (for instance, increasing obstacle clearance or thermal penalty) and inspect the live per-component breakdown so you always know why the policy earned or lost reward.',
      },
    ],
    callout: {
      tone: 'tip',
      title: 'Combine Tailored Rewards with BYOD Datasets',
      body: 'Already have real flight logs (CSV, Parquet, JSONL, LeRobot)? Upload them in Dataset → BYOD and mix offline flight data alongside your online tailored reward signal.',
    },
    action: {
      label: 'Configure Reward Profile',
      description: 'Pick a mission profile and tune per-component reward weights.',
      target: 'train',
    },
  },
  {
    id: 'remote-ssh',
    number: 7,
    shortTitle: 'Remote SSH',
    title: 'Remote SSH Training & Simulation (0% Local Compute)',
    subtitle:
      'Offload 100% of physics stepping and RL training to a remote Linux GPU server while live telemetry, 3D motion, and checkpoints stream back smoothly.',
    readTime: '2 min',
    category: 'Remote Compute',
    highlights: ['100% Remote Execution', '0% Local Compute', 'Live Telemetry Stream', 'Instant Remote Stop'],
    steps: [
      {
        title: 'Enter your remote SSH server details in Train',
        badge: 'Key or Password',
        detail:
          'Expand Remote SSH Execution in the Train panel and provide host, port, username, private key (file path or pasted key) or password, remote working directory, Python binary, and GPU IDs (e.g., CUDA_VISIBLE_DEVICES=0).',
      },
      {
        title: 'Verify connectivity & enable Remote Execution mode',
        badge: 'Test SSH',
        detail:
          'Click Test SSH to verify GPU hardware, Python, and PyTorch on the remote host. When connected, a live emerald "Remote SSH · 0% Local" badge appears in both the TopBar and the 3D Viewport HUD.',
      },
      {
        title: 'Run, watch live in 3D, and stop cleanly anytime',
        badge: 'Zero Local Load',
        detail:
          'All simulation physics, rollouts, and gradient updates execute strictly on the remote machine. Live frames, battery/thermal states, and checkpoints stream back automatically — and Stop Training kills the remote PID and resets the viewport immediately.',
      },
    ],
    cards: [
      {
        title: 'Same Onboard Realism on Remote GPUs',
        tag: 'Consistent Sim2Real',
        tone: 'emerald',
        body: 'Remote CUDA GPUs speed up parallel episode collection, while every single drone episode still enforces the exact onboard NPU/GPU TOPS, VRAM, latency floor, and thermal throttling of your target drone.',
      },
      {
        title: 'Automatic Artifact & Dataset Sync',
        tag: 'Pull Anytime',
        tone: 'cyan',
        body: 'Trained checkpoints, episode metrics, and rollout datasets sync back to your local DroneLab workspace so you can evaluate policies locally, inspect transitions in Dataset, or export edge ONNX/INT8 models.',
      },
    ],
    callout: {
      tone: 'tip',
      title: 'Verify Zero Local Compute at a Glance',
      body: 'Whenever Remote SSH mode is active, both the TopBar and the Viewport 3D HUD display the green Remote SSH (0% local compute) badge. Click the TopBar badge anytime to jump straight to your SSH connection panel.',
    },
    action: {
      label: 'Open Remote SSH Panel',
      description: 'Connect a remote GPU machine for 0% local compute training.',
      target: 'train',
    },
  },
  {
    id: 'lucia-mcp',
    number: 8,
    shortTitle: 'Lucia & MCP',
    title: 'Lucia AI Copilot & MCP Server for AI Agents',
    subtitle:
      'Collaborate directly with Lucia inside DroneLab, or connect external AI agents like Antigravity, Claude Desktop, and Cursor via DroneLab’s MCP server.',
    readTime: '3 min',
    category: 'AI & Automation',
    highlights: ['Built-in Lucia Copilot', 'Standards MCP Server', 'Copy-Paste Configs', 'Full Tool Access'],
    cards: [
      {
        title: 'Lucia AI Copilot (Right Panel)',
        tag: 'Built-in Assistant',
        tone: 'accent',
        body: 'Ask Lucia in plain language to design a custom 5" racing quad, build a 20-obstacle slalom course, inspect battery/thermal bottlenecks, tune reward weights, or diagnose flight crashes. Works across hosted relay, your own API keys, OAuth, local Ollama / LM Studio, and a built-in workspace-aware offline assistant.',
      },
      {
        title: 'External AI Agents via MCP Server',
        tag: 'python -m backend.mcp_server',
        tone: 'cyan',
        body: 'DroneLab exposes a full Model Context Protocol (MCP) server over stdio JSON-RPC. Connect Antigravity, Claude Desktop, Cursor, or Gemini CLI to list/select drones, configure battery & thermal physics, set Earth coordinates, check hardware realism, pick reward profiles, start/stop training, and read live telemetry.',
      },
    ],
    codeTabs: {
      caption: 'MCP Config (backend on :8420)',
      tabs: [
        {
          id: 'antigravity',
          label: 'Antigravity',
          filename: '~/.gemini/antigravity/mcp_config.json',
          note: 'Add under mcpServers in your Antigravity MCP configuration (use your DroneLab venv python path).',
          code: `{
  "mcpServers": {
    "dronelab": {
      "command": "/path/to/DroneLab/backend/.venv/bin/python",
      "args": ["-m", "backend.mcp_server"],
      "cwd": "/path/to/DroneLab",
      "env": {
        "DRONELAB_API_URL": "http://127.0.0.1:8420"
      }
    }
  }
}`,
        },
        {
          id: 'claude',
          label: 'Claude Desktop',
          filename: '~/Library/Application Support/Claude/claude_desktop_config.json',
          note: 'Restart Claude Desktop after saving to see all DroneLab MCP tools in your tool drawer.',
          code: `{
  "mcpServers": {
    "dronelab": {
      "command": "/path/to/DroneLab/backend/.venv/bin/python",
      "args": ["-m", "backend.mcp_server"],
      "cwd": "/path/to/DroneLab",
      "env": {
        "DRONELAB_API_URL": "http://127.0.0.1:8420"
      }
    }
  }
}`,
        },
        {
          id: 'cursor',
          label: 'Cursor',
          filename: '.cursor/mcp.json',
          note: 'Save in your workspace .cursor/mcp.json or global ~/.cursor/mcp.json to let Cursor Agent drive DroneLab.',
          code: `{
  "mcpServers": {
    "dronelab": {
      "command": "/path/to/DroneLab/backend/.venv/bin/python",
      "args": ["-m", "backend.mcp_server"],
      "cwd": "/path/to/DroneLab",
      "env": {
        "DRONELAB_API_URL": "http://127.0.0.1:8420"
      }
    }
  }
}`,
        },
        {
          id: 'cli',
          label: 'CLI / Test',
          filename: 'Terminal',
          note: 'Run the MCP server directly over stdio or point DRONELAB_API_URL to a remote DroneLab backend.',
          code: `cd /path/to/DroneLab
DRONELAB_API_URL=http://127.0.0.1:8420 \\
  python -m backend.mcp_server`,
        },
      ],
    },
    callout: {
      tone: 'tip',
      title: 'Example Prompts for Lucia or External MCP Agents',
      body: 'Try: “Select a heavy-lift hexarotor with a 6S 10000mAh Li-ion pack, set world location to Reykjavik in winter wind, validate Jetson Orin NX with a waypoint navigation reward profile, and start training.”',
    },
    action: {
      label: 'Open Lucia Copilot',
      description: 'Jump to the right-side Lucia panel and send your first prompt.',
      target: 'lucia',
    },
  },
]
