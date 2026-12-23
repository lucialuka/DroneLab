# Deploying DroneLab to `dronelab.lucaf.me`

DroneLab uses a **split architecture** so your secret API keys (`NVIDIA_API_KEY`, `OPENROUTER_API_KEY`, optional `GOOGLE_MAPS_API_KEY`) are **never** pushed to GitHub or shipped in browser JavaScript:

- **Frontend (`frontend/`)** → Static Vite + React + Three.js bundle hosted on **GitHub Pages** at `https://dronelab.lucaf.me`.
- **Backend (`backend/`)** → Hardened FastAPI + WebSocket + PyTorch (CPU) container hosted on **Render**, **Fly.io**, or **Railway** at `https://api.dronelab.lucaf.me` with `DRONELAB_PUBLIC_MODE=1`.

Visitors get free, rate-limited access to the collaborative AI triad:
- **Nemotron Ultra** (`Physics & Math`) via `NVIDIA_API_KEY` (with OpenRouter `:free` fallback)
- **Meta Muse Ember 1.1** (`3D World & Hazards`) via `OPENROUTER_API_KEY`
- **DeepSeek-V4.1-Flash** (`Specs & Analysis`) via `OPENROUTER_API_KEY`

---

## 1. Deploy the Backend (`api.dronelab.lucaf.me`)

Pick **one** hosting provider. All configs are included in the repo root.

### Option A: Render (Blueprint)
1. Push this repo to `lucialuka/DroneLab`.
2. In Render Dashboard → **New + → Blueprint**, select `lucialuka/DroneLab` (auto-reads `render.yaml`).
3. Set the secret environment variables in Render (marked `sync: false`, never committed):
   - `NVIDIA_API_KEY` = your NVIDIA key
   - `OPENROUTER_API_KEY` = your OpenRouter key
   - `GOOGLE_MAPS_API_KEY` = *(optional)*
4. Deploy and wait until `https://<your-render-service>.onrender.com/api/health` returns `{"status": "ok", "public_mode": true, ...}`.
5. Under **Settings → Custom Domains**, add `api.dronelab.lucaf.me`.

> Note: Render free tier spins down after ~15 minutes idle (first request wakes it in ~30–60s). Use Starter or Fly.io if you want faster wake-up.

### Option B: Fly.io
1. Install `flyctl` and run `fly launch --no-deploy` (keeping `fly.toml`).
2. Set secrets strictly on Fly (never in Git):
   ```bash
   fly secrets set NVIDIA_API_KEY="..." OPENROUTER_API_KEY="..."
   ```
3. Deploy:
   ```bash
   fly deploy
   ```
4. Add custom domain certificate:
   ```bash
   fly certs add api.dronelab.lucaf.me
   ```

### Option C: Railway
1. Create a new project from `lucialuka/DroneLab` (Railway detects `Dockerfile`).
2. Set environment variables:
   - `DRONELAB_PUBLIC_MODE=1`
   - `CORS_ORIGINS=https://dronelab.lucaf.me,https://lucialuka.github.io`
   - `NVIDIA_API_KEY=...`
   - `OPENROUTER_API_KEY=...`
3. Add custom domain `api.dronelab.lucaf.me` in Railway Networking settings.

---

## 2. Configure DNS for `lucaf.me`

Add these two records at your DNS provider for `lucaf.me`:

| Type | Name | Target |
| :--- | :--- | :--- |
| `CNAME` | `dronelab` | `lucialuka.github.io` |
| `CNAME` | `api.dronelab` | `<your-render/fly/railway-hostname>` |

*(If using Cloudflare DNS, set `dronelab` to DNS-only / grey cloud while GitHub Pages provisions TLS, then verify HTTPS.)*

---

## 3. Enable GitHub Pages (`dronelab.lucaf.me`)

1. In GitHub → `lucialuka/DroneLab` → **Settings → Secrets and variables → Actions → Variables**:
   - Add a **Repository Variable** (NOT a secret — this URL is public):
     - Name: `VITE_API_BASE_URL`
     - Value: `https://api.dronelab.lucaf.me`
2. In **Settings → Pages**:
   - **Source**: `GitHub Actions`
   - **Custom domain**: `dronelab.lucaf.me`
   - Enable **Enforce HTTPS** once DNS resolves.
3. Push to `main` (or manually trigger **Actions → Deploy Frontend to GitHub Pages**).
   - `frontend/public/CNAME` and `frontend/public/.nojekyll` are automatically copied into `dist/`.
   - The workflow runs `npx tsc --noEmit`, builds with `VITE_API_BASE_URL`, checks `dist/` for leaked API key prefixes, and deploys.

---

## 4. What `DRONELAB_PUBLIC_MODE=1` Protects

When enabled on the hosted backend:
- **Zero key exposure**: Raw API keys never leave the server; even masked key prefixes (`nvapi-***`, `sk-or-***`) are stripped from `/api/health` and `/api/ai/status`.
- **No key-hijack / SSRF**: `PUT /api/ai/config` returns `403`, BYOK/OAuth routes return `403`, and `nvidia`/`openrouter` base URLs are locked to their official endpoints.
- **Triad-only AI routing**: Visitors can only use the 3 configured free Triad models (`Nemotron Ultra`, `Meta Muse Ember 1.1`, `DeepSeek-V4.1-Flash`), never arbitrary paid models.
- **Rate limiting & prompt cap**: Per-IP sliding-window limits (`AI_RATE_LIMIT_PER_MIN=12`, `AI_RATE_LIMIT_PER_DAY=120`, `AI_TEST_RATE_LIMIT_PER_MIN=6`, `AI_MAX_PROMPT_CHARS=6000`).
- **Admin endpoints disabled**: Local folder browsing (`/api/models/connect-folder`), SSH execution (`/api/ssh/*`), server-side HF downloads (`/api/models/hf/download`), and shared dataset wipe (`DELETE /api/dataset/clear`) all return `403`.
- **Restricted CORS**: Only `https://dronelab.lucaf.me`, `https://lucialuka.github.io`, and localhost dev origins are permitted by default (override via `CORS_ORIGINS`).
- **Hidden server paths**: Local filesystem paths (`dronelab_home`, `models_dir`, `datasets_dir`, `workspace`) are omitted from `/api/health`.
- **Optional spend limits**: Set monthly/daily budget caps directly in your NVIDIA NIM / OpenRouter dashboards as an extra safety net.

---

## 5. Verification Checklist

After deploying, verify:
- [ ] `curl https://api.dronelab.lucaf.me/api/health` returns `"public_mode": true`, `configured: true` for `nvidia` & `openrouter`, and `masked: ""` (no key prefixes, no filesystem paths).
- [ ] `curl -X PUT https://api.dronelab.lucaf.me/api/ai/config -H 'Content-Type: application/json' -d '{}'` returns `403`.
- [ ] Opening `https://dronelab.lucaf.me` shows `ENV OK` next to **Nemotron Ultra**, **Meta Muse Ember 1.1**, and **DeepSeek-V4.1-Flash**, with no BYOK/OAuth tabs.
- [ ] WebSocket telemetry connects over `wss://api.dronelab.lucaf.me/ws/sim`.

---

## Desktop App (macOS — v1.0.1)

Prefer a native app over the browser? Download the `v1.0.1` `.dmg` (`desktop-v1.0.1`) for [Apple Silicon (`arm64`)](https://github.com/lucialuka/DroneLab/releases/latest/download/DroneLab-macOS-arm64.dmg) or [Mac Intel (`x64`)](https://github.com/lucialuka/DroneLab/releases/latest/download/DroneLab-macOS-x64.dmg). It uses the same pure black + Anthropic series typography as the web studio and can attach to a local `./start.sh` server, manage its own local workspace, or open the hosted studio at `https://dronelab.lucaf.me`. See [DESKTOP.md](DESKTOP.md).
