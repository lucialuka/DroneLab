# Deploying DroneLab to `dronelab-web.lucaf.me`

The live studio is **`https://dronelab-web.lucaf.me`**. DNS for that hostname currently points at the **Railway** service. That container now serves both:

- the Vite + React studio UI at `/`
- the FastAPI + WebSocket backend at `/api` and `/ws`

GitHub Pages can publish the same UI as a static mirror. Pages cannot run the physics backend, so a Pages build must call the Railway host.

Secret API keys (`NVIDIA_API_KEY`, `OPENROUTER_API_KEY`, optional `GOOGLE_MAPS_API_KEY`) stay on the server. They are never pushed to GitHub or shipped in browser JavaScript.

---

## 1. Railway (live host)

1. Railway builds the repo `Dockerfile`.
2. The image builds `frontend/` and starts FastAPI with `DRONELAB_UI_DIR` pointing at that bundle.
3. Custom domain: `dronelab-web.lucaf.me`.
4. Environment:
   - `DRONELAB_PUBLIC_MODE=1`
   - `CORS_ORIGINS=https://dronelab-web.lucaf.me,https://lucaf.me,https://lucialuka.github.io` (optional; defaults already include these)
   - `NVIDIA_API_KEY=...`
   - `OPENROUTER_API_KEY=...`

Because the UI and API share this origin, the production frontend uses relative `/api` and `/ws` URLs. No separate `api.` hostname is required.

---

## 2. DNS for `lucaf.me`

| Type | Name | Target |
| :--- | :--- | :--- |
| `CNAME` | `dronelab-web` | the Railway hostname for this service |

Keep this record pointed at Railway while Railway is the live host. GitHub Pages can still deploy to `https://lucialuka.github.io/DroneLab/`; that static build calls `https://dronelab-web.lucaf.me` for the API.

If you later move the custom domain to GitHub Pages, add a second hostname for Railway (for example `api.dronelab-web.lucaf.me`) and set the Pages variable `VITE_API_BASE_URL` to that API host.

---

## 3. GitHub Pages (optional static mirror)

1. In GitHub → `lucialuka/DroneLab` → **Settings → Pages**:
   - **Source**: `GitHub Actions`
   - **Custom domain**: leave this empty while `dronelab-web.lucaf.me` points at Railway. Do not set it to a `*.up.railway.app` hostname.
2. Optional repository variable `VITE_API_BASE_URL`. If unset, the workflow builds with `https://dronelab-web.lucaf.me`.
3. Push to `main` or run **Actions → Deploy Frontend to GitHub Pages**.
   - `frontend/public/CNAME` is `dronelab-web.lucaf.me`.
   - The workflow typechecks, builds, checks `dist/` for leaked API key prefixes, and deploys.

The live site remains `https://dronelab-web.lucaf.me` on Railway. GitHub Pages is a static mirror at `https://lucaf.me/DroneLab/` and still needs the Railway backend for `/api` and `/ws`. The Pages build uses base path `/DroneLab/` so scripts, textures, and the Draco decoder load from that folder.

---

## 4. What `DRONELAB_PUBLIC_MODE=1` Protects

When enabled on the hosted backend:
- **Zero key exposure**: Raw API keys never leave the server; even masked key prefixes (`nvapi-***`, `sk-or-***`) are stripped from `/api/health` and `/api/ai/status`.
- **No key-hijack / SSRF**: `PUT /api/ai/config` returns `403`, BYOK/OAuth routes return `403`, and `nvidia`/`openrouter` base URLs are locked to their official endpoints.
- **Triad-only AI routing**: Visitors can only use the 3 configured free Triad models (`Nemotron Ultra`, `Meta Muse Ember 1.1`, `DeepSeek-V4.1-Flash`), never arbitrary paid models.
- **Rate limiting & prompt cap**: Per-IP sliding-window limits (`AI_RATE_LIMIT_PER_MIN=12`, `AI_RATE_LIMIT_PER_DAY=120`, `AI_TEST_RATE_LIMIT_PER_MIN=6`, `AI_MAX_PROMPT_CHARS=6000`).
- **Admin endpoints disabled**: Local folder browsing (`/api/models/connect-folder`), SSH execution (`/api/ssh/*`), server-side HF downloads (`/api/models/hf/download`), and shared dataset wipe (`DELETE /api/dataset/clear`) all return `403`.
- **Restricted CORS**: Only `https://dronelab-web.lucaf.me`, `https://dronelab.lucaf.me`, `https://lucaf.me`, `https://lucialuka.github.io`, and localhost dev origins are permitted by default (override via `CORS_ORIGINS`).
- **Hidden server paths**: Local filesystem paths (`dronelab_home`, `models_dir`, `datasets_dir`, `workspace`) are omitted from `/api/health`.
- **Optional spend limits**: Set monthly/daily budget caps directly in your NVIDIA NIM / OpenRouter dashboards as an extra safety net.

---

## 5. Verification Checklist

After deploying, verify:
- [ ] `curl https://dronelab-web.lucaf.me/` returns the studio HTML, not `{"detail":"Not Found"}`.
- [ ] `curl https://dronelab-web.lucaf.me/api/health` returns `"public_mode": true`.
- [ ] `curl -X PUT https://dronelab-web.lucaf.me/api/ai/config -H 'Content-Type: application/json' -d '{}'` returns `403`.
- [ ] Opening `https://dronelab-web.lucaf.me` loads the studio and talks to `/api/health` on the same host.
- [ ] WebSocket telemetry connects over `wss://dronelab-web.lucaf.me/ws/sim`.

---

## Desktop App (macOS — v1.1.1)

Prefer a native app over the browser? Download the `v1.1.1` `.dmg` (`desktop-v1.1.1`) for [Apple Silicon (`arm64`)](https://github.com/lucialuka/DroneLab/releases/latest/download/DroneLab-macOS-arm64.dmg) or [Mac Intel (`x64`)](https://github.com/lucialuka/DroneLab/releases/latest/download/DroneLab-macOS-x64.dmg). It uses the same pure black + Anthropic series typography as the web studio and can attach to a local `./start.sh` server, manage its own local workspace, or open the hosted studio at `https://dronelab-web.lucaf.me`. See [DESKTOP.md](DESKTOP.md).
