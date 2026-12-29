# Deploying DroneLab

DroneLab splits its public showcase site and its live Web Studio across two separate deployments. Verify active DNS and hosting settings before making changes, as they can differ from the checked-in configuration.

| Surface | URL | Source | Host |
| :--- | :--- | :--- | :--- |
| **Project Page** | `https://lucaf.me/DroneLab/` | `website/` | GitHub Pages |
| **Web Studio App** | `https://dronelab-web.lucaf.me/` | `frontend/` + `backend/` | Railway (`Dockerfile`) |
| **Mac Direct Auto-Download** | `https://lucaf.me/DroneLab/download/` | `website/public/download/` + GitHub Releases | GitHub Pages / Releases |

The Railway container serves both the Vite + React studio UI at `/` and the FastAPI + WebSocket backend at `/api` and `/ws`. GitHub Pages builds only the standalone `website/` project showcase and links visitors to `https://dronelab-web.lucaf.me/` for the live app. The direct latest universal DMG permalink is `https://github.com/lucialuka/DroneLab/releases/latest/download/DroneLab-macOS-universal.dmg`.

Keep server API keys in the hosting provider's secret store, not in Git or frontend build variables. `GOOGLE_MAPS_API_KEY` is used by the server-side tiles proxy. The example environment also supports LucaGate and optional provider keys; see [`.env.example`](../.env.example).

---

## 1. Railway deployment (Web Studio App)

1. Configure Railway to build the repository's `Dockerfile`.
2. The image builds `frontend/` and starts FastAPI with `DRONELAB_UI_DIR` pointing at that bundle.
3. Custom domain: `dronelab-web.lucaf.me` (exclusively on Railway).
4. Environment:
   - `DRONELAB_PUBLIC_MODE=1`
   - `CORS_ORIGINS=https://dronelab-web.lucaf.me,https://lucaf.me,https://lucialuka.github.io` (optional; defaults already include these)
   - Optional provider keys or `LUCAGATE_API_KEY`, depending on the AI connection you configure; see [`.env.example`](../.env.example).
   - Optional `GOOGLE_MAPS_API_KEY` for the server-side Google 3D tiles proxy.

Because the UI and API share this origin, the production frontend uses relative `/api` and `/ws` URLs. No separate `api.` hostname is required.

---

## 2. DNS for `lucaf.me`

| Type | Name | Target |
| :--- | :--- | :--- |
| `CNAME` | `dronelab-web` | the Railway hostname for this service |

Keep `dronelab-web.lucaf.me` pointed at Railway. Do **not** add a `CNAME` file to `website/public/` or set `dronelab-web.lucaf.me` as the GitHub Pages custom domain — that would conflict with Railway.

---

## 3. GitHub Pages (Project Page from `website/`)

1. In GitHub → `lucialuka/DroneLab` → **Settings → Pages**:
   - **Source**: `GitHub Actions`
   - **Custom domain**: leave this empty. The project site inherits `lucaf.me` from the account site (`lucialuka/lucialuka.github.io`) and publishes under `/DroneLab/`. Never set it to `dronelab-web.lucaf.me` or a `*.up.railway.app` hostname.
2. Push changes under `website/**` or `.github/workflows/deploy-pages.yml` to `main`, or run **Actions → Deploy Project Website to GitHub Pages**.
   - The workflow runs from `website/` with `DRONELAB_SITE_BASE=/DroneLab/`, executes `npm ci`, `npx tsc --noEmit`, and `npm run build`, checks `dist/` for leaked API key prefixes, asserts `dist/CNAME` does not exist, verifies `/DroneLab/assets/` asset paths, `dist/assets/dronelab-showcase.gif`, `dist/download/index.html`, and links to `dronelab-web.lucaf.me`, then deploys `website/dist`.

The static page at `https://lucaf.me/DroneLab/download/` automatically starts the universal Mac DMG download (`https://github.com/lucialuka/DroneLab/releases/latest/download/DroneLab-macOS-universal.dmg`) on macOS and lists architecture-specific DMGs, Homebrew tap, curl installer, and checksums. Keep release links and file sizes synced with each release.

### Lowercase `/dronelab` redirect (`lucialuka/lucialuka.github.io`)

GitHub Project Pages paths are case-sensitive to the repository name (`DroneLab`), so `https://lucaf.me/DroneLab/` serves this repo while lowercase `https://lucaf.me/dronelab` resolves to the separate `lucialuka/lucialuka.github.io` user-site repository. To avoid 404s for lowercase links, place this 5-line redirect at `dronelab/index.html` in `lucialuka/lucialuka.github.io`:

```html
<!doctype html>
<meta charset="utf-8">
<meta http-equiv="refresh" content="0; url=/DroneLab/">
<link rel="canonical" href="https://lucaf.me/DroneLab/">
<script>location.replace('/DroneLab/' + location.search + location.hash);</script>
```

---

## 4. What `DRONELAB_PUBLIC_MODE=1` Protects

When enabled on the hosted backend:
- **Key status responses**: The backend does not return raw configured API keys; even masked key prefixes (`nvapi-***`, `sk-or-***`) are stripped from `/api/health` and `/api/ai/status`.
- **Provider configuration restrictions**: `PUT /api/ai/config` returns `403`, BYOK routes return `403`, and `nvidia`/`openrouter` base URLs are locked to their official endpoints.
- **AI routing restrictions**: Public-mode provider configuration is restricted. Lucia and the legacy AI routes have distinct connection paths; inspect [`backend/config.py`](../backend/config.py) and [`.env.example`](../.env.example) for the configured models and relay settings instead of assuming a particular provider or price.
- **Rate limiting & prompt cap**: Defaults are 12 AI requests/minute, 120/day, 6 connection tests/minute, and 6,000 prompt characters. The limiter is in memory and organized by client IP and route bucket; it is not a shared, durable limit across multiple server processes or replicas.
- **Admin endpoints disabled**: Local folder browsing (`/api/models/connect-folder`), SSH execution (`/api/ssh/*`), server-side HF downloads (`/api/models/hf/download`), and shared dataset wipe (`DELETE /api/dataset/clear`) all return `403`.
- **Restricted CORS**: Only `https://dronelab-web.lucaf.me`, `https://dronelab.lucaf.me`, `https://lucaf.me`, `https://lucialuka.github.io`, and localhost dev origins are permitted by default (override via `CORS_ORIGINS`).
- **Hidden server paths**: Local filesystem paths (`dronelab_home`, `models_dir`, `datasets_dir`, `workspace`) are omitted from `/api/health`.
- **Optional spend limits**: Set monthly/daily budget caps directly in your NVIDIA NIM / OpenRouter dashboards as an extra safety net.

---

## 5. Verification Checklist

After deploying, verify both surfaces:

**Railway Web Studio (`https://dronelab-web.lucaf.me/`)**
- [ ] `curl https://dronelab-web.lucaf.me/` returns the studio HTML, not `{"detail":"Not Found"}`.
- [ ] `curl https://dronelab-web.lucaf.me/api/health` returns `"public_mode": true`.
- [ ] `curl -X PUT https://dronelab-web.lucaf.me/api/ai/config -H 'Content-Type: application/json' -d '{}'` returns `403`.
- [ ] Opening `https://dronelab-web.lucaf.me/` loads the studio and talks to `/api/health` on the same host.
- [ ] WebSocket telemetry connects over `wss://dronelab-web.lucaf.me/ws/sim`.
- [ ] The Studio and empty 3D backdrop switch between pure black and light beige.
- [ ] A newly built real-world area uses the same terrain in the viewport and simulator. See [elevation tiles and bathymetry](REALWORLD_CONTRACT.md#elevation-tiles-and-bathymetry).

**GitHub Pages Project Site (`https://lucaf.me/DroneLab/`)**
- [ ] The **Deploy Project Website to GitHub Pages** workflow succeeds and uploads `website/dist` without a `CNAME` file.
- [ ] `curl -I https://lucaf.me/DroneLab/` returns HTTP `200` and references `/DroneLab/assets/...` (not `/assets/...`).
- [ ] `curl -I https://lucaf.me/DroneLab/assets/dronelab-showcase.gif` returns HTTP `200`.
- [ ] `curl -I https://lucaf.me/DroneLab/download/` returns HTTP `200` and auto-downloads `DroneLab-macOS-universal.dmg` from `releases/latest/download/`.
- [ ] Launch/Open Web Studio buttons on `https://lucaf.me/DroneLab/` navigate to `https://dronelab-web.lucaf.me/`.
- [ ] If configured in `lucialuka/lucialuka.github.io`, `https://lucaf.me/dronelab` redirects cleanly to `https://lucaf.me/DroneLab/`.

---

## Desktop App (macOS — v1.4.1)

The [Mac download page](https://lucaf.me/DroneLab/download/) offers automatic latest downloads (`https://github.com/lucialuka/DroneLab/releases/latest/download/DroneLab-macOS-universal.dmg`) plus Apple silicon, Intel, and universal packages. The v1.4.1 community build is ad-hoc signed and lacks Apple notarization. The application starts a bundled engine and opens the Studio in its own window. See [DESKTOP.md](DESKTOP.md).

Companion computers use the standalone Python package and a vehicle-specific adapter. [Onboard installation and integration](ONBOARD.md)

## Persistence and deployment checks

The container sets `DRONELAB_HOME=/data/dronelab`. Mount persistent storage there if datasets, models, scenes, caches, or run artifacts must survive container replacement. Without persistent storage, treat the container filesystem as disposable. [`Dockerfile`](../Dockerfile) defines the image, health check, and default public mode.

The Pages workflow performs a pattern scan for several key prefixes; that is a useful check, not proof that a bundle contains no secrets. Keep all secrets out of client build variables and inspect deployment logs and artifacts before publication. The container starts Uvicorn with proxy headers enabled and trusts forwarded headers from all peers, so deploy behind a trusted proxy that controls those headers; revisit that setting if exposing the service directly.
