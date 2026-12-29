# Deploying DroneLab to `dronelab-web.lucaf.me`

The repository is configured for a hosted deployment at **`https://dronelab-web.lucaf.me`** using Railway. Verify the active DNS and hosting configuration before making changes: they can differ from the checked-in configuration. The container is designed to serve both:

- the Vite + React studio UI at `/`
- the FastAPI + WebSocket backend at `/api` and `/ws`

GitHub Pages can publish the same UI as a static mirror. Pages cannot run the physics backend, so a Pages build must call the Railway host.

Keep server API keys in the hosting provider’s secret store, not in Git or frontend build variables. `GOOGLE_MAPS_API_KEY` is used by the server-side tiles proxy. The example environment also supports LucaGate and optional provider keys; see [`.env.example`](../.env.example).

---

## 1. Railway deployment

1. Configure Railway to build the repository’s `Dockerfile`.
2. The image builds `frontend/` and starts FastAPI with `DRONELAB_UI_DIR` pointing at that bundle.
3. Custom domain: `dronelab-web.lucaf.me`.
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

Point this record at the hostname supplied by your hosting provider when using Railway. GitHub Pages can still deploy to `https://lucaf.me/DroneLab/`; that static build calls `https://dronelab-web.lucaf.me` for the API.

If you later move the custom domain to GitHub Pages, add a second hostname for Railway (for example `api.dronelab-web.lucaf.me`) and set the Pages variable `VITE_API_BASE_URL` to that API host.

---

## 3. GitHub Pages (optional static mirror)

1. In GitHub → `lucialuka/DroneLab` → **Settings → Pages**:
   - **Source**: `GitHub Actions`
   - **Custom domain**: leave this empty while `dronelab-web.lucaf.me` points at Railway. Do not set it to a `*.up.railway.app` hostname.
2. Optional repository variable `VITE_API_BASE_URL`. If unset, the workflow builds with `https://dronelab-web.lucaf.me`.
3. Push to `main` or run **Actions → Deploy Frontend to GitHub Pages**.
   - The workflow typechecks, builds, checks `dist/` for leaked API key prefixes, and deploys.

The Pages site inherits `lucaf.me` from the account site and serves the static UI at `https://lucaf.me/DroneLab/`. The workflow checks the legacy `CNAME` artifact and uses the custom domain set in GitHub Pages settings. The UI points API calls at Railway. The static page at `/DroneLab/download/` starts a versioned universal DMG download on Macs. Its individual DMGs, Homebrew tap, curl command and checksums match the README. Update the links and file sizes with the release.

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

After deploying, verify:
- [ ] `curl https://dronelab-web.lucaf.me/` returns the studio HTML, not `{"detail":"Not Found"}`.
- [ ] `curl https://dronelab-web.lucaf.me/api/health` returns `"public_mode": true`.
- [ ] `curl -X PUT https://dronelab-web.lucaf.me/api/ai/config -H 'Content-Type: application/json' -d '{}'` returns `403`.
- [ ] Opening `https://dronelab-web.lucaf.me` loads the studio and talks to `/api/health` on the same host.
- [ ] WebSocket telemetry connects over `wss://dronelab-web.lucaf.me/ws/sim`.
- [ ] The Studio and empty 3D backdrop switch between pure black and light beige.
- [ ] A newly built real-world area uses the same terrain in the viewport and simulator. See [elevation tiles and bathymetry](REALWORLD_CONTRACT.md#elevation-tiles-and-bathymetry).

---

## Desktop App (macOS — v1.4.1)

The [Mac download page](https://lucaf.me/DroneLab/download/) offers Apple silicon, Intel and universal packages. The v1.4.1 community build is ad-hoc signed and lacks Apple notarization. The application starts a bundled engine and opens the Studio in its own window. See [DESKTOP.md](DESKTOP.md).

Companion computers use the standalone Python package and a vehicle-specific adapter. [Onboard installation and integration](ONBOARD.md)

## Persistence and deployment checks

The container sets `DRONELAB_HOME=/data/dronelab`. Mount persistent storage there if datasets, models, scenes, caches, or run artifacts must survive container replacement. Without persistent storage, treat the container filesystem as disposable. [`Dockerfile`](../Dockerfile) defines the image, health check, and default public mode.

The Pages workflow performs a pattern scan for several key prefixes; that is a useful check, not proof that a bundle contains no secrets. Keep all secrets out of `VITE_` variables and inspect deployment logs and artifacts before publication. The container starts Uvicorn with proxy headers enabled and trusts forwarded headers from all peers, so deploy behind a trusted proxy that controls those headers; revisit that setting if exposing the service directly.
