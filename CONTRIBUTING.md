<!-- readme-skill:begin hero -->
# Contributing to DroneLab

[English](CONTRIBUTING.md) · [中文](CONTRIBUTING.zh.md)

This guide is for people who want to run, test, or change DroneLab from source. Users who only want to fly should start with [`README.md`](README.md) or [`README.zh.md`](README.zh.md).
<!-- readme-skill:end hero -->

<!-- readme-skill:begin setup -->
## Local setup

Work from the repository root.

`./start.sh` looks for `backend/.venv/bin/python` and then starts the frontend with `npm`. The backend imports PyTorch, FastAPI, NumPy, SciPy, and Hugging Face Hub. `backend/requirements.txt` does not list those base packages; `backend/requirements-prod.txt` lists the FastAPI stack, and the container image installs CPU PyTorch separately.

```bash
python3 -m venv backend/.venv
backend/.venv/bin/pip install --upgrade pip
backend/.venv/bin/pip install torch
backend/.venv/bin/pip install -r backend/requirements-prod.txt
backend/.venv/bin/pip install -r backend/requirements.txt
cd frontend
npm ci
cd ..
cp .env.example .env
```

The container image uses Python 3.10. The desktop engine builder currently stages CPython 3.12.16. Frontend and desktop CI use Node.js 22. `frontend/package-lock.json` and `desktop/package-lock.json` are the lockfiles.

Keys in `.env` are optional for a first local flight. Copy from [`.env.example`](.env.example). Never commit `.env`.
<!-- readme-skill:end setup -->

<!-- readme-skill:begin run -->
## Run the studio

From the repository root:

```bash
chmod +x start.sh
./start.sh
```

Then open [http://127.0.0.1:5173](http://127.0.0.1:5173). The health check is [http://127.0.0.1:8420/api/health](http://127.0.0.1:8420/api/health). Press Ctrl+C to stop both services.
<!-- readme-skill:end run -->

<!-- readme-skill:begin test -->
## Tests

Backend:

```bash
backend/.venv/bin/pytest -v backend/tests/
```

Frontend:

```bash
cd frontend
npx tsc --noEmit
npm run build
```

Desktop, from `desktop/`:

```bash
npm ci
npm run typecheck
npm test
```

GitHub workflows that exist today: desktop CI, desktop release, and frontend Pages deploy. A workflow file is not proof that a given commit is green.
<!-- readme-skill:end test -->

<!-- readme-skill:begin desktop -->
## Desktop app

User install notes live in [`docs/DESKTOP.md`](docs/DESKTOP.md). Local packaging, from `desktop/`:

```bash
./scripts/build-dmg.sh arm64
```

`desktop/package.json` also defines `dist:mac:arm64`, `dist:mac:x64`, and `dist:mac:all`. Release tagging is `bash desktop/scripts/release.sh patch` (or `minor` / `major` / an explicit version). That script creates a local commit and `desktop-v*` tag. It does not push.
<!-- readme-skill:end desktop -->

<!-- readme-skill:begin rules -->
## Contribution rules

- Keep user-facing setup in the README. Put architecture, API, physics, and deploy detail in `docs/`.
- Do not commit `.env`, API keys, or files under `DroneLab_Workspace/`.
- Match existing commands and ports. Local source uses `5173` and `8420`. Do not invent a second start path in the README.
- If you change the real-world scene shape, update [`docs/REALWORLD_CONTRACT.md`](docs/REALWORLD_CONTRACT.md) with additive fields only.
- Nested package READMEs under `desktop/` and `DroneLab_DesktopApp/` are separate. Update them only when those packages change.
- This repository has no root `LICENSE` file. Do not add a license claim unless a license file is actually added.
<!-- readme-skill:end rules -->

<!-- readme-skill:begin docs -->
## Docs map

- Users: [`README.md`](README.md) · [`README.zh.md`](README.zh.md)
- Architecture: [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)
- Desktop: [`docs/DESKTOP.md`](docs/DESKTOP.md)
- Deploy: [`docs/DEPLOYMENT.md`](docs/DEPLOYMENT.md)
- Real-world contract: [`docs/REALWORLD_CONTRACT.md`](docs/REALWORLD_CONTRACT.md)
<!-- readme-skill:end docs -->
