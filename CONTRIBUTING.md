# Contributing to DroneLab

<p>
  <a href="CONTRIBUTING.md"><strong>English</strong></a> ·
  <a href="CONTRIBUTING.zh.md">简体中文</a>
</p>

![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white)
![React](https://img.shields.io/badge/React-20232A?style=flat-square&logo=react&logoColor=61DAFB)
![Three.js](https://img.shields.io/badge/Three.js-000000?style=flat-square&logo=three.js&logoColor=white)
![Electron](https://img.shields.io/badge/Electron-47848F?style=flat-square&logo=electron&logoColor=white)

Thanks for your interest in building DroneLab! This guide covers local source setup, testing, packaging, and contribution rules. If you only want to fly or try the studio, head back to [`README.md`](README.md) or [`README.zh.md`](README.zh.md).

---

## 1. Local Development Setup

Run all commands from the repository root.

`./start.sh` launches the backend with `backend/.venv/bin/python` and the frontend with `npm`. The backend requirements include PyTorch, FastAPI, NumPy, SciPy, and Hugging Face Hub. The PyTorch upper bound preserves TorchScript policy export and loading. [PyTorch TorchScript removal](https://docs.pytorch.org/tutorials/intermediate/torch_compile_tutorial.html)

```bash
# 1. Create and populate the Python virtual environment
python3 -m venv backend/.venv
backend/.venv/bin/pip install --upgrade pip
backend/.venv/bin/pip install -r backend/requirements-prod.txt
backend/.venv/bin/pip install -r backend/requirements.txt

# 2. Install frontend dependencies
cd frontend && npm ci && cd ..

# 3. Create your local environment file (API keys are optional for local flights)
cp .env.example .env
```

To run the local Hugging Face model experiments and tests, install the optional adapter with `backend/.venv/bin/pip install transformers`.

**Runtime versions:**
- Container image: Python 3.10
- Desktop bundled engine: CPython 3.12.16
- Frontend & desktop CI: Node.js 22 (`frontend/package-lock.json` and `desktop/package-lock.json`)

---

## 2. Running the Studio Locally

```bash
chmod +x start.sh
./start.sh
```

- **Studio UI:** [http://127.0.0.1:5173](http://127.0.0.1:5173)
- **Backend health check:** [http://127.0.0.1:8420/api/health](http://127.0.0.1:8420/api/health)
- Press `Ctrl+C` to stop both services cleanly.

---

## 3. Running Tests & Checks

Before opening a pull request, run the relevant checks for the areas you touched:

**Backend**
```bash
backend/.venv/bin/pytest -v backend/tests/
```

**Frontend**
```bash
cd frontend
npx tsc --noEmit
npm run build
```

**Desktop** (from `desktop/`)
```bash
cd desktop
npm ci
npm run typecheck
npm test
```

---

## 4. Packaging the macOS Desktop App

User installation notes live in [`docs/DESKTOP.md`](docs/DESKTOP.md). To build a local `.dmg` from `desktop/`:

```bash
cd desktop
./scripts/build-dmg.sh arm64
```

`desktop/package.json` also provides `dist:mac:arm64`, `dist:mac:x64`, and `dist:mac:all`. To create a local release commit and `desktop-v*` tag (does not push automatically):

```bash
bash desktop/scripts/release.sh patch   # or minor | major | explicit version
```

---

## 5. Contributor Rules

Please follow these rules to keep the repository clean, predictable, and easy to maintain:

1. **Keep `README.md` / `README.zh.md` user-focused.** Put architecture internals, API schemas, physics math, and deployment details in `docs/` rather than the main README.
2. **Never commit secrets or local artifacts.** Do not commit `.env`, API keys, or anything under `DroneLab_Workspace/`.
3. **Preserve standard ports and commands.** Local source development uses port `5173` (frontend) and `8420` (backend) via `./start.sh`. Do not introduce conflicting start paths in docs.
4. **Keep the real-world scene contract backwards-compatible.** If you modify the real-world scene payload, update [`docs/REALWORLD_CONTRACT.md`](docs/REALWORLD_CONTRACT.md) using additive fields only.
5. **Respect nested package READMEs.** `desktop/` and `DroneLab_DesktopApp/` have their own READMEs; only update them when those packages change.
6. **Do not claim an unadded license.** This repository currently has no root `LICENSE` file — do not add license badges or legal claims until an actual `LICENSE` file is committed.
7. **Keep pull requests focused.** Use clear commit messages, explain *why* the change is needed in the PR description, and include screenshots or clips for UI/3D visual changes.

---

## 6. Documentation Map

- **User Guides:** [`README.md`](README.md) · [`README.zh.md`](README.zh.md)
- **System Architecture:** [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)
- **macOS Desktop App:** [`docs/DESKTOP.md`](docs/DESKTOP.md)
- **Hosted Deployment:** [`docs/DEPLOYMENT.md`](docs/DEPLOYMENT.md)
- **Real-World Scene Contract:** [`docs/REALWORLD_CONTRACT.md`](docs/REALWORLD_CONTRACT.md)
