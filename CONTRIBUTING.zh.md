<!-- readme-skill:begin hero -->
# 为 DroneLab 做贡献

[English](CONTRIBUTING.md) · [中文](CONTRIBUTING.zh.md)

这份指南面向要从源码运行、测试或修改 DroneLab 的人。只想飞行的使用者请先看 [`README.md`](README.md) 或 [`README.zh.md`](README.zh.md)。
<!-- readme-skill:end hero -->

<!-- readme-skill:begin setup -->
## 本地安装

在仓库根目录操作。

`./start.sh` 会查找 `backend/.venv/bin/python`，然后用 `npm` 启动前端。后端会导入 PyTorch、FastAPI、NumPy、SciPy 和 Hugging Face Hub。`backend/requirements.txt` 没有列出这些基础包；`backend/requirements-prod.txt` 列出了 FastAPI 这一侧，容器镜像会单独安装 CPU 版 PyTorch。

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

容器镜像使用 Python 3.10。桌面引擎构建目前放入 CPython 3.12.16。前端和桌面 CI 使用 Node.js 22。锁文件是 `frontend/package-lock.json` 和 `desktop/package-lock.json`。

第一次本地飞行时，`.env` 里的密钥是可选的。请从 [`.env.example`](.env.example) 复制。不要提交 `.env`。
<!-- readme-skill:end setup -->

<!-- readme-skill:begin run -->
## 运行工作室

在仓库根目录：

```bash
chmod +x start.sh
./start.sh
```

然后打开 [http://127.0.0.1:5173](http://127.0.0.1:5173)。健康检查地址是 [http://127.0.0.1:8420/api/health](http://127.0.0.1:8420/api/health)。按 Ctrl+C 会同时停下两个服务。
<!-- readme-skill:end run -->

<!-- readme-skill:begin test -->
## 测试

后端：

```bash
backend/.venv/bin/pytest -v backend/tests/
```

前端：

```bash
cd frontend
npx tsc --noEmit
npm run build
```

桌面端，在 `desktop/` 中：

```bash
npm ci
npm run typecheck
npm test
```

当前存在的 GitHub 工作流：桌面 CI、桌面发布、前端 Pages 部署。有工作流文件，并不等于某次提交已经通过。
<!-- readme-skill:end test -->

<!-- readme-skill:begin desktop -->
## 桌面应用

用户安装说明见 [`docs/DESKTOP.md`](docs/DESKTOP.md)。本地打包，在 `desktop/` 中：

```bash
./scripts/build-dmg.sh arm64
```

`desktop/package.json` 还定义了 `dist:mac:arm64`、`dist:mac:x64` 和 `dist:mac:all`。发布打标签使用 `bash desktop/scripts/release.sh patch`（或 `minor` / `major` / 明确版本号）。该脚本会创建本地提交和 `desktop-v*` 标签，但不会推送。
<!-- readme-skill:end desktop -->

<!-- readme-skill:begin rules -->
## 贡献规则

- 面向使用者的安装步骤放在 README。架构、API、物理和部署细节放在 `docs/`。
- 不要提交 `.env`、API 密钥，或 `DroneLab_Workspace/` 下的文件。
- 沿用现有命令和端口。本地源码使用 `5173` 和 `8420`。不要在 README 里另造一条启动路径。
- 如果改了真实场景的数据结构，只以新增字段的方式更新 [`docs/REALWORLD_CONTRACT.md`](docs/REALWORLD_CONTRACT.md)。
- `desktop/` 和 `DroneLab_DesktopApp/` 下的嵌套 README 是分开的。只有那些包本身变化时才改它们。
- 本仓库根目录没有 `LICENSE` 文件。在真正加入许可证文件之前，不要声称某种许可证。
<!-- readme-skill:end rules -->

<!-- readme-skill:begin docs -->
## 文档地图

- 使用者：[`README.md`](README.md) · [`README.zh.md`](README.zh.md)
- 架构：[`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)
- 桌面：[`docs/DESKTOP.md`](docs/DESKTOP.md)
- 部署：[`docs/DEPLOYMENT.md`](docs/DEPLOYMENT.md)
- 真实场景约定：[`docs/REALWORLD_CONTRACT.md`](docs/REALWORLD_CONTRACT.md)
<!-- readme-skill:end docs -->
