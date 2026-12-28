# 为 DroneLab 做贡献

<p>
  <a href="CONTRIBUTING.md">English</a> ·
  <a href="CONTRIBUTING.zh.md"><strong>简体中文</strong></a>
</p>

![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white)
![React](https://img.shields.io/badge/React-20232A?style=flat-square&logo=react&logoColor=61DAFB)
![Three.js](https://img.shields.io/badge/Three.js-000000?style=flat-square&logo=three.js&logoColor=white)
![Electron](https://img.shields.io/badge/Electron-47848F?style=flat-square&logo=electron&logoColor=white)

感谢你关注并参与 DroneLab 的开发！本指南面向希望从源码运行、测试、打包或提交代码的开发者。如果你只想体验试飞与训练，请先查看 [`README.zh.md`](README.zh.md) 或 [`README.md`](README.md)。

---

## 1. 本地开发环境配置

请均在仓库根目录执行以下命令。

`./start.sh` 会使用 `backend/.venv/bin/python` 启动后端，并用 `npm` 启动前端。后端依赖包括 PyTorch、FastAPI、NumPy、SciPy 和 Hugging Face Hub。PyTorch 的版本上限保留了 TorchScript 策略的导出和加载功能。[PyTorch 移除 TorchScript 的说明](https://docs.pytorch.org/tutorials/intermediate/torch_compile_tutorial.html)

```bash
# 1. 创建并配置 Python 虚拟环境
python3 -m venv backend/.venv
backend/.venv/bin/pip install --upgrade pip
backend/.venv/bin/pip install -r backend/requirements-prod.txt
backend/.venv/bin/pip install -r backend/requirements.txt

# 2. 安装前端依赖
cd frontend && npm ci && cd ..

# 3. 创建本地环境变量文件（首次本地试飞时 API Key 为可选项）
cp .env.example .env
```

如需运行本地 Hugging Face 模型实验和测试，请执行 `backend/.venv/bin/pip install transformers` 安装可选适配器。

**运行环境版本参考：**
- 容器镜像：Python 3.10
- 桌面端内置引擎：CPython 3.12.16
- 前端与桌面端 CI：Node.js 22（锁文件为 `frontend/package-lock.json` 与 `desktop/package-lock.json`）

---

## 2. 从源码运行工作室

```bash
chmod +x start.sh
./start.sh
```

- **工作室界面：** [http://127.0.0.1:5173](http://127.0.0.1:5173)
- **后端健康检查：** [http://127.0.0.1:8420/api/health](http://127.0.0.1:8420/api/health)
- 按 `Ctrl+C` 可同时优雅停止前后端服务。

---

## 3. 运行测试与类型检查

提交 Pull Request 前，请针对修改的模块运行对应检查：

**后端**
```bash
backend/.venv/bin/pytest -v backend/tests/
```

**前端**
```bash
cd frontend
npx tsc --noEmit
npm run build
```

**桌面端**（在 `desktop/` 目录中）
```bash
cd desktop
npm ci
npm run typecheck
npm test
```

---

## 4. 打包 macOS 桌面应用

面向用户的安装说明见 [`docs/DESKTOP.md`](docs/DESKTOP.md)。如需在本地打包 `.dmg`（在 `desktop/` 目录中执行）：

```bash
cd desktop
./scripts/build-dmg.sh arm64
```

`desktop/package.json` 同时定义了 `dist:mac:arm64`、`dist:mac:x64` 和 `dist:mac:all`。如需生成本地发布提交和 `desktop-v*` 标签（不会自动推送）：

```bash
bash desktop/scripts/release.sh patch   # 也支持 minor | major | 指定版本号
```

---

## 5. 贡献规则

为保持仓库整洁、稳定且易于维护，请遵守以下约定：

1. **保持 `README.md` / `README.zh.md` 面向普通用户。** 架构细节、接口定义、物理建模与部署说明请统一放在 `docs/` 目录中。
2. **严禁提交敏感信息或本地工作区文件。** 不要提交 `.env`、API 密钥或 `DroneLab_Workspace/` 下的任何文件。
3. **沿用标准端口与启动方式。** 本地源码运行固定使用 `5173`（前端）与 `8420`（后端）端口，并通过 `./start.sh` 启动，不要在文档中另造启动入口。
4. **保持真实世界场景协议向后兼容。** 若修改真实场景的数据结构，请仅以**新增字段**的方式同步更新 [`docs/REALWORLD_CONTRACT.md`](docs/REALWORLD_CONTRACT.md)。
5. **独立维护子包 README。** `desktop/` 与 `DroneLab_DesktopApp/` 拥有各自独立的 README，仅在对应子包变更时更新。
6. **不要虚构许可证声明。** 本仓库根目录目前没有 `LICENSE` 文件，在正式加入前请勿添加许可证徽章或声明。
7. **保持 PR 聚焦清晰。** 使用明确的提交信息，在 PR 描述中说明改动背景；涉及界面或 3D 视觉效果的改动请附上截图或录屏。

---

## 6. 文档索引

- **用户指南：** [`README.zh.md`](README.zh.md) · [`README.md`](README.md)
- **系统架构：** [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)
- **Mac 桌面应用：** [`docs/DESKTOP.md`](docs/DESKTOP.md)
- **在线部署说明：** [`docs/DEPLOYMENT.md`](docs/DEPLOYMENT.md)
- **真实世界场景约定：** [`docs/REALWORLD_CONTRACT.md`](docs/REALWORLD_CONTRACT.md)
