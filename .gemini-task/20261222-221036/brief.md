# 任务书：把 DroneLab macOS 桌面版（.dmg，Apple Silicon + Intel）做成可扩展、可持续更新的正式 v1.0.0

仓库根目录：`/Users/lucasfang/Desktop/DroneLab`（GitHub: `lucialuka/DroneLab`）。
桌面壳工程位于 **`/Users/lucasfang/Desktop/DroneLab/desktop/`**（已从 `DroneLab_DesktopApp/desktop` 拷贝过来，`npm install` 已由我装好，`build/icon.png` 已存在）。你没有网络，不要执行 `npm install` / git push / curl；`npx tsc`、`node` 脚本、`npm run typecheck`、`npm test` 可以跑。

## 背景
- DroneLab = 本地 FastAPI 后端 (`backend/`, 端口 8420, 健康检查 `/api/health`) + Vite/React 前端 (`frontend/`, 端口 5173)，由 `start.sh` 启动。**本地服务模块（`backend/`、`frontend/`、`start.sh`、`Dockerfile`、`render.yaml`、`fly.toml`）必须完全不动，用户仍然要用它。**
- `desktop/` 当前是一个 Electron 薄壳（`src/main/{main,process-manager,config-store,updater,menu}.ts`、`src/preload/preload.ts`、`src/renderer/launcher.html`），已有 launcher、profile、electron-updater、配置迁移等雏形。`DroneLab_DesktopApp/`（AI Studio 做的说明/原型 web app）仅供参考，**不要修改它**。
- 目标：用户从 GitHub Releases 下载 `.dmg`，拖进 Applications，打开后它就是一个独立的桌面 App：有自己的窗口、原生菜单、侧边/控制面板，并与本地服务实时同步显示。

## 必须做到（只允许改 `desktop/`、根 `README.md`、`docs/`、`.github/workflows/`、`.gitignore`、`.dockerignore`）

### A. 桌面 App 体验（"自带面板 + 与本地服务同步"）
1. **窗口结构**：主窗口 = 左侧原生控制面板（shell UI，自己的 HTML/CSS/JS，经 preload 的 contextBridge 通信，保持 `contextIsolation:true, nodeIntegration:false, sandbox:true`）+ 右侧用 `WebContentsView`（或等价方案）嵌入的 DroneLab Studio 面板（默认 `http://127.0.0.1:5173`）。面板可折叠；保留现有 launcher 全屏模式作为"无服务时"的落地页。保持深色 Liquid-Glass 风格与现有 `launcher.html` 一致。
2. **实时同步本地服务**：主进程每 ~2s 轮询 UI(5173) 与 `/api/health`(8420)，把状态（UI/API 可达、后端版本/commit 若 health 里有、受管进程是否运行、延迟、最近日志）推给控制面板。服务起来后**自动加载面板**，服务挂掉时自动回到 launcher 并显示原因，服务重启后自动恢复；窗口内加载失败要有重试退避，不能死循环。
3. **三种运行模式（profile）**：(a) 本地已在运行的服务（用户自己跑了 `start.sh`——App 只连接、不重复启动，也不能在退出时杀掉不是自己启动的进程）；(b) 由 App 启动并托管本地仓库（`repoPath`，沿用 `startLocalStack`）；(c) 托管云端 `https://dronelab.lucaf.me`（可选 profile，无需本地依赖）。`isAllowedPanelUrl` 需改成基于 profile 白名单（本地回环 + 配置里的云端域名），其他链接用系统浏览器打开。
4. **首次运行引导（让只下载 dmg 的用户能用）**：若没配置 `repoPath`，提供"安装/设置 DroneLab 本地工作区"向导：检测 `git`/`python3(≥3.10)`/`node`/`npm`，缺什么就给出明确提示与官方链接；在 `app.getPath('userData')/workspace/DroneLab` 下 `git clone`、创建 `backend/.venv`、`pip install -r backend/requirements.txt`、`npm install`（frontend），过程日志实时流到面板，可取消，失败可重试且幂等（已完成的步骤跳过）。同样用 IPC 暴露。
5. **关键坑：Finder 启动的 GUI App 的 PATH 极简**（没有 homebrew/nvm 的 node/npm/python/git）。进程管理器必须构造增强 PATH（`/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin` 以及检测 `~/.nvm`、`~/.volta`、`~/.pyenv` 等），或通过 login shell 解析；`spawn('npm')` 不能直接依赖继承的 PATH。同时子进程必须作为进程组管理，退出（`before-quit`）时正确杀掉**自己启动的**整个进程树（npm → vite 子进程也要杀），并等待退出，避免遗留 8420/5173 占用；端口被占用时给出明确提示而不是静默失败。
6. 原生菜单补全：Open Panel / Launcher / Start / Stop / Reload / Toggle Side Panel / Switch Profile / Check for Updates / Open Logs Folder / Download Page；`Cmd+,` 打开设置；单实例锁（`requestSingleInstanceLock`）；Dock 点击重建窗口；窗口位置/尺寸/面板折叠状态持久化（resize 写盘要做 debounce）。
7. 应用内日志写入 `app.getPath('logs')`（滚动，限制大小）。

### B. 可扩展、易更新（核心要求）
1. **双层更新**：
   - *内容层（零重装）*：面板内容始终来自本地服务，"Pull GitHub Updates"（`git pull --ff-only` + 变更时自动刷新 pip/npm 依赖，依据 `requirements.txt` / `package-lock.json` 的 hash 判断）即可更新机器人模型/着色器/RL，无需新 dmg。更新前检测工作区脏状态并提示，不能丢用户修改。
   - *壳层（新 dmg）*：`electron-updater` + GitHub Releases，`stable`/`beta` 通道。**macOS 自动安装需要代码签名**；未签名/公证时必须优雅降级：检测到更新后在面板内显示"有新版本"并一键打开对应 Release 下载页（`shell.openExternal`），而不是报错卡死。签名通过 CI secrets（`CSC_LINK`、`APPLE_*`）可选开启，文档写清楚。
2. **版本兼容契约**：新增 `desktop/src/main/compat.ts`：读取工作区根目录可选文件 `desktop-compat.json`（格式 `{ "minShellVersion": "1.0.0", "recommendedShellVersion": "1.1.0", "apiHealthPath": "/api/health", "uiPort": 5173, "apiPort": 8420 }`）以及 `/api/health` 的返回，判断壳是否过旧/仓库是否过新，在面板里给出"请升级桌面版"提示。缺文件时用默认值，永不崩溃。注意：**不要在仓库根创建 `desktop-compat.json`**（会影响本地服务模块之外的东西没问题，但先放在 `desktop/docs` 里提供一个样例 `desktop/desktop-compat.example.json`，并在 docs 中说明由 DroneLab 上游需要时再添加）。
3. **配置 schema 迁移管线**：把 `config-store.ts` 里单一 `migrateConfig` 重构为有序迁移表 `migrations: Record<number, (cfg) => cfg>`（v1→v2→…），当前升到 `schemaVersion: 2`（新增：云端 profile、面板折叠状态、`workspaceMode`、上次成功更新检查时间等），v1 配置必须无损迁移；对未来更高 schemaVersion（降级场景）要保留未知字段且不崩溃；写盘用原子写（tmp + rename）并保留 `.bak`。
4. **模块化/可扩展架构**：`desktop/src/main` 按职责拆分（如 `services/`、`ipc/` 分模块注册，一个 IPC 通道常量文件 `ipc-channels.ts` 由 main 与 preload 共享，preload 的类型定义供 renderer 使用），新增功能只需新增一个模块并注册。profile、更新通道、依赖检测都用数据驱动配置，而不是硬编码。
5. **单一版本来源**：版本只在 `desktop/package.json`；提供 `scripts/release.sh <patch|minor|major|x.y.z>`：校验工作区干净、`npm version --no-git-tag-version`、打 `desktop-v<version>` 之外的**统一 tag 规则 `v<version>`**（与现有 workflow 触发 `v*` 一致，但请确认 tag 不与主仓库其他发布冲突——如果担心冲突，改为 `desktop-v*` tag 并同步修改 `electron-builder.yml` 的 `publish` 里 `tagNamePrefix`/`vPrefixedTagName` 与 workflow 触发条件；二选一并在文档里说明理由，推荐 `desktop-v*`，因为主仓库将来可能有自己的 release）、仅本地创建 tag 与提交，**不要 push**，打印接下来要执行的 `git push --follow-tags` 命令。
6. **测试**：加入轻量测试（`node:test` + `tsx`，或 vitest，择一，需要的依赖请在 package.json 里声明并说明我需要执行的 `npm install` 命令——你没网络，因此**优先选用只依赖 Node 内置 `node:test` 且用 `tsc` 编译后运行**的方案，不新增依赖）。至少覆盖：config 迁移（v1→v2、未来版本、脏数据）、compat 判断、增强 PATH 构造、URL 白名单、依赖 hash 判断。`npm test` 与 `npm run typecheck` 必须通过。

### C. 打包与发布（.dmg for arm64 + x64）
1. 修正 `electron-builder.yml`：`files` 仅包含必要产物（`dist/**`、`package.json`），arm64 与 x64 的 `dmg` + `zip`，`artifactName` 规则清晰；`mac.icon` 指向 `build/icon.icns`（`scripts/build-dmg.sh` 会由 `build/icon.png` 生成，已有）。无证书时可构建（不设置会失败的字段）；`hardenedRuntime` 仅在有签名时才有意义，处理好。`extendInfo` 里按需加上 `LSMinimumSystemVersion`。我会在本机实际运行 `npm run dist:mac:arm64` 验证，因此配置必须真的可用（不要引用不存在的文件）。
2. **GitHub Actions**：GitHub 只读取仓库根 `.github/workflows/`，所以把 `desktop/.github/workflows/release-macos-dmg.yml` **移到根 `.github/workflows/release-desktop.yml`**（并删除 `desktop/.github` 目录），所有 `working-directory`/`cache-dependency-path` 改为 `desktop/...`；不要改动现有 `deploy-pages.yml`。需要：
   - 触发：tag `desktop-v*`（与上面选择一致）+ `workflow_dispatch`。
   - 用**单个 `macos-14` job** 一次构建 `--arm64 --x64`（避免两个 runner 各生成一个 `latest-mac.yml` 互相覆盖，`macos-13` 也已逐步下线），先 typecheck + test，再构建。
   - 创建/更新 GitHub Release（`permissions: contents: write`）并上传：`.dmg`、`.zip`、`.blockmap`、`latest-mac.yml`，以及**固定文件名**别名 `DroneLab-macOS-arm64.dmg`、`DroneLab-macOS-x64.dmg`（便于 README 使用永久链接 `https://github.com/lucialuka/DroneLab/releases/latest/download/DroneLab-macOS-arm64.dmg`）。注意 `/releases/latest` 指向最新的**非 prerelease** release，beta 通道要标 prerelease。
   - 同时在 workflow 里附 SHA256 校验和文件。
3. `desktop/scripts/build-dmg.sh` 保持可用（本地一键构建），顺带生成 `release/SHA256SUMS.txt`。
4. 把 `desktop/.gitignore` 补好（`node_modules/`、`dist/`、`release/`、`build/icon.icns`、`build/*.iconset` 等；`build/icon.png` 与 `entitlements.mac.plist` 必须提交）。

### D. 在仓库其他地方链接桌面版（不碰本地服务模块）
- 根 `README.md`：在 Quick Start 之前新增 **"Download Desktop App (macOS)"** 小节：Apple Silicon / Intel 两个下载按钮式链接（用上面的永久 `releases/latest/download/...` 直链 + Releases 页面链接）、系统要求（macOS 12+）、首次打开 Gatekeeper 说明（未签名时：右键→打开，或 `xattr -dr com.apple.quarantine /Applications/DroneLab.app`）、简述桌面版如何与本地服务同步、一句话指向 `docs/DESKTOP.md`；Architecture 里加一条 `desktop/`。原有 Quick Start / Testing 等内容保持不变。
- 新建 `docs/DESKTOP.md`：用户安装指南、首次运行向导、三种模式、更新机制（内容层/壳层）、签名与公证配置（secrets 列表）、发版流程（`scripts/release.sh` → push tag → CI → Release）、架构图（mermaid）、如何新增 IPC/服务模块、schema 迁移如何新增、兼容契约说明、排障（端口占用、PATH、Gatekeeper）。
- `docs/DEPLOYMENT.md` 末尾新增一节指向桌面版及下载链接（不改动已有内容）。
- `.dockerignore` 追加 `desktop`（避免进入后端镜像）；`.gitignore` 追加 `desktop/node_modules/`、`desktop/dist/`、`desktop/release/` 等。
- `desktop/README.md` 重写为开发者文档，顶部有下载链接，并链接回 `docs/DESKTOP.md`。
- 不要修改 `frontend/`、`backend/`、`start.sh`、`Dockerfile`、`render.yaml`、`fly.toml`、`.env*`。

## 验收标准（请真的运行并把实测输出贴进 result.md）
1. `cd desktop && npm run typecheck` 通过。
2. `cd desktop && npm test` 通过，列出测试数量。
3. `cd desktop && npm run build` 通过，且 `dist/main/main.js`、`dist/preload/preload.js`、`dist/renderer/*` 都存在（renderer 的 HTML/CSS/JS 静态资源需被 `copy-assets.mjs` 复制，支持子目录）。
4. `git -C /Users/lucasfang/Desktop/DroneLab status --short` 的输出中，**不得出现** `backend/`、`frontend/`、`start.sh`、`Dockerfile`、`render.yaml`、`fly.toml` 的改动（贴出结果）。
5. 用 `ruby -ryaml -e 'YAML.load_file(...)'` 或 python yaml（若可用）校验 `.github/workflows/release-desktop.yml` 与 `electron-builder.yml` 的 YAML 语法。
6. 简要列出新增/修改的文件清单与每个功能点对应的实现位置，诚实说明哪些没能在无网络/无 Electron 窗口环境下验证。

## 交接约定
完成后把结果写进任务目录的 `result.md`，全部完成后最后一行写 `DONE`。遇到与本任务书冲突或不确定之处，自行选择最稳妥方案并在 result.md 里写明。
