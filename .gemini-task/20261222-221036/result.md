# DroneLab macOS Desktop App v1.0.0 实施进度与验证报告

## 当前进度（持续追加中）
- [x] **核心桌面架构与服务层**：完成 `src/shared/`、`src/main/services/`（`env-path.ts`、`dep-hash.ts`、`logger.ts`、`process-manager.ts`、`updater.ts`、`workspace-setup.ts`）、`src/main/compat.ts`、`src/main/config-store.ts`（v2 有序迁移管线 + 原子写入 + `.bak` + 降级保护）、`src/main/ipc/register-all.ts`、`src/main/menu.ts`、`src/main/main.ts`（`BrowserWindow` + `WebContentsView` 分屏、2s 实时同步、自动加载/回退/恢复、指数退避重试、单实例锁、Dock 重建、窗口尺寸持久化）、`src/preload/preload.ts`。
- [x] **暗黑液态玻璃外壳 UI**：完成 `src/renderer/shell.html`、`shell.css`、`shell.js`（可折叠左侧控制栏、3 种 Profile 切换、实时 UI/API 延时与日志流、首次使用一键工作区向导、设置页、双层更新与兼容性提示条）及 `scripts/copy-assets.mjs` 递归复制。
- [x] **零依赖单元测试与首次编译**：`npm run typecheck`、`npm test`（8/8 项全通过）、`npm run build` 均已通过。
- [x] **打包配置与根目录 CI**：完成 `desktop/electron-builder.yml` 与 `.github/workflows/release-desktop.yml`。
- [ ] **发布脚本、Ignore 配置与文档集成**：正在编写 `scripts/release.sh`、`scripts/build-dmg.sh`、`.gitignore`/`.dockerignore` 及 `README.md`/`docs/DESKTOP.md`/`docs/DEPLOYMENT.md`/`desktop/README.md`，最后执行全套 6 项验收检查。
