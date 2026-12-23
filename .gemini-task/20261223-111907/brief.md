# 任务书：消除桌面版左侧栏、修复面板与 Preload 致命 Bug、按 Apple HIG Layout + Apple Design + Anthropic 字体全面重做纯黑 UI（同时覆盖桌面版 `desktop/` 与本地服务前端 `frontend/`）

仓库根目录：`/Users/lucasfang/Desktop/DroneLab`
允许修改范围：**仅限 `desktop/` 与 `frontend/`**（以及必要的 `docs/DESKTOP.md` 小幅同步）。**禁止修改** `backend/`、`start.sh`、`Dockerfile`、`render.yaml`、`fly.toml`、`DroneLab_DesktopApp/`。
注意：你没有网络，不要执行 `npm install` / `curl` / `git push`；`npm run typecheck`、`npm test`、`npm run build`、`npx tsc --noEmit`、`node` 均可本地运行。

---

## 一、必须修复的致命 Bug 与面板 Bug

### 1. 【致命根因】`desktop/src/preload/preload.ts` 在 `sandbox: true` 下崩溃导致整个桌面 UI 瘫痪
- 现状：`desktop/src/main/main.ts` 开启了 `sandbox: true`，但 `preload.ts` `import { IPC_CHANNELS } from '../shared/ipc-channels'`，编译后为 `require("../shared/ipc-channels")`。**Electron 沙盒 preload 禁止 `require` 相对路径本地模块**，直接抛出异常导致 `window.dronelabDesktop === undefined`，`shell.js` 在第 3 行 `if (!api) return;` 静默退出！
- 这就是用户截图中 **Workspace Profile 下拉框为空、Live Telemetry 永远卡在 "Checking..."、所有按钮无响应** 的真正原因！
- **修复**：把 `IPC_CHANNELS` 常量直接内联到 `desktop/src/preload/preload.ts`（确保编译后的 `dist/preload/preload.js` **除了 `require("electron")` 之外没有任何其他 `require(...)`**），保持 `contextIsolation: true, nodeIntegration: false, sandbox: true` 不变。并在 `desktop/test/desktop.test.ts` 里新增测试，自动校验 `preload.ts` 内联的通道集合与 `src/shared/ipc-channels.ts` 100% 一致，且 `dist/preload/preload.js` 不含本地 `require`。

### 2. 彻底消除桌面版最左侧的 Control Sidebar（用户截图附件）
- **完全移除** `desktop/src/renderer/shell.html` 中的 `<aside id="sidebar">`（以及 296px / 56px 左侧栏布局、`COLLAPSED_SIDEBAR_WIDTH`、所有 `sidebar-*` 残留 DOM ID 和事件绑定，确保零 `TypeError`）。
- 替代方案（遵循 Apple macOS HIG）：
  - 使用 `nativeTheme.themeSource = 'dark'` 与 **纯黑 `backgroundColor: '#000000'`**。
  - 保留 `titleBarStyle: 'hiddenInset'`，`trafficLightPosition: { x: 16, y: 12 }`。
  - 顶部仅保留一条极其克制、**高度 38px 的纯黑一体化 macOS Titlebar/Toolbar**（`-webkit-app-region: drag`，左侧为 macOS 红黄绿交通灯留出 `padding-left: 78px` 安全区）：
    - 居中：**Apple 分段控件（Segmented Control）**——`Studio` · `Launcher` · `Setup` · `Settings`（带平滑指示状态）
    - 右侧：极简实时状态圆点（UI / API 延时）+ 紧凑 Profile 切换下拉 + 快捷操作（Reload `↻` / Logs）。
    - **绝不要任何左侧栏！**
  - 当 `viewMode === 'panel'` 时，`WebContentsView` 铺满 **100% 窗口宽度**：`x: 0, y: 38, width: contentW, height: Math.max(0, contentH - 38)`。与 Studio 内的 `TopBar` 绝不与交通灯重叠！
  - 可选：`CmdOrCtrl+B` / `View` 菜单改为「Toggle Desktop Toolbar」（折叠为 28px 极简拖拽条或隐藏，避免残留 "Toggle Side Panel" 文案），或者 `panel` 模式下按 `CmdOrCtrl+Shift+T` 切换；`CmdOrCtrl+1` Studio、`CmdOrCtrl+2` Launcher、`CmdOrCtrl+3` Setup、`CmdOrCtrl+,` Settings 保持可用。

### 3. 桌面版其他面板与窗口 Bug 修复（`desktop/src/main/main.ts`）
- **自动回退/抢焦点 Bug**：`did-fail-load` 或 `refreshStatusNow()` 的自动切回 `launcher` / 自动打开 `panel` 逻辑，**绝不能打断用户正在操作的 `wizard` 或 `settings` 视图**（仅当 `currentViewMode === 'panel'` 才自动回退到 launcher；仅当 `currentViewMode === 'launcher'` 且非用户手动停留时才自动进 panel）。
- **多显示器窗口坐标越界**：从 `config.json` 恢复 `windowBounds` 前，用 `screen.getAllDisplays()` 校验窗口是否落在可见屏幕工作区内；若越界（例如拔掉外接屏），居中重置到主屏工作区，防止窗口打开不可见。
- **窗口布局同步**：除了 `resize`，还监听 `enter-full-screen`、`leave-full-screen`、`maximize`、`unmaximize`、`restore` 触发 `layoutPanelView()`，并在 `did-finish-load` 时立即下发 `layout`、`config`、`status`、`updater`。
- **更新 `desktop/src/main/config-store.ts`**：兼容旧配置中残留的 `sidebarCollapsed`/`sidebarWidth` 字段（不报错、平滑迁移），并确保 `DEFAULT_PROFILES` 正常返回。
- **更新 `desktop/src/renderer/launcher.html`**：同样改为纯黑 `#000000` + Apple Design + Anthropic 字体（与 `shell.html` 保持一致）。
- **`desktop/src/main/menu.ts`**：清理「Toggle Side Panel」文案，改为与新一体化顶部栏一致的菜单项。

### 4. 本地服务前端 `frontend/` 的面板与布局 Bug 检查与修复
- `frontend/src/App.tsx`：检查左右两栏 `aside` 的 `min-h-0`、`min-w-0`、自适应宽度与滚动边界，在窄屏（例如 1024px–1280px 窗口内）不会把中间 3D 视口挤扁到 0 或溢出横向滚动条（使用 `clamp(280px, 24vw, 340px)` / `min-w-0` / 合理 `overflow-y-auto`）。
- `frontend/src/components/TopBar.tsx`：确保按钮组在 1024px–1280px 宽度下不换行、不溢出裁切（`min-w-0`、合理 `shrink-0` / 紧凑间距），视觉层级清晰（左侧：面板切换 + DroneLab 标志；中间：分段 Stage Tabs；右侧：紧凑 Transport + 主操作 Button + AI 面板开关）。
- `frontend/src/components/Viewport3D/HudOverlay.tsx`：
  - 修复 `Navigation Popover Drawer` 硬编码 `top-[156px]` 在工具栏换行或非 Real-World 切换时可能遮挡或错位的问题（改成在安全 flex/锚定位置展开，或合理 `top-3` + `max-h-[calc(100%-24px)]` 配合独立滚动，不压住底部遥测卡片）。
  - 确保顶部 3 行工具条、底部遥测卡与 FPV PiP 在较小视口下不互相覆盖。
- `frontend/src/components/RightPanel/AIConnectionPanel.tsx`：确保连接抽屉展开时消息列表仍保留最小可用高度且内部独立滚动、不挤掉底部输入框；`connOpen` 抽屉使用纯黑 neutral 表面与 hairline 分割线。
- `frontend/src/components/Viewport3D/GlobeMapPicker.tsx` 与 `frontend/src/components/DatasetView/DatasetExplorer.tsx`：检查内部滚动容器 `min-h-0` 和无溢出问题。
- **注意**：检查 `frontend/src/components/liquid-glass/` 里所有硬编码的深蓝/灰蓝底色（如 `glass-select.tsx`、`glass-button-group.tsx`、`controls/glass/tokens.ts`）并修正！

---

## 二、设计系统：纯黑（Pure Black）+ Apple HIG Layout + Apple Design + Anthropic 字体系列

### 1. 纯黑中性色彩系统（零深蓝！Zero Dark Blue！）
彻底清除 `desktop/` 和 `frontend/` 中所有偏蓝黑/青灰色的底色：
- 例如 `#060911`, `#050608`, `#08090c`, `#0c0e14`, `#0f1219`, `#111318`, `#12161f`, `#151a24`, `#1a202c`, `#1e2636`, `#05070c`, `#080b12`, `#070a10`, `#060910`, `#02040a`, `#17181c`, `#1c1d21`, `#1e2a3b`, `#2a2c31`, `rgba(11,16,28,...)`, `rgba(17,25,42,...)`, `rgba(15,23,42,...)`, 蓝色 `radial-gradient(...)` 背景光晕。
- 统一替换为**绝对纯黑 + 极克制暖中性灰（Anthropic 质感）**：
  - 主画布 / 背景 (`--bg-base` / `--surface-base`): **`#000000`**（纯黑！不得加任何蓝色 radial gradient）
  - 面板 / 侧栏表面 (`--bg-panel` / `--surface-panel`): **`#0a0a0a`** 或 `rgba(10, 10, 10, 0.88)` + `backdrop-filter: blur(24px) saturate(180%)`
  - 卡片 / 轻分组 (`--bg-surface` / `--surface-elevated`): **`rgba(255, 255, 255, 0.035)`**（hover: `rgba(255, 255, 255, 0.06)`）
  - 弹层 / 下拉菜单 (`--bg-popover` / `--surface-popover`): **`#141414`**（带 `1px solid rgba(255,255,255,0.12)` 亮顶边与克制阴影）
  - 极细分割线 (`--border-subtle`): **`rgba(255, 255, 255, 0.08)`**（强分割：`rgba(255, 255, 255, 0.14)`）
  - 主文字 (`--text-primary`): **`#F5F4F0`**（Anthropic 暖象牙白，纯黑底上比冷白更护眼且高级）
  - 次要文字 (`--text-secondary`): **`#A3A19C`**（暖中性石色）
  - 弱化文字 (`--text-tertiary`): **`#6F6E6A`**
  - 主强调色 / 交互高亮：Apple 克制原则 —— 主按钮用高对比 **纯白/象牙白实心 (`#F5F4F0` 底 + `#000000` 字)** 或克制的 **Anthropic 暖陶土色 / 极简中性高亮**，焦点环与语义状态用 Apple System Colors：
    - 语义绿（Online / Ready）: `#30D158`
    - 语义琥珀（Warning / Manual）: `#FF9F0A`
    - 语义红（Danger / Stop / Error）: `#FF453A`
    - 信息/选中强调（可选极少量）: `#D97757`（Anthropic Terracotta 陶土橙，少量用于品牌/选中指示/主强调）或 `#F5F4F0`（黑白极致克制）。推荐：**主操作按钮 `#F5F4F0`（黑字），品牌微标/激活指示点/小徽章克制使用 Anthropic `#D97757` 或纯白微光**，彻底告别廉价霓虹青蓝 `#38bdf8` / `#0891b2` / `#3291ff` 大面积铺色！（注意：3D 着色器 `Shaders.ts` 里的真实天空/水面物理颜色不要乱改，只改 UI 界面！）

### 2. Anthropic 系列字体排印（100% 离线可用 + Apple 光学排版）
遵循 Anthropic 标志性的**人文衬线标题 + 现代无衬线正文 + 等宽数值**体系，同时遵守 Apple Typography（`font-optical-sizing: auto`、字号相关的 tracking 与 leading、`tabular-nums`）：
- **Display / Headings / Brand（衬线）**：
  `--font-serif: "Anthropic Serif", "Newsreader", "Tiempos Headline", "Copernicus", "Iowan Old Style", Georgia, "Times New Roman", serif;`
  - 大标题：`font-family: var(--font-serif); font-optical-sizing: auto; letter-spacing: -0.025em; line-height: 1.08; font-weight: 500;`（macOS 自带 `Iowan Old Style` 和 `Georgia`，与 Anthropic 衬线气韵极为接近！）
- **UI Body / Controls（无衬线）**：
  `--font-sans: "Anthropic Sans", "Styrene B", "Styrene A", -apple-system, BlinkMacSystemFont, "SF Pro Text", "Inter", system-ui, sans-serif;`
  - 正文：`line-height: 1.48; letter-spacing: -0.005em;`
  - 小号标签/分组头：`letter-spacing: 0.05em;`（正字距增强可读性）
- **Monospace / Telemetry / Endpoints / Logs（等宽）**：
  `--font-mono: "Anthropic Mono", "SF Mono", ui-monospace, SFMono-Regular, Menlo, monospace;`
  - 所有数字、延时、高度、速度、坐标、版本强制 `font-variant-numeric: tabular-nums;`（避免数字跳动）。
- 严格**离线可用**：不要往 HTML 里加会阻塞或违反 CSP 的外部 CDN `<link>`。

### 3. Apple Human Interface Guidelines — Layout (https://developer.apple.com/design/human-interface-guidelines/layout)
严格落实以下核心规范到 `desktop/` 和 `frontend/`：
- **Visual Hierarchy（视觉层级）**：Top-to-bottom、leading-to-trailing 自然阅读顺序；主要内容（3D 视口 / 主工作区）占据最大空间，控制项退居次要位置。
- **Margins & Safe Areas（安全区与呼吸感）**：窗口内边距遵循 8pt/16pt 网格节奏（macOS 窗口内 `16px–24px` 留白）；避开红黄绿交通灯区域；不把关键操作压在窗口最底边。
- **Grouping with Negative Space（用留白而非层层套框分组）**：减少 "盒子套盒子套盒子" 的视觉噪音！用一致的对齐、留白、极淡分割线 (`1px solid rgba(255,255,255,0.08)`) 和克制背景层次区分区域。
- **Alignment & Indentation（对齐与缩进）**：表单标签、KV 行、按钮组、状态点严格垂直/水平基线对齐。
- **Progressive Disclosure（渐进披露）**：常用操作一目了然；高级配置、原始日志、完整环境诊断收在折叠/切换视图内。
- **Fluid Motion & Apple Design（流畅物理反馈）**：
  - 按下即响应：`.btn:active`、`button:active` 施加 `transform: scale(0.97); transition: transform 90ms ease-out;`。
  - 阻尼感过渡：`cubic-bezier(0.22, 1, 0.36, 1)`，仅动画 compositor 属性（`transform`, `opacity`），永不阻塞输入。
  - 材质层次：浮层工具条 / 弹层使用 `backdrop-filter: blur(24px) saturate(180%)` + 极细亮顶边 `rgba(255,255,255,0.1)`；不把浅色半透明叠在另一层浅色半透明上。
  - 完整无障碍媒体查询：`@media (prefers-reduced-motion: reduce)`、`@media (prefers-reduced-transparency: reduce)`、`@media (prefers-contrast: more)`。

---

## 三、验收标准（务必实际运行并贴出完整实测结果到 `result.md`）
1. `cd /Users/lucasfang/Desktop/DroneLab/desktop && npm run typecheck && npm test && npm run build` 全部通过（列出新增的 preload 沙盒安全校验测试）。
2. 检查 `desktop/dist/preload/preload.js` 里的 `require(` 调用，证明**只有 `require("electron")`**。
3. 检查 `desktop/src/renderer/shell.html` 不再包含 `id="sidebar"` 或任何左侧栏样式。
4. `cd /Users/lucasfang/Desktop/DroneLab/frontend && npx tsc --noEmit && npm run build` 全部通过。
5. 用 grep 扫描 `desktop/src/` 与 `frontend/src/`（排除 `Shaders.ts`）确认旧的深蓝背景 hex（`#060911`, `#050608`, `#08090c`, `#0c0e14`, `#0f1219`, `#12161f`, `#151a24`, `#1a202c`, `#1e2636`, `#05070c`, `#080b12`, `#070a10`, `#060910`, `#02040a`）已清理干净。
6. `git -C /Users/lucasfang/Desktop/DroneLab status --short` 确认 **未修改** `backend/`、`start.sh`、`Dockerfile`、`render.yaml`、`fly.toml`、`DroneLab_DesktopApp/`。

## 交接约定
完成后把完整结果与命令输出写入任务目录 `result.md`，最后一行写 `DONE`。
