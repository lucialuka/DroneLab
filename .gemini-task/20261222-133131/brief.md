# New Task — Milestone 3: Inspector Panels, AI Copilot & Dataset Explorer Cleanup + Inline Feedback (R1, R2, R3)

Milestone 1 is complete and Milestone 2 is also complete. Now execute **Milestone 3** in `/Users/lucasfang/Desktop/DroneLab`.

## Goal
Remove all `toast(...)` imports/calls across the inspector panels, AI Copilot panel, and Dataset Explorer, replacing explicit action errors/confirmations with clean **panel-local inline status/error banners**, deduplicate the `3D Collision Wireframe Overlay` switch in `EnvironmentPanel.tsx`, and refine section/surface styling for a clean, neat production UI while preserving **every single parameter, slider, switch, select, input, chart, table, and button** (including any newly added controls already in `RLModelPanel.tsx` such as `Embedded Control Prior (Anti-Drop)` / `use_control_prior` and `use_control_bridge`).

## Strict File Ownership (ONLY edit these 5 files)
1. `frontend/src/components/LeftPanel/DevicePanel.tsx`
2. `frontend/src/components/LeftPanel/EnvironmentPanel.tsx`
3. `frontend/src/components/LeftPanel/RLModelPanel.tsx`
4. `frontend/src/components/RightPanel/AIConnectionPanel.tsx`
5. `frontend/src/components/DatasetView/DatasetExplorer.tsx`

Do NOT modify `App.tsx`, `TopBar.tsx`, `HudOverlay.tsx`, `Viewport3D.tsx`, `GlobeMapPicker.tsx`, `useKeyboardControl.ts`, `index.css`, `liquid-glass/*`, `frontend/src/types/dronelab.ts`, `frontend/tests/*`, or `backend/*`.

## Exact Requirements
1. **Remove ALL `toast` imports & calls in all 5 files**:
   - Remove `import { toast } from '@/components/liquid-glass/glass-toast'` from all 5 files.
   - Replace `toast.error(...)` / `toast.success(...)` / `toast(...)` with simple **panel-local inline status/error state** (a small inline banner in the panel/subtab header or near the action area, styled cleanly with `border-rose-500/30 bg-rose-500/10 text-rose-200` for errors and `border-emerald-500/25 bg-emerald-500/10 text-emerald-200` for explicit confirmations like CAD/manual import, course build, BYOK save/test, OAuth, SSH probe/run/pull, integrity check, or export).
   - Routine slider/toggle/select changes that already update visible control state do NOT need noisy banners (only explicit save/action confirmations or errors need inline feedback).
   - **Never** render floating/fixed corner pop-outs (`position: fixed` corner overlays). All feedback must be inline in-flow inside its panel.
2. **`EnvironmentPanel.tsx` Deduplication (R3)**:
   - On the `World` subtab, when `realWorldScene` is active, `Collision Wireframe Overlay` is already rendered inside the Active Real-World Scene card. Wrap the standalone `3D Collision Wireframe Overlay` card below it with `{!realWorldScene && (...)}` so there are never two identical `Collision Wireframe Overlay` switches rendered simultaneously on the `World` subtab! (Keep the one on the `Course` subtab intact.)
3. **`AIConnectionPanel.tsx` Cleanliness (R3)**:
   - Remove redundant `shadow-[0_0_8px_#34d399]` dot glows.
   - Keep the Triad status strip (`Nemotron Ultra`, `Meta Muse Ember 1.1`, `DeepSeek-V4.1-Flash`) clean and compact (single-line or tight rows without bloated padding/decoration).
   - Surface BYOK save/test, OAuth start/verify/disconnect, AI patch applied, and AI error feedback cleanly via inline in-panel status/error notice.
   - Keep all Free Triad, BYOK, OAuth, Quick Action Chips (`Design Drone`, `Build World`, `Add Incidents`, `Tune Reward`), chat/step progress stream, and composer intact.
4. **`DevicePanel.tsx`, `RLModelPanel.tsx`, `DatasetExplorer.tsx` Functional Parity & Polish (R3)**:
   - Preserve EVERY subtab (`Models|Inertia|Motors|Sensors`, `Algo|Parallel|Models|Reward|SSH`), EVERY existing and newly added parameter/slider/input/switch/select/button/chart/table/badge/readout (do NOT revert `Embedded Control Prior (Anti-Drop)` or `use_control_bridge` in `RLModelPanel.tsx`).
   - Refine section borders, spacing, and typography for a clean, restrained dark UI (`border-white/10`, consistent `studio-section` / `studio-input` hierarchy, remove redundant neon glows or heavy drop shadows).

## Verification & Delivery
Run in `/Users/lucasfang/Desktop/DroneLab`:
1. `grep -rn "glass-toast\|\btoast\b" frontend/src/components/LeftPanel/ frontend/src/components/RightPanel/ frontend/src/components/DatasetView/` -> confirm 0 matches.
2. `cd /Users/lucasfang/Desktop/DroneLab/frontend && npx tsc --noEmit && npm run build` -> must exit 0 with zero errors.
3. Write exact modified files and verification output into the new task's `result.md`, ending the last line with `DONE`.