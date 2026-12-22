# Milestone 1: Eliminate Corner Pop-Outs, Top-Left Waves & Wave/Toast Runtime Paths

## Goal
Eliminate the left-corner pop-out toast stack and the top-left WebGL2 wave/gather/sweep distortion effects from DroneLab while keeping the frontend compiling cleanly (`npx tsc --noEmit && npm run build`) so Milestones 2 and 3 can migrate panel `toast(...)` calls to inline status/error feedback.

## Strict File Ownership (ONLY edit/delete these files)
1. `frontend/src/App.tsx`
2. `frontend/src/hooks/useKeyboardControl.ts`
3. `frontend/src/components/liquid-glass/index.ts`
4. `frontend/src/components/liquid-glass/glass-action-button.tsx`
5. `frontend/src/components/liquid-glass/glass-toast.tsx` (convert to a zero-DOM, zero-gather no-op shim for now; Milestone 4/final cleanup will delete it after M2/M3 remove remaining `toast` imports)
6. Delete:
   - `frontend/src/components/liquid-glass/glass-gather.ts`
   - `frontend/src/components/liquid-glass/glass-sweep.ts`
   - `frontend/src/components/liquid-glass/glass-wave-model.ts`
   - `frontend/src/components/liquid-glass/glass-wave-renderer.ts`

Do NOT modify any other files (do not edit `TopBar.tsx`, `HudOverlay.tsx`, `Viewport3D.tsx`, `GlobeMapPicker.tsx`, `DevicePanel.tsx`, `EnvironmentPanel.tsx`, `RLModelPanel.tsx`, `AIConnectionPanel.tsx`, `DatasetExplorer.tsx`, `glass-layer.tsx`, `glass-button.tsx`, `glass-tabs.tsx`, `glass-select.tsx`, or any `backend/` files).

## Exact Requirements
1. **`frontend/src/App.tsx`**:
   - Remove `import { GlassToaster } from '@/components/liquid-glass/glass-toast'` and remove `<GlassToaster side="top" align="start" offset={68} title="DroneLab" />`.
   - Preserve everything else (`GlassStyles`, `TopBar`, 3-column layout, `ViewportErrorBoundary`, `useSimWebSocket`, `useKeyboardControl`).
2. **`frontend/src/hooks/useKeyboardControl.ts`**:
   - Remove `import { toast } from '@/components/liquid-glass/glass-toast'` and all `toast(...)` calls (`KeyM`, `KeyH`, `KeyR`, `KeyB`). Keep all keyboard control logic, store updates, and 20Hz heartbeat intact.
3. **`frontend/src/components/liquid-glass/glass-toast.tsx`**:
   - Replace implementation with a minimal zero-DOM, zero-WebGL, zero-`glass-gather` no-op shim (without importing `glass-gather` or `@ui-sdk/react/toast`) that preserves TypeScript compatibility for existing callers until M2/M3 replace them:
     - `toast(title: string, options?: Record<string, unknown>)` plus `toast.success`, `toast.error`, `toast.info`, `toast.warning`, `toast.loading`, `toast.dismiss`, `toast.promise` (all safe no-ops returning empty string/resolved value as appropriate).
     - `createToaster`, `GlassToaster`, `GlassToast`, `GlassToastTitle`, `GlassToastDescription`, `GlassToastAction`, `GlassToastClose`, `HAZE`, `ARRIVE`, `LEAVE`, and types `GlassToastData`, `GlassToasterProps`, `GlassToastProps` (all rendering `null` / no-op).
4. **`frontend/src/components/liquid-glass/glass-action-button.tsx`**:
   - Remove the `glass-sweep` import (`sweepFrom`, `sweepPage`, `SWEEP`, `SweepFrom`), remove `LETTERS_CSS` / `<style href="liquid-glass-letters">` and letter-by-letter `blur(10px) brightness(0)` animation (`data-glass-letter`, `LABEL_MASK`), and remove `flushSync` / `sweepPage` wave execution.
   - Preserve **all** exported TypeScript symbols and prop signatures (`GlassActionButton`, `GlassActionButtonProps`, `GlassActionState`, `GlassActionSweep`, default export).
   - Keep `onAction`, `onActionError`, `pendingLabel`, `successLabel`, `errorLabel`, `resetAfter`, `resetKey`, `disabled`, and `sweep` prop (if `sweep` is passed as an object with `change`, still execute `work.then(() => { land(); turn.change?.() }, fail)` cleanly without any screen wave). Render label cleanly without blur-letter animation.
5. **`frontend/src/components/liquid-glass/index.ts`**:
   - Verify all existing barrel exports still compile cleanly with zero references to `glass-toast`, `glass-gather`, `glass-sweep`, or `glass-wave-*`.
6. **Delete** `glass-gather.ts`, `glass-sweep.ts`, `glass-wave-model.ts`, `glass-wave-renderer.ts` after verifying nothing in `frontend/src/` imports them.

## Verification & Delivery
Run in `/Users/lucasfang/Desktop/DroneLab`:
1. `grep -rn -E "GlassToaster|glass-gather|glass-sweep|glass-wave|gatherPage|sweepPage" frontend/src/` -> confirm 0 matches (or explain any match if in deleted/commented files, should be 0 matches).
2. `cd /Users/lucasfang/Desktop/DroneLab/frontend && npx tsc --noEmit && npm run build` -> must exit 0 with zero errors.
3. Write exact changed/deleted files and full command outputs into `result.md` in the task directory, ending the last line with `DONE`.