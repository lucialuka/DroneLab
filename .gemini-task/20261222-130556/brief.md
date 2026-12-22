# Milestone 2: Clean Surface Kit & Shell / HUD / Viewport Refinement (R1, R2, R3)

## Goal
Refine the DroneLab surface kit, TopBar, 3D HUD overlay, 3D viewport, and GlobeMapPicker for clean production use (inspired by React Bits / Aceternity UI restraint: crisp hairline `1px` borders, subtle `150ms` CSS transitions, zero corner pop-outs, zero WebGL2 DOM-snapshot / rubber-band / letter-blur noise), while preserving **every** parameter, control, keyboard shortcut, and TypeScript export.

## Strict File Ownership (ONLY edit these files)
1. `frontend/src/index.css`
2. `frontend/src/components/TopBar.tsx`
3. `frontend/src/components/Viewport3D/HudOverlay.tsx`
4. `frontend/src/components/Viewport3D/Viewport3D.tsx`
5. `frontend/src/components/Viewport3D/GlobeMapPicker.tsx`
6. `frontend/src/components/liquid-glass/glass-layer.tsx`
7. `frontend/src/components/liquid-glass/glass-button.tsx`
8. `frontend/src/components/liquid-glass/glass-button-group.tsx`
9. `frontend/src/components/liquid-glass/glass-tabs.tsx`
10. `frontend/src/components/liquid-glass/glass-select.tsx`

Do NOT modify `App.tsx`, `useKeyboardControl.ts`, `glass-action-button.tsx`, `glass-toast.tsx`, `liquid-glass/index.ts`, `liquid-glass/controls/RangeSlider.tsx`, `liquid-glass/controls/Switch.tsx`, `LeftPanel/*`, `RightPanel/*`, `DatasetExplorer.tsx`, `SceneEngine.ts`, `RobotBuilder3D.ts`, `WorldBuilder3D.ts`, `Shaders.ts`, `frontend/tests/*`, or `backend/*`.

## Exact Requirements
1. **Surface Kit (`glass-layer.tsx`, `glass-button.tsx`, `glass-button-group.tsx`, `glass-tabs.tsx`, `glass-select.tsx`)**:
   - **CRITICAL**: Preserve ALL exported TypeScript symbols and prop signatures across all 5 files (`GlassLayer`, `GlassStyles`, `GlassSwap`, `GlassReveal`, `GLASS_REVEAL`, `followGlass`, `GLASS_CSS`, `useGlassTempo`, `lightGlass`, `whenSettled`, `GlassLayerProps`, `GlassMaterial`, `GlassDroplet`, `GlassOptics`; `GlassButton`, `GlassButtonProps`, `GlassButtonSize`; `GlassButtonGroup`, `GlassButtonGroupItem`, `GlassButtonGroupSeparator`, `GlassButtonGroupText`, `GlassButtonGroupProps`, `GlassButtonGroupItemProps`, `GlassButtonGroupSize`, `GlassButtonGroupOrientation`; `GlassTabs`, `GlassTabsProps`, `GlassTabOption`; `GlassSelect`, `GlassSelectProps`, `GlassSelectOption` + default exports) so `liquid-glass/index.ts` and unused sibling files compile cleanly.
   - In `glass-layer.tsx`: convert `GlassLayer`, `GlassStyles`, `GlassSwap`, `GlassReveal`, `followGlass`, `lightGlass`, `whenSettled` into lightweight CSS-only/no-op passthroughs with ZERO `dom-snapshot` (`drawDom`/`drawAround`), ZERO WebGL2 canvas attachment, ZERO `PULL` drag stretch, and ZERO `blur(10px) brightness(0)` letter-blur keyframes. Keep `GlassSwap` and `GlassReveal` rendering children cleanly without blur animation.
   - In `glass-button.tsx` and `glass-button-group.tsx`: remove WebGL2 `GlassLayer` / `GlassSwap` overhead and replace with clean dark Tailwind/Aceternity-inspired button surfaces (`border-white/12`, crisp hover/active `150ms` transitions, crisp focus-visible rings), keeping all props (`material`, `size`, `icon`, `iconPosition`, `tint`, `reveal`, `asChild`, etc.) and ARIA/button semantics intact.
   - In `glass-tabs.tsx`: preserve `@ui-sdk/react/segmented-control` ARIA & keyboard behavior, remove `<GlassLens />` (`drawAround()` snapshot), and use clean CSS active-pill highlight (`bg-white/12 text-white border border-white/15` or crisp indicator) with `150ms` transition.
   - In `glass-select.tsx`: preserve `@ui-sdk/react/select` ARIA, typeahead & keyboard behavior, remove `<GlassPopupAnchor>`/`<GlassPopupSurface>` (gooey neck / `drawDom` snapshot), and render the dropdown list with clean CSS popover styling (`border border-white/12 bg-[#111318]/95 backdrop-blur-md shadow-lg`).
2. **`frontend/src/index.css`**:
   - Refine `.studio-panel`, `.studio-section`, `.studio-input`, etc. for clean, crisp Aceternity/React Bits surface hierarchy (hairline `1px` borders `rgba(255,255,255,0.1)`, clean dark backgrounds, subtle transitions, zero heavy glow clutter).
3. **`frontend/src/components/TopBar.tsx`**:
   - Remove `toast` import and all `toast(...)` calls! Add optional slim panel-local inline status/error text inside `TopBar` only for explicit action errors or brief status if useful (never floating or pop-out).
   - Remove neon icon glow (`shadow-[0_0_20px_rgba(50,145,255,0.35)]`) and dot glow (`shadow-[0_0_8px_#34d399]`).
   - Replace `GlassActionButton` gooey/blur-letter effects with a clean button (or clean `GlassActionButton` usage once M1 simplifies it — even better, use a crisp solid/accent `<button>` or `GlassButton` with spinner/loading state for `Start Online RL` / `Stop Training` so there is zero droplet/spacer jitter). Keep all 9 controls + `Studio · {mode}` readout + WS indicator intact!
4. **`frontend/src/components/Viewport3D/HudOverlay.tsx`**:
   - Remove `toast` import and all `toast(...)` calls; replace navigation drawer `toast` calls (address geocode, A* route plan errors/results) with panel-local inline status/error text inside the Navigation drawer.
   - Replace heavy `GlassCard` wrappers (AI Progress Card, Telemetry Card) with clean crisp dark translucent cards (`rounded-xl border border-white/12 bg-[#08090c]/88 backdrop-blur-md`).
   - Remove `animate-pulse` dots, neon amber glow (`shadow-[0_0_24px_rgba(245,158,11,0.28)]`), and heavy `shadow-[0_20px_56px_...]` drop shadows.
   - Preserve EVERY camera mode (`Orbit|Chase|FPV|Top|Free-Fly`), `Reset`, status pills, shader mode (`PBR|Wire|Contour|Thermal`), gizmos (`CoM|Inertia|Thrust|Vel|LiDAR|Trail|Caliper`), `PIP`, `Collision`, real-world strip (`Reconstructed|Photorealistic`, `Collision`, `Roads`, `Solar Time`, Quality, `Navigation (N)`), Navigation drawer controls, telemetry readouts, keycap legend, FPV frame, and attribution bar.
5. **`frontend/src/components/Viewport3D/Viewport3D.tsx`**:
   - Remove `toast` import and `toast(...)` call on map click-to-add-waypoint (the waypoint appears immediately in 3D + HUD count). Keep everything else intact.
6. **`frontend/src/components/Viewport3D/GlobeMapPicker.tsx`**:
   - Remove `toast` import and all `toast(...)` calls; display build/load errors inline in the overlay/bar!
   - Remove `animate-pulse` on progress dots and heavy `shadow-[0_18px_48px_...]` / `shadow-[0_16px_48px_...]` drop shadows in favor of crisp `border-white/12` surfaces. Keep all search, 66 curated places, globe, map, TerraDraw, and build overlay UI intact.

## Verification & Delivery
Run in `/Users/lucasfang/Desktop/DroneLab/frontend`:
`npx tsc --noEmit && npm run build` -> must exit 0 with zero errors.
Write exact modified files and verification output into `result.md`, ending the last line with `DONE`.