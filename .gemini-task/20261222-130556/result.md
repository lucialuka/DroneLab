# Milestone 2: Clean Surface Kit & Shell / HUD / Viewport Refinement

## Modified Files (10/10 owned files, strict ownership respected)
1. `frontend/src/components/liquid-glass/glass-layer.tsx` — Lightweight CSS-only/no-op passthroughs preserving all exported symbols & types (`GlassLayer`, `GlassStyles`, `GlassSwap`, `GlassReveal`, `GLASS_REVEAL`, `followGlass`, `GLASS_CSS`, `useGlassTempo`, `lightGlass`, `whenSettled`, `GlassLayerProps`, `GlassMaterial`, `GlassDroplet`, `GlassOptics` + default); zero WebGL2 canvas attachment, zero `dom-snapshot` (`drawDom`/`drawAround`), zero `PULL` drag stretch, zero `blur(10px) brightness(0)` letter-blur keyframes.
2. `frontend/src/components/liquid-glass/glass-button.tsx` — Clean dark Tailwind surfaces (`border-white/12`, `150ms` transitions, focus-visible rings), preserving all props, `asChild`, and `@ui-sdk/react/button` semantics.
3. `frontend/src/components/liquid-glass/glass-button-group.tsx` — Clean CSS button group & item surfaces with `150ms` transitions, preserving `@ui-sdk/react/toolbar` ARIA/roving focus and all exports/props.
4. `frontend/src/components/liquid-glass/glass-tabs.tsx` — Removed `<GlassLens />` (`drawAround` snapshot); crisp CSS active-pill highlight with `150ms` transitions, preserving `@ui-sdk/react/segmented-control` ARIA & keyboard behavior.
5. `frontend/src/components/liquid-glass/glass-select.tsx` — Removed `<GlassPopupAnchor>`/`<GlassPopupSurface>` gooey neck/snapshot; clean CSS popover (`border-white/12 bg-[#111318]/95 backdrop-blur-md shadow-lg`), preserving `@ui-sdk/react/select` ARIA, typeahead & keyboard behavior.
6. `frontend/src/index.css` — Refined `.studio-panel`, `.studio-section`, `.studio-input`, `.studio-textarea` with hairline `1px` borders and `150ms` transitions.
7. `frontend/src/components/TopBar.tsx` — Removed `toast` import & calls, added slim inline error status, removed neon icon/dot glows, replaced `GlassActionButton` with crisp `GlassButton` + spinner loading state; preserved all 9 controls + `Studio · {mode}` + WS indicator.
8. `frontend/src/components/Viewport3D/HudOverlay.tsx` — Removed `toast` import & calls (replaced with panel-local inline status inside Navigation drawer), replaced `GlassCard` wrappers with `rounded-xl border border-white/12 bg-[#08090c]/88 backdrop-blur-md`, removed `animate-pulse` dots, neon amber glow, and heavy drop shadows; preserved all camera, shader, gizmo, real-world, navigation, telemetry, keycap, FPV, and attribution UI.
9. `frontend/src/components/Viewport3D/Viewport3D.tsx` — Removed `toast` import & call on map click-to-add-waypoint.
10. `frontend/src/components/Viewport3D/GlobeMapPicker.tsx` — Removed `toast` import & calls (displaying build/load errors inline in bar/overlay), removed `animate-pulse` progress dots and heavy drop shadows in favor of crisp `border-white/12` surfaces; preserved all search, 66 curated places, globe, map, TerraDraw, and build overlay UI.

## Verification
- Legacy reference scan across owned files (`toast|animate-pulse|drawDom|drawAround|blur(10px)|GlassLens|GlassPopupAnchor|GlassPopupSurface`): `CLEAN` (exit 0)
- `npx tsc --noEmit && npm run build` in `/Users/lucasfang/Desktop/DroneLab/frontend`: **exit 0**
```text
> dronelab-frontend@1.0.0 build
> vite build

vite v6.4.6 building for production...
transforming...
✓ 812 modules transformed.
rendering chunks...
computing gzip size...
dist/index.html                                 0.51 kB │ gzip:     0.35 kB
dist/assets/index-BRr8JFXP.css                171.46 kB │ gzip:    25.79 kB
dist/assets/runtime-CJdAJ0Ae.js                21.59 kB │ gzip:     8.01 kB
dist/assets/sheet-presentation-b4AkZUW3.js     39.61 kB │ gzip:    14.51 kB
dist/assets/index-BaW0p_ON.js               4,422.83 kB │ gzip: 1,258.90 kB
✓ built in 5.42s
```

DONE
