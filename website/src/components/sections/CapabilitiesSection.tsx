import { GlassCard } from '@/components/liquid-glass'
import { CAPABILITIES } from '@/data/siteContent'

function LuciaSchematic() {
  return (
    <div
      aria-label="Lucia AI command routing schematic"
      className="relative flex aspect-[16/9] w-full items-center justify-center overflow-hidden rounded-2xl border border-current/12 bg-[#08080a] p-3"
    >
      <svg
        viewBox="0 0 380 214"
        fill="none"
        role="img"
        aria-label="Prompt to Plan, Auto, or Full Auto mode routed to Local, LucaGate, or Ollama"
        className="h-full w-full"
      >
        <defs>
          <pattern id="lucia-grid" width="24" height="24" patternUnits="userSpaceOnUse">
            <path d="M24 0H0V24" stroke="rgba(255,255,255,0.05)" strokeWidth="1" />
          </pattern>
        </defs>
        <rect width="380" height="214" fill="url(#lucia-grid)" />

        {/* Prompt bar */}
        <rect x="24" y="24" width="332" height="44" rx="12" fill="#141418" stroke="rgba(255,255,255,0.16)" />
        <circle cx="46" cy="46" r="6" fill="#d97757" />
        <text x="64" y="51" fill="#f5f4f0" fontSize="14" fontFamily="JetBrains Mono Variable, monospace">
          &quot;Add 20 slalom gates&quot;
        </text>
        <rect x="255" y="38" width="2" height="16" rx="1" fill="#d97757" />
        <rect x="312" y="34" width="32" height="24" rx="8" fill="#d97757" />
        <path d="M323 46h10m0 0-3.5-3.5M333 46l-3.5 3.5" stroke="#000000" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round" />

        {/* Mode pills */}
        <g transform="translate(24 88)">
          <rect width="98" height="30" rx="15" fill="#141418" stroke="rgba(255,255,255,0.18)" />
          <text x="49" y="20" textAnchor="middle" fill="#d4d2cc" fontSize="12.5" fontWeight="600" fontFamily="Hanken Grotesk Variable, system-ui, sans-serif">
            Plan
          </text>
        </g>
        <g transform="translate(141 88)">
          <rect width="98" height="30" rx="15" fill="#141418" stroke="rgba(255,255,255,0.18)" />
          <text x="49" y="20" textAnchor="middle" fill="#d4d2cc" fontSize="12.5" fontWeight="600" fontFamily="Hanken Grotesk Variable, system-ui, sans-serif">
            Auto
          </text>
        </g>
        <g transform="translate(258 88)">
          <rect width="98" height="30" rx="15" fill="#d97757" />
          <text x="49" y="20" textAnchor="middle" fill="#000000" fontSize="12.5" fontWeight="700" fontFamily="Hanken Grotesk Variable, system-ui, sans-serif">
            Full Auto
          </text>
        </g>

        {/* Connector lines */}
        <path d="M73 118v18q0 8 8 8h109m117-26v18q0 8-8 8H190m0-26v40" stroke="rgba(255,255,255,0.22)" strokeWidth="1.5" />
        <path d="M190 144H73v14m117-14v14m0-14h117v14" stroke="#d97757" strokeWidth="1.5" strokeOpacity="0.85" />

        {/* Routing nodes */}
        {[
          { x: 24, label: 'Local', sub: 'Instant' },
          { x: 141, label: 'LucaGate', sub: 'Default' },
          { x: 258, label: 'Ollama', sub: 'Offline' },
        ].map((node, idx) => (
          <g key={node.label} transform={`translate(${node.x} 158)`}>
            <rect
              width="98"
              height="38"
              rx="10"
              fill={idx === 1 ? '#1e1916' : '#121216'}
              stroke={idx === 1 ? '#d97757' : 'rgba(255,255,255,0.18)'}
              strokeWidth="1.2"
            />
            <text x="49" y="18" textAnchor="middle" fill="#f5f4f0" fontSize="12.5" fontWeight="600" fontFamily="Hanken Grotesk Variable, system-ui, sans-serif">
              {node.label}
            </text>
            <text x="49" y="31" textAnchor="middle" fill="#a8a59e" fontSize="12" fontFamily="JetBrains Mono Variable, monospace">
              {node.sub}
            </text>
          </g>
        ))}
      </svg>
    </div>
  )
}

function OnboardSchematic() {
  return (
    <div
      aria-label="Onboard waypoint supervisor telemetry pipeline"
      className="relative flex aspect-[16/9] w-full items-center justify-center overflow-hidden rounded-2xl border border-current/12 bg-[#08080a] p-3"
    >
      <svg
        viewBox="0 0 380 214"
        fill="none"
        role="img"
        aria-label="ENU telemetry to Free Space to Route Check to Flight Controller with obstacle avoidance arc"
        className="h-full w-full"
      >
        <defs>
          <pattern id="onboard-grid" width="24" height="24" patternUnits="userSpaceOnUse">
            <path d="M24 0H0V24" stroke="rgba(255,255,255,0.05)" strokeWidth="1" />
          </pattern>
        </defs>
        <rect width="380" height="214" fill="url(#onboard-grid)" />

        {/* Mini waypoint avoidance path */}
        <path
          d="M44 96 C 110 96, 134 38, 194 38 C 254 38, 276 96, 338 96"
          stroke="#d97757"
          strokeWidth="2.2"
          strokeLinecap="round"
        />
        <line x1="44" y1="96" x2="338" y2="96" stroke="rgba(255,255,255,0.2)" strokeWidth="1.2" strokeDasharray="5 5" />

        {/* Obstacle barrier */}
        <rect x="172" y="64" width="42" height="44" rx="6" fill="#231814" stroke="#d97757" strokeOpacity="0.65" strokeWidth="1.2" />
        <path d="M181 74l24 24M205 74l-24 24" stroke="#d97757" strokeOpacity="0.45" strokeWidth="1.2" />

        {/* Waypoint markers */}
        <circle cx="44" cy="96" r="5" fill="#f5f4f0" />
        <circle cx="194" cy="38" r="5.5" fill="#d97757" />
        <circle cx="338" cy="96" r="5" fill="#f5f4f0" />
        <text x="194" y="25" textAnchor="middle" fill="#d97757" fontSize="12" fontFamily="JetBrains Mono Variable, monospace">
          verified leg
        </text>

        {/* 4-node telemetry pipeline */}
        {[
          { x: 18, w: 66, label: 'ENU', accent: false },
          { x: 102, w: 80, label: 'Free Space', accent: false },
          { x: 200, w: 86, label: 'Route Check', accent: true },
          { x: 304, w: 58, label: 'FC', accent: false },
        ].map((node) => (
          <g key={node.label} transform={`translate(${node.x} 138)`}>
            <rect
              width={node.w}
              height="44"
              rx="10"
              fill={node.accent ? '#1f1915' : '#131317'}
              stroke={node.accent ? '#d97757' : 'rgba(255,255,255,0.2)'}
              strokeWidth="1.4"
            />
            <text
              x={node.w / 2}
              y="26"
              textAnchor="middle"
              fill={node.accent ? '#faf6ed' : '#e4e2dc'}
              fontSize="12"
              fontWeight="600"
              fontFamily="Hanken Grotesk Variable, system-ui, sans-serif"
            >
              {node.label}
            </text>
          </g>
        ))}

        {/* Directional arrows */}
        {[
          [84, 102],
          [182, 200],
          [286, 304],
        ].map(([x1, x2]) => (
          <g key={x1}>
            <line x1={x1 + 2} y1="160" x2={x2 - 3} y2="160" stroke="#d97757" strokeWidth="1.6" />
            <path d={`M${x2 - 7} 156l4 4-4 4`} stroke="#d97757" strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round" />
          </g>
        ))}
      </svg>
    </div>
  )
}

function KeyCap({ label, wide = false, accent = false }: { label: string; wide?: boolean; accent?: boolean }) {
  return (
    <kbd
      className={`inline-flex h-11 items-center justify-center rounded-xl border font-mono text-[0.875rem] leading-none font-semibold shadow-[0_2px_0_rgba(0,0,0,0.2)] ${
        wide ? 'min-w-[5.25rem] px-4' : 'w-11 px-2'
      } ${
        accent
          ? 'border-accent/45 bg-accent/14'
          : 'border-current/22 bg-current/8'
      }`}
    >
      {label}
    </kbd>
  )
}

export function CapabilitiesSection() {
  return (
    <section
      id="capabilities"
      aria-labelledby="capabilities-heading"
      className="relative z-10 px-5 py-20 sm:px-8 sm:py-28"
    >
      <div className="mx-auto flex w-full max-w-6xl flex-col gap-10 sm:gap-12">
        {/* Compact header — zero intro paragraph */}
        <div className="relative flex max-w-3xl flex-col gap-3">
          <div
            aria-hidden="true"
            className="pointer-events-none absolute -inset-x-6 -inset-y-6 -z-10 rounded-[32px]"
            style={{
              background:
                'radial-gradient(ellipse 84% 88% at 32% 45%, color-mix(in srgb, var(--color-canvas) 84%, transparent) 0%, color-mix(in srgb, var(--color-canvas) 48%, transparent) 60%, transparent 100%)',
            }}
          />
          <div className="flex items-center gap-3">
            <span className="inline-flex items-center rounded-full bg-[#a64a2a] px-3 py-1 font-sans text-[0.875rem] leading-none font-semibold text-[#faf6ed] dark:bg-[#d97757] dark:text-[#000000]">
              Domains
            </span>
            <span className="font-sans text-[0.95rem] font-medium text-ink-secondary">
              Air · Land · Ocean
            </span>
          </div>
          <h2
            id="capabilities-heading"
            className="font-serif text-[clamp(2.25rem,4.4vw,3.5rem)] leading-[1.06] font-normal tracking-[-0.025em] text-ink"
          >
            Air. Land. Ocean.
          </h2>
        </div>

        {/* Visual-first 2×3 / 3×2 Bento grid */}
        <div className="grid grid-cols-1 gap-5 md:grid-cols-2 lg:grid-cols-3">
          {CAPABILITIES.map((cap) => (
            <GlassCard
              key={cap.id}
              live
              className="group flex h-full flex-col gap-4 p-4 !text-ink sm:p-5"
            >
              {cap.imageSrc ? (
                <div className="relative aspect-[16/9] w-full overflow-hidden rounded-2xl bg-black/90">
                  <img
                    src={`${import.meta.env.BASE_URL}${cap.imageSrc}`}
                    alt={cap.title}
                    loading="lazy"
                    decoding="async"
                    className="h-full w-full object-cover object-center transition-transform duration-500 group-hover:scale-[1.03] motion-reduce:transition-none motion-reduce:group-hover:scale-100"
                  />
                </div>
              ) : cap.visual === 'lucia' ? (
                <LuciaSchematic />
              ) : (
                <OnboardSchematic />
              )}

              <div className="flex flex-1 flex-col gap-2.5 px-1 pb-1">
                <div className="flex flex-col gap-1">
                  <h3 className="font-serif text-[1.4rem] leading-[1.2] font-normal">
                    {cap.title}
                  </h3>
                  <p className="font-serif text-[1rem] leading-[1.45] opacity-85">
                    {cap.tagline}
                  </p>
                </div>

                <div className="mt-auto flex flex-wrap gap-1.5 pt-1">
                  {cap.specs.map((spec) => (
                    <span
                      key={spec}
                      className="inline-flex items-center rounded-full border border-current/15 bg-current/6 px-2.5 py-1 font-mono text-[0.8125rem] leading-none"
                    >
                      {spec}
                    </span>
                  ))}
                </div>
              </div>
            </GlassCard>
          ))}
        </div>

        {/* Visual Keyboard Cluster */}
        <GlassCard live className="p-6 !text-ink sm:p-7">
          <div className="flex flex-wrap items-end justify-between gap-x-8 gap-y-6">
            {/* Left: QWE / ASD */}
            <div className="flex flex-col gap-2.5">
              <div className="flex flex-col gap-2">
                <div className="flex items-center gap-2">
                  <KeyCap label="Q" />
                  <KeyCap label="W" accent />
                  <KeyCap label="E" />
                </div>
                <div className="flex items-center gap-2">
                  <KeyCap label="A" accent />
                  <KeyCap label="S" accent />
                  <KeyCap label="D" accent />
                </div>
              </div>
              <div className="flex items-center gap-4 font-sans text-[0.8125rem] font-medium opacity-85">
                <span>WASD · Pitch / Roll</span>
                <span>Q / E · Yaw</span>
              </div>
            </div>

            {/* Center: Space + Shift */}
            <div className="flex flex-col gap-2.5">
              <div className="flex items-center gap-2">
                <KeyCap label="Space" wide />
                <KeyCap label="Shift" wide />
              </div>
              <span className="font-sans text-[0.8125rem] font-medium opacity-85">
                Climb / Dive
              </span>
            </div>

            {/* Right: M / H / R / B */}
            <div className="flex flex-col gap-2.5">
              <div className="flex flex-wrap items-center gap-2">
                {[
                  { k: 'M', label: 'Manual' },
                  { k: 'H', label: 'Hover' },
                  { k: 'R', label: 'Reset' },
                  { k: 'B', label: 'Incident' },
                ].map((item) => (
                  <div key={item.k} className="flex flex-col items-center gap-1.5">
                    <KeyCap label={item.k} />
                    <span className="font-sans text-[0.8125rem] font-medium opacity-85">
                      {item.label}
                    </span>
                  </div>
                ))}
              </div>
            </div>
          </div>
        </GlassCard>
      </div>
    </section>
  )
}

export default CapabilitiesSection
