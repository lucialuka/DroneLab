import { ArrowRight01Icon } from '@hugeicons/core-free-icons'
import { HugeiconsIcon } from '@hugeicons/react'
import { useState } from 'react'

import { GlassCard } from '@/components/liquid-glass'
import { ARCHITECTURE_NODES, type ArchitectureNode } from '@/data/siteContent'

type NodeId = ArchitectureNode['id']

export function SystemArchitectureVisual() {
  const [selectedId, setSelectedId] = useState<NodeId>('physics')

  const activeNode =
    ARCHITECTURE_NODES.find((node) => node.id === selectedId) ?? ARCHITECTURE_NODES[1]

  return (
    <GlassCard live className="flex flex-col gap-6 p-5 !text-ink sm:p-7">
      {/* Interactive 6-node horizontal dataflow schematic */}
      <div className="relative">
        {/* Subtle horizontal flow rail behind nodes on desktop */}
        <svg
          aria-hidden="true"
          viewBox="0 0 1000 40"
          preserveAspectRatio="none"
          className="pointer-events-none absolute inset-x-6 top-1/2 hidden h-10 -translate-y-1/2 lg:block"
        >
          <line
            x1="0"
            y1="20"
            x2="1000"
            y2="20"
            stroke="currentColor"
            strokeOpacity="0.22"
            strokeWidth="2"
            strokeDasharray="6 6"
          />
        </svg>

        <div
          role="radiogroup"
          aria-label="DroneLab system architecture modules"
          className="relative z-10 grid grid-cols-2 gap-3 sm:grid-cols-3 lg:grid-cols-6"
        >
          {ARCHITECTURE_NODES.map((node, index) => {
            const isSelected = node.id === activeNode.id
            return (
              <div key={node.id} className="relative flex items-center">
                <button
                  type="button"
                  role="radio"
                  aria-checked={isSelected}
                  onClick={() => setSelectedId(node.id)}
                  className={`flex h-full min-h-[4.5rem] w-full cursor-pointer flex-col items-start justify-between gap-1.5 rounded-2xl border px-3.5 py-3 text-left transition-[background-color,border-color,box-shadow] outline-none focus-visible:ring-2 focus-visible:ring-accent ${
                    isSelected
                      ? 'border-accent bg-accent/14 ring-1 ring-accent'
                      : 'border-current/15 bg-current/6 hover:bg-current/10'
                  }`}
                >
                  <div className="flex w-full items-center justify-between gap-2">
                    <span className="font-sans text-[0.9rem] leading-tight font-semibold">
                      {node.label}
                    </span>
                    <span
                      aria-hidden="true"
                      className={`size-2 shrink-0 rounded-full ${
                        isSelected ? 'bg-accent' : 'bg-current/25'
                      }`}
                    />
                  </div>
                  <span className="font-mono text-[0.8125rem] leading-none opacity-80">
                    {node.metric}
                  </span>
                </button>

                {index < ARCHITECTURE_NODES.length - 1 && (
                  <span
                    aria-hidden="true"
                    className="pointer-events-none absolute -right-2.5 z-20 hidden text-accent lg:inline-flex"
                  >
                    <HugeiconsIcon icon={ArrowRight01Icon} strokeWidth={2.2} className="size-3.5" />
                  </span>
                )}
              </div>
            )
          })}
        </div>
      </div>

      {/* 4-column key → value technical telemetry strip */}
      <dl
        aria-live="polite"
        className="grid grid-cols-1 gap-4 border-t border-current/12 pt-5 sm:grid-cols-2 lg:grid-cols-4"
      >
        {activeNode.specs.map((spec) => (
          <div key={spec.k} className="flex flex-col gap-1">
            <dt className="font-mono text-[0.8125rem] leading-none font-medium opacity-75">
              {spec.k}
            </dt>
            <dd className="font-serif text-[1.1rem] leading-[1.35] sm:text-[1.16rem]">
              {spec.v}
            </dd>
          </div>
        ))}
      </dl>
    </GlassCard>
  )
}

export default SystemArchitectureVisual
