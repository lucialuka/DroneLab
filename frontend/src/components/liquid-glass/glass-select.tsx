'use client'

import { Select, SelectContent, SelectItem, SelectLabel, SelectList, SelectTrigger, SelectValue } from '@ui-sdk/react/select'
import type { ReactNode } from 'react'

import type { GlassTempo } from './engine'

export type GlassSelectOption = { value: string; label: ReactNode; disabled?: boolean }

export type GlassSelectProps = {
  label: ReactNode
  options: GlassSelectOption[]
  value?: string | null
  defaultValue?: string | null
  onValueChange?: (value: string | null) => void
  placeholder?: string
  disabled?: boolean
  name?: string
  tempo?: GlassTempo
  className?: string
}

export function GlassSelect({
  label,
  options,
  value,
  defaultValue,
  onValueChange,
  placeholder,
  disabled,
  name,
  tempo: _tempo,
  className = '',
}: GlassSelectProps) {
  const controlled = value !== undefined ? { value } : {}
  const initial = defaultValue !== undefined ? { defaultValue } : {}

  return (
    <Select
      {...controlled}
      {...initial}
      onValueChange={(next: unknown) => onValueChange?.((next as string | null) ?? null)}
      placeholder={placeholder}
      disabled={disabled}
      name={name}
    >
      <div className={`flex w-64 flex-col gap-1.5 ${className}`}>
        <SelectLabel className="text-xs font-medium text-neutral-300">{label}</SelectLabel>
        <SelectTrigger className="flex h-9 w-full cursor-pointer items-center justify-between rounded-lg border border-white/12 bg-white/[0.05] pr-3 pl-3.5 text-[13px] font-medium text-white outline-none select-none transition-colors duration-150 hover:border-white/20 hover:bg-white/[0.08] focus-visible:ring-2 focus-visible:ring-[#D97757] focus-visible:ring-offset-1 focus-visible:ring-offset-black disabled:cursor-not-allowed disabled:opacity-40">
          <SelectValue />
          <svg
            aria-hidden
            viewBox="0 0 24 24"
            fill="none"
            stroke="currentColor"
            strokeWidth="2"
            strokeLinecap="round"
            strokeLinejoin="round"
            className="size-4 shrink-0 text-neutral-400"
          >
            <path d="m6 9 6 6 6-6" />
          </svg>
        </SelectTrigger>
      </div>
      <SelectContent
        sideOffset={6}
        className="z-50 min-w-[var(--trigger-width,12rem)] rounded-xl border border-white/[0.12] bg-[#141414]/95 p-1 text-[13px] text-[#F5F4F0] shadow-lg backdrop-blur-xl outline-none"
      >
        <SelectList className="max-h-72 overflow-y-auto rounded-lg outline-none">
          {options.map((o) => (
            <SelectItem
              key={o.value}
              value={o.value}
              disabled={o.disabled}
              className="relative flex h-8 cursor-pointer items-center rounded-md px-2.5 font-medium text-neutral-200 outline-none select-none transition-colors duration-150 data-[disabled]:cursor-not-allowed data-[disabled]:opacity-40 data-[highlighted]:bg-white/10 data-[highlighted]:text-white data-[selected]:bg-white/12 data-[selected]:font-semibold data-[selected]:text-white"
            >
              {o.label}
            </SelectItem>
          ))}
        </SelectList>
      </SelectContent>
    </Select>
  )
}

export default GlassSelect
