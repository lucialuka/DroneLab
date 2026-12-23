'use client'

import { Toolbar, ToolbarButton, ToolbarGroup, ToolbarSeparator } from '@ui-sdk/react/toolbar'
import {
  Children,
  cloneElement,
  createContext,
  isValidElement,
  useContext,
  useEffect,
  useRef,
  useState,
  type ButtonHTMLAttributes,
  type FocusEvent,
  type HTMLAttributes,
  type PointerEvent,
  type ReactElement,
  type ReactNode,
} from 'react'

import type { GlassTempo } from './engine'
import { GLASS_REVEAL, GlassReveal, type GlassMaterial } from './glass-layer'

export type GlassButtonGroupSize = 'sm' | 'md' | 'lg'
export type GlassButtonGroupOrientation = 'horizontal' | 'vertical'

export type GlassButtonGroupProps = {
  children?: ReactNode
  orientation?: GlassButtonGroupOrientation
  size?: GlassButtonGroupSize
  material?: GlassMaterial
  tint?: number
  disabled?: boolean
  loop?: boolean
  tempo?: GlassTempo
  className?: string
} & Omit<HTMLAttributes<HTMLDivElement>, 'children' | 'className'>

export type GlassButtonGroupItemProps = {
  children?: ReactNode
  asChild?: boolean
  reveal?: string
  className?: string
} & Omit<ButtonHTMLAttributes<HTMLButtonElement>, 'children' | 'className'>

type Group = { size: GlassButtonGroupSize; vertical: boolean }

const GroupContext = createContext<Group>({ size: 'md', vertical: false })
const Bar = createContext(false)

type FrameProps = Pick<GlassButtonGroupProps, 'children' | 'orientation' | 'disabled' | 'loop' | 'className'> &
  Omit<HTMLAttributes<HTMLDivElement>, 'children' | 'className'>

function Frame({ children, orientation, disabled, loop, ...rest }: FrameProps) {
  const nested = useContext(Bar)
  if (nested) {
    return (
      <ToolbarGroup disabled={disabled} {...rest}>
        {children}
      </ToolbarGroup>
    )
  }
  return (
    <Toolbar orientation={orientation} disabled={disabled} loop={loop} {...rest}>
      <Bar.Provider value>{children}</Bar.Provider>
    </Toolbar>
  )
}

const bodies: Record<GlassButtonGroupSize, { pad: string; corners: string }> = {
  sm: { pad: 'p-0.5', corners: 'rounded-lg' },
  md: { pad: 'p-0.5', corners: 'rounded-lg' },
  lg: { pad: 'p-1', corners: 'rounded-xl' },
}

const rules: Record<GlassButtonGroupSize, string> = { sm: 'h-3.5', md: 'h-4', lg: 'h-5' }

const items: Record<GlassButtonGroupSize, string> = {
  sm: 'h-7 min-w-7 gap-1.5 px-2.5 text-[12px] [&_svg]:size-3.5',
  md: 'h-8 min-w-8 gap-1.5 px-3 text-[13px] [&_svg]:size-4',
  lg: 'h-10 min-w-10 gap-2 px-4 text-[14px] [&_svg]:size-[18px]',
}

const gaps: Record<GlassButtonGroupSize, number> = { sm: 6, md: 8, lg: 8 }
const TOUCH_HOLD = 1200

const surfaces: Record<GlassMaterial, string> = {
  clear: 'border border-white/12 bg-white/[0.05] text-white backdrop-blur-md',
  tinted: 'border border-white/12',
}

export function GlassButtonGroup({
  children,
  orientation = 'horizontal',
  size = 'md',
  material = 'tinted',
  tint: _tint,
  disabled,
  loop,
  tempo,
  className = '',
  ...rest
}: GlassButtonGroupProps) {
  const vertical = orientation === 'vertical'
  if (Children.toArray(children).some((child) => isValidElement(child) && child.type === GlassButtonGroup)) {
    return (
      <Frame
        orientation={orientation}
        disabled={disabled}
        loop={loop}
        data-glass-tempo={tempo}
        className={`inline-flex shrink-0 gap-2 ${vertical ? 'flex-col items-stretch' : 'items-center'} ${className}`}
        {...rest}
      >
        {children}
      </Frame>
    )
  }

  const defaultBg = material === 'tinted' && !/(^|\s)!?bg-/.test(className) ? 'bg-white/[0.06] text-[#F5F4F0]' : ''
  const corners = /(^|\s)!?rounded-/.test(className) ? '' : bodies[size].corners

  return (
    <Frame
      orientation={orientation}
      disabled={disabled}
      loop={loop}
      data-glass-tempo={tempo}
      className={`inline-flex shrink-0 ${vertical ? 'flex-col items-stretch' : 'items-center'} gap-0.5 ${corners} ${bodies[size].pad} font-medium whitespace-nowrap select-none ${surfaces[material]} ${defaultBg} ${className}`}
      {...rest}
    >
      <GroupContext.Provider value={{ size, vertical }}>{children}</GroupContext.Provider>
    </Frame>
  )
}

export function GlassButtonGroupItem({
  children,
  asChild = false,
  reveal,
  className = '',
  type = 'button',
  ...rest
}: GlassButtonGroupItemProps) {
  const { size } = useContext(GroupContext)
  const bar = useContext(Bar)
  const classes = `inline-flex shrink-0 cursor-pointer items-center justify-center rounded-md ${items[size]} outline-none transition-colors duration-150 hover:bg-white/10 active:bg-white/15 focus-visible:ring-2 focus-visible:ring-[#D97757] disabled:pointer-events-none disabled:opacity-40 aria-disabled:pointer-events-none aria-disabled:opacity-40 [&_svg]:shrink-0`

  const [open, setOpen] = useState(false)
  const closing = useRef(0)
  useEffect(() => () => clearTimeout(closing.current), [])
  const opening = reveal !== undefined && !asChild

  const turn = (next: boolean, after = 0) => {
    clearTimeout(closing.current)
    if (after) closing.current = window.setTimeout(() => setOpen(next), after)
    else setOpen(next)
  }

  const { onPointerEnter, onPointerLeave, onFocus, onBlur, style, ...plain } = rest
  const reach = opening
    ? {
        'aria-label': reveal,
        ...plain,
        style: { '--glass-gap': `${gaps[size]}px`, ...style } as ButtonHTMLAttributes<HTMLButtonElement>['style'],
        onPointerEnter: (event: PointerEvent<HTMLButtonElement>) => {
          onPointerEnter?.(event)
          turn(true)
        },
        onPointerLeave: (event: PointerEvent<HTMLButtonElement>) => {
          onPointerLeave?.(event)
          turn(false, event.pointerType === 'touch' ? TOUCH_HOLD : 0)
        },
        onFocus: (event: FocusEvent<HTMLButtonElement>) => {
          onFocus?.(event)
          if (event.currentTarget.matches(':focus-visible')) turn(true)
        },
        onBlur: (event: FocusEvent<HTMLButtonElement>) => {
          onBlur?.(event)
          turn(false)
        },
      }
    : rest

  const shape = opening ? `transition-[padding,background-color] ${GLASS_REVEAL}` : ''
  const face = opening ? (
    <GlassReveal word={reveal} shown={open} keep>
      {children}
    </GlassReveal>
  ) : (
    children
  )

  if (bar) {
    return (
      <ToolbarButton
        render={asChild ? (Children.only(children) as ReactElement) : undefined}
        type={type}
        className={`${classes} ${shape} ${className}`}
        {...reach}
      >
        {asChild ? undefined : face}
      </ToolbarButton>
    )
  }

  if (asChild) {
    const child = Children.only(children) as ReactElement<{ className?: string }>
    return cloneElement(child, { ...rest, className: `${classes} ${child.props.className ?? ''} ${className}` } as Record<string, unknown>)
  }

  return (
    <button type={type} className={`${classes} ${shape} ${className}`} {...reach}>
      {face}
    </button>
  )
}

export function GlassButtonGroupSeparator({ className = '' }: { className?: string }) {
  const { size, vertical } = useContext(GroupContext)
  const bar = useContext(Bar)
  const line = (
    <span
      role="separator"
      aria-orientation={vertical ? 'horizontal' : 'vertical'}
      className={`shrink-0 bg-white/12 ${vertical ? 'mx-2 my-0.5 h-px' : `mx-0.5 ${rules[size]} w-px`} ${className}`}
    />
  )
  return bar ? <ToolbarSeparator render={line} /> : line
}

export function GlassButtonGroupText({
  children,
  className = '',
  ...rest
}: { children?: ReactNode; className?: string } & Omit<HTMLAttributes<HTMLSpanElement>, 'children' | 'className'>) {
  const { size } = useContext(GroupContext)
  return (
    <span className={`inline-flex shrink-0 items-center justify-center ${items[size]} font-medium text-neutral-400 ${className}`} {...rest}>
      {children}
    </span>
  )
}

export default GlassButtonGroup
