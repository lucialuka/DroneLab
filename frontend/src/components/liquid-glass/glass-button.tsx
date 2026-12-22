'use client'

import { Button } from '@ui-sdk/react/button'
import { Children, cloneElement, type ComponentProps, type ReactElement, type ReactNode } from 'react'

import type { GlassTempo } from './engine'
import type { GlassMaterial } from './glass-layer'

export type GlassButtonSize = 'sm' | 'md' | 'lg' | 'xl'

export type GlassButtonProps = {
  children?: ReactNode
  material?: GlassMaterial
  size?: GlassButtonSize
  icon?: ReactNode
  iconPosition?: 'start' | 'end'
  tint?: number
  pull?: boolean
  asChild?: boolean
  tempo?: GlassTempo
  className?: string
} & Omit<ComponentProps<typeof Button>, 'children' | 'className' | 'render'>

const sizes: Record<GlassButtonSize, string> = {
  sm: 'h-8 gap-1.5 px-3.5 text-[12px] [&_svg]:size-3.5',
  md: 'h-9 gap-2 px-4 text-[13px] [&_svg]:size-4',
  lg: 'h-11 gap-2 px-5 text-[14px] [&_svg]:size-[18px]',
  xl: 'h-14 gap-2.5 px-7 text-base [&_svg]:size-5',
}

const surfaces: Record<GlassMaterial, string> = {
  clear:
    'border border-white/12 bg-white/[0.06] text-white hover:border-white/20 hover:bg-white/[0.11] active:bg-white/[0.14]',
  tinted:
    'border border-white/12 hover:brightness-110 active:brightness-95',
}

export function GlassButton({
  children,
  material = 'clear',
  size = 'md',
  icon,
  iconPosition = 'end',
  tint: _tint,
  pull: _pull,
  asChild = false,
  tempo,
  className = '',
  type = 'button',
  ...rest
}: GlassButtonProps) {
  const own = asChild
    ? `${(Children.only(children) as ReactElement<{ className?: string }>).props.className ?? ''} ${className}`
    : className
  const corners = /(^|\s)!?rounded-/.test(own) ? '' : 'rounded-lg'
  const classes = `inline-flex shrink-0 cursor-pointer items-center justify-center ${corners} font-medium whitespace-nowrap select-none outline-none transition-[background-color,border-color,color,filter,opacity] duration-150 focus-visible:ring-2 focus-visible:ring-[#3291FF] focus-visible:ring-offset-1 focus-visible:ring-offset-black disabled:cursor-not-allowed disabled:opacity-40 aria-disabled:opacity-40 [&_svg]:shrink-0 ${sizes[size]} ${surfaces[material]}`

  const content = (label: ReactNode) => (
    <>
      {icon && iconPosition === 'start' && icon}
      {label}
      {icon && iconPosition === 'end' && icon}
    </>
  )

  if (asChild) {
    const child = Children.only(children) as ReactElement<{ className?: string; children?: ReactNode }>
    return cloneElement(
      child,
      {
        ...rest,
        'data-glass-tempo': tempo,
        className: `${classes} ${child.props.className ?? ''} ${className}`,
      } as Record<string, unknown>,
      content(child.props.children),
    )
  }

  return (
    <Button data-glass-tempo={tempo} type={type} className={`${classes} ${className}`} {...rest}>
      {content(children)}
    </Button>
  )
}

export default GlassButton
