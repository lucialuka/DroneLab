import { useEffect, useRef } from 'react'
import { useDroneLabStore } from '@/store/useDroneLabStore'
import { toast } from '@/components/liquid-glass/glass-toast'

const IGNORED_TAGS = new Set(['INPUT', 'TEXTAREA', 'SELECT'])

function isTypingTarget(target: EventTarget | null): boolean {
  if (!(target instanceof HTMLElement)) return false
  if (IGNORED_TAGS.has(target.tagName)) return true
  if (target.isContentEditable) return true
  if (target.closest('[contenteditable="true"], [role="combobox"], [role="textbox"]')) return true
  return false
}

export function useKeyboardControl() {
  const heldRef = useRef<Set<string>>(new Set())
  const stickyRef = useRef(false)
  const hoverHoldRef = useRef(false)

  useEffect(() => {
    const computeAndSend = (force = false) => {
      const held = heldRef.current
      const store = useDroneLabStore.getState()

      let pitch = 0
      let roll = 0
      let yaw = 0
      let throttle = 0

      if (held.has('KeyW') || held.has('ArrowUp')) pitch += 1
      if (held.has('KeyS') || held.has('ArrowDown')) pitch -= 1
      if (held.has('KeyD') || held.has('ArrowRight')) roll += 1
      if (held.has('KeyA') || held.has('ArrowLeft')) roll -= 1
      if (held.has('KeyE')) yaw += 1
      if (held.has('KeyQ')) yaw -= 1
      if (held.has('Space')) throttle += 1
      if (held.has('ShiftLeft') || held.has('ShiftRight')) throttle -= 1

      const hasInput = pitch !== 0 || roll !== 0 || yaw !== 0 || throttle !== 0
      const active = stickyRef.current || hoverHoldRef.current || hasInput

      const pressedKeys = Array.from(held)
      store.setManualControlState({
        active,
        sticky: stickyRef.current,
        hoverHold: hoverHoldRef.current,
        throttle,
        pitch,
        roll,
        yaw,
        pressedKeys,
      })

      if (active || force) {
        store.sendWsMessage({
          type: 'manual_control',
          active,
          sticky: stickyRef.current,
          throttle,
          pitch,
          roll,
          yaw,
          hover_hold: hoverHoldRef.current,
        })
      }
    }

    const onKeyDown = (e: KeyboardEvent) => {
      if (isTypingTarget(e.target)) return
      if (e.metaKey || e.ctrlKey || e.altKey) return

      const code = e.code
      if (
        code === 'Space' ||
        code === 'ArrowUp' ||
        code === 'ArrowDown' ||
        code === 'ArrowLeft' ||
        code === 'ArrowRight'
      ) {
        e.preventDefault()
      }

      if (e.repeat) return

      // One-shot global hotkeys
      if (code === 'KeyM') {
        stickyRef.current = !stickyRef.current
        if (!stickyRef.current) hoverHoldRef.current = false
        computeAndSend(true)
        toast(stickyRef.current ? 'Manual override locked ON' : 'Manual override returned to AI')
        return
      }
      if (code === 'KeyH') {
        hoverHoldRef.current = !hoverHoldRef.current
        if (hoverHoldRef.current) stickyRef.current = true
        computeAndSend(true)
        toast(hoverHoldRef.current ? 'Hover hold engaged' : 'Hover hold released')
        return
      }
      if (code === 'KeyR') {
        useDroneLabStore.getState().resetEpisodeLive()
        toast('Episode reset')
        return
      }
      if (code === 'KeyB') {
        useDroneLabStore.getState().triggerIncidentLive()
        toast('Dynamic incident triggered')
        return
      }

      const relevant =
        code === 'KeyW' ||
        code === 'KeyA' ||
        code === 'KeyS' ||
        code === 'KeyD' ||
        code === 'KeyQ' ||
        code === 'KeyE' ||
        code === 'Space' ||
        code === 'ShiftLeft' ||
        code === 'ShiftRight' ||
        code === 'ArrowUp' ||
        code === 'ArrowDown' ||
        code === 'ArrowLeft' ||
        code === 'ArrowRight'

      if (!relevant) return
      heldRef.current.add(code)
      computeAndSend(true)
    }

    const onKeyUp = (e: KeyboardEvent) => {
      const code = e.code
      if (!heldRef.current.has(code)) return
      heldRef.current.delete(code)
      computeAndSend(true)
    }

    const onBlur = () => {
      if (heldRef.current.size > 0) {
        heldRef.current.clear()
        computeAndSend(true)
      }
    }

    window.addEventListener('keydown', onKeyDown)
    window.addEventListener('keyup', onKeyUp)
    window.addEventListener('blur', onBlur)

    // Keep streaming manual control heartbeat at 20Hz while sticky or keys held
    const timer = window.setInterval(() => {
      if (heldRef.current.size > 0 || stickyRef.current || hoverHoldRef.current) {
        computeAndSend(false)
      }
    }, 50)

    return () => {
      window.removeEventListener('keydown', onKeyDown)
      window.removeEventListener('keyup', onKeyUp)
      window.removeEventListener('blur', onBlur)
      window.clearInterval(timer)
    }
  }, [])
}
