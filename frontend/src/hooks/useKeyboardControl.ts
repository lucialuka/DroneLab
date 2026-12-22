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

const FLIGHT_KEYS = new Set([
  'KeyW',
  'KeyA',
  'KeyS',
  'KeyD',
  'KeyQ',
  'KeyE',
  'Space',
  'ShiftLeft',
  'ShiftRight',
  'ArrowUp',
  'ArrowDown',
  'ArrowLeft',
  'ArrowRight',
])

export function useKeyboardControl() {
  const heldRef = useRef<Set<string>>(new Set())

  useEffect(() => {
    const computeAndSend = (force = false) => {
      const held = heldRef.current
      const store = useDroneLabStore.getState()
      const sticky = store.manualControlState.sticky
      const hoverHold = store.manualControlState.hoverHold

      // Yield WASD/flight keys to Free-Fly camera whenever cameraMode === 'freefly' and manual drone control is NOT locked on
      if (store.cameraMode === 'freefly' && !sticky && !hoverHold) {
        if (held.size > 0) held.clear()
        if (store.manualControlState.active) {
          store.setManualControlState({
            active: false,
            throttle: 0,
            pitch: 0,
            roll: 0,
            yaw: 0,
            pressedKeys: [],
          })
          store.sendWsMessage({
            type: 'manual_control',
            active: false,
            sticky: false,
            throttle: 0,
            pitch: 0,
            roll: 0,
            yaw: 0,
            hover_hold: false,
          })
        }
        return
      }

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
      const active = sticky || hoverHold || hasInput

      const pressedKeys = Array.from(held)
      store.setManualControlState({
        active,
        sticky,
        hoverHold,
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
          sticky,
          throttle,
          pitch,
          roll,
          yaw,
          hover_hold: hoverHold,
        })
      }
    }

    const onKeyDown = (e: KeyboardEvent) => {
      if (isTypingTarget(e.target)) return
      if (e.metaKey || e.ctrlKey || e.altKey) return

      const store = useDroneLabStore.getState()
      // Never intercept keyboard shortcuts while the full-center Globe/Map picker is open
      if (store.mapPickerOpen) return

      const code = e.code

      // Yield WASD/Space/Shift/Q/E/Arrows to SceneEngine free-fly camera when freefly active and manual override NOT locked
      if (
        store.cameraMode === 'freefly' &&
        !store.manualControlState.sticky &&
        !store.manualControlState.hoverHold &&
        FLIGHT_KEYS.has(code)
      ) {
        return
      }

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
        const nextSticky = !store.manualControlState.sticky
        store.setManualControlState({
          sticky: nextSticky,
          active: nextSticky,
          hoverHold: nextSticky ? store.manualControlState.hoverHold : false,
        })
        computeAndSend(true)
        toast(nextSticky ? 'Manual override locked ON' : 'Manual override returned to AI')
        return
      }
      if (code === 'KeyH') {
        const nextHover = !store.manualControlState.hoverHold
        const nextSticky = nextHover ? true : store.manualControlState.sticky
        store.setManualControlState({
          hoverHold: nextHover,
          sticky: nextSticky,
          active: nextSticky || nextHover,
        })
        computeAndSend(true)
        toast(nextHover ? 'Hover hold engaged' : 'Hover hold released')
        return
      }
      if (code === 'KeyR') {
        store.resetEpisodeLive()
        toast('Episode reset')
        return
      }
      if (code === 'KeyB') {
        store.triggerIncidentLive()
        toast('Dynamic incident triggered')
        return
      }

      if (!FLIGHT_KEYS.has(code)) return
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
      const st = useDroneLabStore.getState()
      if (st.mapPickerOpen) return
      if (
        heldRef.current.size > 0 ||
        st.manualControlState.sticky ||
        st.manualControlState.hoverHold
      ) {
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
