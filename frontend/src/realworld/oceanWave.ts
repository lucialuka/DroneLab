import { Vector4 } from 'three'
import type { PhysicsParams } from '@/types/dronelab'

/** Match MarineCraft.sample_water, mapping north to Three.js negative Z. */
export function waveVector(p: PhysicsParams, out = new Vector4()) {
  const w = 2 * Math.PI / Math.max(1, p.wave_period_s ?? 6)
  const k = w * w / Math.max(.1, p.gravity_mps2)
  const theta = (p.wave_heading_deg ?? 0) * Math.PI / 180
  return out.set((p.wave_height_m ?? 0) / 2, k * Math.cos(theta), -k * Math.sin(theta), w)
}

export const waveShader = `
  uniform vec4 uWave;
  float wavePhase(vec2 p) { return dot(uWave.yz, p) - uWave.w * uTime; }
  float elevation(vec2 p) { return uWave.x * cos(wavePhase(p)); }
  vec2 waveNormal(vec2 p) { return uWave.x * uWave.yz * sin(wavePhase(p)); }
`
