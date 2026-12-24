/**
 * Google Photorealistic 3D Tiles layer powered by `3d-tiles-renderer` v0.5.x.
 * Streams tiles through our same-origin backend proxy `/api/geo/google3d/v1/3dtiles/root.json`
 * (the Google API key is never exposed to the browser).
 * Reorients ECEF tiles into local ENU -> Three.js Y-up space centered at `scene.origin`.
 */

import * as THREE from 'three'
import { DRACOLoader } from 'three/examples/jsm/loaders/DRACOLoader.js'
import { TilesRenderer } from '3d-tiles-renderer'
import {
  GLTFExtensionsPlugin,
  ReorientationPlugin,
  TilesFadePlugin,
  UpdateOnChangePlugin,
} from '3d-tiles-renderer/plugins'
import { apiUrl } from '@/lib/runtimeConfig'
import type { RealWorldOrigin, RealWorldQuality } from '@/types/realworld'

const DEG2RAD = Math.PI / 180

export interface PhotorealisticTilesRig {
  group: THREE.Group
  tilesRenderer: TilesRenderer
  setQuality: (quality: RealWorldQuality) => void
  setResolution: (width: number, height: number) => void
  update: () => void
  getAttributions: () => string[]
  dispose: () => void
}

function qualityErrorTarget(q: RealWorldQuality): number {
  switch (q) {
    case 'low':
      return 16
    case 'medium':
      return 10
    case 'high':
      return 6
    case 'ultra':
      return 3
  }
}

export function createPhotorealisticTilesLayer(
  origin: RealWorldOrigin,
  camera: THREE.PerspectiveCamera,
  renderer: THREE.WebGLRenderer,
  quality: RealWorldQuality,
  onAttributionChange?: (attributions: string[]) => void,
): PhotorealisticTilesRig {
  const group = new THREE.Group()
  group.name = 'GooglePhotorealistic3DTiles'

  const tilesRenderer = new TilesRenderer(apiUrl('/api/geo/google3d/v1/3dtiles/root.json'))
  tilesRenderer.errorTarget = qualityErrorTarget(quality)

  // DRACO decoder served from local /draco/ (copied from three/examples/jsm/libs/draco/gltf/)
  const dracoLoader = new DRACOLoader()
  dracoLoader.setDecoderPath(`${import.meta.env.BASE_URL}draco/`)
  tilesRenderer.registerPlugin(
    new GLTFExtensionsPlugin({
      dracoLoader,
    }),
  )

  try {
    tilesRenderer.registerPlugin(new TilesFadePlugin())
  } catch {
    // optional plugin
  }

  try {
    tilesRenderer.registerPlugin(new UpdateOnChangePlugin())
  } catch {
    // optional plugin
  }

  // Reorient WGS84 ECEF tileset so `origin` sits at (0, 0, 0) with +X East, +Y Up, -Z North
  try {
    tilesRenderer.registerPlugin(
      new ReorientationPlugin({
        lat: origin.lat * DEG2RAD,
        lon: origin.lon * DEG2RAD,
        height: origin.alt_m,
        recenter: true,
      }),
    )
  } catch {
    // Fallback if ReorientationPlugin options differ
  }

  tilesRenderer.setCamera(camera)
  tilesRenderer.setResolutionFromRenderer(camera, renderer)
  group.add(tilesRenderer.group)

  let lastAttrKey = ''
  const collectAttributions = (): string[] => {
    const out: string[] = []
    try {
      const attrs = tilesRenderer.getAttributions([])
      for (const a of attrs) {
        if (a?.value && typeof a.value === 'string') {
          const clean = a.value.trim()
          if (clean && !out.includes(clean)) out.push(clean)
        }
      }
    } catch {
      // ignore if tileset not yet loaded
    }
    if (out.length === 0) {
      out.push('Google Photorealistic 3D Tiles')
    }
    return out
  }

  let frameCounter = 0

  return {
    group,
    tilesRenderer,
    setQuality: (q: RealWorldQuality) => {
      tilesRenderer.errorTarget = qualityErrorTarget(q)
    },
    setResolution: (w: number, h: number) => {
      tilesRenderer.setResolution(camera, w, h)
    },
    update: () => {
      camera.updateMatrixWorld()
      tilesRenderer.update()
      frameCounter++
      if (onAttributionChange && frameCounter % 45 === 0) {
        const list = collectAttributions()
        const key = list.join(' | ')
        if (key !== lastAttrKey) {
          lastAttrKey = key
          onAttributionChange(list)
        }
      }
    },
    getAttributions: collectAttributions,
    dispose: () => {
      group.remove(tilesRenderer.group)
      tilesRenderer.dispose()
      dracoLoader.dispose()
    },
  }
}
