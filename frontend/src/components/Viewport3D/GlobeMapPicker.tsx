import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import * as THREE from 'three'
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js'
import { GlassButton } from '@/components/liquid-glass'
import { api } from '@/lib/api'
import { useDroneLabStore } from '@/store/useDroneLabStore'
import type { GeoBBox } from '@/types/dronelab'

interface PresetLocation {
  id: string
  name: string
  subtitle: string
  lat: number
  lon: number
  zoom: number
  spanDeg: number
}

const PRESET_LOCATIONS: PresetLocation[] = [
  { id: 'sf', name: 'San Francisco', subtitle: 'Downtown & Bay', lat: 37.7749, lon: -122.4194, zoom: 15, spanDeg: 0.008 },
  { id: 'alps', name: 'Swiss Alps', subtitle: 'Lauterbrunnen Valley', lat: 46.5422, lon: 7.9821, zoom: 13, spanDeg: 0.022 },
  { id: 'tokyo', name: 'Tokyo', subtitle: 'Shinjuku Corridor', lat: 35.6895, lon: 139.6917, zoom: 15, spanDeg: 0.008 },
  { id: 'shenzhen', name: 'Shenzhen', subtitle: 'Nanshan Tech Bay', lat: 22.5431, lon: 113.9501, zoom: 15, spanDeg: 0.009 },
  { id: 'canyon', name: 'Grand Canyon', subtitle: 'South Rim Gorge', lat: 36.1069, lon: -112.1129, zoom: 13, spanDeg: 0.025 },
  { id: 'harbor', name: 'Coastal Harbor', subtitle: 'Elliott Bay Seattle', lat: 47.6062, lon: -122.3321, zoom: 14, spanDeg: 0.012 },
]

function latLonToVec3(lat: number, lon: number, radius: number): THREE.Vector3 {
  const phi = ((90 - lat) * Math.PI) / 180
  const theta = ((lon + 180) * Math.PI) / 180
  return new THREE.Vector3(
    -radius * Math.sin(phi) * Math.cos(theta),
    radius * Math.cos(phi),
    radius * Math.sin(phi) * Math.sin(theta),
  )
}

function latLonToWorldPx(lat: number, lon: number, zoom: number): [number, number] {
  const scale = 256 * Math.pow(2, zoom)
  const x = ((lon + 180) / 360) * scale
  const sinLat = Math.sin((lat * Math.PI) / 180)
  const clamped = Math.max(-0.9999, Math.min(0.9999, sinLat))
  const y = (0.5 - Math.log((1 + clamped) / (1 - clamped)) / (4 * Math.PI)) * scale
  return [x, y]
}

function worldPxToLatLon(px: number, py: number, zoom: number): [number, number] {
  const scale = 256 * Math.pow(2, zoom)
  const lon = (px / scale) * 360 - 180
  const n = Math.PI - (2 * Math.PI * py) / scale
  const lat = (180 / Math.PI) * Math.atan(0.5 * (Math.exp(n) - Math.exp(-n)))
  return [Math.max(-85, Math.min(85, lat)), Math.max(-180, Math.min(180, lon))]
}

function buildEarthTexture(): HTMLCanvasElement {
  const w = 1024
  const h = 512
  const canvas = document.createElement('canvas')
  canvas.width = w
  canvas.height = h
  const ctx = canvas.getContext('2d')!

  // Deep obsidian ocean gradient
  const grad = ctx.createLinearGradient(0, 0, 0, h)
  grad.addColorStop(0, '#071222')
  grad.addColorStop(0.5, '#030914')
  grad.addColorStop(1, '#071222')
  ctx.fillStyle = grad
  ctx.fillRect(0, 0, w, h)

  // Lat/Lon tactical graticule
  ctx.strokeStyle = 'rgba(56, 189, 248, 0.14)'
  ctx.lineWidth = 1
  for (let lon = -180; lon <= 180; lon += 15) {
    const x = ((lon + 180) / 360) * w
    ctx.beginPath()
    ctx.moveTo(x, 0)
    ctx.lineTo(x, h)
    ctx.stroke()
  }
  for (let lat = -75; lat <= 75; lat += 15) {
    const y = ((90 - lat) / 180) * h
    ctx.beginPath()
    ctx.moveTo(0, y)
    ctx.lineTo(w, y)
    ctx.stroke()
  }

  // Stylized dark continent silhouettes (approximate polygon patches for crisp offline digital globe)
  const plot = (pts: [number, number][]) => {
    ctx.beginPath()
    pts.forEach(([lon, lat], i) => {
      const x = ((lon + 180) / 360) * w
      const y = ((90 - lat) / 180) * h
      if (i === 0) ctx.moveTo(x, y)
      else ctx.lineTo(x, y)
    })
    ctx.closePath()
    ctx.fill()
    ctx.stroke()
  }

  ctx.fillStyle = '#0e1d30'
  ctx.strokeStyle = 'rgba(56, 189, 248, 0.48)'
  ctx.lineWidth = 1.6

  // North America
  plot([[-168, 66], [-140, 70], [-95, 70], [-64, 58], [-55, 48], [-76, 35], [-81, 25], [-97, 26], [-85, 10], [-108, 22], [-125, 38], [-135, 58], [-162, 56]])
  // Greenland
  plot([[-52, 60], [-20, 72], [-30, 82], [-66, 78]])
  // South America
  plot([[-80, 10], [-60, 8], [-35, -8], [-44, -24], [-60, -40], [-68, -55], [-76, -42], [-72, -16]])
  // Europe
  plot([[-10, 36], [2, 52], [12, 60], [28, 70], [42, 68], [46, 52], [30, 44], [22, 37], [6, 42]])
  // Africa
  plot([[-17, 16], [10, 36], [33, 32], [50, 12], [40, -18], [28, -34], [14, -32], [10, 4], [-14, 6]])
  // Asia
  plot([[30, 44], [46, 52], [50, 68], [98, 73], [142, 70], [170, 65], [142, 50], [128, 35], [122, 22], [105, 12], [90, 22], [72, 10], [58, 25], [38, 32]])
  // Japan
  plot([[130, 31], [136, 34], [142, 41], [145, 44], [139, 41], [134, 36]])
  // Australia
  plot([[114, -22], [130, -12], [150, -18], [153, -32], [140, -38], [122, -34]])

  // Illuminated city clusters near presets & hubs
  const hubs: [number, number][] = [
    [-122.4, 37.8], [-118.2, 34.0], [-74.0, 40.7], [-87.6, 41.8], [-122.3, 47.6],
    [-0.1, 51.5], [2.3, 48.8], [8.0, 46.5], [13.4, 52.5], [37.6, 55.7],
    [139.7, 35.7], [114.1, 22.5], [121.5, 31.2], [103.8, 1.3], [77.2, 28.6],
    [55.3, 25.2], [151.2, -33.9], [-46.6, -23.5], [127.0, 37.6], [-112.1, 36.1],
  ]
  for (const [lon, lat] of hubs) {
    const x = ((lon + 180) / 360) * w
    const y = ((90 - lat) / 180) * h
    const g = ctx.createRadialGradient(x, y, 1, x, y, 16)
    g.addColorStop(0, 'rgba(103, 232, 249, 0.95)')
    g.addColorStop(0.35, 'rgba(50, 145, 255, 0.42)')
    g.addColorStop(1, 'rgba(50, 145, 255, 0)')
    ctx.fillStyle = g
    ctx.beginPath()
    ctx.arc(x, y, 16, 0, Math.PI * 2)
    ctx.fill()
  }

  return canvas
}

function GlobeCanvas({
  selectedId,
  onSelectPreset,
}: {
  selectedId: string
  onSelectPreset: (loc: PresetLocation) => void
}) {
  const containerRef = useRef<HTMLDivElement>(null)
  const canvasRef = useRef<HTMLCanvasElement>(null)
  const selectedRef = useRef(selectedId)
  selectedRef.current = selectedId
  const onSelectRef = useRef(onSelectPreset)
  onSelectRef.current = onSelectPreset

  useEffect(() => {
    const container = containerRef.current
    const canvas = canvasRef.current
    if (!container || !canvas) return

    const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: true })
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2))
    renderer.setClearColor(0x000000, 0)

    const scene = new THREE.Scene()
    const camera = new THREE.PerspectiveCamera(42, 1, 0.1, 50)
    camera.position.set(0, 0.75, 3.25)

    const controls = new OrbitControls(camera, canvas)
    controls.enableDamping = true
    controls.enablePan = false
    controls.minDistance = 1.9
    controls.maxDistance = 5.2
    controls.autoRotate = true
    controls.autoRotateSpeed = 0.45

    const earthTex = new THREE.CanvasTexture(buildEarthTexture())
    earthTex.colorSpace = THREE.SRGBColorSpace
    const globeMesh = new THREE.Mesh(
      new THREE.SphereGeometry(1, 56, 40),
      new THREE.MeshStandardMaterial({
        map: earthTex,
        roughness: 0.7,
        metalness: 0.18,
      }),
    )
    scene.add(globeMesh)

    // Fresnel atmospheric rim halo
    const haloMat = new THREE.ShaderMaterial({
      side: THREE.BackSide,
      transparent: true,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
      vertexShader: /* glsl */ `
        varying vec3 vNormalW;
        varying vec3 vPosW;
        void main() {
          vec4 wp = modelMatrix * vec4(position, 1.0);
          vPosW = wp.xyz;
          vNormalW = normalize(mat3(modelMatrix) * normal);
          gl_Position = projectionMatrix * viewMatrix * wp;
        }
      `,
      fragmentShader: /* glsl */ `
        varying vec3 vNormalW;
        varying vec3 vPosW;
        void main() {
          vec3 V = normalize(cameraPosition - vPosW);
          float rim = pow(clamp(0.68 - dot(vNormalW, -V), 0.0, 1.0), 3.0);
          gl_FragColor = vec4(0.2, 0.62, 1.0, rim * 0.72);
        }
      `,
    })
    scene.add(new THREE.Mesh(new THREE.SphereGeometry(1.13, 40, 28), haloMat))

    scene.add(new THREE.AmbientLight(0xb8d4f5, 1.15))
    const key = new THREE.DirectionalLight(0xe0f2fe, 1.65)
    key.position.set(3, 2, 4)
    scene.add(key)

    // Clickable preset location markers
    const markers: { id: string; mesh: THREE.Mesh; ring: THREE.Mesh; loc: PresetLocation }[] = []
    const hitTargets: THREE.Object3D[] = []
    PRESET_LOCATIONS.forEach((loc) => {
      const p = latLonToVec3(loc.lat, loc.lon, 1.02)
      const mesh = new THREE.Mesh(
        new THREE.SphereGeometry(0.032, 14, 14),
        new THREE.MeshBasicMaterial({ color: 0x38bdf8 }),
      )
      mesh.position.copy(p)
      mesh.userData = { loc }
      scene.add(mesh)
      hitTargets.push(mesh)

      const ring = new THREE.Mesh(
        new THREE.RingGeometry(0.045, 0.062, 24),
        new THREE.MeshBasicMaterial({ color: 0x10b981, side: THREE.DoubleSide, transparent: true, opacity: 0.8 }),
      )
      ring.position.copy(latLonToVec3(loc.lat, loc.lon, 1.018))
      ring.lookAt(0, 0, 0)
      scene.add(ring)
      markers.push({ id: loc.id, mesh, ring, loc })
    })

    const raycaster = new THREE.Raycaster()
    const pointer = new THREE.Vector2()
    let downX = 0
    let downY = 0
    const onPointerDown = (e: PointerEvent) => {
      downX = e.clientX
      downY = e.clientY
      controls.autoRotate = false
    }
    const onPointerUp = (e: PointerEvent) => {
      if (Math.hypot(e.clientX - downX, e.clientY - downY) > 6) return
      const rect = canvas.getBoundingClientRect()
      pointer.x = ((e.clientX - rect.left) / rect.width) * 2 - 1
      pointer.y = -((e.clientY - rect.top) / rect.height) * 2 + 1
      raycaster.setFromCamera(pointer, camera)
      const hits = raycaster.intersectObjects(hitTargets, false)
      if (hits.length > 0) {
        const loc = hits[0].object.userData.loc as PresetLocation
        onSelectRef.current(loc)
      }
    }
    canvas.addEventListener('pointerdown', onPointerDown)
    canvas.addEventListener('pointerup', onPointerUp)

    const resize = () => {
      const w = Math.max(120, container.clientWidth)
      const h = Math.max(120, container.clientHeight)
      renderer.setSize(w, h, false)
      camera.aspect = w / h
      camera.updateProjectionMatrix()
    }
    const ro = new ResizeObserver(resize)
    ro.observe(container)
    resize()

    let raf = 0
    const start = performance.now()
    const animate = () => {
      raf = requestAnimationFrame(animate)
      const t = (performance.now() - start) / 1000
      markers.forEach((m) => {
        const active = m.id === selectedRef.current
        ;(m.mesh.material as THREE.MeshBasicMaterial).color.setHex(active ? 0x10b981 : 0x38bdf8)
        m.mesh.scale.setScalar(active ? 1.35 : 1.0)
        m.ring.scale.setScalar(active ? 1.2 + 0.35 * Math.sin(t * 4.5) : 0.85)
        ;(m.ring.material as THREE.MeshBasicMaterial).opacity = active ? 0.9 : 0.35
      })
      controls.update()
      renderer.render(scene, camera)
    }
    animate()

    return () => {
      cancelAnimationFrame(raf)
      ro.disconnect()
      canvas.removeEventListener('pointerdown', onPointerDown)
      canvas.removeEventListener('pointerup', onPointerUp)
      controls.dispose()
      earthTex.dispose()
      haloMat.dispose()
      scene.traverse((obj) => {
        const m = obj as THREE.Mesh
        if (m.geometry) m.geometry.dispose()
        if (m.material && !Array.isArray(m.material)) m.material.dispose()
      })
      renderer.dispose()
      // Explicitly free canvas backing store so Chromium promptly releases the WebGL slot
      canvas.width = 0
      canvas.height = 0
    }
  }, [])

  return (
    <div ref={containerRef} className="relative h-full w-full overflow-hidden rounded-2xl bg-[#03050a]">
      <canvas ref={canvasRef} className="block h-full w-full cursor-grab active:cursor-grabbing" />
    </div>
  )
}

function SlippyMapCanvas({
  centerLat,
  centerLon,
  zoom,
  bbox,
  mode,
  onPan,
  onZoom,
  onBBoxChange,
}: {
  centerLat: number
  centerLon: number
  zoom: number
  bbox: { south: number; west: number; north: number; east: number }
  mode: 'pan' | 'draw'
  onPan: (lat: number, lon: number) => void
  onZoom: (delta: number) => void
  onBBoxChange: (b: { south: number; west: number; north: number; east: number }) => void
}) {
  const containerRef = useRef<HTMLDivElement>(null)
  const canvasRef = useRef<HTMLCanvasElement>(null)
  const tileCacheRef = useRef<Map<string, HTMLImageElement | 'loading' | 'failed'>>(new Map())
  const dragRef = useRef<{ active: boolean; x0: number; y0: number; x1: number; y1: number; cpx0: number; cpy0: number } | null>(null)
  const [renderTick, setRenderTick] = useState(0)

  const redraw = useCallback(() => {
    const canvas = canvasRef.current
    const container = containerRef.current
    if (!canvas || !container) return
    const dpr = Math.min(window.devicePixelRatio || 1, 2)
    const w = Math.max(200, container.clientWidth)
    const h = Math.max(200, container.clientHeight)
    if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
      canvas.width = Math.round(w * dpr)
      canvas.height = Math.round(h * dpr)
    }
    const ctx = canvas.getContext('2d')!
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0)

    // Dark base background + tactical fallback grid (visible if offline or while tiles load)
    ctx.fillStyle = '#070b12'
    ctx.fillRect(0, 0, w, h)
    ctx.strokeStyle = 'rgba(56, 189, 248, 0.08)'
    ctx.lineWidth = 1
    const gridStep = 40
    for (let x = 0; x < w; x += gridStep) {
      ctx.beginPath()
      ctx.moveTo(x, 0)
      ctx.lineTo(x, h)
      ctx.stroke()
    }
    for (let y = 0; y < h; y += gridStep) {
      ctx.beginPath()
      ctx.moveTo(0, y)
      ctx.lineTo(w, y)
      ctx.stroke()
    }

    const zInt = Math.max(10, Math.min(18, Math.round(zoom)))
    const maxTile = Math.pow(2, zInt)
    const [cx, cy] = latLonToWorldPx(centerLat, centerLon, zInt)
    const topLeftX = cx - w * 0.5
    const topLeftY = cy - h * 0.5

    const tx0 = Math.floor(topLeftX / 256)
    const tx1 = Math.floor((topLeftX + w) / 256)
    const ty0 = Math.floor(topLeftY / 256)
    const ty1 = Math.floor((topLeftY + h) / 256)

    // Draw OSM tiles inverted dark for pure-black aesthetic
    ctx.save()
    ctx.filter = 'invert(1) hue-rotate(185deg) brightness(0.76) contrast(1.18) saturate(0.65)'
    for (let ty = ty0; ty <= ty1; ty++) {
      if (ty < 0 || ty >= maxTile) continue
      for (let tx = tx0; tx <= tx1; tx++) {
        const wrappedTx = ((tx % maxTile) + maxTile) % maxTile
        const key = `${zInt}/${wrappedTx}/${ty}`
        const cached = tileCacheRef.current.get(key)
        const drawX = tx * 256 - topLeftX
        const drawY = ty * 256 - topLeftY
        if (cached instanceof HTMLImageElement) {
          ctx.drawImage(cached, drawX, drawY, 256, 256)
        } else if (!cached) {
          tileCacheRef.current.set(key, 'loading')
          const img = new Image()
          img.crossOrigin = 'anonymous'
          img.onload = () => {
            tileCacheRef.current.set(key, img)
            setRenderTick((n) => n + 1)
          }
          img.onerror = () => {
            tileCacheRef.current.set(key, 'failed')
          }
          img.src = `https://tile.openstreetmap.org/${zInt}/${wrappedTx}/${ty}.png`
        }
      }
    }
    ctx.restore()

    // Draw selected BBox rectangle
    const [bx0, by0] = latLonToWorldPx(bbox.north, bbox.west, zInt)
    const [bx1, by1] = latLonToWorldPx(bbox.south, bbox.east, zInt)
    const rx = Math.min(bx0, bx1) - topLeftX
    const ry = Math.min(by0, by1) - topLeftY
    const rw = Math.abs(bx1 - bx0)
    const rh = Math.abs(by1 - by0)

    ctx.fillStyle = 'rgba(50, 145, 255, 0.18)'
    ctx.fillRect(rx, ry, rw, rh)
    ctx.strokeStyle = '#38bdf8'
    ctx.lineWidth = 2
    ctx.strokeRect(rx, ry, rw, rh)

    // Corner ticks
    const tick = 10
    ctx.strokeStyle = '#10b981'
    ctx.lineWidth = 3
    const corners = [
      [rx, ry, 1, 1],
      [rx + rw, ry, -1, 1],
      [rx, ry + rh, 1, -1],
      [rx + rw, ry + rh, -1, -1],
    ]
    corners.forEach(([x, y, sx, sy]) => {
      ctx.beginPath()
      ctx.moveTo(x, y + sy * tick)
      ctx.lineTo(x, y)
      ctx.lineTo(x + sx * tick, y)
      ctx.stroke()
    })

    // Crosshair center
    const mpx = rx + rw * 0.5
    const mpy = ry + rh * 0.5
    ctx.strokeStyle = 'rgba(16, 185, 129, 0.85)'
    ctx.lineWidth = 1.5
    ctx.beginPath()
    ctx.moveTo(mpx - 8, mpy)
    ctx.lineTo(mpx + 8, mpy)
    ctx.moveTo(mpx, mpy - 8)
    ctx.lineTo(mpx, mpy + 8)
    ctx.stroke()
  }, [bbox, centerLat, centerLon, zoom])

  useEffect(() => {
    redraw()
  }, [redraw, renderTick])

  useEffect(() => {
    const container = containerRef.current
    if (!container) return
    const ro = new ResizeObserver(redraw)
    ro.observe(container)
    return () => ro.disconnect()
  }, [redraw])

  const getLocal = (e: React.PointerEvent) => {
    const rect = canvasRef.current!.getBoundingClientRect()
    return [e.clientX - rect.left, e.clientY - rect.top, rect.width, rect.height] as const
  }

  const onPointerDown = (e: React.PointerEvent) => {
    ;(e.target as HTMLElement).setPointerCapture(e.pointerId)
    const [x, y] = getLocal(e)
    const zInt = Math.max(10, Math.min(18, Math.round(zoom)))
    const [cpx, cpy] = latLonToWorldPx(centerLat, centerLon, zInt)
    dragRef.current = { active: true, x0: x, y0: y, x1: x, y1: y, cpx0: cpx, cpy0: cpy }
  }

  const onPointerMove = (e: React.PointerEvent) => {
    const d = dragRef.current
    if (!d?.active) return
    const [x, y, w, h] = getLocal(e)
    d.x1 = x
    d.y1 = y
    const zInt = Math.max(10, Math.min(18, Math.round(zoom)))
    if (mode === 'pan') {
      const ncx = d.cpx0 - (x - d.x0)
      const ncy = d.cpy0 - (y - d.y0)
      const [lat, lon] = worldPxToLatLon(ncx, ncy, zInt)
      onPan(lat, lon)
    } else {
      const topLeftX = d.cpx0 - w * 0.5
      const topLeftY = d.cpy0 - h * 0.5
      const [lat0, lon0] = worldPxToLatLon(topLeftX + d.x0, topLeftY + d.y0, zInt)
      const [lat1, lon1] = worldPxToLatLon(topLeftX + x, topLeftY + y, zInt)
      if (Math.abs(x - d.x0) > 6 && Math.abs(y - d.y0) > 6) {
        onBBoxChange({
          north: Math.max(lat0, lat1),
          south: Math.min(lat0, lat1),
          west: Math.min(lon0, lon1),
          east: Math.max(lon0, lon1),
        })
      }
    }
  }

  const onPointerUp = () => {
    dragRef.current = null
  }

  const onWheel = (e: React.WheelEvent) => {
    e.preventDefault()
    onZoom(e.deltaY < 0 ? 1 : -1)
  }

  return (
    <div ref={containerRef} className="relative h-full w-full overflow-hidden rounded-2xl border border-white/10 bg-[#05080d]">
      <canvas
        ref={canvasRef}
        className={`block h-full w-full ${mode === 'draw' ? 'cursor-crosshair' : 'cursor-grab active:cursor-grabbing'}`}
        onPointerDown={onPointerDown}
        onPointerMove={onPointerMove}
        onPointerUp={onPointerUp}
        onWheel={onWheel}
      />
      <div className="pointer-events-none absolute right-2.5 bottom-2 text-[10px] text-white/40">
        © OpenStreetMap contributors · Dark tactical overlay
      </div>
    </div>
  )
}

export function GlobeMapPicker({ open = true, onClose }: { open?: boolean; onClose: () => void }) {
  const setEnv = useDroneLabStore((s) => s.setEnv)
  const activeStage = useDroneLabStore((s) => s.activeStage)
  const setActiveStage = useDroneLabStore((s) => s.setActiveStage)

  const [selectedLoc, setSelectedLoc] = useState<PresetLocation>(PRESET_LOCATIONS[0])
  const [centerLat, setCenterLat] = useState(PRESET_LOCATIONS[0].lat)
  const [centerLon, setCenterLon] = useState(PRESET_LOCATIONS[0].lon)
  const [zoom, setZoom] = useState(PRESET_LOCATIONS[0].zoom)
  const [locationName, setLocationName] = useState(PRESET_LOCATIONS[0].name)
  const [mapMode, setMapMode] = useState<'draw' | 'pan'>('draw')
  const [bbox, setBbox] = useState({
    south: PRESET_LOCATIONS[0].lat - PRESET_LOCATIONS[0].spanDeg * 0.5,
    north: PRESET_LOCATIONS[0].lat + PRESET_LOCATIONS[0].spanDeg * 0.5,
    west: PRESET_LOCATIONS[0].lon - PRESET_LOCATIONS[0].spanDeg * 0.65,
    east: PRESET_LOCATIONS[0].lon + PRESET_LOCATIONS[0].spanDeg * 0.65,
  })
  const [query, setQuery] = useState('')
  const [searchStatus, setSearchStatus] = useState<string | null>(null)
  const [fetching, setFetching] = useState(false)
  const [fetchError, setFetchError] = useState<string | null>(null)

  const selectPreset = useCallback((loc: PresetLocation) => {
    setSelectedLoc(loc)
    setCenterLat(loc.lat)
    setCenterLon(loc.lon)
    setZoom(loc.zoom)
    setLocationName(loc.name)
    setBbox({
      south: loc.lat - loc.spanDeg * 0.5,
      north: loc.lat + loc.spanDeg * 0.5,
      west: loc.lon - loc.spanDeg * 0.65,
      east: loc.lon + loc.spanDeg * 0.65,
    })
    setSearchStatus(null)
    setFetchError(null)
  }, [])

  const metrics = useMemo(() => {
    const latMid = (bbox.north + bbox.south) * 0.5
    const metersLat = Math.abs(bbox.north - bbox.south) * 111320
    const metersLon = Math.abs(bbox.east - bbox.west) * 111320 * Math.cos((latMid * Math.PI) / 180)
    const areaKm2 = (metersLat * metersLon) / 1e6
    return {
      widthM: Math.round(metersLon),
      heightM: Math.round(metersLat),
      areaKm2: areaKm2.toFixed(2),
      centerLat: latMid,
      centerLon: (bbox.east + bbox.west) * 0.5,
    }
  }, [bbox])

  const handleSearch = async (e: React.FormEvent) => {
    e.preventDefault()
    if (!query.trim()) return
    setSearchStatus('Searching…')
    try {
      const res = await fetch(
        `https://nominatim.openstreetmap.org/search?format=json&limit=1&q=${encodeURIComponent(query.trim())}`,
      )
      if (!res.ok) throw new Error('Search unavailable')
      const data = (await res.json()) as { lat: string; lon: string; display_name: string }[]
      if (!data.length) {
        setSearchStatus('No matching location found.')
        return
      }
      const lat = parseFloat(data[0].lat)
      const lon = parseFloat(data[0].lon)
      const label = data[0].display_name.split(',')[0] || query.trim()
      setCenterLat(lat)
      setCenterLon(lon)
      setZoom(14)
      setLocationName(label)
      setBbox({ south: lat - 0.005, north: lat + 0.005, west: lon - 0.0065, east: lon + 0.0065 })
      setSearchStatus(`Centered on ${label}`)
    } catch {
      setSearchStatus('Offline or rate-limited — pick a preset or drag on map.')
    }
  }

  const handleFetchTerrain = async () => {
    setFetching(true)
    setFetchError(null)
    const payload: GeoBBox = {
      south: Number(bbox.south.toFixed(6)),
      west: Number(bbox.west.toFixed(6)),
      north: Number(bbox.north.toFixed(6)),
      east: Number(bbox.east.toFixed(6)),
      center_lat: Number(metrics.centerLat.toFixed(6)),
      center_lon: Number(metrics.centerLon.toFixed(6)),
      zoom: Math.round(zoom),
      location_name: locationName,
    }
    try {
      const env = await api.fetchGeoEnv(payload)
      setEnv(env)
      if (activeStage === 'device') setActiveStage('world')
      onClose()
    } catch (err) {
      setFetchError(err instanceof Error ? err.message : 'Failed to fetch terrain from backend.')
    } finally {
      setFetching(false)
    }
  }

  if (!open) return null

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/80 p-4 backdrop-blur-md">
      <div className="flex h-[min(780px,92vh)] w-[min(1180px,96vw)] flex-col overflow-hidden rounded-3xl border border-white/12 bg-[#08090c] shadow-2xl">
        {/* Header */}
        <div className="flex h-16 shrink-0 items-center justify-between border-b border-white/10 px-5">
          <div className="flex items-center gap-3">
            <div className="h-2.5 w-2.5 rounded-full bg-cyan-400 shadow-[0_0_12px_rgba(34,211,238,0.8)]" />
            <div>
              <h2 className="text-[15px] font-semibold text-white">Interactive 3D Globe & Real-World Area Picker</h2>
              <p className="text-[11px] text-white/50">
                Select any bounding box worldwide — downloads AWS Terrarium DEM + OSM 3D buildings
              </p>
            </div>
            <span className="inline-flex shrink-0 items-center rounded-full border border-cyan-400/45 bg-cyan-500/20 px-2.5 py-0.5 text-[10px] font-semibold tracking-wider whitespace-nowrap text-cyan-200 uppercase">
              GEO
            </span>
          </div>
          <GlassButton material="tinted" size="sm" className="bg-zinc-800 text-white" onClick={onClose}>
            Close
          </GlassButton>
        </div>

        {/* Body: 3D Globe + 2D Slippy BBox Map */}
        <div className="grid min-h-0 flex-1 grid-cols-1 gap-4 p-4 lg:grid-cols-[360px_1fr]">
          {/* Left column: 3D Globe + Preset Chips */}
          <div className="flex min-h-0 flex-col gap-3">
            <div className="relative min-h-[260px] flex-1 overflow-hidden rounded-2xl border border-white/10">
              <GlobeCanvas selectedId={selectedLoc.id} onSelectPreset={selectPreset} />
              <div className="pointer-events-none absolute top-2.5 left-3 text-[11px] font-medium tracking-wide text-cyan-300/85">
                DIGITAL EARTH · DRAG TO ORBIT
              </div>
            </div>

            <div className="grid grid-cols-2 gap-2">
              {PRESET_LOCATIONS.map((loc) => {
                const active = selectedLoc.id === loc.id
                return (
                  <button
                    key={loc.id}
                    type="button"
                    onClick={() => selectPreset(loc)}
                    className={`rounded-xl border px-3 py-2 text-left transition ${
                      active
                        ? 'border-cyan-400/70 bg-cyan-500/15 text-white'
                        : 'border-white/10 bg-white/[0.03] text-white/75 hover:border-white/25 hover:bg-white/[0.06]'
                    }`}
                  >
                    <div className="text-xs font-semibold">{loc.name}</div>
                    <div className="text-[10px] text-white/45">{loc.subtitle}</div>
                  </button>
                )
              })}
            </div>
          </div>

          {/* Right column: Search + 2D Map + Readouts */}
          <div className="flex min-h-0 flex-col gap-3">
            <form onSubmit={handleSearch} className="flex flex-wrap items-center gap-2">
              <input
                type="text"
                value={query}
                onChange={(e) => setQuery(e.target.value)}
                placeholder="Search city or landmark (Nominatim)…"
                className="studio-input min-w-[200px] flex-1"
              />
              <GlassButton type="submit" material="tinted" size="sm" className="bg-zinc-800 text-white">
                Search
              </GlassButton>
              <GlassButton
                material="tinted"
                size="sm"
                className={mapMode === 'draw' ? 'bg-cyan-600 text-white' : 'bg-zinc-800 text-white'}
                onClick={() => setMapMode('draw')}
              >
                Draw BBox
              </GlassButton>
              <GlassButton
                material="tinted"
                size="sm"
                className={mapMode === 'pan' ? 'bg-cyan-600 text-white' : 'bg-zinc-800 text-white'}
                onClick={() => setMapMode('pan')}
              >
                Pan
              </GlassButton>
              <GlassButton
                material="tinted"
                size="sm"
                className="bg-zinc-800 text-white"
                onClick={() => setZoom((z) => Math.max(10, z - 1))}
              >
                −
              </GlassButton>
              <GlassButton
                material="tinted"
                size="sm"
                className="bg-zinc-800 text-white"
                onClick={() => setZoom((z) => Math.min(18, z + 1))}
              >
                +
              </GlassButton>
            </form>

            {searchStatus && <div className="text-[11px] text-cyan-300/80">{searchStatus}</div>}

            <div className="min-h-[280px] flex-1">
              <SlippyMapCanvas
                centerLat={centerLat}
                centerLon={centerLon}
                zoom={zoom}
                bbox={bbox}
                mode={mapMode}
                onPan={(lat, lon) => {
                  setCenterLat(lat)
                  setCenterLon(lon)
                }}
                onZoom={(delta) => setZoom((z) => Math.max(10, Math.min(18, z + delta)))}
                onBBoxChange={setBbox}
              />
            </div>

            {/* Live readout strip */}
            <div className="flex flex-wrap items-center justify-between gap-3 rounded-2xl border border-white/10 bg-white/[0.03] px-4 py-2.5 text-xs">
              <div className="flex flex-wrap gap-4 font-mono text-[11px] text-white/75">
                <span>
                  <span className="text-white/40">Center </span>
                  {metrics.centerLat.toFixed(4)}, {metrics.centerLon.toFixed(4)}
                </span>
                <span>
                  <span className="text-white/40">Span </span>
                  {metrics.widthM}m × {metrics.heightM}m
                </span>
                <span>
                  <span className="text-white/40">Area </span>
                  <span className="text-cyan-300">{metrics.areaKm2} km²</span>
                </span>
                <span>
                  <span className="text-white/40">Zoom </span>z{Math.round(zoom)}
                </span>
              </div>
              <GlassButton
                material="tinted"
                size="md"
                className="bg-cyan-600 text-white"
                disabled={fetching}
                onClick={handleFetchTerrain}
              >
                {fetching ? 'Fetching Terrain & OSM…' : 'Fetch Real 3D Terrain & Buildings (AWS + OSM)'}
              </GlassButton>
            </div>
            {fetchError && <div className="text-xs text-rose-400">{fetchError}</div>}
          </div>
        </div>
      </div>
    </div>
  )
}
