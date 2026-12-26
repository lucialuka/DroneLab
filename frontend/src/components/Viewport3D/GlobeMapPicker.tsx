import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import Globe, { type GlobeInstance } from 'globe.gl'
import * as maplibregl from 'maplibre-gl'
import 'maplibre-gl/dist/maplibre-gl.css'

if (typeof maplibregl.setWorkerUrl === 'function') {
  maplibregl.setWorkerUrl(`${import.meta.env.BASE_URL}maplibre-gl-worker.mjs`)
}
import {
  TerraDraw,
  TerraDrawRectangleMode,
  TerraDrawSelectMode,
  type GeoJSONStoreFeatures,
} from 'terra-draw'
import { TerraDrawMapLibreGLAdapter } from 'terra-draw-maplibre-gl-adapter'
import { GlassButton } from '@/components/liquid-glass'
import { realworldApi } from '@/lib/realworldApi'
import { apiUrl } from '@/lib/runtimeConfig'
import { FEATURED_PLACES } from '@/realworld/featuredPlaces'
import { bboxDimensionsM, bboxFromCenterAndMeters } from '@/realworld/geo'
import { useDroneLabStore } from '@/store/useDroneLabStore'
import type {
  FeaturedPlace,
  GeoSearchResult,
  RealWorldBBox,
  RealWorldJobStage,
} from '@/types/realworld'

const RECENT_SEARCH_KEY = 'dronelab_recent_geo_searches_v1'
const PRESET_SPANS_M = [
  { label: '250m', meters: 250 },
  { label: '500m', meters: 500 },
  { label: '1km', meters: 1000 },
  { label: '2km', meters: 2000 },
  { label: '4km', meters: 4000 },
] as const

const FILTER_CHIPS = ['All', 'Asia', 'Europe', 'Americas', 'Marine', 'Nature', 'Landmarks'] as const
type FilterChip = (typeof FILTER_CHIPS)[number]

const NATURE_TAGS = new Set([
  'Mountain',
  'Alpine',
  'Canyon',
  'Fjord',
  'Coastal',
  'River',
  'Island',
  'Waterfront',
  'Reef',
  'Trench',
  'Ridge',
  'Caldera',
  'Ocean',
])
const LANDMARK_TAGS = new Set(['Landmark', 'Historic', 'Skyline', 'Bridge', 'Harbour', 'Canals'])

const BUILD_STAGES: { id: RealWorldJobStage; label: string }[] = [
  { id: 'terrain', label: 'Terrain DEM' },
  { id: 'imagery', label: 'Satellite Imagery' },
  { id: 'buildings', label: '3D Buildings' },
  { id: 'roads', label: 'Road Network' },
  { id: 'water', label: 'Water Bodies' },
  { id: 'vegetation', label: 'Vegetation' },
  { id: 'collision', label: 'Collision Mesh' },
  { id: 'finalize', label: 'Finalize' },
]

interface RecentSearchEntry {
  display_name: string
  lat: number
  lon: number
  bbox?: [number, number, number, number]
}

function loadRecentSearches(): RecentSearchEntry[] {
  try {
    const raw = localStorage.getItem(RECENT_SEARCH_KEY)
    if (!raw) return []
    const arr = JSON.parse(raw)
    return Array.isArray(arr) ? arr.slice(0, 6) : []
  } catch {
    return []
  }
}

function saveRecentSearch(entry: RecentSearchEntry): RecentSearchEntry[] {
  const prev = loadRecentSearches().filter(
    (e) => Math.abs(e.lat - entry.lat) > 1e-4 || Math.abs(e.lon - entry.lon) > 1e-4,
  )
  const next = [entry, ...prev].slice(0, 6)
  try {
    localStorage.setItem(RECENT_SEARCH_KEY, JSON.stringify(next))
  } catch {
    // ignore storage quota errors
  }
  return next
}

function bboxToRectangleFeature(bbox: RealWorldBBox): GeoJSONStoreFeatures {
  return {
    type: 'Feature',
    properties: { mode: 'rectangle' },
    geometry: {
      type: 'Polygon',
      coordinates: [
        [
          [bbox.west, bbox.north],
          [bbox.east, bbox.north],
          [bbox.east, bbox.south],
          [bbox.west, bbox.south],
          [bbox.west, bbox.north],
        ],
      ],
    },
  }
}

function featureToBBox(feature: GeoJSONStoreFeatures): RealWorldBBox | null {
  if (feature.geometry.type !== 'Polygon') return null
  const ring = feature.geometry.coordinates[0]
  if (!ring || ring.length < 4) return null
  let south = Infinity
  let north = -Infinity
  let west = Infinity
  let east = -Infinity
  for (const [lon, lat] of ring) {
    if (lat < south) south = lat
    if (lat > north) north = lat
    if (lon < west) west = lon
    if (lon > east) east = lon
  }
  if (!Number.isFinite(south) || north <= south || east <= west) return null
  return { south, west, north, east }
}

interface GlobePointItem {
  id: string
  name: string
  country: string
  tag: string
  region?: string
  lat: number
  lng: number
  defaultSpanM: number
  isCustom?: boolean
}

function InteractiveGlobeView({
  places,
  droppedPin,
  onSelectPlace,
  onDropPin,
}: {
  places: FeaturedPlace[]
  droppedPin: { lat: number; lon: number; label: string; loading: boolean } | null
  onSelectPlace: (lat: number, lon: number, name: string, spanM: number) => void
  onDropPin: (lat: number, lon: number) => void
}) {
  const hostRef = useRef<HTMLDivElement>(null)
  const globeRef = useRef<GlobeInstance | null>(null)
  const onSelectRef = useRef(onSelectPlace)
  onSelectRef.current = onSelectPlace
  const onDropRef = useRef(onDropPin)
  onDropRef.current = onDropPin
  const transitionTimerRef = useRef<number | null>(null)

  const pointData = useMemo<GlobePointItem[]>(() => {
    const items: GlobePointItem[] = places.map((p) => ({
      id: p.id,
      name: p.name,
      country: p.country,
      tag: p.tag,
      region: p.region,
      lat: p.lat,
      lng: p.lon,
      defaultSpanM: p.defaultSpanM ?? 1200,
    }))
    if (droppedPin) {
      items.push({
        id: '__dropped_pin__',
        name: droppedPin.label,
        country: `${droppedPin.lat.toFixed(4)}°, ${droppedPin.lon.toFixed(4)}°`,
        tag: 'Selected Pin',
        lat: droppedPin.lat,
        lng: droppedPin.lon,
        defaultSpanM: 1000,
        isCustom: true,
      })
    }
    return items
  }, [places, droppedPin])

  useEffect(() => {
    const container = hostRef.current
    if (!container) return

    const globe = new Globe(container, { animateIn: false })
    globeRef.current = globe

    globe
      .globeImageUrl(`${import.meta.env.BASE_URL}textures/earth-blue-marble.jpg`)
      .bumpImageUrl(`${import.meta.env.BASE_URL}textures/earth-topology.png`)
      .backgroundImageUrl(`${import.meta.env.BASE_URL}textures/night-sky.png`)
      .showAtmosphere(true)
      .atmosphereColor('#38bdf8')
      .atmosphereAltitude(0.18)
      .pointLat('lat')
      .pointLng('lng')
      .pointColor((d: object) => {
        const p = d as GlobePointItem
        if (p.isCustom) return '#10b981'
        return p.region === 'Marine' ? '#2dd4bf' : '#38bdf8'
      })
      .pointAltitude((d: object) => ((d as GlobePointItem).isCustom ? 0.045 : 0.018))
      .pointRadius((d: object) => ((d as GlobePointItem).isCustom ? 0.55 : 0.34))
      .pointLabel((d: object) => {
        const p = d as GlobePointItem
        return `<div style="background:color-mix(in srgb, var(--color-panel) 94%, transparent);border:1px solid var(--border-subtle);border-radius:10px;padding:6px 10px;font-family:var(--font-sans);color:var(--color-ink);box-shadow:0 8px 24px rgba(0,0,0,0.28);">
          <div style="font-family:var(--font-serif);font-size:13px;font-weight:500;">${p.name}</div>
          <div style="font-size:10px;color:var(--color-muted);margin-top:2px;">${p.country} · <span style="color:var(--color-accent);">${p.tag}</span></div>
        </div>`
      })
      .ringsData([])
      .ringLat('lat')
      .ringLng('lng')
      .ringColor(() => (t: number) => `rgba(16, 185, 129, ${Math.max(0, 1 - t)})`)
      .ringMaxRadius(4.2)
      .ringPropagationSpeed(2.4)
      .ringRepeatPeriod(1100)
      .onPointClick((pt: object) => {
        const p = pt as GlobePointItem
        globe.pointOfView({ lat: p.lat, lng: p.lng, altitude: 0.45 }, 650)
        if (transitionTimerRef.current) window.clearTimeout(transitionTimerRef.current)
        transitionTimerRef.current = window.setTimeout(() => {
          onSelectRef.current(p.lat, p.lng, p.name, p.defaultSpanM)
        }, 520)
      })
      .onGlobeClick((coords: { lat: number; lng: number }) => {
        globe.pointOfView({ lat: coords.lat, lng: coords.lng, altitude: 1.35 }, 650)
        onDropRef.current(coords.lat, coords.lng)
      })

    const controls = globe.controls()
    controls.enableDamping = true
    controls.dampingFactor = 0.08
    controls.autoRotate = true
    controls.autoRotateSpeed = 0.35
    const stopAutoRotate = () => {
      controls.autoRotate = false
    }
    container.addEventListener('pointerdown', stopAutoRotate, { once: true })

    globe.pointOfView({ lat: 25, lng: 115, altitude: 2.2 }, 0)

    const resize = () => {
      const w = Math.max(200, container.clientWidth)
      const h = Math.max(200, container.clientHeight)
      globe.width(w).height(h)
    }
    const ro = new ResizeObserver(resize)
    ro.observe(container)
    resize()

    return () => {
      if (transitionTimerRef.current) window.clearTimeout(transitionTimerRef.current)
      ro.disconnect()
      container.removeEventListener('pointerdown', stopAutoRotate)
      try {
        globe._destructor()
      } catch {
        // ignore
      }
      container.innerHTML = ''
      globeRef.current = null
    }
  }, [])

  useEffect(() => {
    const globe = globeRef.current
    if (!globe) return
    globe.pointsData(pointData)
    globe.ringsData(droppedPin ? [{ lat: droppedPin.lat, lng: droppedPin.lon }] : [])
  }, [pointData, droppedPin])

  return (
    <div className="relative h-full w-full overflow-hidden bg-canvas">
      <div ref={hostRef} className="h-full w-full cursor-grab active:cursor-grabbing" />
      <div className="pointer-events-none absolute top-3 left-3 flex items-center gap-2 rounded-full border border-white/12 bg-black/65 px-3 py-1 text-[11px] font-medium text-cyan-200 backdrop-blur-md">
        <span className="h-2 w-2 rounded-full bg-cyan-400" />
        3D Earth · Click land or any ocean to drop a pin · Teal beacons = Marine bathymetry
      </div>
    </div>
  )
}

function SatelliteMapView({
  centerLat,
  centerLon,
  bbox,
  showOsmLabels,
  showOceanBathymetry,
  drawTool,
  onBBoxChange,
  onCursorMove,
  onMapCenterChange,
}: {
  centerLat: number
  centerLon: number
  bbox: RealWorldBBox
  showOsmLabels: boolean
  showOceanBathymetry: boolean
  drawTool: 'select' | 'rectangle'
  onBBoxChange: (next: RealWorldBBox) => void
  onCursorMove: (lat: number, lon: number) => void
  onMapCenterChange: (lat: number, lon: number) => void
}) {
  const containerRef = useRef<HTMLDivElement>(null)
  const mapRef = useRef<maplibregl.Map | null>(null)
  const drawRef = useRef<TerraDraw | null>(null)
  const syncingFromPropsRef = useRef(false)
  const onBBoxChangeRef = useRef(onBBoxChange)
  onBBoxChangeRef.current = onBBoxChange
  const onCursorMoveRef = useRef(onCursorMove)
  onCursorMoveRef.current = onCursorMove
  const onCenterRef = useRef(onMapCenterChange)
  onCenterRef.current = onMapCenterChange

  useEffect(() => {
    const container = containerRef.current
    if (!container) return

    const map = new maplibregl.Map({
      container,
      style: {
        version: 8,
        sources: {
          imagery: {
            type: 'raster',
            tiles: [apiUrl('/api/geo/tiles/imagery/{z}/{x}/{y}')],
            tileSize: 256,
            maxzoom: 19,
            attribution: 'Imagery © Esri',
          },
          ocean_base: {
            type: 'raster',
            tiles: [apiUrl('/api/geo/tiles/ocean_base/{z}/{x}/{y}')],
            tileSize: 256,
            maxzoom: 13,
            attribution: 'Ocean Bathymetry © Esri',
          },
          osm: {
            type: 'raster',
            tiles: [apiUrl('/api/geo/tiles/osm/{z}/{x}/{y}')],
            tileSize: 256,
            maxzoom: 19,
            attribution: '© OpenStreetMap contributors',
          },
        },
        layers: [
          {
            id: 'satellite-base',
            type: 'raster',
            source: 'imagery',
            minzoom: 0,
            maxzoom: 22,
          },
          {
            id: 'ocean-bathymetry-layer',
            type: 'raster',
            source: 'ocean_base',
            minzoom: 0,
            maxzoom: 22,
            paint: {
              'raster-opacity': showOceanBathymetry ? 0.92 : 0,
            },
          },
          {
            id: 'osm-labels-overlay',
            type: 'raster',
            source: 'osm',
            minzoom: 0,
            maxzoom: 22,
            paint: {
              'raster-opacity': showOsmLabels ? 0.42 : 0,
            },
          },
        ],
      },
      center: [centerLon, centerLat],
      zoom: 15,
      pitch: 0,
      bearing: 0,
      maxZoom: 19,
      minZoom: 2,
    })

    map.addControl(new maplibregl.NavigationControl({ visualizePitch: true }), 'top-right')
    map.addControl(new maplibregl.ScaleControl({ maxWidth: 140, unit: 'metric' }), 'bottom-left')

    mapRef.current = map

    map.on('mousemove', (e: maplibregl.MapMouseEvent) => {
      onCursorMoveRef.current(e.lngLat.lat, e.lngLat.lng)
    })

    map.on('moveend', () => {
      const c = map.getCenter()
      onCenterRef.current(c.lat, c.lng)
    })

    map.on('load', () => {
      const draw = new TerraDraw({
        adapter: new TerraDrawMapLibreGLAdapter({ map }),
        modes: [
          new TerraDrawRectangleMode({
            styles: {
              fillColor: '#38bdf8',
              fillOpacity: 0.2,
              outlineColor: '#38bdf8',
              outlineWidth: 2.5,
            },
          }),
          new TerraDrawSelectMode({
            flags: {
              rectangle: {
                feature: {
                  draggable: true,
                  coordinates: {
                    midpoints: false,
                    draggable: true,
                    deletable: false,
                  },
                },
              },
            },
            styles: {
              selectedPolygonColor: '#10b981',
              selectedPolygonFillOpacity: 0.22,
              selectedPolygonOutlineColor: '#10b981',
              selectedPolygonOutlineWidth: 2.5,
              selectionPointColor: '#10b981',
              selectionPointOutlineColor: '#ffffff',
              selectionPointWidth: 6,
              selectionPointOutlineWidth: 2,
            },
          }),
        ],
      })

      draw.start()
      drawRef.current = draw

      // Seed initial bbox rectangle
      syncingFromPropsRef.current = true
      const initialFeature = bboxToRectangleFeature(bbox)
      draw.addFeatures([initialFeature])
      draw.setMode(drawTool)
      const snap = draw.getSnapshot()
      if (drawTool === 'select' && snap[0]?.id !== undefined) {
        try {
          draw.selectFeature(snap[0].id)
        } catch {
          // ignore
        }
      }
      syncingFromPropsRef.current = false

      // Fit map cleanly around bbox
      map.fitBounds(
        [
          [bbox.west, bbox.south],
          [bbox.east, bbox.north],
        ],
        { padding: 70, duration: 0, maxZoom: 17 },
      )

      draw.on('change', () => {
        if (syncingFromPropsRef.current) return
        const feats = draw.getSnapshot().filter((f) => f.geometry.type === 'Polygon')
        if (feats.length === 0) return
        // Keep only the latest rectangle
        if (feats.length > 1) {
          const toRemove = feats.slice(0, -1).map((f) => f.id).filter((id): id is string | number => id !== undefined)
          if (toRemove.length > 0) {
            syncingFromPropsRef.current = true
            draw.removeFeatures(toRemove)
            syncingFromPropsRef.current = false
          }
        }
        const latest = feats[feats.length - 1]
        const nextBbox = featureToBBox(latest)
        if (nextBbox) {
          onBBoxChangeRef.current(nextBbox)
        }
      })

      draw.on('finish', (id) => {
        const feats = draw.getSnapshot().filter((f) => f.geometry.type === 'Polygon')
        const stale = feats
          .filter((f) => f.id !== id)
          .map((f) => f.id)
          .filter((fid): fid is string | number => fid !== undefined)
        if (stale.length > 0) {
          syncingFromPropsRef.current = true
          draw.removeFeatures(stale)
          syncingFromPropsRef.current = false
        }
      })
    })

    const ro = new ResizeObserver(() => {
      map.resize()
    })
    ro.observe(container)

    return () => {
      ro.disconnect()
      if (drawRef.current) {
        try {
          drawRef.current.stop()
        } catch {
          // ignore
        }
        drawRef.current = null
      }
      map.remove()
      mapRef.current = null
    }
    // Mount once per Satellite Map session; prop updates handled in effects below
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [])

  // Toggle street labels overlay opacity
  useEffect(() => {
    const map = mapRef.current
    if (!map || !map.isStyleLoaded()) return
    if (map.getLayer('osm-labels-overlay')) {
      map.setPaintProperty('osm-labels-overlay', 'raster-opacity', showOsmLabels ? 0.42 : 0)
    }
  }, [showOsmLabels])

  // Toggle ocean bathymetry overlay opacity
  useEffect(() => {
    const map = mapRef.current
    if (!map || !map.isStyleLoaded()) return
    if (map.getLayer('ocean-bathymetry-layer')) {
      map.setPaintProperty('ocean-bathymetry-layer', 'raster-opacity', showOceanBathymetry ? 0.92 : 0)
    }
  }, [showOceanBathymetry])

  // Switch TerraDraw mode between select (drag/resize) and rectangle (draw new)
  useEffect(() => {
    const draw = drawRef.current
    if (!draw) return
    draw.setMode(drawTool)
    if (drawTool === 'select') {
      const feats = draw.getSnapshot().filter((f) => f.geometry.type === 'Polygon')
      if (feats[0]?.id !== undefined) {
        try {
          draw.selectFeature(feats[0].id)
        } catch {
          // ignore
        }
      }
    }
  }, [drawTool])

  // Sync external bbox changes (preset size buttons, search selection, sidebar click) into TerraDraw & map view
  const bboxKey = `${bbox.south.toFixed(6)},${bbox.west.toFixed(6)},${bbox.north.toFixed(6)},${bbox.east.toFixed(6)}`
  const lastSyncedKeyRef = useRef(bboxKey)
  useEffect(() => {
    if (lastSyncedKeyRef.current === bboxKey) return
    lastSyncedKeyRef.current = bboxKey
    const draw = drawRef.current
    const map = mapRef.current
    if (!draw || !map) return

    // Check if TerraDraw already has essentially this exact bbox (from user drag)
    const feats = draw.getSnapshot().filter((f) => f.geometry.type === 'Polygon')
    if (feats.length === 1) {
      const cur = featureToBBox(feats[0])
      if (
        cur &&
        Math.abs(cur.south - bbox.south) < 1e-6 &&
        Math.abs(cur.north - bbox.north) < 1e-6 &&
        Math.abs(cur.west - bbox.west) < 1e-6 &&
        Math.abs(cur.east - bbox.east) < 1e-6
      ) {
        return
      }
    }

    syncingFromPropsRef.current = true
    draw.clear()
    draw.addFeatures([bboxToRectangleFeature(bbox)])
    if (draw.getMode() === 'select') {
      const nextSnap = draw.getSnapshot()
      if (nextSnap[0]?.id !== undefined) {
        try {
          draw.selectFeature(nextSnap[0].id)
        } catch {
          // ignore
        }
      }
    }
    syncingFromPropsRef.current = false

    map.fitBounds(
      [
        [bbox.west, bbox.south],
        [bbox.east, bbox.north],
      ],
      { padding: 70, duration: 420, maxZoom: 17 },
    )
  }, [bbox, bboxKey])

  return <div ref={containerRef} className="h-full w-full bg-canvas" />
}

export function GlobeMapPicker({
  open = true,
  onClose,
}: {
  open?: boolean
  onClose: () => void
}) {
  const geoCapabilities = useDroneLabStore((s) => s.geoCapabilities)
  const loadGeoCapabilities = useDroneLabStore((s) => s.loadGeoCapabilities)
  const recentRealWorldScenes = useDroneLabStore((s) => s.recentRealWorldScenes)
  const loadRecentRealWorldScenes = useDroneLabStore((s) => s.loadRecentRealWorldScenes)
  const loadRealWorldScene = useDroneLabStore((s) => s.loadRealWorldScene)
  const buildRealWorldFromBbox = useDroneLabStore((s) => s.buildRealWorldFromBbox)
  const cancelRealWorldBuildJob = useDroneLabStore((s) => s.cancelRealWorldBuildJob)
  const realWorldBuildJob = useDroneLabStore((s) => s.realWorldBuildJob)
  const setActiveStage = useDroneLabStore((s) => s.setActiveStage)
  const pickerInitialQuery = useDroneLabStore((s) => s.pickerInitialQuery)
  const setPickerInitialQuery = useDroneLabStore((s) => s.setPickerInitialQuery)

  const [viewMode, setViewMode] = useState<'globe' | 'map'>('globe')
  const [sidebarOpen, setSidebarOpen] = useState(true)
  const [regionFilter, setRegionFilter] = useState<FilterChip>('All')
  const [sidebarFilter, setSidebarFilter] = useState('')

  // Search bar state
  const [searchQuery, setSearchQuery] = useState('')
  const [searchResults, setSearchResults] = useState<GeoSearchResult[]>([])
  const [searching, setSearching] = useState(false)
  const [dropdownOpen, setDropdownOpen] = useState(false)
  const [highlightIdx, setHighlightIdx] = useState(-1)
  const [recentSearches, setRecentSearches] = useState<RecentSearchEntry[]>(() => loadRecentSearches())

  // Selection state
  const [placeName, setPlaceName] = useState('Shibuya Crossing')
  const [centerLat, setCenterLat] = useState(35.6595)
  const [centerLon, setCenterLon] = useState(139.7004)
  const [bbox, setBbox] = useState<RealWorldBBox>(() => bboxFromCenterAndMeters(35.6595, 139.7004, 1000))
  const [droppedPin, setDroppedPin] = useState<{
    lat: number
    lon: number
    label: string
    loading: boolean
  } | null>(null)
  const [showOsmLabels, setShowOsmLabels] = useState(true)
  const [showOceanBathymetry, setShowOceanBathymetry] = useState(false)
  const [drawTool, setDrawTool] = useState<'select' | 'rectangle'>('select')
  const [cursorCoords, setCursorCoords] = useState<{ lat: number; lon: number } | null>(null)
  const [loadingCachedId, setLoadingCachedId] = useState<string | null>(null)
  const [inlineError, setInlineError] = useState<string | null>(null)

  const searchAbortRef = useRef<AbortController | null>(null)
  const reverseAbortRef = useRef<AbortController | null>(null)

  // Ensure capabilities & recent cached scenes are fresh on open
  useEffect(() => {
    if (!open) return
    if (!geoCapabilities) loadGeoCapabilities().catch(() => {})
    loadRecentRealWorldScenes().catch(() => {})
  }, [open, geoCapabilities, loadGeoCapabilities, loadRecentRealWorldScenes])

  // Consume initial query passed from EnvironmentPanel inline search
  useEffect(() => {
    if (open && pickerInitialQuery.trim()) {
      setSearchQuery(pickerInitialQuery.trim())
      setDropdownOpen(true)
      setPickerInitialQuery('')
    }
  }, [open, pickerInitialQuery, setPickerInitialQuery])

  // Debounced autocomplete search against /api/geo/search
  useEffect(() => {
    const q = searchQuery.trim()
    if (!q) {
      setSearchResults([])
      setSearching(false)
      return
    }
    const timer = window.setTimeout(async () => {
      searchAbortRef.current?.abort()
      const ac = new AbortController()
      searchAbortRef.current = ac
      setSearching(true)
      try {
        const res = await realworldApi.searchGeo(q, 8, ac.signal)
        if (!ac.signal.aborted) {
          setSearchResults(res)
          setHighlightIdx(res.length > 0 ? 0 : -1)
        }
      } catch {
        if (!ac.signal.aborted) setSearchResults([])
      } finally {
        if (!ac.signal.aborted) setSearching(false)
      }
    }, 260)

    return () => {
      window.clearTimeout(timer)
    }
  }, [searchQuery])

  // Cleanup aborts on unmount
  useEffect(() => {
    return () => {
      searchAbortRef.current?.abort()
      reverseAbortRef.current?.abort()
    }
  }, [])

  const filteredPlaces = useMemo(() => {
    const q = sidebarFilter.trim().toLowerCase()
    return FEATURED_PLACES.filter((p) => {
      if (regionFilter === 'Asia' || regionFilter === 'Europe' || regionFilter === 'Americas') {
        if (p.region !== regionFilter) return false
      } else if (regionFilter === 'Marine') {
        if (p.region !== 'Marine' && !p.tags?.includes('Marine')) return false
      } else if (regionFilter === 'Nature') {
        if (!NATURE_TAGS.has(p.tag)) return false
      } else if (regionFilter === 'Landmarks') {
        if (!LANDMARK_TAGS.has(p.tag)) return false
      }
      if (!q) return true
      return (
        p.name.toLowerCase().includes(q) ||
        p.country.toLowerCase().includes(q) ||
        p.tag.toLowerCase().includes(q) ||
        p.region.toLowerCase().includes(q) ||
        Boolean(p.tags?.some((t) => t.toLowerCase().includes(q)))
      )
    })
  }, [regionFilter, sidebarFilter])

  const openAreaOnMap = useCallback(
    (
      lat: number,
      lon: number,
      name: string,
      spanM = 1000,
      explicitBbox?: RealWorldBBox,
      enableBathymetry?: boolean,
    ) => {
      setPlaceName(name)
      setCenterLat(lat)
      setCenterLon(lon)
      setBbox(explicitBbox ?? bboxFromCenterAndMeters(lat, lon, spanM))
      if (enableBathymetry !== undefined) {
        setShowOceanBathymetry(enableBathymetry)
      }
      setViewMode('map')
      setDropdownOpen(false)
    },
    [],
  )

  const handleSelectSearchResult = useCallback(
    (item: GeoSearchResult | RecentSearchEntry) => {
      const shortName = item.display_name.split(',')[0]?.trim() || item.display_name
      const nextRecent = saveRecentSearch({
        display_name: item.display_name,
        lat: item.lat,
        lon: item.lon,
        bbox: item.bbox,
      })
      setRecentSearches(nextRecent)
      setSearchQuery(shortName)

      let targetBbox: RealWorldBBox | undefined
      if (item.bbox && item.bbox.length === 4) {
        const candidate: RealWorldBBox = {
          south: item.bbox[0],
          west: item.bbox[1],
          north: item.bbox[2],
          east: item.bbox[3],
        }
        const dims = bboxDimensionsM(candidate)
        const maxKm2 = geoCapabilities?.max_area_km2 ?? 25
        if (dims.areaKm2 > 0.02 && dims.areaKm2 <= maxKm2) {
          targetBbox = candidate
        }
      }
      openAreaOnMap(item.lat, item.lon, shortName, 1200, targetBbox)
    },
    [geoCapabilities?.max_area_km2, openAreaOnMap],
  )

  const handleGlobeDropPin = useCallback(async (lat: number, lon: number) => {
    setDroppedPin({
      lat,
      lon,
      label: `${lat.toFixed(4)}°, ${lon.toFixed(4)}°`,
      loading: true,
    })
    reverseAbortRef.current?.abort()
    const ac = new AbortController()
    reverseAbortRef.current = ac
    try {
      const rev = await realworldApi.reverseGeo(lat, lon, ac.signal)
      if (!ac.signal.aborted) {
        const raw = rev.display_name?.trim() ?? ''
        const isOceanFallback = !raw || /unable to geocode|unknown/i.test(raw)
        const label = isOceanFallback
          ? `Ocean Point · ${lat.toFixed(4)}°, ${lon.toFixed(4)}°`
          : raw.split(',').slice(0, 2).join(', ').trim()
        setDroppedPin({ lat, lon, label, loading: false })
      }
    } catch {
      if (!ac.signal.aborted) {
        setDroppedPin({
          lat,
          lon,
          label: `${lat.toFixed(4)}°, ${lon.toFixed(4)}°`,
          loading: false,
        })
      }
    }
  }, [])

  const applyPresetSpan = useCallback(
    (meters: number) => {
      const next = bboxFromCenterAndMeters(centerLat, centerLon, meters)
      setBbox(next)
    },
    [centerLat, centerLon],
  )

  const dims = useMemo(() => bboxDimensionsM(bbox), [bbox])
  const maxAreaKm2 = geoCapabilities?.max_area_km2 ?? 25
  const areaExceeded = dims.areaKm2 > maxAreaKm2
  const estBuildMb = Math.max(1.2, Math.min(85, dims.areaKm2 * 6.5 + 1.8))

  const handleStartBuild = useCallback(async () => {
    if (areaExceeded) return
    setInlineError(null)
    try {
      await buildRealWorldFromBbox(bbox, placeName)
    } catch (err) {
      setInlineError(err instanceof Error ? err.message : String(err))
    }
  }, [areaExceeded, bbox, buildRealWorldFromBbox, placeName])

  const handleReloadCachedScene = useCallback(
    async (sceneId: string, _name: string) => {
      setLoadingCachedId(sceneId)
      setInlineError(null)
      try {
        await loadRealWorldScene(sceneId)
        setActiveStage('world')
        onClose()
      } catch (err) {
        setInlineError(err instanceof Error ? err.message : String(err))
      } finally {
        setLoadingCachedId(null)
      }
    },
    [loadRealWorldScene, onClose, setActiveStage],
  )

  const dropdownItems = searchQuery.trim() ? searchResults : recentSearches

  const handleSearchKeyDown = (e: React.KeyboardEvent<HTMLInputElement>) => {
    if (e.key === 'Escape') {
      setDropdownOpen(false)
      return
    }
    if (e.key === 'ArrowDown') {
      e.preventDefault()
      setDropdownOpen(true)
      setHighlightIdx((i) => Math.min(dropdownItems.length - 1, i + 1))
    } else if (e.key === 'ArrowUp') {
      e.preventDefault()
      setHighlightIdx((i) => Math.max(0, i - 1))
    } else if (e.key === 'Enter') {
      e.preventDefault()
      if (highlightIdx >= 0 && dropdownItems[highlightIdx]) {
        handleSelectSearchResult(dropdownItems[highlightIdx])
      } else if (dropdownItems[0]) {
        handleSelectSearchResult(dropdownItems[0])
      }
    }
  }

  if (!open) return null

  const isBuilding =
    realWorldBuildJob !== null &&
    (realWorldBuildJob.status === 'queued' || realWorldBuildJob.status === 'running')
  const buildError = realWorldBuildJob?.status === 'error' ? realWorldBuildJob.error : null
  const activeStageIdx = BUILD_STAGES.findIndex((s) => s.id === realWorldBuildJob?.stage)

  return (
    <div className="relative flex h-full w-full flex-col overflow-hidden bg-canvas text-ink">
      {/* Top 48px Header + Autocomplete Search Bar */}
      <div className="relative z-30 flex h-12 shrink-0 items-center justify-between gap-2.5 border-b border-white/10 bg-panel px-3">
        <div className="flex shrink-0 items-center gap-2">
          <GlassButton
            size="sm"
            material="tinted"
            className="bg-raised text-white"
            onClick={() => {
              if (isBuilding) cancelRealWorldBuildJob()
              onClose()
            }}
          >
            ← Back
          </GlassButton>

          <button
            type="button"
            onClick={() => setSidebarOpen((o) => !o)}
            className="cursor-pointer rounded-lg border border-white/12 bg-white/[0.04] px-2.5 py-1 text-[11px] font-medium text-neutral-300 transition hover:bg-white/10 hover:text-white"
            title="Toggle curated places sidebar"
          >
            {sidebarOpen ? 'Hide Places' : `Places (${FEATURED_PLACES.length})`}
          </button>

          <div className="hidden items-center gap-0.5 rounded-full border border-white/12 bg-black/60 p-0.5 sm:flex">
            <button
              type="button"
              onClick={() => setViewMode('globe')}
              className={`cursor-pointer rounded-full px-2.5 py-0.5 text-[11px] font-semibold transition ${
                viewMode === 'globe' ? 'bg-ink text-black' : 'text-neutral-400 hover:text-white'
              }`}
            >
              3D Globe
            </button>
            <button
              type="button"
              onClick={() => setViewMode('map')}
              className={`cursor-pointer rounded-full px-2.5 py-0.5 text-[11px] font-semibold transition ${
                viewMode === 'map' ? 'bg-ink text-black' : 'text-neutral-400 hover:text-white'
              }`}
            >
              Satellite Map
            </button>
          </div>
        </div>

        {/* Autocomplete Search Input */}
        <div className="relative min-w-[180px] flex-1 max-w-xl">
          <input
            type="text"
            value={searchQuery}
            onChange={(e) => {
              setSearchQuery(e.target.value)
              setDropdownOpen(true)
            }}
            onFocus={() => setDropdownOpen(true)}
            onBlur={() => window.setTimeout(() => setDropdownOpen(false), 160)}
            onKeyDown={handleSearchKeyDown}
            placeholder="Search any place, address, lat/lon (35.6595, 139.7005), DMS, or Google/OSM URL…"
            className="studio-input h-8 w-full pr-16 text-[12px]"
          />
          {searching && (
            <span className="pointer-events-none absolute top-1/2 right-2.5 -translate-y-1/2 text-[10px] text-cyan-300">
              Searching…
            </span>
          )}
          {!searching && searchQuery && (
            <button
              type="button"
              onMouseDown={(e) => {
                e.preventDefault()
                setSearchQuery('')
                setSearchResults([])
              }}
              className="absolute top-1/2 right-2 -translate-y-1/2 cursor-pointer rounded px-1 text-[11px] text-neutral-400 hover:text-white"
            >
              ✕
            </button>
          )}

          {dropdownOpen && dropdownItems.length > 0 && (
            <div className="absolute top-9 right-0 left-0 z-50 max-h-72 overflow-y-auto rounded-xl border border-white/12 bg-panel/98 p-1 shadow-lg backdrop-blur-md">
              {!searchQuery.trim() && (
                <div className="px-2.5 py-1 text-[10px] font-semibold tracking-wider text-neutral-500 uppercase">
                  Recent Searches
                </div>
              )}
              {dropdownItems.map((item, idx) => (
                <button
                  key={`${item.lat}_${item.lon}_${idx}`}
                  type="button"
                  onMouseDown={(e) => {
                    e.preventDefault()
                    handleSelectSearchResult(item)
                  }}
                  className={`flex w-full cursor-pointer items-center justify-between gap-2 rounded-lg px-2.5 py-1.5 text-left transition ${
                    idx === highlightIdx
                      ? 'bg-cyan-500/20 text-white'
                      : 'text-neutral-200 hover:bg-white/[0.07]'
                  }`}
                >
                  <span className="truncate text-[12px]">{item.display_name}</span>
                  <span className="shrink-0 font-mono text-[10px] text-neutral-400">
                    {item.lat.toFixed(3)}, {item.lon.toFixed(3)}
                  </span>
                </button>
              ))}
            </div>
          )}
        </div>

        <div className="hidden shrink-0 items-center gap-1.5 lg:flex">
          <span className="inline-flex items-center rounded-full border border-cyan-400/40 bg-cyan-500/15 px-2.5 py-0.5 text-[10px] font-semibold tracking-wider text-cyan-200 uppercase">
            REAL-WORLD GIS
          </span>
        </div>
      </div>

      {/* Body: Left Curated Sidebar + Main Globe/Satellite Stage */}
      <div className="flex min-h-0 flex-1 overflow-hidden">
        {/* Left Curated Sidebar */}
        {sidebarOpen && (
          <aside className="flex w-[268px] shrink-0 flex-col border-r border-white/10 bg-panel">
            {/* Recent Cached Scenes */}
            {recentRealWorldScenes.length > 0 && (
              <div className="border-b border-white/10 p-2.5">
                <div className="mb-1.5 flex items-center justify-between">
                  <span className="text-[10px] font-semibold tracking-wider text-emerald-300 uppercase">
                    Recent Cached Scenes ({recentRealWorldScenes.length})
                  </span>
                  <span className="text-[9px] text-neutral-500">1-click</span>
                </div>
                <div className="flex max-h-32 flex-col gap-1 overflow-y-auto">
                  {recentRealWorldScenes.map((sc) => (
                    <button
                      key={sc.id}
                      type="button"
                      disabled={loadingCachedId !== null}
                      onClick={() => handleReloadCachedScene(sc.id, sc.name)}
                      className="flex cursor-pointer items-center justify-between gap-2 rounded-lg border border-emerald-500/25 bg-emerald-500/8 px-2.5 py-1.5 text-left transition hover:border-emerald-400/50 hover:bg-emerald-500/15"
                    >
                      <div className="min-w-0">
                        <div className="truncate text-[11px] font-semibold text-white">{sc.name}</div>
                        <div className="font-mono text-[9px] text-neutral-400">
                          {sc.stats ? `${sc.stats.buildings} bldgs · ${sc.stats.roads_km.toFixed(1)} km` : sc.id}
                        </div>
                      </div>
                      <span className="shrink-0 text-[10px] font-semibold text-emerald-300">
                        {loadingCachedId === sc.id ? '…' : 'Load'}
                      </span>
                    </button>
                  ))}
                </div>
              </div>
            )}

            {/* Curated Featured Places */}
            <div className="flex min-h-0 flex-1 flex-col p-2.5">
              <div className="mb-1.5 flex items-center justify-between">
                <span className="text-[10px] font-semibold tracking-wider text-neutral-400 uppercase">
                  Curated Places ({filteredPlaces.length}/{FEATURED_PLACES.length})
                </span>
              </div>
              <input
                type="text"
                value={sidebarFilter}
                onChange={(e) => setSidebarFilter(e.target.value)}
                placeholder="Filter curated places…"
                className="studio-input mb-2 h-7 text-[11px]"
              />
              <div className="mb-2 flex flex-wrap gap-1">
                {FILTER_CHIPS.map((chip) => (
                  <button
                    key={chip}
                    type="button"
                    onClick={() => setRegionFilter(chip)}
                    className={`cursor-pointer rounded-full px-2 py-0.5 text-[10px] font-medium transition ${
                      regionFilter === chip
                        ? 'bg-ink text-black'
                        : 'border border-white/10 bg-white/[0.03] text-neutral-400 hover:text-white'
                    }`}
                  >
                    {chip}
                  </button>
                ))}
              </div>
              <div className="flex min-h-0 flex-1 flex-col gap-1 overflow-y-auto pr-0.5">
                {filteredPlaces.map((p) => {
                  const active = placeName === p.name && viewMode === 'map'
                  return (
                    <button
                      key={p.id}
                      type="button"
                      onClick={() =>
                        openAreaOnMap(
                          p.lat,
                          p.lon,
                          p.name,
                          p.defaultSpanM ?? 1200,
                          undefined,
                          p.region === 'Marine' ? true : undefined,
                        )
                      }
                      className={`flex cursor-pointer items-center justify-between gap-2 rounded-lg border px-2.5 py-1.5 text-left transition ${
                        active
                          ? 'border-cyan-400/65 bg-cyan-500/15'
                          : 'border-white/6 bg-white/[0.02] hover:border-white/20 hover:bg-white/[0.06]'
                      }`}
                    >
                      <div className="min-w-0">
                        <div className="truncate text-[11px] font-medium text-white">{p.name}</div>
                        <div className="truncate text-[10px] text-neutral-500">
                          {p.country} · {p.region}
                        </div>
                      </div>
                      <span
                        className={`shrink-0 rounded-full border border-white/10 bg-black/40 px-1.5 py-0.5 text-[9px] ${
                          p.region === 'Marine' ? 'text-teal-300' : 'text-cyan-300'
                        }`}
                      >
                        {p.tag}
                      </span>
                    </button>
                  )
                })}
              </div>
            </div>
          </aside>
        )}

        {/* Main Stage: 3D Globe OR Satellite Area Map */}
        <div className="relative flex min-h-0 min-w-0 flex-1 flex-col overflow-hidden">
          {viewMode === 'globe' ? (
            <div className="relative min-h-0 flex-1">
              <InteractiveGlobeView
                places={filteredPlaces}
                droppedPin={droppedPin}
                onSelectPlace={(lat, lon, name, spanM) => {
                  const matched = FEATURED_PLACES.find((p) => p.name === name)
                  openAreaOnMap(
                    lat,
                    lon,
                    name,
                    spanM,
                    undefined,
                    matched?.region === 'Marine' ? true : undefined,
                  )
                }}
                onDropPin={handleGlobeDropPin}
              />

              {/* Floating Dropped Pin Action Card */}
              {droppedPin && (
                <div className="absolute right-4 bottom-4 left-4 z-20 mx-auto flex max-w-lg flex-wrap items-center justify-between gap-3 rounded-xl border border-white/12 bg-panel/94 px-4 py-3 backdrop-blur-md">
                  <div className="min-w-0 flex-1">
                    <div className="flex items-center gap-2">
                      <span className="h-2 w-2 rounded-full bg-emerald-400" />
                      <span className="truncate text-[13px] font-semibold text-white">
                        {droppedPin.loading ? 'Resolving location…' : droppedPin.label}
                      </span>
                    </div>
                    <div className="mt-0.5 font-mono text-[11px] text-neutral-400">
                      {droppedPin.lat.toFixed(5)}°, {droppedPin.lon.toFixed(5)}°
                    </div>
                  </div>
                  <GlassButton
                    size="sm"
                    material="tinted"
                    className="bg-go text-go-ink"
                    onClick={() =>
                      openAreaOnMap(
                        droppedPin.lat,
                        droppedPin.lon,
                        droppedPin.label,
                        droppedPin.label.startsWith('Ocean Point') ? 3000 : 1000,
                        undefined,
                        droppedPin.label.startsWith('Ocean Point') ? true : undefined,
                      )
                    }
                  >
                    Select Area Here →
                  </GlassButton>
                </div>
              )}
            </div>
          ) : (
            <div className="relative flex min-h-0 flex-1 flex-col">
              {/* Map Floating Top-Left Toolbar */}
              <div className="pointer-events-auto absolute top-3 left-3 z-20 flex flex-wrap items-center gap-1.5">
                <GlassButton
                  size="sm"
                  material="tinted"
                  className="bg-raised text-white"
                  onClick={() => setViewMode('globe')}
                >
                  ← Back to 3D Globe
                </GlassButton>

                <div className="flex items-center gap-0.5 rounded-full border border-white/15 bg-black/75 p-0.5 backdrop-blur-md">
                  <button
                    type="button"
                    onClick={() => setDrawTool('select')}
                    className={`cursor-pointer rounded-full px-2.5 py-1 text-[11px] font-semibold transition ${
                      drawTool === 'select' ? 'bg-go text-go-ink' : 'text-neutral-300 hover:text-white'
                    }`}
                  >
                    Move / Resize
                  </button>
                  <button
                    type="button"
                    onClick={() => setDrawTool('rectangle')}
                    className={`cursor-pointer rounded-full px-2.5 py-1 text-[11px] font-semibold transition ${
                      drawTool === 'rectangle' ? 'bg-ink text-black' : 'text-neutral-300 hover:text-white'
                    }`}
                  >
                    Draw Box
                  </button>
                </div>

                {/* Instant Preset Size Buttons */}
                <div className="flex items-center gap-0.5 rounded-full border border-white/15 bg-black/75 p-0.5 backdrop-blur-md">
                  {PRESET_SPANS_M.map((sp) => (
                    <button
                      key={sp.label}
                      type="button"
                      onClick={() => applyPresetSpan(sp.meters)}
                      className="cursor-pointer rounded-full px-2 py-1 text-[10px] font-semibold text-neutral-300 transition hover:bg-white/15 hover:text-white"
                    >
                      {sp.label}
                    </button>
                  ))}
                </div>

                <button
                  type="button"
                  onClick={() => setShowOsmLabels((v) => !v)}
                  className={`cursor-pointer rounded-full border px-2.5 py-1 text-[11px] font-semibold backdrop-blur-md transition ${
                    showOsmLabels
                      ? 'border-cyan-400/50 bg-cyan-500/20 text-cyan-200'
                      : 'border-white/15 bg-black/75 text-neutral-400 hover:text-white'
                  }`}
                >
                  Labels {showOsmLabels ? 'ON' : 'OFF'}
                </button>

                <button
                  type="button"
                  onClick={() => setShowOceanBathymetry((v) => !v)}
                  className={`cursor-pointer rounded-full border px-2.5 py-1 text-[11px] font-semibold backdrop-blur-md transition ${
                    showOceanBathymetry
                      ? 'border-teal-400/55 bg-teal-500/20 text-teal-200'
                      : 'border-white/15 bg-black/75 text-neutral-400 hover:text-white'
                  }`}
                  title="Toggle Esri World Ocean Base bathymetry tiles"
                >
                  Ocean Bathymetry {showOceanBathymetry ? 'ON' : 'OFF'}
                </button>
              </div>

              {/* Live Cursor Lat/Lon Readout */}
              {cursorCoords && (
                <div className="pointer-events-none absolute right-14 bottom-20 z-20 rounded-lg border border-white/12 bg-black/70 px-2.5 py-1 font-mono text-[10px] text-neutral-300 backdrop-blur-md">
                  {cursorCoords.lat.toFixed(5)}°, {cursorCoords.lon.toFixed(5)}°
                </div>
              )}

              {/* MapLibre + TerraDraw Canvas */}
              <div className="min-h-0 flex-1">
                <SatelliteMapView
                  centerLat={centerLat}
                  centerLon={centerLon}
                  bbox={bbox}
                  showOsmLabels={showOsmLabels}
                  showOceanBathymetry={showOceanBathymetry}
                  drawTool={drawTool}
                  onBBoxChange={setBbox}
                  onCursorMove={(lat, lon) => setCursorCoords({ lat, lon })}
                  onMapCenterChange={(lat, lon) => {
                    setCenterLat(lat)
                    setCenterLon(lon)
                  }}
                />
              </div>

              {/* Bottom Action & Readout Bar */}
              <div className="z-20 flex flex-wrap items-center justify-between gap-3 border-t border-white/10 bg-panel px-4 py-2.5">
                <div className="flex flex-wrap items-center gap-x-4 gap-y-1 text-[11px]">
                  <div className="font-semibold text-white">{placeName}</div>
                  <div className="font-mono text-neutral-300">
                    {Math.round(dims.widthM)}m × {Math.round(dims.heightM)}m
                  </div>
                  <div className={`font-mono font-semibold ${areaExceeded ? 'text-rose-400' : 'text-cyan-300'}`}>
                    {dims.areaKm2.toFixed(2)} km²
                    {areaExceeded && ` (max ${maxAreaKm2} km²)`}
                  </div>
                  <div className="font-mono text-neutral-400">Est. ~{estBuildMb.toFixed(1)} MB</div>
                  {inlineError && !buildError && (
                    <div role="status" className="rounded border border-rose-500/35 bg-rose-500/10 px-2 py-0.5 text-[11px] text-rose-300">
                      {inlineError}
                    </div>
                  )}
                </div>

                <GlassButton
                  size="md"
                  material="tinted"
                  disabled={areaExceeded || isBuilding}
                  onClick={handleStartBuild}
                  className={areaExceeded ? 'bg-danger-soft text-rose-200' : 'bg-go text-go-ink'}
                >
                  {isBuilding ? 'Building 3D World…' : 'Load Real-World 3D Environment'}
                </GlassButton>
              </div>
            </div>
          )}

          {/* Inline error bar when in globe mode (e.g. cached scene load failure) */}
          {inlineError && viewMode === 'globe' && !buildError && (
            <div
              role="status"
              className="flex items-center justify-between gap-2 border-t border-rose-500/30 bg-rose-950/60 px-3 py-1.5 text-[11px] text-rose-200"
            >
              <span className="truncate">{inlineError}</span>
              <button
                type="button"
                onClick={() => setInlineError(null)}
                className="cursor-pointer rounded px-1.5 text-rose-300 hover:text-white"
              >
                ✕
              </button>
            </div>
          )}

          {/* Attribution Footer */}
          <div className="flex shrink-0 items-center justify-between border-t border-white/8 bg-canvas px-3 py-1 text-[10px] text-neutral-500">
            <span>© OpenStreetMap contributors (ODbL) · Imagery © Esri · Terrain: AWS Terrain Tiles</span>
            <span className="font-mono">Max area: {maxAreaKm2} km²</span>
          </div>

          {/* Live SSE Build Progress / Error Overlay */}
          {(isBuilding || buildError) && (
            <div className="absolute inset-0 z-40 flex items-center justify-center bg-black/82 p-6 backdrop-blur-md">
              <div className="w-full max-w-md rounded-xl border border-white/12 bg-panel p-5">
                {buildError ? (
                  <>
                    <div className="flex items-center gap-2 text-rose-400">
                      <span className="h-2.5 w-2.5 rounded-full bg-rose-500" />
                      <h3 className="text-[14px] font-semibold">Real-World Build Failed</h3>
                    </div>
                    <p className="mt-2 rounded-lg border border-rose-500/25 bg-rose-500/10 p-3 font-mono text-[11px] leading-relaxed text-rose-200">
                      {buildError}
                    </p>
                    <p className="mt-2 text-[11px] text-neutral-400">
                      Real-world mode never substitutes fake terrain. Check network/Overpass availability or try a smaller bounding box.
                    </p>
                    <div className="mt-4 flex items-center justify-end gap-2">
                      <GlassButton
                        size="sm"
                        material="tinted"
                        className="bg-raised text-white"
                        onClick={() => {
                          setInlineError(null)
                          cancelRealWorldBuildJob()
                        }}
                      >
                        Dismiss
                      </GlassButton>
                      <GlassButton
                        size="sm"
                        material="tinted"
                        className="bg-ink text-black"
                        onClick={handleStartBuild}
                      >
                        Retry Build
                      </GlassButton>
                    </div>
                  </>
                ) : (
                  <>
                    <div className="flex items-center justify-between">
                      <div className="flex items-center gap-2">
                        <span className="h-2 w-2 rounded-full bg-cyan-400" />
                        <h3 className="text-[14px] font-semibold text-white">
                          Building {placeName}
                        </h3>
                      </div>
                      <span className="font-mono text-[12px] font-semibold text-cyan-300">
                        {Math.round((realWorldBuildJob?.progress ?? 0) * 100)}%
                      </span>
                    </div>

                    <div className="mt-3 h-2 w-full overflow-hidden rounded-full bg-white/10">
                      <div
                        className="h-full rounded-full bg-gradient-to-r from-cyan-400 to-emerald-400 transition-all duration-300"
                        style={{
                          width: `${Math.max(4, Math.min(100, (realWorldBuildJob?.progress ?? 0) * 100))}%`,
                        }}
                      />
                    </div>

                    <p className="mt-2.5 text-[11px] text-neutral-300">
                      {realWorldBuildJob?.message || 'Preparing pipeline…'}
                    </p>

                    <div className="mt-3 grid grid-cols-2 gap-1.5">
                      {BUILD_STAGES.map((st, idx) => {
                        const done = activeStageIdx > idx
                        const current = activeStageIdx === idx
                        return (
                          <div
                            key={st.id}
                            className={`flex items-center gap-2 rounded-lg border px-2.5 py-1 text-[11px] ${
                              current
                                ? 'border-cyan-400/50 bg-cyan-500/15 text-cyan-200'
                                : done
                                  ? 'border-emerald-500/35 bg-emerald-500/10 text-emerald-300'
                                  : 'border-white/10 bg-white/[0.02] text-neutral-500'
                            }`}
                          >
                            <span
                              className={`h-1.5 w-1.5 rounded-full ${
                                current
                                  ? 'bg-cyan-400'
                                  : done
                                    ? 'bg-emerald-400'
                                    : 'bg-neutral-600'
                              }`}
                            />
                            <span>{st.label}</span>
                          </div>
                        )
                      })}
                    </div>

                    <div className="mt-4 flex justify-end">
                      <GlassButton
                        size="sm"
                        material="tinted"
                        className="bg-raised text-white"
                        onClick={cancelRealWorldBuildJob}
                      >
                        Cancel
                      </GlassButton>
                    </div>
                  </>
                )}
              </div>
            </div>
          )}
        </div>
      </div>
    </div>
  )
}
