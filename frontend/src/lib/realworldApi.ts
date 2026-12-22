import type {
  GeoCapabilities,
  GeoReverseResult,
  GeoSearchResult,
  RealWorldBuildAccepted,
  RealWorldBuildRequest,
  RealWorldJobStatus,
  RealWorldScene,
  RealWorldSceneSummary,
} from '@/types/realworld'
import {
  FIXTURE_SCENE_ID,
  generateFixtureTerrainF32,
  getFixtureRealWorldScene,
  getFixtureSceneSummary,
} from '@/realworld/fixtures/demoScene'
import { apiUrl } from '@/lib/runtimeConfig'
import { parseRawCoordinates } from '@/realworld/geo'

export function isFixtureModeEnabled(): boolean {
  if (typeof window === 'undefined') return false
  const params = new URLSearchParams(window.location.search)
  return params.get('rwfixture') === '1'
}

async function rwJson<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(apiUrl(url), {
    ...init,
    headers: {
      ...(init?.body ? { 'Content-Type': 'application/json' } : {}),
      ...(init?.headers ?? {}),
    },
  })
  if (!res.ok) {
    let msg = `${res.status} ${res.statusText}`
    try {
      const data = await res.json()
      msg = data.detail || data.error || data.message || msg
    } catch {
      const text = await res.text().catch(() => '')
      if (text) msg = text.slice(0, 240)
    }
    throw new Error(msg)
  }
  return (await res.json()) as T
}

const DEFAULT_CAPABILITIES: GeoCapabilities = {
  google_photorealistic_3d: false,
  imagery: ['esri_world_imagery'],
  terrain: 'aws_terrarium',
  vector: 'openstreetmap_overpass',
  geocoder: 'nominatim',
  max_area_km2: 25,
}

export const realworldApi = {
  async getCapabilities(): Promise<GeoCapabilities> {
    if (isFixtureModeEnabled()) {
      return { ...DEFAULT_CAPABILITIES }
    }
    try {
      return await rwJson<GeoCapabilities>('/api/geo/capabilities')
    } catch {
      return { ...DEFAULT_CAPABILITIES }
    }
  },

  async searchGeo(q: string, limit = 8, signal?: AbortSignal): Promise<GeoSearchResult[]> {
    const trimmed = q.trim()
    if (!trimmed) return []

    // Client-side raw coordinate shortcut (also supported by backend)
    const raw = parseRawCoordinates(trimmed)
    if (raw) {
      return [
        {
          display_name: `${raw.lat.toFixed(5)}, ${raw.lon.toFixed(5)} (Coordinates)`,
          lat: raw.lat,
          lon: raw.lon,
          type: 'coordinates',
          class: 'place',
          importance: 1,
          place_id: `coord_${raw.lat}_${raw.lon}`,
        },
      ]
    }

    if (isFixtureModeEnabled()) {
      return [
        {
          display_name: `${trimmed} (Fixture Demo — Shibuya Bay)`,
          lat: 35.6595,
          lon: 139.7004,
          type: 'city',
          class: 'place',
          importance: 0.9,
          bbox: [35.6566, 139.6968, 35.6624, 139.704],
          place_id: 'fixture_search_1',
        },
      ]
    }

    const res = await rwJson<GeoSearchResult[]>(
      `/api/geo/search?q=${encodeURIComponent(trimmed)}&limit=${limit}`,
      { signal },
    )
    return Array.isArray(res) ? res : []
  },

  async reverseGeo(lat: number, lon: number, signal?: AbortSignal): Promise<GeoReverseResult> {
    if (isFixtureModeEnabled()) {
      return {
        display_name: `Fixture Location (${lat.toFixed(4)}, ${lon.toFixed(4)})`,
        address: { city: 'Shibuya Bay' },
      }
    }
    return rwJson<GeoReverseResult>(
      `/api/geo/reverse?lat=${encodeURIComponent(String(lat))}&lon=${encodeURIComponent(String(lon))}`,
      { signal },
    )
  },

  async startBuild(req: RealWorldBuildRequest): Promise<RealWorldBuildAccepted> {
    if (isFixtureModeEnabled()) {
      return { job_id: `fixture_job_${Date.now()}` }
    }
    return rwJson<RealWorldBuildAccepted>('/api/environments/realworld/build', {
      method: 'POST',
      body: JSON.stringify(req),
    })
  },

  async getJobStatus(jobId: string): Promise<RealWorldJobStatus> {
    if (isFixtureModeEnabled() || jobId.startsWith('fixture_job_')) {
      return {
        status: 'done',
        stage: 'finalize',
        progress: 1,
        message: 'Fixture scene ready',
        error: null,
        scene_id: FIXTURE_SCENE_ID,
      }
    }
    return rwJson<RealWorldJobStatus>(
      `/api/environments/realworld/jobs/${encodeURIComponent(jobId)}`,
    )
  },

  /**
   * Subscribe to job progress via SSE `/jobs/{id}/events` with automatic fallback to polling.
   * Returns an unsubscribe cleanup function.
   */
  subscribeJobEvents(
    jobId: string,
    onUpdate: (status: RealWorldJobStatus) => void,
    onFatalError: (err: Error) => void,
  ): () => void {
    let closed = false

    // Fixture mode simulated staged build
    if (isFixtureModeEnabled() || jobId.startsWith('fixture_job_')) {
      const stages: [RealWorldJobStatus['stage'], string, number][] = [
        ['terrain', 'Loading fixture heightfield (129×129)...', 0.14],
        ['imagery', 'Synthesizing ortho satellite imagery...', 0.28],
        ['buildings', 'Extruding 16 footprints & roof profiles...', 0.48],
        ['roads', 'Draping road network & river bridge...', 0.64],
        ['water', 'Preparing river & pond Fresnel shaders...', 0.76],
        ['vegetation', 'Scattering conifer, deciduous & palm trees...', 0.86],
        ['collision', 'Indexing collision prisms & heightfield...', 0.94],
        ['finalize', 'Scene ready', 1.0],
      ]
      let idx = 0
      const timer = window.setInterval(() => {
        if (closed) return
        const [stage, message, progress] = stages[idx]
        const isLast = idx === stages.length - 1
        onUpdate({
          status: isLast ? 'done' : 'running',
          stage,
          progress,
          message,
          error: null,
          scene_id: isLast ? FIXTURE_SCENE_ID : null,
        })
        idx++
        if (isLast) window.clearInterval(timer)
      }, 180)
      return () => {
        closed = true
        window.clearInterval(timer)
      }
    }

    let es: EventSource | null = null
    let pollTimer: number | null = null

    const startPolling = () => {
      if (closed || pollTimer !== null) return
      const poll = async () => {
        if (closed) return
        try {
          const st = await realworldApi.getJobStatus(jobId)
          if (closed) return
          onUpdate(st)
          if (st.status === 'done' || st.status === 'error') {
            if (pollTimer !== null) window.clearInterval(pollTimer)
            pollTimer = null
          }
        } catch (err) {
          if (closed) return
          if (pollTimer !== null) window.clearInterval(pollTimer)
          pollTimer = null
          onFatalError(err instanceof Error ? err : new Error(String(err)))
        }
      }
      poll()
      pollTimer = window.setInterval(poll, 1200)
    }

    try {
      es = new EventSource(apiUrl(`/api/environments/realworld/jobs/${encodeURIComponent(jobId)}/events`))
      es.onmessage = (evt) => {
        if (closed) return
        try {
          const parsed = JSON.parse(evt.data) as RealWorldJobStatus
          onUpdate(parsed)
          if (parsed.status === 'done' || parsed.status === 'error') {
            es?.close()
          }
        } catch {
          // ignore malformed keepalives
        }
      }
      es.onerror = () => {
        es?.close()
        es = null
        if (!closed) startPolling()
      }
    } catch {
      startPolling()
    }

    return () => {
      closed = true
      es?.close()
      if (pollTimer !== null) window.clearInterval(pollTimer)
    }
  },

  async getScene(sceneId: string): Promise<RealWorldScene> {
    if (sceneId === FIXTURE_SCENE_ID || isFixtureModeEnabled()) {
      return getFixtureRealWorldScene()
    }
    return rwJson<RealWorldScene>(`/api/environments/realworld/${encodeURIComponent(sceneId)}`)
  },

  async fetchTerrainF32(heightsUrl: string): Promise<Float32Array> {
    if (heightsUrl.startsWith('__fixture__')) {
      return generateFixtureTerrainF32()
    }
    const res = await fetch(apiUrl(heightsUrl))
    if (!res.ok) {
      throw new Error(`Failed to fetch terrain.f32 (${res.status})`)
    }
    const buf = await res.arrayBuffer()
    return new Float32Array(buf)
  },

  async listScenes(): Promise<RealWorldSceneSummary[]> {
    if (isFixtureModeEnabled()) {
      return [getFixtureSceneSummary()]
    }
    try {
      const res = await rwJson<RealWorldSceneSummary[] | { scenes: RealWorldSceneSummary[] }>(
        '/api/environments/realworld/scenes',
      )
      return Array.isArray(res) ? res : res.scenes ?? []
    } catch {
      return []
    }
  },
}
