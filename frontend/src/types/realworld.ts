import type { BuildingSpec } from './dronelab'

export type RealWorldRenderMode = 'reconstructed' | 'photorealistic'
export type RealWorldQuality = 'low' | 'medium' | 'high' | 'ultra'

export interface GeoCapabilities {
  google_photorealistic_3d: boolean
  imagery: string[]
  terrain: string
  vector: string
  geocoder: string
  max_area_km2: number
  bathymetry?: string
  bathymetry_sources?: string[]
  ocean_imagery?: string
}

export interface GeoSearchResult {
  display_name: string
  lat: number
  lon: number
  type: string
  class: string
  importance: number
  bbox?: [number, number, number, number] // [south, west, north, east]
  place_id: string | number
}

export interface GeoReverseResult {
  display_name: string
  address?: Record<string, string>
}

export interface RealWorldBBox {
  south: number
  west: number
  north: number
  east: number
}

export interface RealWorldOrigin {
  lat: number
  lon: number
  alt_m: number
}

export interface RealWorldBuildRequest {
  south: number
  west: number
  north: number
  east: number
  name: string
  prefer_marine?: boolean
  season?: 'spring' | 'summer' | 'autumn' | 'winter'
  terrain_cell_m?: number
  imagery_zoom?: number
  features?: {
    buildings?: boolean
    roads?: boolean
    water?: boolean
    vegetation?: boolean
    landcover?: boolean
    furniture?: boolean
  }
}

export interface RealWorldBuildAccepted {
  job_id: string
}

export type RealWorldJobStage =
  | 'terrain'
  | 'imagery'
  | 'buildings'
  | 'roads'
  | 'water'
  | 'vegetation'
  | 'collision'
  | 'finalize'

export interface RealWorldJobStatus {
  status: 'queued' | 'running' | 'done' | 'error'
  stage: RealWorldJobStage | string
  progress: number // 0..1
  message: string
  error: string | null
  scene_id: string | null
}

export interface RealWorldSceneSummary {
  id: string
  name: string
  bbox: RealWorldBBox
  created_at: string
  stats?: RealWorldStats
}

export type RoofShape =
  | 'flat'
  | 'gabled'
  | 'hipped'
  | 'pyramidal'
  | 'skillion'
  | 'dome'
  | 'gambrel'
  | 'mansard'
  | 'round'
  | string

export interface RealWorldRoof {
  shape: RoofShape
  height: number
  angle?: number | null
  direction?: number | null
  colour?: string | null
  material?: string | null
}

export interface RealWorldBuildingPart {
  name?: string | null
  kind: string
  footprint: [number, number][]
  holes?: [number, number][][]
  base_z: number
  min_height?: number
  height: number
  levels?: number
  roof?: RealWorldRoof | null
  colour?: string | null
  material?: string | null
}

export interface RealWorldBuilding extends RealWorldBuildingPart {
  id: string
  osm?: string
  parts?: RealWorldBuildingPart[]
}

export type RoadClass =
  | 'motorway'
  | 'trunk'
  | 'primary'
  | 'secondary'
  | 'tertiary'
  | 'residential'
  | 'service'
  | 'pedestrian'
  | 'footway'
  | 'cycleway'
  | 'path'
  | 'track'
  | 'rail'
  | 'tram'
  | string

export interface RealWorldRoad {
  id: string
  class: RoadClass
  name?: string | null
  width_m: number
  lanes?: number
  oneway?: boolean
  surface?: string
  bridge?: boolean
  tunnel?: boolean
  layer?: number
  walkable?: boolean
  drivable?: boolean
  deck_thickness_m?: number
  points: [number, number, number][]
  speed_kph?: number
}

export interface RealWorldWater {
  id: string
  kind: 'sea' | 'lake' | 'river' | 'canal' | 'pond' | 'stream' | string
  rings: [number, number][][]
  holes?: [number, number][][]
  level_z: number
  line?: [number, number, number][] | null
  width_m?: number | null
}

export interface RealWorldLandcover {
  id: string
  kind: string
  rings: [number, number][][]
  holes?: [number, number][][]
}

export interface RealWorldTree {
  x: number
  y: number
  z: number
  height: number
  crown_r: number
  species: 'deciduous' | 'conifer' | 'palm' | 'unknown' | string
  source?: string
}

export interface RealWorldFurniture {
  kind:
    | 'street_lamp'
    | 'traffic_signal'
    | 'bench'
    | 'power_pole'
    | 'tower'
    | 'wind_turbine'
    | string
  x: number
  y: number
  z: number
  height: number
}

export interface RealWorldTerrainMeta {
  cols: number
  rows: number
  cell_m: [number, number]
  min_z: number
  max_z: number
  sample_grid?: 'linear_latitude'
  heights_url: string
  source: string
}

export interface RealWorldImageryMeta {
  url: string
  width: number
  height: number
  zoom: number
  source: string
}

export interface RealWorldStats {
  buildings: number
  roads_km: number
  trees: number
  build_seconds: number
}

export interface RealWorldBathymetry {
  has_marine: boolean
  sea_level_z: number
  min_depth_m: number
  max_depth_m: number
  mean_depth_m: number
  ocean_fraction: number
  domain: 'marine' | 'coastal' | 'land' | string
  source: string
  regional_cell_m?: [number, number]
  regional_coverage?: number
  regional_source_label?: string
  vertical_datum?: string | null
  regional_status?: "used" | "no_coverage" | "unavailable"
  seabed_slope_max_deg: number
  water_temp_c: number
  salinity_psu: number
  current_mps: [number, number, number]
}

export interface RealWorldUrbanProfile {
  building_count: number
  max_building_height_m: number
  density_per_km2: number
  has_bridges: boolean
  bridge_count: number
  drivable_road_km: number
  walkable_path_km: number
  complexity_tier: 'sparse' | 'suburban' | 'dense_urban' | 'megacity' | string
}

export interface RealWorldScene {
  version: number
  id: string
  name: string
  created_at: string
  bbox: RealWorldBBox
  origin: RealWorldOrigin
  size_m: [number, number]
  terrain: RealWorldTerrainMeta
  imagery: RealWorldImageryMeta
  buildings: RealWorldBuilding[]
  roads: RealWorldRoad[]
  water: RealWorldWater[]
  landcover: RealWorldLandcover[]
  trees: RealWorldTree[]
  furniture: RealWorldFurniture[]
  attribution: string[]
  stats: RealWorldStats
  source_status?: Record<string, string>
  bathymetry?: RealWorldBathymetry | null
  marine_obstacles?: BuildingSpec[]
  urban_profile?: RealWorldUrbanProfile | null
}

export interface FeaturedPlace {
  id: string
  name: string
  region: 'Asia' | 'Europe' | 'Americas' | 'Middle East' | 'Oceania' | 'Africa' | 'Marine'
  country: string
  lat: number
  lon: number
  defaultSpanM?: number
  tag: string
  tags?: string[]
}
