/**
 * Client-side OSM road graph builder + A* shortest-path router for real-world navigation.
 */

import type { RealWorldRoad } from '@/types/realworld'

export interface RoadGraphNode {
  id: number
  x: number
  y: number
  z: number
  edges: { to: number; dist: number; cost: number; roadId: string; roadName: string | null }[]
}

export interface RoadGraph {
  nodes: RoadGraphNode[]
}

const ROAD_SPEED_WEIGHT: Record<string, number> = {
  motorway: 0.75,
  trunk: 0.8,
  primary: 0.85,
  secondary: 0.9,
  tertiary: 0.95,
  residential: 1.0,
  service: 1.15,
  pedestrian: 1.35,
  cycleway: 1.25,
  footway: 1.4,
  path: 1.5,
  track: 1.45,
}

/**
 * Build a connected undirected/directed graph from RealWorldRoad polylines.
 * Nodes within `snapTolM` metres are merged via spatial hashing.
 */
export function buildRoadGraph(roads: RealWorldRoad[], snapTolM = 1.5): RoadGraph {
  const nodes: RoadGraphNode[] = []
  const cellMap = new Map<string, number[]>()
  const invCell = 1 / Math.max(0.25, snapTolM)

  const getOrCreateNode = (x: number, y: number, z: number): number => {
    const cx = Math.floor(x * invCell)
    const cy = Math.floor(y * invCell)
    for (let dx = -1; dx <= 1; dx++) {
      for (let dy = -1; dy <= 1; dy++) {
        const bucket = cellMap.get(`${cx + dx},${cy + dy}`)
        if (!bucket) continue
        for (const nid of bucket) {
          const n = nodes[nid]
          if (Math.hypot(n.x - x, n.y - y) <= snapTolM) {
            return nid
          }
        }
      }
    }
    const id = nodes.length
    nodes.push({ id, x, y, z, edges: [] })
    const key = `${cx},${cy}`
    const bucket = cellMap.get(key)
    if (bucket) bucket.push(id)
    else cellMap.set(key, [id])
    return id
  }

  for (const road of roads) {
    if (road.class === 'rail' || road.class === 'tram') continue
    const pts = road.points
    if (!pts || pts.length < 2) continue
    const weight = ROAD_SPEED_WEIGHT[road.class] ?? 1.1
    let prevId = getOrCreateNode(pts[0][0], pts[0][1], pts[0][2] ?? 0)
    for (let i = 1; i < pts.length; i++) {
      const curId = getOrCreateNode(pts[i][0], pts[i][1], pts[i][2] ?? 0)
      if (curId === prevId) continue
      const a = nodes[prevId]
      const b = nodes[curId]
      const dist = Math.hypot(b.x - a.x, b.y - a.y)
      if (dist < 1e-4) continue
      const cost = dist * weight
      a.edges.push({ to: curId, dist, cost, roadId: road.id, roadName: road.name ?? null })
      if (!road.oneway) {
        b.edges.push({ to: prevId, dist, cost, roadId: road.id, roadName: road.name ?? null })
      } else {
        // Drones can fly above one-way streets too, just slightly prefer legal direction
        b.edges.push({ to: prevId, dist, cost: cost * 1.15, roadId: road.id, roadName: road.name ?? null })
      }
      prevId = curId
    }
  }

  return { nodes }
}

export function findNearestRoadNode(
  graph: RoadGraph,
  x: number,
  y: number,
  maxDistM = Infinity,
): { node: RoadGraphNode; distM: number } | null {
  let best: RoadGraphNode | null = null
  let bestDist = maxDistM
  for (const n of graph.nodes) {
    const d = Math.hypot(n.x - x, n.y - y)
    if (d < bestDist) {
      bestDist = d
      best = n
    }
  }
  return best ? { node: best, distM: bestDist } : null
}

export interface RouteResult {
  points: [number, number, number][] // ENU [x, y, z]
  distanceM: number
  roadNames: string[]
  snapped: boolean
}

/**
 * A* shortest path on the road graph between two ENU (x, y) points.
 * Falls back to direct line if the graph is empty or disconnected.
 */
export function findRoadRouteAStar(
  graph: RoadGraph,
  startEnu: [number, number, number],
  goalEnu: [number, number, number],
  aglOffsetM = 12,
): RouteResult {
  const sSnap = findNearestRoadNode(graph, startEnu[0], startEnu[1], 400)
  const gSnap = findNearestRoadNode(graph, goalEnu[0], goalEnu[1], 400)
  if (!sSnap || !gSnap) {
    const d = Math.hypot(goalEnu[0] - startEnu[0], goalEnu[1] - startEnu[1])
    return {
      points: [startEnu, goalEnu],
      distanceM: d,
      roadNames: [],
      snapped: false,
    }
  }

  const startId = sSnap.node.id
  const goalId = gSnap.node.id
  const goalNode = graph.nodes[goalId]

  const gScore = new Map<number, number>([[startId, 0]])
  const fScore = new Map<number, number>([
    [startId, Math.hypot(goalNode.x - sSnap.node.x, goalNode.y - sSnap.node.y) * 0.75],
  ])
  const cameFrom = new Map<number, { prev: number; roadName: string | null }>()
  const open = new Set<number>([startId])
  const closed = new Set<number>()

  while (open.size > 0) {
    let current = -1
    let bestF = Infinity
    for (const id of open) {
      const f = fScore.get(id) ?? Infinity
      if (f < bestF) {
        bestF = f
        current = id
      }
    }
    if (current === -1) break
    if (current === goalId) {
      // Reconstruct path
      const chain: RoadGraphNode[] = []
      const names = new Set<string>()
      let cur: number | undefined = goalId
      while (cur !== undefined) {
        chain.push(graph.nodes[cur])
        const rec = cameFrom.get(cur)
        if (rec?.roadName) names.add(rec.roadName)
        cur = rec?.prev
      }
      chain.reverse()

      const points: [number, number, number][] = []
      let totalDist = 0
      for (let i = 0; i < chain.length; i++) {
        const n = chain[i]
        points.push([n.x, n.y, n.z + aglOffsetM])
        if (i > 0) {
          totalDist += Math.hypot(n.x - chain[i - 1].x, n.y - chain[i - 1].y)
        }
      }
      return {
        points,
        distanceM: totalDist,
        roadNames: Array.from(names),
        snapped: true,
      }
    }

    open.delete(current)
    closed.add(current)

    const curG = gScore.get(current) ?? Infinity
    for (const edge of graph.nodes[current].edges) {
      if (closed.has(edge.to)) continue
      const tentativeG = curG + edge.cost
      if (tentativeG < (gScore.get(edge.to) ?? Infinity)) {
        cameFrom.set(edge.to, { prev: current, roadName: edge.roadName })
        gScore.set(edge.to, tentativeG)
        const nb = graph.nodes[edge.to]
        const h = Math.hypot(goalNode.x - nb.x, goalNode.y - nb.y) * 0.75
        fScore.set(edge.to, tentativeG + h)
        open.add(edge.to)
      }
    }
  }

  // Disconnected components: direct fallback
  const d = Math.hypot(goalEnu[0] - startEnu[0], goalEnu[1] - startEnu[1])
  return {
    points: [startEnu, goalEnu],
    distanceM: d,
    roadNames: [],
    snapped: false,
  }
}

/**
 * Compute total 3D path length in metres for a waypoint sequence.
 */
export function computePathDistanceM(waypoints: [number, number, number][]): number {
  let total = 0
  for (let i = 1; i < waypoints.length; i++) {
    const a = waypoints[i - 1]
    const b = waypoints[i]
    total += Math.hypot(b[0] - a[0], b[1] - a[1], b[2] - a[2])
  }
  return total
}
