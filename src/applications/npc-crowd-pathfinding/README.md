# applications/npc-crowd-pathfinding — A16 crowd navigation solver

A16 crowd pathfinding for NPCs on a known static map. The module separates
**global navigation** (a static PSLG navmesh, portal graph, clearance-aware
A*/ALT, funnel string-pulling, reverse-Dijkstra flow fields) from **local
avoidance** (ORCA/RVO velocity half-planes for discs against people and walls),
and adds selective replanning, door/portal state changes, spatial and
spatiotemporal indexes, and a small space-time reservation planner for strict
no-collision groups.

It composes Part 3 `CSR`/connectivity/bridge analysis, Part 6
`IndexedBinaryHeap` and `CalendarQueue`, Part 8 `HashSet`, Part 15
`SpatialHash`, Part 16 `PlanarGraph`, Part 18 `PRQuadtree`, Part 20 `RTree`,
Part 29 `DynamicConnectivity`, and Part 33 `TPRTree`.

```js
import {
  CrowdPathfindingSolver,
  Navmesh,
  NavmeshRouter,
  CrowdSimulation,
} from 'ds-app/applications/npc-crowd-pathfinding';

const solver = new CrowdPathfindingSolver(
  {
    vertices: [[0, 0], [20, 0], [20, 20], [0, 20]],
    segments: [[0, 1], [1, 2], [2, 3], [3, 0]],
  },
  {
    dt: 0.1,
    flowFieldThreshold: 4,
    replanBudget: 16,
  },
);

solver.route([1, 1], [19, 19]);
solver.flowField([19, 19]);

const agent = solver.addAgent({
  position: [1, 1],
  goal: [19, 19],
  radius: 0.4,
  maxSpeed: 3,
});

for (let tick = 0; tick < 200; tick++) {
  solver.step();
}
solver.agent(agent)?.position; // advanced position
solver.validate();              // true
```

## Public surface

### Navmesh

`Navmesh.fromTriangles(triangles, options?)` builds a cell complex from a
triangle soup; `Navmesh.fromPSLG({ vertices?, segments }, options?)` triangulates
a planar straight-line graph with Part 16's `PlanarGraph` (and marks faces
walkable through `walkable: (face) => boolean` and `faceAttributes`). Each
walkable cell stores its vertices, centroid, area, terrain cost, clearance
(inscribed disc radius), and incident portals. Portals carry the shared edge
endpoints, width, open/forward/backward flags, and an extra cost multiplier.

- `locate(point)` / `locateCell(point)` — `RTree`-accelerated point location.
- `portal(id)`, `cell(id)`, `portalFits(id, radius)`, `cellFits(id, radius)`.
- `setPortalState(id, patch)`, `setPortalOpen(id, open)`, `blockPortal(id)`,
  `unblockPortal(id)` — increment `stateVersion` on change.
- `wallSegments()` — mesh boundary plus closed portals, used by local avoidance.
- `portalGraph` (`CSR`) and `undirectedPortalGraph` (`CSR`).
- `validate()`.

### Router

`NavmeshRouter` searches the portal graph using an `IndexedBinaryHeap` with
decrease-key and visitation stamps. Every edge is weighted by cell-centre
distance × averaged terrain cost × portal cost, and radius filtering requires
the agent's disc to fit each cell and portal (`width >= 2 * radius`).

- `route(start, goal, { radius?, algorithm?, maxExpansions?, startCell?, goalCell? })`
  returns `{ found, path, corridor, portals, cost, length, stats, reason }`.
  The corridor is the exact discretized route; `path` is the funnel-shortened
  polyline through the portals. Algorithms: `dijkstra`, `astar`, `alt`, `auto`.
- `buildLandmarks(count)` — ALT lower-bound tables from geometric Dijkstra
  distances (admissible under later portal closures and non-negative cost
  increases).
- `flowField(destination, { radius? })` — cached reverse-Dijkstra field keyed
  by destination cells, radius, navmesh state version, and policy version.
  `FlowField.sample(point)` / `directionAt(point)` / `waypointAt(point)` steer in
  O(log n) with point location. `invalidateFlowFields()` drops the cache.
- `reachable(fromCell, toCell, { radius? })` — uses Part 29
  `DynamicConnectivity` for fully bidirectional open portals and falls back to
  directed BFS when one-way portals are open or clearance is required.
- `analyze()` — connected components, bridge portals, and articulation cells
  from Part 3.
- `validate()`.

### Local avoidance

`orca.ts` exports `solveOrca`, `solveVelocityLP`, `orcaAgentHalfPlane`,
`orcaWallHalfPlane`, `buildOrcaHalfPlanes`, and `estimateTimeToCollision`.
Agent–agent constraints use the truncated velocity obstacle over `timeHorizon`
and split responsibility reciprocally (default 0.5 each; non-reciprocating
neighbors receive the full share). Wall constraints project the segment gap over
`timeHorizonObstacles` (or one simulation step when already penetrating). The
2D linear program minimizes `|v - preferred|²` inside the half-planes and speed
disc by enumerating boundary candidates, with a bounded projected fallback for
infeasible crowds. `maxAcceleration` is applied after the solve.

### Crowd simulation

`new CrowdSimulation(navmesh, router?, options?)` runs a fixed tick:

1. Advance the `CalendarQueue` replan requests and process up to
   `replanBudget` searches (round-robin queue order, stale requests skipped).
2. Rebuild or incrementally sync the neighbor broad phase: `SpatialHash`,
   `PRQuadtree`, or `TPRTree` (selected by `spatial.kind`).
3. Compute preferred velocities from the funnel path, flow field, or direct
   goal, including right-hand bias and temporary lateral yield.
4. Gather neighbors and nearby walls (Part 20 `RTree`), solve ORCA
   simultaneously, and integrate positions.
5. Resolve residual disc/wall overlaps, then update arrival, stuck detection,
   corridor-deviation checks, and replan requests.

Agents sharing a goal cell trigger a lazy flow field once the group reaches
`flowFieldThreshold`. Blocking a portal clears only routes that used it (or
stale flow fields) and schedules their replan. `addObstacle` / `removeObstacle`
inject temporary prop segments without touching the navmesh. `trace(ticks)`
records per-tick positions for deterministic replay checks.

Key metrics in `CrowdStepStats`: cumulative `replans`, `flowFieldUses`,
`flowFieldBuilds`, `stuckEvents`, `yieldEvents`, and per-tick
`neighborsExamined`, `maxNeighborsPerAgent`, `overlapPairs`, `maxOverlap`,
`maxWallPenetration`, `arrivedAgents`, and `activeAgents`.

### Strict collision-free planning

`SpaceTimePlanner` (also `solver.planSpaceTime`) expands `(cell, time)` states
with an `IndexedBinaryHeap` and stores occupied pairs in a Part 8 `HashSet`.
Waiting in place and moving through open portals are transitions; clearance and
portal state are enforced. `reservePlan(plan)` / `reservePath(cells, startTime)`
and `releasePath` maintain reservations for small priority-ordered groups.

### High-level solver

`CrowdPathfindingSolver` accepts a `Navmesh`, `{ triangles }`, or PSLG input and
wires together `navmesh`, `router`, `simulation`, and `spaceTime`. Aliases
`CrowdSolver` and `NpcCrowdPathfindingSolver` are exported.

## Invariants and validation

1. Every portal is a shared edge of both adjacent cells and every cell lists its
   incident portals exactly once.
2. Every walkable point locates to one walkable cell; cell centres locate inside
   the mesh.
3. Route corridor/portal lengths differ by one; every route portal is open,
   direction-compatible, and at least `2 * radius` wide; every route cell fits
   the radius.
4. Flow fields match single-goal reverse Dijkstra values and never link an
   unreachable cell.
5. The spatial broad phase returns a superset of agents within the exact
   interaction range; the wall index matches its segments.
6. A fixed seed and fixed tick produce an identical snapshot trace.
7. Blocked portals never appear in a live agent route.

`validate()` is implemented on `Navmesh`, `NavmeshRouter`, `FlowField`,
`CrowdNeighborIndex`, `WallSpatialIndex`, `SpaceTimePlanner`,
`CrowdSimulation`, and `CrowdPathfindingSolver`.

## Complexity

`V` cells, `E` portals, `A` agents, `K` neighbor candidates, `W` nearby walls,
`H` flow-field cache size, `L` landmarks.

| Operation | Complexity |
|-----------|------------|
| `Navmesh.fromTriangles` | O(V log V) build, O(V) space |
| `Navmesh.fromPSLG` | O(n²) simple faces, O(n³) with holes (Part 16) |
| `Navmesh.locate` | O(log V + k) typical via R-tree |
| `Navmesh` portal state toggle | O(1), increments `stateVersion` |
| `route` A*/ALT/Dijkstra | O((V + E) log V), fewer expansions with ALT/funnel |
| `buildLandmarks(k)` | O(k (V + E) log V) |
| `flowField` (cache miss) | O((V + E) log V); cache hit O(1) |
| `FlowField.sample` | O(log V) point location |
| `reachable` (bidirectional) | O(log V) amortized plus O(E) sync per version change |
| `CrowdSimulation.step` | O(A log A + A·K log K + A·W + contact pass) |
| `CrowdNeighborIndex.sync/query` | O(A) hash/quadtree; O(A log A) TPR sync |
| `solveOrca` | O(K log K + W log W + (K+W)³) with small capped constraint lists |
| `SpaceTimePlanner.plan` | O((T·V + T·E) log(T·V)) time, O(T·V) space |

## Testing and benchmarks

`tests/unit/npc-crowd-pathfinding.test.ts` covers triangulated and PSLG maps,
portal/clearance/one-way routing, A* vs Dijkstra and ALT parity, funnel
string-pulling, flow-field parity and invalidation, dynamic connectivity
reachability, ORCA LP/sideways/wall behavior, all three neighbor indexes
including TPR prediction, wall/prop indexing, deterministic crowd ticks, shared
goal flow fields, portal blocking, obstacle injection, space-time reservations,
and solver validation.

`npm run benchmark:npc-crowd-pathfinding` measures navmesh build, path queries,
flow fields, and a deterministic crossing crowd.
