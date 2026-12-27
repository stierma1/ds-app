# applications/route-planning — route-planning solver

A14 route planning: fastest paths on a directed, travel-time-weighted road network. The module
composes the Part 3 `CSR` graph, Part 6 `IndexedBinaryHeap` with decrease-key, a Part 20 `RTree`
over edge bounding boxes, Part 36-style ALT landmark tables, and contraction hierarchies with
shortcut unpacking. It supports fractional query endpoints on edges, junction turn restrictions
and penalties, and an isochrone helper.

```js
import { Router } from 'ds-app/applications/route-planning';

const router = new Router({
  nodes: [
    { id: 'a', point: [13.405, 52.52] },
    { id: 'b', point: [13.415, 52.52] },
    { id: 'c', point: [13.415, 52.53] },
  ],
  edges: [
    { id: 'ab', from: 'a', to: 'b', travelTime: 60 },
    { id: 'bc', from: 'b', to: 'c', travelTime: 70 },
  ],
  preprocess: 'contraction-hierarchies',
});
router.buildLandmarks({ landmarks: 8 });

const route = router.route([13.408, 52.52], [13.415, 52.528]);
route.travelTime;                 // seconds
route.geometry;                   // coordinates along the route
route.steps;                      // edge steps with fractions and turn penalties
router.isochrone([13.405, 52.52], 900); // reachable sub-network within 15 minutes
router.validate();                // true
```

## Input and options

A network is a collection of nodes and directed edges:

- `RoadNodeInput` is `{ id, point }` with `point = [longitude, latitude]` (or `lon`/`lat`, or
  `x`/`y`). Node ids are non-empty strings or finite numbers and must be unique.
- `RoadEdgeInput` is `{ id?, from, to, travelTime }` (or `time`/`weight`), with non-negative finite
  travel time in seconds. `id` is optional and generated uniquely when omitted. Parallel edges
  between the same endpoints are allowed; the Part 3 CSR view keeps the fastest edge per pair and
  the search graph keeps all of them. `directed` defaults to `true`; setting `directed: false`
  adds a reverse edge for every input edge.
- `TurnRestrictionInput` is `{ via, fromEdge, toEdge, forbidden?, penalty? }`. `fromEdge` must end
  at `via` and `toEdge` must start at `via`. A restriction with neither `forbidden` nor `penalty`
  defaults to `forbidden: true`. Multiple restrictions on the same turn combine by OR on
  `forbidden` and addition on `penalty`.

`Router` accepts either `new Router({ nodes, edges, ... })` or
`new Router(nodes, edges, options)`. Options:

- `preprocess?: 'none' | 'landmarks' | 'alt' | 'contraction-hierarchies' | 'ch'` — default
  `'none'`.
- `landmarks?: number` — ALT landmark count for preprocessing, default `8`.
- `maxSpeed?: number` — optional upper bound in metres/second for the great-circle A* heuristic.
  By default the router derives a conservative maximum speed from `edgeLength / travelTime`
  (and disables the heuristic when a positive-length zero-time edge would make it unbounded).
- `spatialMaxEntries?: number` — R-tree node capacity for snapping, default `8`.
- `turnRestrictions?: Iterable<TurnRestrictionInput>`.

`RouteEndpoint` is a node id, a `[longitude, latitude]` coordinate, `{ node }`, or `{ point }`.

## Query contract

### Snapping

`router.snap(point, { maxDistance? })` returns the nearest edge segment as

```ts
interface SnapResult {
  edgeId: EdgeId;
  edgeIndex: number;
  from: NodeId;
  to: NodeId;
  fraction: number;   // 0..1 from from -> to
  point: [number, number]; // projected coordinate
  distance: number;   // metres from the query point
  travelTime: number; // full edge travel time
}
```

The Part 20 `RTree` narrows candidates by bounding box; exact segment distance uses a local
equirectangular projection and great-circle distance. `maxDistance` returns `undefined` when
exceeded, and an empty network returns `undefined`.

### Routing

`router.route(start, end, { algorithm?, maxSnapDistance?, maxSpeed? })` returns a `RouteResult`:

```ts
interface RouteResult {
  found: boolean;
  travelTime: number;      // seconds; Infinity when not found
  distance: number;        // metres along geometry
  geometry: [number, number][];
  path: NodeId[];          // edge tail of first step through head of last step
  steps: RouteStep[];
  snappedStart: SnapResult | null; // null for node-id endpoints
  snappedEnd: SnapResult | null;
  algorithm: 'dijkstra' | 'a-star' | 'bidirectional' | 'alt' | 'contraction-hierarchy';
  stats: RouteStats;
}
```

Algorithms (`RouteAlgorithm`, with aliases `astar` → `a-star`, `ch` → `contraction-hierarchy`,
`auto` → CH if built, otherwise ALT if built, otherwise Dijkstra):

- **`dijkstra`** — multi-source/multi-target Dijkstra over an `IndexedBinaryHeap` with decrease-key.
- **`a-star`** — Dijkstra ordered by `g + h` with a great-circle lower bound divided by the
  maximum speed bound (target-seed aware, so it stays admissible with partial endpoints).
- **`bidirectional`** — alternating forward and reverse searches with meeting updates and a
  safe settled-frontier termination bound.
- **`alt`** — A* with ALT landmark lower bounds; builds landmarks lazily when absent.
- **`contraction-hierarchy`** — bidirectional upward query on a preprocessed hierarchy; builds
  the hierarchy lazily when absent. Shortcuts are unpacked into original edge steps.

Partial endpoints: when a coordinate snaps to the interior (fraction `f`) of edge `u -> v`,
routing starts/ends at that fractional position. A forward source candidate reaches `v` with
travel time `(1 - f) * travelTime`; a reverse edge `v -> u`, if present, reaches `u` with
`f * reverseTravelTime`. Target candidates are symmetric. A direct partial traversal of the same
edge is evaluated without entering the graph. A one-way edge whose target lies behind the source
requires a loop back through the network and is handled by all algorithms (the hierarchy delegates
that corner case to the exact bidirectional search).

Turn restrictions and penalties compile to an edge-expanded line graph: vertices are directed
edges, arcs are allowed turns through a junction, and arc weight is
`turnPenalty + travelTime(nextEdge)`. Every algorithm above runs unchanged on the expanded graph;
`router.hasTurnRestrictions` reports whether it is active and `router.network.searchView.mode` is
`'edge'` rather than `'node'`. `RouteStep.turnPenalty` records the penalty paid to enter a step.

### Isochrone

`router.isochrone(originPoint, budgetSeconds, options?)` runs a bounded Dijkstra from the snapped
origin and returns:

- `nodes`: reachable node ids ordered by travel time then id;
- `edges`: reachable edge ids in discovery order;
- `frontier`: reachable nodes with no outgoing edge that stays within budget;
- `polygon`: convex-hull ring of the reachable coordinates plus the snapped origin;
- `travelTimes`: `Map<NodeId, number>` of shortest travel times;
- `settled`: number of settled search states.

### OSM import

`await Router.fromOSM(input, options?)` accepts OSM XML text, an OSM-like object
`{ nodes?, ways?, relations? }` (also a normalized `{ nodes, edges }` object), or in Node a
`.osm` XML file path. Ways become
directed edges between consecutive referenced nodes using `maxspeed` (km/h) or
`options.defaultSpeedKph` (default 50), with `oneway` honoured (`yes`/`-1`/`no`).
`no_*` and `only_*` turn restrictions with a `from` way, `via` node, and `to` way become
forbidden turns on the generated edges. `.osm.pbf` binaries are not parsed; convert them to OSM
XML or pass an OSM-like object.

### Container, validation and serialization

`Router` implements `Container<RoadEdge>` over the network edges (`size`, `isEmpty`, `clear`,
`toArray`, fail-fast iteration, `validate`, `serialize`). Aliases: `RoutePlanner`,
`RoutePlanningSolver`, `RouteIndex`.

`validate()` checks the CSR graph, edge/node indices and travel times, turn rule construction, the
snap index size, and any built ALT tables or contraction hierarchy (ranks, upward adjacencies,
shortcut endpoints). `serialize()` writes nodes, edges, restrictions, directedness, preprocessing
configuration, and whether landmarks/hierarchy were built; `Router.deserialize(json)` rebuilds the
network and derived structures and rejects malformed payloads.

## Preprocessing and algorithms

### ALT landmarks

Landmarks are chosen deterministically by farthest-first great-circle spread over the search
states (nodes, or edges in the expanded graph). For each landmark `L`, exact distances
`d(L, v)` (forward Dijkstra) and `d(v, L)` (reverse Dijkstra) are stored. The bound

```text
d(u, v) >= max_L { d(L, v) - d(L, u),  d(u, L) - d(v, L), 0 }
```

is admissible and consistent for A* and supports directed graphs. `AltLandmarks.lowerBound(u, v)`
exposes the bound directly.

### Contraction hierarchies

Vertices are contracted in priority order by edge difference
`requiredShortcuts - activeDegree` plus contracted-neighbor count (with vertex index tie-break).
Contraction runs witness searches from each incoming neighbor in the active graph excluding the
vertex; if no path of cost at most `w(u, v) + w(v, w)` exists, a shortcut `u -> w` is added with
the two half-arcs recorded for recursive unpacking. The final hierarchy stores upward forward and
upward reverse adjacencies; a bidirectional Dijkstra climbs both and unpacks shortcuts to original
edges. `ContractionHierarchy.validate()` verifies ranks, upward arcs, and shortcut consistency.

## Complexity

`V` search vertices, `E` search arcs, `L` landmarks, `S` settled states, `K` shortcut expansions.

| Operation | Time | Space / notes |
|-----------|------|---------------|
| Construction (`Router`) | O(V + E log E) | CSR build + R-tree bulk load |
| `snap` | O(log n + candidates) expected | Exact segment projection over R-tree candidates |
| Dijkstra | O((V + E) log V) | Indexed binary heap, decrease-key |
| A* (great circle) | O((V + E) log V) worst, fewer settled | Consistent target-aware heuristic |
| Bidirectional | O((V + E) log V) worst, about half | Forward + reverse indexed heaps |
| ALT preprocessing | O(L (V + E) log V) | O(L V) distance rows |
| ALT query | A* with `O(L)` heuristic per relaxation | Tighter bounds on road networks |
| CH preprocessing | heuristic; witness searches per contracted vertex | Shortcuts plus two half-arc records |
| CH query | O((S + K) log V) | Upward searches and recursive unpacking |
| Turn restrictions | edge-expanded graph: `|E|` states, `sum deg*(deg-1)` arcs | All algorithms run unchanged |
| `isochrone` | O(bounded Dijkstra) | Convex hull of reachable coordinates |
| `validate` | O(V + E + preprocessing rows) | Invariant checks |

## Validation and benchmarks

- `tests/unit/route-planning.test.ts` checks every algorithm against Part 3 `dijkstra` on a grid
  and on random directed graphs with penalties, forbidden turns, zero weights, node and fractional
  coordinate endpoints; verifies ALT admissibility, CH shortcut unpacking and validation, exact
  snapping against brute-force projection, isochrone reachability against Dijkstra distances,
  OSM XML import, serialization, container semantics, and malformed-input errors.
- `npm run benchmark:route-planning` builds a weighted grid (default 18×18, 30 queries; pass the
  side and query count as arguments), reports ALT and CH preprocessing time, shortcut count,
  average query latency, queries per second, average settled states, validity against Dijkstra,
  snap latency, and isochrone statistics.
