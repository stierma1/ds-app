# A14 — Route Planning

**Module:** `ds-app/applications/route-planning` · **Status:** implemented ·
**Builds on:** Part 3 (graphs, CSR), Part 6 (indexed heaps), Part 36 (landmarks), Part 20 (R-trees), Part 24 (bitsets)

## Use case

Shortest paths on road networks for navigation, logistics, and
isochrone maps: millions of nodes, queries that must return in milliseconds,
and a graph that is static for hours but then updated. Plain Dijkstra settles
a large fraction of the continent for a long query; the techniques here
reduce that to thousands of nodes.

## Problem

Given a road network (nodes at junctions, directed edges with travel-time
weights, turn restrictions) and a source and target given as coordinates,
return the fastest route. Preprocessing may take minutes and extra memory;
queries must be fast; the result must be exact.

## How it is solved

1. **Graph and snapping.** The network keeps a Part 3 `CSR` graph for
   traversal and a parallel compact arc table for hot loops. Query coordinates
   are snapped to the nearest edge with a Part 20 `RTree` over edge bounding
   boxes, refined with exact point-to-segment projection. Routes start and end
   at fractional positions on those edges; partial edges become source/target
   candidates with their fractional travel time.
2. **Dijkstra and A\***. The baseline is Dijkstra over a Part 6
   `IndexedBinaryHeap` with decrease-key, initialised with source candidates
   and terminated with a settled-frontier bound. A\* adds a target-aware
   great-circle lower bound divided by the network's maximum speed (or a
   caller-supplied bound), so it is admissible and expands fewer nodes in the
   direction of the target.
3. **Bidirectional search.** Forward search from the source and backward
   search from the target alternate; each side climbs its own graph and the
   search stops when the settled-frontier lower bound reaches the best meeting
   distance found so far. The route is reconstructed from both parent chains.
4. **ALT (landmarks).** Landmarks are chosen deterministically farthest-first;
   exact forward and reverse distances from every landmark to every search
   state are precomputed with Dijkstra (the Part 36 landmark idea). For a
   directed graph the triangle inequality gives the lower bound
   `max_L { d(L, t) - d(L, v), d(v, L) - d(t, L), 0 }`, which makes A\* expand
   an order of magnitude fewer states on road-like networks.
5. **Contraction hierarchies.** Nodes are ordered by importance (edge
   difference plus contracted-neighbor count) and contracted one at a time: a
   node is removed, witness searches find whether a shortest alternative
   exists, and shortcuts are added when no witness is equally short. The query
   is a bidirectional Dijkstra that only climbs ranks; shortcuts are unpacked
   recursively into original edges. The hierarchy is built lazily or through
   `preprocess: 'contraction-hierarchies'`.
6. **Turn restrictions and costs.** Forbidden and penalized turns are compiled
   to an edge-expanded line graph (states are directed edges, arcs are allowed
   turns with `turnPenalty + nextEdgeWeight`), so every algorithm above handles
   them unchanged. The route reports each step's turn penalty, and a one-way
   same-edge target behind the source is solved by requiring a positive loop
   through the network (the hierarchy delegates that corner case to the exact
   bidirectional search).
7. **Snapping and isochrones.** `Router.snap` returns the nearest edge and
   fraction; `Router.isochrone` runs a bounded Dijkstra from the snapped origin
   and returns reachable nodes, edges, frontier, travel times, and the convex
   hull of reachable coordinates. OSM XML extracts (or OSM-like objects) are
   converted by `Router.fromOSM`, including `maxspeed`, `oneway`, and basic
   `no_*`/`only_*` restrictions.

## Structures used

| Part | Structure | Role |
|------|-----------|------|
| 3 | `CSR` | Immutable compact network representation and validation |
| 6 | `IndexedBinaryHeap` | Priority queue with decrease-key for all searches |
| 36 | Landmark distances (ALT tables) | Admissible/consistent ALT lower bounds |
| 20 | `RTree` | Snapping coordinates to candidate edge bounding boxes |
| 24 | Bitset thinking / typed flags | Visited/settled frontiers in arrays |

## Complexity summary

| Technique | Preprocessing | Query (settled nodes on a continental graph) | Extra space |
|-----------|---------------|-----------------------------------------------|-------------|
| Dijkstra | none | O((V + E) log V); millions | none |
| A\* (great circle) | none | fewer, direction-dependent | none |
| Bidirectional | none | about half | none |
| ALT | O(L · (V + E) log V) | tens of thousands | O(L · V) distances |
| Contraction hierarchies | heuristic witness searches | hundreds | shortcuts, a fraction of E |
| Turn restrictions | edge expansion | same algorithms on the line graph | one state per directed edge |

## Example

```js
import { Router } from 'ds-app/applications/route-planning';

const router = new Router({
  nodes,   // [{ id, point: [lon, lat] }, ...]
  edges,   // [{ id?, from, to, travelTime }, ...]
  turnRestrictions: [
    { via: 'junction', fromEdge: 'in', toEdge: 'out', forbidden: true },
  ],
  preprocess: 'contraction-hierarchies',
});
router.buildLandmarks({ landmarks: 8 });

const route = router.route([13.405, 52.52], [11.576, 48.137]);
route.travelTime;      // seconds
route.geometry.length; // coordinates along the route
route.steps;           // fractional edge steps and turn penalties
router.isochrone([13.405, 52.52], 900); // reachable sub-network within 15 minutes

// OSM XML text or an OSM-like object:
const fromXml = await Router.fromOSM(osmXml);
```

`Router.fromOSM` accepts OSM XML text, an OSM-like object, or in Node a `.osm`
XML file path; `.osm.pbf` files must be converted before calling it. `RoutePlanner`,
`RoutePlanningSolver`, and `RouteIndex` are aliases of `Router`.

## Validation and benchmark data

- Every technique is differential-tested against Dijkstra on random directed
  graphs, random penalty/forbidden turn networks, zero-weight edges, node-id
  endpoints, and fractional coordinate endpoints. Contraction-hierarchy
  unpacking reproduces original edges and shortest distances; ALT bounds are
  checked for admissibility; snapping is compared against brute-force segment
  projection; isochrones are checked against Dijkstra reachability; OSM XML
  import is checked on hand-built ways, one-way tags, and a turn restriction;
  serialization round-trips networks with restrictions and preprocessing.
- `npm run benchmark:route-planning` (default 18×18 grid, 30 queries) reports
  ALT/CH preprocessing time, shortcut count, query latency, queries per second,
  settled states, validity against Dijkstra, snap latency, and isochrone
  statistics. Pass a grid side and query count as arguments to resize. Real
  OSM/DIMACS extracts can be swapped in through the same node/edge input API.
