# Part 16 — Planar Straight Line Graphs

**Module:** `ds-app/pslg` · **Source:** `src/pslg/` · **Status:** done

## Scope

Planar straight-line graphs (PSLGs) represented with a doubly connected edge
list (DCEL / half-edge structure), plus ear-clipping triangulation, point
location, and overlay operations. Coordinates are finite numbers; the graph may
be disconnected.

## Common API

```ts
import type { Point } from 'ds-app/core';

export type VertexId = number;
export type HalfEdgeId = number;
export type FaceId = number;

export interface PlanarGraph {
  readonly vertexCount: number;
  readonly halfEdgeCount: number;
  readonly faceCount: number;

  addVertex(x: number, y: number): VertexId;
  removeVertex(v: VertexId): boolean;
  addEdge(u: VertexId, v: VertexId): HalfEdgeId;
  removeEdge(e: HalfEdgeId): boolean;

  vertices(): Iterable<VertexId>;
  halfEdges(): Iterable<HalfEdgeId>;
  faces(): Iterable<FaceId>;

  source(e: HalfEdgeId): VertexId;
  target(e: HalfEdgeId): VertexId;
  twin(e: HalfEdgeId): HalfEdgeId;
  next(e: HalfEdgeId): HalfEdgeId;
  prev(e: HalfEdgeId): HalfEdgeId;
  face(e: HalfEdgeId): FaceId;
  incidentHalfEdges(v: VertexId): Iterable<HalfEdgeId>;
  outerFace(): FaceId;

  vertexPoint(v: VertexId): [number, number];
  faceRing(face: FaceId): [number, number][];
  faceHoleRings(face: FaceId): [number, number][][];
  faceArea(face: FaceId): number;

  readonly locationBuilt: boolean;
  buildLocation(options?: { rng?: number }): void;
  locate(point: Point): FaceId | undefined;
  triangulate(): PlanarGraph;
  overlay(other: PlanarGraph): PlanarGraph;
  validate(): true | string;
}

export type SegmentId = number;

export interface TrapezoidalMap {
  readonly segmentCount: number;
  readonly trapezoidCount: number;
  locate(point: Point): { above: SegmentId | undefined; below: SegmentId | undefined; trapezoid: number };
  validate(): true | string;
}

export function buildTrapezoidalMap(segments: Array<[Point, Point]>, options?: { rng?: number }): TrapezoidalMap;
```

`PlanarGraph.fromRotationSystem(vertexCount, rotation)` constructs an
embedding directly from a rotation system (`rotation[v]` is the
counterclockwise neighbour order at vertex `v`) in O(V + E) expected time.
The coordinates are placeholders on the unit circle; the half-edge, face, and
Euler structure is exact. A rotation system that is asymmetric, repeats a
neighbour, contains a self-loop, or is not planar (a component with
`V − E + F ≠ 2`) throws `RangeError`. This is the entry point used by
`ds-app/pq-trees` for planarity embeddings.

### Semantics

- `PlanarGraph` is a handle-based topology structure, not a generic container;
  it exposes counts, iterators, and `validate()` directly instead of extending
  `Container`.
- Each undirected edge is stored as two half-edges; `twin(twin(e)) === e`.
- `next(e)` is the next half-edge counterclockwise around `face(e)`;
  `prev(next(e)) === e`.
- `addEdge` splits the target faces if the edge is inserted inside a face and
  rejects crossings, duplicate edges, and non-finite coordinates.
- `removeVertex` removes all incident edges.
- `locate` returns the face containing the point, or the outer face for points
  outside the graph, and `undefined` on an empty graph. It uses a linear scan
  until `buildLocation()` builds the trapezoidal search structure; any later
  `addEdge`/`removeEdge` resets `locationBuilt` to `false`.
- `TrapezoidalMap` is the same search structure exposed on its own for a set
  of non-crossing segments: `locate` reports the segments directly above and
  below the point. A crossing pair of segments throws `RangeError`.
- `triangulate` returns a new PSLG whose bounded faces are triangles.
- `overlay` returns the arrangement of both graphs and does not mutate either
  input.
- `validate()` checks half-edge cycles, twin/next consistency, vertex incidence,
  face cycles, and Euler's formula.

## Implementations and complexity

The shipped implementation is one DCEL with a rebuilt topology, a vertical-slab
location index, ear-clipping triangulation, and a pairwise-splitting overlay.

| Operation | Implementation | Complexity |
|-----------|----------------|------------|
| `addVertex` | append vertex record | O(1) |
| `addEdge` | validate collision-free segment, rebuild cycles | O(V + E) typical; O(V + E log Δ + H·r) worst |
| `removeEdge` | deactivate half-edge pair, rebuild cycles | O(V + E) typical; O(V + E log Δ + H·r) worst |
| `removeVertex` | deactivate incident pairs, rebuild cycles | O(V + E) typical; O(V + E log Δ + H·r) worst |
| `incidentHalfEdges` | stored outgoing list | O(deg) |
| Face boundary traversal | half-edge `next` cycle | O(deg) |
| `locate` | linear face scan | O(n) |
| `locate` after `buildLocation` | slab binary search | O(log n) typical, O(n) on a slab boundary |
| `triangulate` | batched ear clipping for simple faces; validated bridges/diagonals for holes | O(n²) simple faces; O(n³) with holes |
| `overlay` | pairwise intersections, split, deduplicate | O((n + k)²) |
| Space | DCEL, plus O(n²) worst-case slab index | O(V + E + F) without location; O(n²) with it |

| Operation | `TrapezoidalMap` |
|-----------|------------------|
| `buildTrapezoidalMap` | O(n²) |
| `locate` | O(log n) typical, O(n) on a slab boundary |
| Space | O(n²) worst case |

Definitions: `n` = number of vertices/edges, `k` = number of intersections in
the overlay, `deg` = vertex degree, `Δ` = maximum vertex degree, `H` = number
of hole cycles directly enclosed by a face the mutation creates or dissolves,
`r` = boundary length of that face. A planar graph with `C` connected components
satisfies `V - E + F = 1 + C`, which is `2` when connected; `validate()` checks
the global formula.

### Notes

- The DCEL stores, per half-edge, its origin, twin, next, previous, and incident
  face. Vertex records hold one outgoing half-edge.
- Face records hold one boundary cycle for each boundary component; the outer
  face is represented explicitly and owns every outermost boundary cycle.
  Disconnected components nested inside a bounded face become hole boundaries of
  that face.
- Every structural mutation rebuilds the half-edge cycles from the active
  vertices and edges. This keeps the twin/next/prev identities exact for
  disconnected graphs, bridges, and holes.
- Mutation cost. Each rebuild sorts the outgoing half-edges of every vertex by
  angle (O(E log Δ), linear for bounded degree) and assigns hole cycles to
  enclosing faces incrementally: a cycle the mutation did not touch keeps its
  previous face unless a newly created face is smaller and contains it. The
  remaining worst case is a mutation that closes or opens a face of `r` boundary
  vertices directly enclosing `H` separate components; each hole is tested
  against the new face individually, costing O(H·r), which is O(V²) when both
  grow with the graph (e.g. closing a coastline around many islands; about
  13.5 ms for 800 ring vertices around 800 components). Typical edits stay
  O(V + E).
- Possible enhancement: that worst case can be reduced to O((H + r) log(H + r))
  by a batched point-in-polygon sweep (sort hole sample points and face edges
  by y, sweep while keeping the crossing edges ordered by x in a balanced tree,
  and read inside/outside from the rank parity), giving O((V + E) log V)
  mutations overall. It is not implemented because its degenerate cases
  (horizontal edges, samples level with vertices, tolerance-boundary points)
  must agree exactly with `pointInPolygon`, and it would need differential
  fuzzing against the per-hole test before replacing it.
- `buildLocation` builds a vertical-slab decomposition from the sorted vertex
  x-coordinates. Each slab stores its spanning edges in vertical order, and the
  face of each gap follows from the face on the upper side of the edge below it.
  One left-to-right sweep keeps the active edges ordered (non-crossing edges
  never swap between slabs), so construction is O(n²) worst case with no
  per-slab sort.
  The `rng` option is validated and accepted for interface compatibility; the
  construction itself is deterministic.
- `triangulate` batch-ear-clips each simple bounded face. Faces with holes and
  faces with isolated interior vertices add validated bridges or diagonals and
  continue from the live embedding, so no crossing diagonal is introduced; once
  a face has become a single (weak) ring, it is ear-clipped in one batch as well.
  Simple polygons with no self-intersections are supported directly; general
  PSLGs should be refined with `overlay` first.
- `overlay` reports every pairwise intersection, splits both inputs at the
  intersection parameters, deduplicates coincident subsegments, and rebuilds a
  new graph without mutating either input.
- `TrapezoidalMap` uses the same slab decomposition over non-crossing segments
  and reports the segment directly above and below each query point.

## Example

```js
import { PlanarGraph } from 'ds-app/pslg';

const g = new PlanarGraph();
const a = g.addVertex(0, 0);
const b = g.addVertex(1, 0);
const c = g.addVertex(0, 1);
g.addEdge(a, b);
g.addEdge(b, c);
g.addEdge(c, a);

g.faceCount;          // 2 including the outer face
g.locate([0.2, 0.2]); // bounded face
g.validate();         // true
```

## Conformance checklist

- Half-edge/twin/next/prev identities hold after randomized edge insertions and
  removals.
- Euler's formula is checked for connected components, including isolated
  vertices and bridges.
- `locate` is tested on points inside, outside, on edges, and on vertices.
- Triangulation produces only triangular bounded faces and preserves the
  boundary.
- Overlay handles disjoint, touching, crossing, and coincident edges.
- `validate()` detects a broken twin link and a corrupted face cycle.
- `TrapezoidalMap.locate` matches a direct above/below scan on random
  non-crossing segment sets, including shared endpoints and vertical segments.

## Phase 6 implementation coverage

`tests/unit/pslg.test.ts` covers the checklist: randomized grid insertion and
removal with a `validate()` pass after every mutation, Euler's formula over
isolated vertices, bridges, and disconnected and nested components, indexed
`locate` parity with the linear scan, simple and holed polygon triangulation,
and overlay of disjoint, touching, crossing, and coincident edges.
`npm run benchmark:pslg` reports grid construction, naive and indexed
point location, triangulation, trapezoidal-map queries, and overlay times.
