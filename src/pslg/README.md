# pslg — planar straight-line graphs, triangulation, and point location

Planar straight-line graphs from Part 16. The module ships `PlanarGraph`, a
doubly connected edge list (DCEL) over finite 2D points, and
`buildTrapezoidalMap`, a slab point-location structure over non-crossing
segments.

## Contract

```ts
interface PlanarGraph {
  readonly vertexCount: number;
  readonly halfEdgeCount: number;
  readonly faceCount: number;
  readonly locationBuilt: boolean;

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

  buildLocation(options?: { rng?: number }): void;
  locate(point: Point): FaceId | undefined;
  triangulate(): PlanarGraph;
  overlay(other: PlanarGraph): PlanarGraph;
  validate(): true | string;
}

interface TrapezoidalMap {
  readonly segmentCount: number;
  locate(point: Point): {
    above: SegmentId | undefined;
    below: SegmentId | undefined;
    trapezoid: number;
  };
  validate(): true | string;
}
```

`PlanarGraph` is a handle-based topology structure rather than a generic
container, so it exposes counts, iterators, and `validate()` directly.

`PlanarGraph.fromRotationSystem(vertexCount, rotation)` constructs an
embedding directly from a rotation system (`rotation[v]` is the
counterclockwise neighbour order at vertex `v`) in O(V + E) expected time.
The coordinates are placeholders on the unit circle; the half-edge, face, and
Euler structure is exact. A rotation system that is asymmetric, repeats a
neighbour, contains a self-loop, or is not planar (a component with
`V − E + F ≠ 2`) throws `RangeError`. This is the entry point used by
`ds-app/pq-trees` for planarity embeddings.

- Each undirected edge is stored as two half-edges; `twin(twin(e)) === e`.
- `next(e)` is the next half-edge counterclockwise around `face(e)`, and
  `prev(next(e)) === e`.
- `addEdge` splits the faces incident to the new edge. It rejects self-loops,
  duplicate edges, coincident endpoints, crossings, overlaps, and edges that
  pass through another vertex.
- `removeVertex` removes all incident edges. `removeEdge` merges the two faces
  that shared the edge.
- `locate` returns `undefined` on an empty graph, the outer face `0` for points
  outside every bounded face, and a bounded face otherwise. Boundary points
  return one of the incident faces.
- `buildLocation(options)` builds the slab index; any later structural mutation
  resets `locationBuilt` to `false`.
- `triangulate` returns a new graph. Every bounded face of the result is a
  triangle and every original vertex and edge is preserved.
- `overlay` returns the arrangement of both inputs without mutating either one.
- `validate` checks active handles, twin/next/prev identities (including that
  `next(e)` starts where `e` ends), vertex incidence,
  face cycles, and Euler's formula `V - E + F = 1 + C`.

`buildTrapezoidalMap` rejects crossing and overlapping segment pairs with
`RangeError` and accepts shared endpoints and vertical segments. `locate`
reports the segments directly above and below the query point.

## Complexity

`n` vertices/edges, `k` overlay intersections, `deg` vertex degree.

| Operation | Complexity |
|-----------|------------|
| `addVertex` | O(1) |
| `addEdge`, `removeEdge`, `removeVertex` | O(V + E) typical; O(V + E log Δ + H·r) worst |
| `incidentHalfEdges`, face traversal | O(deg) |
| `locate` | O(n) |
| `locate` after `buildLocation` | O(log n) typical, O(n) on a slab boundary |
| `triangulate` | O(n²) simple faces, O(n³) with holes |
| `overlay` | O((n + k)²) |
| `buildTrapezoidalMap` | O(n²) |
| Space | O(V + E + F); O(n²) worst case once `buildLocation` has run |

Every mutation rebuilds the half-edge cycles from the active vertices and
edges. The rebuild keeps `next`/`prev` correct for disconnected graphs,
bridges, and holes, at the cost of an O(V + E) insertion and removal (plus the
O(deg log deg) angular sort at each vertex). Hole cycles are assigned to their
enclosing faces incrementally: a boundary cycle that the mutation did not touch
keeps its previous enclosing face unless a face created by the mutation is
smaller and contains it, so untouched components are not re-located against
every face. The remaining worst case is a mutation that creates or dissolves a
face directly enclosing many hole cycles; those holes are checked against the
new face (bounding-box filtered), costing O(H·r) for `H` enclosed holes and a
new face of `r` vertices, which reaches O(V²) when both grow with the graph.
A batched point-in-polygon sweep could reduce this to O((H + r) log(H + r)),
and mutations to O((V + E) log V); see doc 16's notes for why it is not yet
implemented.

Geometric predicates use tolerances scaled to the coordinate magnitude
(about 64 ulps), so tiny and huge coordinates behave like unit-scale input.
A boundary cycle is a bounded face when its signed area is positive beyond the
rounding-error bound of its own shoelace sum, so long thin faces are kept. A
hole cycle is assigned to its enclosing face by testing one of its own
vertices (a stepped-off sample point is used only for boundary ties).

`buildLocation` sweeps the sorted vertex x-coordinates into vertical slabs.
Each slab keeps its spanning edges in vertical order (one left-to-right sweep
maintains the order, O(n²) worst case); the face of a gap is the
face above the edge below it, so query location needs two binary searches.
Queries on a slab boundary or within tolerance of an edge fall back to the
linear face scan. The slab table holds O(n²) entries in the worst case. The
`rng` option is validated and accepted for interface compatibility, but the
slab construction is deterministic.

`triangulate` batch-ear-clips simple bounded faces. Faces with holes, or with
isolated vertices inside them, add validated bridges/diagonals and continue from
the live embedding so no crossing diagonal is created; the weak ring left after
bridging is ear-clipped in one batch. `overlay` splits both
inputs at every pairwise intersection and deduplicates coincident subsegments.

## Invariants

1. Every active half-edge has an active twin, and `twin(twin(e)) === e`.
2. `prev(next(e)) === e` and `next(prev(e)) === e` for every active half-edge.
3. `face(next(e)) === face(e)`, and every active half-edge belongs to exactly
   one boundary cycle.
4. A vertex's stored outgoing half-edge is incident to that vertex, and every
   active half-edge appears in its origin's incidence list.
5. The outer face owns every outermost cycle; a disconnected component nested
   inside a bounded face contributes a hole cycle to that face.
6. Euler's formula holds globally, including isolated vertices and bridges.
7. `TrapezoidalMap` segments are finite, non-degenerate, and pairwise
   non-crossing; slab orders are consistent with the segment geometry.

## Testing and benchmarks

`tests/unit/pslg.test.ts` covers the conformance checklist: randomized edge
insertion and removal, Euler's formula with isolates, bridges, and nested
components, indexed `locate` parity with the linear scan, simple and holed
triangulation, overlay of disjoint, touching, crossing, and coincident edges,
and `TrapezoidalMap` parity with a direct above/below scan including shared
endpoints and vertical segments. It also corrupts a twin link and a face cycle
to check `validate()`.

`npm run benchmark:phase6-pslg` reports grid construction, naive and indexed
point location, triangulation, trapezoidal-map queries, and overlay times.
