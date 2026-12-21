# applications/computational-geometry — computational geometry solver

A stateful computational-geometry solver for the A9 application: convex hulls in 2D and 3D,
Delaunay triangulations and Voronoi diagrams, closest pair, rotating calipers, polygon booleans,
polygon triangulation, point location, and proximity queries. Geometry is planar; exact integer
fallbacks make orientation and in-circle predicates correct on collinear, cocircular, duplicate,
and retried coordinates.

```js
import {
  ComputationalGeometrySolver,
  convexHull,
  closestPair,
  delaunay,
  polygonUnion,
  polygonArea,
} from 'ds-app/applications/computational-geometry';

const pts = [[0, 0], [4, 0], [4, 3], [0, 3], [2, 1]];
convexHull(pts);                 // [[0,0],[4,0],[4,3],[0,3]]
closestPair(pts);                // { a, b, distance: √5, ... }
const dt = delaunay(pts);        // 4 triangles
dt.planarGraph.validate();       // true (Part 16 DCEL)
dt.voronoi().faceCount;          // 6 = 5 sites + outer face
dt.voronoi().validate();         // true

const square = [[0, 0], [2, 0], [2, 2], [0, 2]];
const triangle = [[1, 0], [3, 0], [1, 2]];
polygonUnion(square, triangle).length; // 1 output polygon/ring
polygonArea(polygonUnion(square, triangle)); // 4.5

const solver = new ComputationalGeometrySolver({ seed: 7 });
solver.addPoints(pts);
solver.hull();                   // cached O(n log n) hull
solver.nearest([2, 1], 2);       // kd-tree nearest points
solver.addPolygon('active', square);
solver.locate([0.5, 0.5]);       // { regions: ['active'], indices: [0] }
solver.validate();               // true
```

## Contract

### Geometry and predicates

`Point2D` is `[x, y]`; `Point3D` is `[x, y, z]`; `Polygon2D` is `{ outer, holes }` with an open,
counterclockwise outer ring and clockwise holes. Polygon inputs may be a single ring, a ring list
(outer first), or a `Polygon2D`.

- `orient2d(a, b, c)`, `orient2dSign(a, b, c)`, `orient3dSign(a, b, c, d)` — robust orientation
  predicates. A floating-point filter returns immediately when its error bound certifies the sign;
  otherwise the determinant is evaluated exactly as a `BigInt` expression over the binary
  decomposition of the input doubles.
- `incircle(a, b, c, d)`, `incircleSign(a, b, c, d)` — normalized `+1` inside the circumcircle,
  `-1` outside, `0` cocircular, independent of triangle orientation.
- `readPoint2D`, `readPoint3D`, `readPoints2D`, `readPoints3D`, `readRing`, `readPolygons`,
  `normalizePolygon`, `cleanRing`, `closeRing`, `signedRingArea`, `signedPolygonArea`,
  `distance2D`, `distanceSquared2D`, `distanceSquared3D`, `samePoint2D`, `pointKey2D`,
  `coordinateTolerance` — validation and numeric helpers.

### Convex hulls

- `convexHull(points, { algorithm?: 'monotone-chain' | 'quickhull', includeCollinear? })` — O(n log n)
  counterclockwise hull without the repeated first point. Andrew's monotone chain uses Part 1
  `ArrayList` stacks; QuickHull uses an explicit frame stack. Both share exact orientation, so
  degenerate inputs agree. Collinear boundary points are dropped unless `includeCollinear` is true.
- `convexHullQuickhull(points, options?)` — QuickHull alias.
- `convexHull3D(points)` — expected O(n log n) 3D QuickHull with face adjacency and conflict
  lists, farthest-first face selection through a Part 6 `BinaryHeap`. Returns
  `{ vertices, faces, edges, volume }`; coplanar or degenerate inputs return no faces and volume 0.

### Delaunay and Voronoi

`delaunay(points, { seed? })` returns a `DelaunayTriangulation`; `new DelaunayTriangulation(...)`
does the same.

| Member | Semantics |
|--------|-----------|
| `sites`, `triangles`, `hull`, `hullIndices`, `triangleCount`, `edgeCount`, `edges()` | Unique sites, CCW triangles with circumcenters, hull, and edge list. |
| `planarGraph` / `graph` | Lazily materialized Part 16 `PlanarGraph` with sites as vertex ids `0..n-1` and Delaunay edges as DCEL edges. |
| `voronoi()` | Cached `VoronoiDiagram`: clipped Voronoi dual as a Part 16 `PlanarGraph`, one bounded face per site plus the outer face. |
| `triangleAt(point)` | Locates the containing triangle through the planar graph's slab index. |
| `nearestSite(point)`, `nearestSiteIndex(point)` | Part 15 `KdTree` nearest-site query. |
| `validate()` | Empty-circumcircle check for every triangle and site, CCW orientation, hull-edge coverage, Euler formula, and built Voronoi validation. |

Construction is randomized incremental Bowyer-Watson with a history DAG: deleting a triangle
records its replacement triangles as children, so locating the triangle containing a new site walks
from the root to a live leaf in expected O(log n) steps. The Delaunay cavity is the connected set
of live triangles whose circumcircle contains the new site; its boundary is retriangulated as a fan
to the new point with adjacency patched locally. `seed` controls the insertion permutation.

`VoronoiDiagram` exposes `sites`, `cells` (`siteIndex`, `site`, Delaunay `neighbors`, `face`),
`planarGraph` / `graphRef`, `faceCount`, `cell(siteIndex)`, `cellPolygon(siteIndex)`,
`faceAt(point)`, `siteIndexAt(point)`, `nearestSite`, `nearestSites(point, k)`,
`nearestSiteIndex`, and `validate()`. Finite Voronoi vertices are triangle circumcenters merged by
coincident position (cocircular inputs); unbounded rays are clipped to a bounding rectangle and
consecutive rays are joined along the rectangle boundary. Collinear sites build parallel strip
cells instead, so `faceCount` remains `sites + 1`.

### Closest pair and rotating calipers

- `closestPair(points)` — O(n log n) x-sweep with a Part 9 `RedBlackTree` active strip ordered by
  `(y, inputIndex)`. Each point pays O(log n) tree work and O(1) expected candidate comparisons.
  Returns `{ a, b, distance, distanceSquared, indexA, indexB }` or `undefined` for fewer than two
  points; ties break on input indices.
- `diameter(points)`, `width(points)` / `minimumWidth(points)`,
  `minimumAreaBoundingRectangle(points)`, `rotatingCalipers(points)`, `antipodalPairs(hull)` —
  O(n log n + h) including the hull (O(h) calipers walk after the hull). Rotating support pointers
  advance monotonically around the hull; the minimum-area rectangle has a side flush with a hull
  edge.

### Polygons

- `pointInRing(point, ring)`, `pointInPolygon(point, polygon)`, `polygonContainsPoint` — return
  `1` inside, `0` on the boundary, `-1` outside. Exact orientation handles boundary points.
- `polygonArea`, `polygonPerimeter`, `interiorPointOfPolygon` — accept ring, ring list, `Polygon2D`,
  or `Polygon2D[]` (for area).
- `polygonBoolean(a, b, operation)`, `polygonUnion`, `polygonIntersection`,
  `polygonDifference` / `polygonSubtract`, `polygonXor` — return `Polygon2D[]` (one entry per
  connected output component; each entry carries its outer ring and holes). Both boundaries become
  Part 16 `PlanarGraph`s; `overlay` computes the arrangement; each bounded face is labeled by an
  interior scanline sample against both inputs; selected face boundaries cancel shared directed
  edges and reassemble into closed outer rings (CCW) and holes (CW). Touching components at a
  single vertex remain separate polygons.
- `triangulatePolygon(polygon)` — Part 16 DCEL triangulation, returning closed CCW triangle rings
  whose centroids lie inside the original polygon (hole-interior faces excluded).

### Point location

`PointLocationIndex` / `PointLocator` stores named polygon regions:

| Member | Semantics |
|--------|-----------|
| constructor(`regions?`, `{ rng? }`), `addRegion` / `setRegion`, `removeRegion` / `deleteRegion`, `hasRegion`, `getRegion`, `regionIds`, `regionsList`, `size`, `clear` | Region lifecycle; edits invalidate the derived location structure. |
| `locate(point)` | `{ regions: string[], indices: number[] }` in insertion order. |
| `regionsAt(point)`, `containsPoint(point)` | Convenience wrappers. |
| `validate()` | Checks region orientation and the built trapezoidal map. |

For non-crossing regions the index builds a Part 16 `TrapezoidalMap` over all boundary edges and
uses the segments directly below and above the query to find candidate owners in O(log n + c)
typical time, verified with exact point-in-polygon. When boundaries cross (overlapping regions) or
one region's bounding box nests inside another, the builder falls back to a bounding-box-filtered
exact scan, O(R).

### `ComputationalGeometrySolver`

`ComputationalGeometrySolver` (alias `GeometrySolver`) extends `ContainerBase<GeometryPoint>` and
owns insertion-ordered named points and named polygon regions. Every derived structure is lazy and
cached per point/polygon version; edits only invalidate the affected family.

```ts
interface ComputationalGeometrySolverOptions {
  seed?: number;                    // randomized construction seed
  hullAlgorithm?: 'monotone-chain' | 'quickhull';
  points?: Iterable<GeometryPointInput>; // [x,y] | { id?, point } | { id?, x, y }
  polygons?: Iterable<{ id: string; polygon: PolygonInput }>;
}
```

| Member | Semantics |
|--------|-----------|
| `addPoint` / `insertPoint` / `add`, `addPoints`, `removePoint` / `deletePoint` / `remove`, `getPoint`, `hasPoint`, `pointIds`, `points` / `sites`, `pointList` | Point state and edits; ids are generated when omitted; duplicate ids throw. |
| `addPolygon` / `setPolygon` / `addRegion`, `removePolygon` / `deletePolygon`, `hasPolygon`, `getPolygon`, `polygonIds`, `polygonCount` | Named normalized polygon regions. |
| `hull` / `convexHull`, `hull3D` / `convexHull3D`, `delaunay`, `voronoi`, `closestPair` | Cached geometric constructions; explicit options bypass the default cache. |
| `diameter`, `width`, `minimumAreaBoundingRectangle`, `rotatingCalipers` | Cached-hull rotating-calipers queries. |
| `nearest(point, k?)`, `within(point, radius)` | Cached Part 15 `KdTree` proximity queries returning `{ id, point, distance, distanceSquared }`. |
| `locate`, `regionsAt`, `containsPoint` | Cached `PointLocationIndex` queries over stored polygons. |
| `union`, `intersection`, `difference`, `boolean` | Polygon booleans accepting a stored polygon id or inline polygon input. |
| `size`, `isEmpty`, `toArray`, `[Symbol.iterator]`, `clear` | Common container surface; iterators are fail-fast snapshots. |
| `validate`, `serialize`, `ComputationalGeometrySolver.deserialize` | Validates authoritative state and any live caches; serializes points and polygons only. |

## Solver performance

`n` points, `h` hull vertices, `T` Delaunay triangles, `R` polygon regions with `m` boundary
edges, `k` query results, `c` exact candidates.

| Operation | Time | Notes |
|-----------|------|-------|
| `addPoint` / `removePoint` / `getPoint` / `hasPoint` | O(1) average | Map operation plus cache invalidation flags |
| `addPolygon` / `removePolygon` / `getPolygon` | O(m) validation | Normalizes rings; invalidates the region locator |
| `hull` / `convexHull` | O(n log n) first call per point version, O(1) cached | Returns O(h) copy |
| `hull3D` / `convexHull3D` | O(n log n) expected first call, O(1) cached | Part 6 heap + conflict-list QuickHull |
| `delaunay` | O(n log n) expected first call, O(1) cached | Randomized Bowyer-Watson with history DAG |
| `voronoi` | O(n log n + T) expected combinatorial dual plus O(T²) typical Part 16 DCEL materialization, O(1) cached | Each `PlanarGraph.addEdge` rebuilds cycles; slab location build is O(T²) worst |
| `closestPair` | O(n log n) first call, O(1) cached | Part 9 `RedBlackTree` sweep strip |
| `diameter` / `width` / `minimumAreaBoundingRectangle` / `rotatingCalipers` | O(h) from cached hull | Calipers walk visits each support pointer once |
| `nearest(point, k)` | O(n log n) kd-tree build once per point version, then O((log n + k) log n) expected | Part 15 `KdTree` |
| `within(point, radius)` | O(n log n) build once, then O((log n + k) log n) expected | Same kd-tree range scan |
| `locate` / `regionsAt` / `containsPoint` | O(log m + c) typical for non-crossing regions; O(R) fallback | Part 16 trapezoidal map or bbox-filtered exact scan |
| `union` / `intersection` / `difference` / `boolean` | O((m + k)²) typical | Part 16 pairwise overlay, face label sampling, ring reassembly |
| `validate` | O(n + R + built caches) | Cached Delaunay validation is O(n·T) |
| `serialize` / `deserialize` | O(n + R·m) | Caches rebuild lazily |
| Space | O(n + T + R·m) | Authoritative maps plus lazy caches |

## Algorithms

- **Exact predicates.** `orient2d`, `incircle`, and `orient3d` use a scale-aware floating filter;
  ambiguous cases decompose doubles into exact `mantissa · 2^exponent` integers and evaluate the
  determinant with `BigInt`.
- **Hull.** Monotone chain sorts by `(x, y)` and builds lower and upper `ArrayList` stacks.
  QuickHull partitions points by the farthest point from each chord. 3D QuickHull starts from an
  extreme tetrahedron, flood-fills the visible face cap through shared-edge adjacency, and retriangulates
  the horizon to the apex.
- **Delaunay / Voronoi.** Bowyer-Watson with a super triangle large enough that its boundary
  circumcircles do not intrude into the finite hull; live-triangle adjacency lets the conflict cavity
  flood-fill from the located leaf. The Voronoi dual places circumcenter vertices, merges coincident
  cocircular vertices, clips hull-edge dual rays to a bounding rectangle, chains the outer boundary,
  and builds a Part 16 `PlanarGraph`.
- **Closest pair.** x-sweep with a red-black tree keyed by `(y, index)`; only points in the current
  best-distance square are active and range-scanned.
- **Calipers.** Antipodal distance, width, and minimum-area rectangle use monotone support pointers
  over the convex hull.
- **Booleans.** Input rings become DCELs; `PlanarGraph.overlay` splits intersections and rebuilds
  faces; face samples label inside/outside; selected directed edges cancel reverse pairs and chain
  into closed rings; holes attach to the smallest containing outer ring.

## Validation and benchmarks

- `tests/unit/computational-geometry.test.ts` covers exact predicate signs on degenerate and
  translated inputs, monotone/QuickHull differential checks, 3D tetrahedron/cube volume and face
  counts, closest-pair brute-force differential tests, calipers against brute force, Delaunay
  empty-circle/validation checks on random/grid/cocircular/collinear inputs, Voronoi face counts
  and nearest-site brute force, polygon area identities including holes, triangulation area,
  point-location regions, solver cache invalidation/serialization/iteration, and malformed inputs.
- `npm run benchmark:computational-geometry` (default 5,000 points, 500 Voronoi sites) reports hull,
  calipers, closest pair, Delaunay, Voronoi dual, kd-tree k-nearest throughput, and polygon boolean
  time. Pass counts as arguments to resize.
- `npm run build` discovers `applications/computational-geometry` automatically and emits its
  subpath build and declarations.
