# applications/gis — geographic information solver

A stateful GIS solver for planar maps: indexed point/line/polygon feature layers, a Delaunay TIN
terrain, a compressed raster DEM, polygon overlay with attribute joins, and Morton/Hilbert/geohash
tiling. Coordinates are planar; projections are out of scope.

```js
import { GisSolver, FeatureLayer, Terrain } from 'ds-app/applications/gis';

const parcels = new FeatureLayer({ index: 'str' });
parcels.add({
  id: 'p1',
  properties: { zone: 'R' },
  geometry: { type: 'Polygon', coordinates: [[[0, 0], [10, 0], [10, 10], [0, 10], [0, 0]]] },
});
parcels.search({ min: [9, 9], max: [11, 11] }); // [p1], exact geometry tested
parcels.nearest([20, 5], 1);                    // [{ feature: p1, distance: 10 }]
parcels.validate();                             // true

const tin = Terrain.fromSamples([
  { x: 0, y: 0, z: 0 }, { x: 10, y: 0, z: 20 },
  { x: 0, y: 10, z: 30 }, { x: 10, y: 10, z: 50 },
]);
tin.elevationAt([5, 5]);                        // 25
tin.contours(10);                               // polylines every 10 elevation units

const gis = new GisSolver({ tileBounds: { min: [0, 0], max: [100, 100] } });
gis.addLayer('roads', { index: 'rstar' });
gis.insert({ id: 'r1', geometry: { type: 'LineString', coordinates: [[0, 0], [100, 0]] } }, 'roads');
gis.tileWindow({ min: [0, 0], max: [10, 10] }, 'roads');
gis.validate();                                 // true
```

## Contract

### Geometry types

`Point2D` is `[x, y]`; `Bounds2D` is `{ min, max }` with closed bounds. Features accept the
GeoJSON geometry spellings `Point`, `LineString`, `Polygon`, `MultiPoint`, `MultiLineString`, and
`MultiPolygon`. Polygons carry outer ring first and optional holes; rings are normalized to closed
rings. `FeatureLayer.fromGeoJSON` accepts a `FeatureCollection` or single `Feature`, and
`toGeoJSON()` emits the same. Properties must be plain objects and are copied on insertion.

### `FeatureLayer`

`FeatureLayer` implements `Container<Feature>` and adds spatial queries and edits. Its spatial index
is derived lazily:

- `index: 'str'` (default `auto` for static layers) — Part 20 packed `STRTree`. Any edit invalidates
  it; the next query pays one O(n log n) Sort-Tile-Recursive rebuild.
- `index: 'rtree'` / `'rstar'` — dynamic Part 20 trees, updated incrementally on add/update/delete.
- `index: 'quadtree'` / `'linear'` — Part 18 point indexes for Point-only layers; `bounds` is the
  fixed universe and points outside it throw `RangeError`.

| Member | Semantics |
|--------|-----------|
| `add` / `insert`, `update`, `delete` / `remove`, `get`, `has`, `clear`, `size`, `isEmpty`, `toArray`, `[Symbol.iterator]` | Common container and edit surface over insertion-ordered features; iterators are fail-fast snapshots. |
| `search(bounds, { exact? })` | Closed-window query. `exact` defaults true: candidates from the spatial index are filtered by exact geometry intersection; `false` returns bounding-box candidates only. |
| `containsPoint(point)` | Features whose exact geometry contains the point (points/segments/polygon interior or boundary). |
| `nearest(point, k?)` | Exact k nearest features by Euclidean geometry distance, ties in insertion order. Candidate count doubles until the k-th exact distance is certified against the bounding-box lower bound. |
| `within(point, radius)` | Exact features with distance at most `radius`, sorted by distance then insertion order. |
| `build()`, `indexStats()`, `indexBuilt`, `indexNeedsRebuild`, `requiresPoints` | Explicit lazy-index build and diagnostics. |
| `boundsOf(id)`, `kind`, `name` | Cached feature bounds, resolved index kind, and layer name. |
| `subscribe(listener)` | Registers a mutation notification used by `GisSolver`; returns an unsubscribe function. |
| `validate()`, `serialize()`, `FeatureLayer.deserialize(json)` | Invariant check over ids/order/bounds/cached index and schema-preserving round trip. |

### `Terrain` (TIN)

`Terrain` implements `Container<TerrainSample>` over elevation samples `{ x, y, z }` or `[x, y, z]`.
Building runs incremental Bowyer-Watson Delaunay triangulation, stores triangle topology in a Part 16
`PlanarGraph`, and builds a Part 16 `TrapezoidalMap` over the unique triangle edges for point
location. Each triangle caches its plane gradient, slope angle, and downslope azimuth.

| Member | Semantics |
|--------|-----------|
| `Terrain.fromSamples(samples)`, `sampleCount`, `triangleCount`, `triangles`, `bounds`, `minElevation`, `maxElevation` | Construction and cached triangle data (`TinTriangle`). |
| `elevationAt(point)` | Barycentric interpolation in the triangle containing the point, or `undefined` outside the TIN hull. |
| `triangleAt(point)`, `slopeAt(point)` | Located triangle / `{ gradient, slope, aspect, triangleIndex }`. |
| `contours(interval, { interval?, start?, end? })` | Marching-triangle contour polylines. By default the argument is a spacing and every multiple across the elevation range is extracted; `{ interval: false }` extracts one exact level. |
| `contourAt(level)` | Polylines at one exact elevation level. |
| `planarGraph`, `locationMap`, `validate()`, `serialize()`, `Terrain.deserialize(json)` | Exposed Part 16 structures, invariant check, and sample round trip. |

### `RasterDem` (DEM)

`RasterDem` (alias `Dem`) implements `Container<number>` over a row-major elevation grid. Cells are
grouped into power-of-two blocks addressed by Part 18 Morton codes; a block whose range is within
`tolerance` becomes one uniform patch caching `min`, `max`, `mean`, and world bounds.

| Member | Semantics |
|--------|-----------|
| `width`, `height`, `origin`, `cellSize`, `bounds`, `min`, `max`, `mean` | Grid shape and summary statistics. |
| `cell(col, row)`, `sample(col, row)`, `cellAt(point)`, `toArray()`, `[Symbol.iterator]()`, `clear()` | Raw cells; `clear()` keeps dimensions and zeroes elevations. |
| `elevationAt(point)` | Bilinear interpolation of the four surrounding cell-centre samples, `undefined` outside the grid. |
| `patchAt(point, level?)`, `elevationAtLevel(point, level?)` | Level-of-detail query down the block tree; uniform patches stop descent early. |
| `patches`, `patchCount` | Compressed tree root and patch count. |
| `contours(level)`, `contourInterval(step, options?)` | Marching-squares contours with polyline stitching. |
| `validate()`, `serialize()`, `RasterDem.deserialize(json)` | Block summary/coverage check and grid round trip. |

### `HilbertKeyStore` and tiling helpers

`HilbertKeyStore<T>` implements `Container<T>` over points keyed by Hilbert code in a Part 14
`BPlusTree<bigint, ...>`. Every record key is `(hilbertCode << 32) | sequence`. `window(bounds)`
decomposes the query box into disjoint aligned quadtree blocks, runs one contiguous Hilbert range
scan per block, and filters the scanned points exactly; boundary slivers stop at a coarse block so
the scan stays a few reads rather than one per boundary cell.

- `hilbertIndex(x, y, bits)` / `hilbertDecode(distance, bits)` — integer Hilbert cell index and inverse.
- `hilbertKeyForPoint(point, bounds, bits)` / `hilbertCellBounds(key, bounds, bits)` — world-space
  quantization helpers.
- `geohashEncode(point, precision?)` / `geohashDecode(hash)` — base-32 geohash string and cell bounds.
- `mortonTileBounds(point, bounds, resolution?)` — Part 18 Morton code and cell bounds.
- `HilbertKeyStore`: `insert(point, value)`, `delete(point, value?)`, `window`/`query`/`search`,
  `range(loHilbert, hiHilbert)`, `keyAt(point)`, `pageStats`, `blockTransfers`,
  `resetPageCounters()`, plus the container surface and serialization.

### Map overlay

`overlayPolygonLayers(layerA, layerB)` converts each layer's polygon boundaries into a Part 16
`PlanarGraph` (deduplicating shared vertices/edges), calls `PlanarGraph.overlay`, and samples one
interior point per result face to join attributes from both layers through their spatial indexes.
`OverlayFace` carries a closed `ring`, closed `holes`, `area`, `featuresA`, `featuresB`,
`attributesA`, `attributesB`, and merged `attributes` (B wins on key conflicts). The result includes
the overlay `graph` and global Euler characteristic.

### `GisSolver`

`GisSolver` implements `Container<GisFeature>` across all layers in layer-creation then
layer-insertion order. It owns named `FeatureLayer` instances, optional `Terrain` and `RasterDem`,
and a per-layer Hilbert tile cache synchronized with each layer's mutation version.

```ts
interface GisSolverOptions {
  index?: 'auto' | 'str' | 'rtree' | 'rstar' | 'quadtree' | 'linear';
  dynamic?: boolean;
  maxEntries?: number; minEntries?: number;
  split?: 'quadratic' | 'linear' | 'rstar';
  bounds?: Bounds2D; maxDepth?: number; leafCapacity?: number;
  layers?: Iterable<string | { name: string; options?: Partial<FeatureLayerOptions> }>;
  tileBounds?: Bounds2D; hilbertBits?: number; // default 16
  terrain?: Iterable<TerrainSampleInput>;
  dem?: DemOptions;
}
```

| Member | Semantics |
|--------|-----------|
| `addLayer(name, options?)`, `removeLayer(name)`, `hasLayer`, `layer` / `getLayer`, `layers`, `layerNames` | Layer management. `insert` auto-creates a missing layer. |
| `insert` / `addFeature`, `updateFeature`, `delete` / `removeFeature` / `deleteFeature`, `get` / `findFeature`, `has` | Feature edits and lookups, with a layer name or first-owning-layer search. |
| `search`, `searchAll`, `containsPoint`, `featuresAt`, `nearest`, `within` | Spatial queries across one layer or all layers; cross-layer results carry `layer`. |
| `setTerrain` / `buildTerrain` / `clearTerrain`, `terrain`, `elevationAt`, `slopeAt`, `contours` | TIN terrain state and queries. |
| `setDem` / `buildDem` / `clearDem`, `dem`, `demElevationAt`, `demPatchAt`, `demContours` | Raster DEM state and queries. |
| `overlay(layerA, layerB)` | Polygon overlay and attribute join. |
| `tileIndex(layer?, options?)`, `tileWindow(bounds, layer?)`, `geoHash` / `geohash`, `hilbertKey` / `tileKey` | Lazy Hilbert B+-tree tile cache and tiling helpers. `tileWindow` uses Hilbert range scans for Point layers and exact layer search for other geometries. |
| `size`, `isEmpty`, `toArray`, `[Symbol.iterator]`, `clear` | Container surface. Direct edits through a layer subscription keep size/version synchronized. |
| `validate()`, `serialize()`, `GisSolver.deserialize(json)` | Validates layers, terrain, DEM, and synchronized tile caches; serializes authoritative state only. |

## Solver performance

`n` features in a layer, `L` layers, `k` results, `c` exact candidates, `t` TIN triangles, `W×H`
DEM cells, `b` quadtree blocks covering a tile window, `B` B+-tree order, `h = log_B n`, `F` result
overlay faces.

| Operation | Time | Notes |
|-----------|------|-------|
| `FeatureLayer.add/update/delete` (static `str`) | O(geometry) + O(1) invalidation | Next query rebuilds in O(n log n) |
| `FeatureLayer.add/update/delete` (dynamic R*/quadtree) | O(log n) typical | Part 20 R*-tree or Part 18 quadtree edit |
| `FeatureLayer.search` | O(n log n) lazy build after edit, then O(log n + c) typical | Exact predicate per candidate |
| `FeatureLayer.nearest(point, k)` | O((log n + c) log n) typical | Doubling candidates certifies exact k |
| `FeatureLayer.within` | O(log n + c) typical | Index range plus exact distance filter |
| `GisSolver.search` (one layer) | Same as `FeatureLayer.search` | Cross-layer adds O(L) overhead |
| `GisSolver.nearest` / `within` | O(L·layer cost + k log k) | Per-layer exact results merged by distance |
| `Terrain` build | O(n²) worst, O(n log n) expected + DCEL/trapezoidal build | Bowyer-Watson, Part 16 topology/location |
| `Terrain.elevationAt` / `slopeAt` | O(log t) typical, O(t) boundary fallback | Cached triangle plane |
| `Terrain.contours` | O(t + r log r) typical | Marching triangles and segment linking |
| `RasterDem` build | O(W·H·log max(W,H)) | Morton-addressed block summaries |
| `RasterDem.elevationAt` | O(1) | Bilinear from raw grid |
| `RasterDem.patchAt` / `elevationAtLevel` | O(log max(W,H)) | Stops early on uniform patches |
| `RasterDem.contours` | O(W·H + c log c) | Marching squares |
| `overlayPolygonLayers` | O((n + k)² + F·(log n + c)) typical | Part 16 pairwise overlay; attribute join via indexes |
| `HilbertKeyStore.insert/delete` | O(h + bits) / O(h + d) | `d` duplicate points at the coordinate |
| `HilbertKeyStore.window` | O(b·h + s + k log k) typical | One range scan per disjoint covering block; `s` stored points in those blocks are filtered exactly |
| `GisSolver.tileIndex` | O(n + n·(bits + h)) first call per layer version, O(1) cached | Invalidated by layer mutation version |
| `GisSolver.tileWindow` (Points) | O(b·h + s + k log k) typical | Other geometries fall back to exact `search` |
| `validate` | O(features + indexes + terrain + DEM) | Checks synchronized caches |
| Space | O(features + terrain + DEM) plus lazy indexes/tile caches | Tile caches are per layer and derived |

## Algorithms

- **Exact feature predicates.** Window queries test exact point-in-bounds, segment-vs-box, and
  polygon-vs-box (vertices, edges, box corners; holes excluded via point-in-polygon). Distance tests
  use point-to-segment distance and polygon containment. Nearest queries use the R-tree/quadtree box
  distance as a lower bound and expand candidates until the k-th exact distance is certified.
- **Delaunay TIN.** Bowyer-Watson inserts samples into a super triangle, removes triangles whose
  circumcircle contains the point, and retriangulates the boundary cavity, producing CCW triangles.
  Triangle edges are inserted into a Part 16 DCEL and located through a Part 16 trapezoidal map;
  elevations use barycentric weights, and contours use marching triangles with canonical edge
  intersection coordinates so adjacent triangles share endpoints.
- **Compressed DEM.** A top-down power-of-two block tree computes per-block `min`/`max`/`mean` and
  Morton address via Part 18's `mortonCode`; blocks within `tolerance` become uniform leaves.
  Bilinear queries read the raw grid in O(1); level-of-detail queries descend one block path.
- **Hilbert tiling.** The standard recursive rotation Hilbert curve maps integer cells to a
  contiguous order; a query window is decomposed into aligned squares, each square maps to one
  contiguous Hilbert range, and the Part 14 B+-tree scans those ranges.
- **Overlay.** Each input layer is converted into one planar DCEL with shared vertices and edges
  deduplicated. Part 16's overlay splits pairwise segment intersections and rebuilds faces; each
  face gets attributes by sampling an interior point (scanline method) in both layer indexes.

## Validation and benchmarks

- `tests/unit/gis.test.ts` covers Hilbert round trips/locality, geohash, differential Hilbert window
  queries against brute force, feature layer exact/BBox queries, nearest/within/contains differential
  behavior, dynamic R*-tree and static STR synchronization, quadtree/linear point layers, TIN
  interpolation/slope/contours, DEM bilinear/LOD/compression/contours, overlay faces/Euler/attribute
  joins, solver lifecycle/serialization, and malformed-input errors.
- `npm run benchmark:gis` (default 20,000 points) reports STR build, exact window and k-nearest
  throughput, R*-tree inserts, Hilbert B+-tree build/window, TIN build/elevation/contours, DEM
  compression/elevation, overlay time, and solver inserts. Pass a point count to resize.
- `npm run build` discovers `applications/gis` automatically and emits its subpath build and types.
