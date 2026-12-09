# Part 15 — Multidimensional Spatial Data Structures

**Module:** `ds-app/spatial` · **Source:** `src/spatial/` · **Status:** implemented

## Scope

Indexes for points and objects in `d` dimensions: kd-trees, range trees,
vantage-point trees, ball trees, cover trees, and spatial hashing. Bounding-box indexes with
their own storage policy are covered in Part 20; region-partition point indexes
(quadtrees and octrees) are covered in Part 18.

**Implemented in Phase 6:** `KdTree`, `RangeTreeD`, `VantagePointTree`,
`MetricTree` (a balanced median-split metric tree, not a Burkhard–Keller
tree), `BallTree`, `CoverTree`, and
`SpatialHash`. All seven fit
behind the same `PointIndex<T>` contract. Parts 16-21 remain separate modules.

## Common API

```ts
import type { Container, NearestResult, Point, Bounds } from 'ds-app/core';

export interface PointIndex<T> extends Container<T> {
  insert(point: Point, value: T): void;
  delete(point: Point, value?: T): boolean;
  search(bounds: Bounds): T[];
  nearest(point: Point, k?: number): NearestResult<T>[];
  range(point: Point, radius: number): NearestResult<T>[];
}

export interface PointIndexOptions {
  dimensions: number;
  metric?: (a: Point, b: Point) => number;
  leafSize?: number;
}

export interface SpatialHashOptions extends PointIndexOptions {
  cellSize?: number;
}
```

Shared members come from [`Container`](./00-common-contract.md#container).
This part uses point insertion; the shared
[`SpatialIndex`](./00-common-contract.md#spatial-index) contract, which inserts
bounding boxes, is used by R-trees in Part 20. `nearest` and `range` return
results sorted by distance with deterministic tie-breaking.

### Semantics

- `Point` is a fixed-length array of finite numbers; `dimensions` is fixed at
  construction and every point must match it.
- Duplicate points are allowed; `delete(point, value)` removes the matching
  value, otherwise the first occurrence.
- `search(bounds)` is an exact axis-aligned range query unless a structure is
  documented as approximate (Part 21).
- `range(point, radius)` uses the configured metric; the default is Euclidean.
- `validate()` checks node bounds, point membership, tree order, and size.

## Implementations and complexity

| Structure | Build | `insert` | `delete` | Orthogonal range | `nearest` | Space |
|-----------|-------|----------|----------|------------------|-----------|-------|
| `KdTree` | O(n log n) | O(log n) avg, O(n log n) worst | O(log n) avg, O(n log n) worst | O(n^{1-1/d} + k) balanced, O(n) unbalanced | O(log n) avg, O(n) worst | O(n) |
| `RangeTreeD` (d-dim) | O(n log^{d-1} n) | O(1) recorded, O(n log^{d-1} n) rebuild | O(1) recorded, rebuild | O(log^d n + k) | O(n) unless augmented | O(n log^{d-1} n) |
| `VantagePointTree` | O(n log n) worst | O(1) recorded, O(n log n) rebuild | O(1) recorded, rebuild | O(n) | O(log n) avg, O(n) worst | O(n) |
| `MetricTree` (balanced) | O(n log n) expected | O(1) recorded, rebuild | O(1) recorded, rebuild | O(n) | O(log n) avg, O(n) worst | O(n) |
| `BallTree` | O(n log n) avg | O(h) avg, O(n) worst | O(1) recorded, rebuild when tombstones dominate | O(n), pruned by ball-box distance | O(log n) avg, O(n) worst | O(n) |
| `CoverTree` | O(n·h) expected | O(h) expected | O(1) recorded, rebuild when tombstones dominate | O(n), pruned by ball-box distance | O(log n) avg, O(n) worst | O(n) |
| `SpatialHash` | O(n) | O(1) avg, O(n) worst | O(1) avg, O(n) worst | O(cells + k) avg, O(n) worst | O(n log k) | O(n + cells) |

Definitions: `n` points, `k` reported results, `d` dimensions, `h` structure
height, `cells` the number of hash cells enumerated by a query. Range-tree
bounds assume a balanced construction; `RangeTree` is primarily a static
structure and dynamic updates may rebuild affected subtrees. Vantage-point,
metric, ball, and cover trees are metric structures: they accelerate
`nearest` and radius queries, not orthogonal range queries.

The Phase 6 `RangeTreeD`, `VantagePointTree`, and `MetricTree` implementations
record mutations against the entry set and rebuild the index on the next
distance query, so the insertion and deletion rows report the constant-time
update record plus the amortized rebuild. `BallTree` and `CoverTree` insert
directly, tombstone deletions, and rebuild once tombstones dominate.

### Notes

- **kd-tree:** splits on one dimension per level at the median. Incremental
  insertion rebuilds the highest subtree on the insertion path whose larger
  child holds more than 3/4 of it (scapegoat style), so the height stays
  `O(log n)` for any insertion order. A random insertion order costs `O(log n)`
  on average; adversarial orders (sorted, clustered, or duplicated
  coordinates) trigger repeated subtree rebuilds, each `O(m log m)` for `m`
  rebuilt points, for an amortized `O(log² n)` per insert.
  `O(n^{1-1/d} + k)`, which is `O(√n + k)` in 2D, is the worst-case bound for
  orthogonal range reporting on a balanced tree (Lee and Wong); a tree degraded
  by unbalanced dynamic insertion can reach `O(n)`. Build uses introselect
  (median-of-three pivots with a median-of-medians fallback), which is linear
  worst case, so construction is `O(n log n)` worst case.
- **range tree:** a balanced tree on the first dimension with a range tree on
  each node's secondary structure. `RangeTreeD` is shared with
  [Part 17](./17-interval-segment-range-priority.md); fractional cascading
  reduces the query to `O(log^{d-1} n + k)`.
- **vantage-point tree:** partitions by distance to a vantage point; effective
  for high-dimensional metric data but degrades when distances concentrate.
  Equal distances stay in the inside subtree so the outside invariant is strict.
  Each node selects the median distance with a linear-worst-case introselect and
  splitting stops at depth `2·⌈log2(n+1)⌉ + 8` (deeper entries share a leaf
  bucket), so construction is `O(n log n)` worst case.
- **metric tree:** a balanced metric tree splits at a median pivot distance and
  prunes the near and far subtrees with the triangle-inequality bounds
  `d - r` and `d + r`. Entries that stay equidistant across every level
  (duplicates or cocircular sets) share a bucket. It is exact for any true
  metric, including discrete distances.
- **ball tree:** stores points in nested balls and splits between two far-apart
  poles found by farthest-point passes; each node is centered on the entry
  nearest the middle of the poles' diameter and keeps the exact covering radius,
  so construction needs only the metric. Bounding
  distances prune `nearest` and radius searches; box queries use the Euclidean
  ball-box bound.
- **cover tree:** a leveled hierarchy of nested covers (Beygelzimer, Kakade, and
  Langford) in the compressed explicit-level form with base 2: each distinct
  center is one node on an integer level `L` and belongs to every cover set
  `C_i` with `i <= L`. `validate()` checks the three invariants after every
  insert and delete: *nesting* (`C_i ⊆ C_{i-1}`: a child's level is strictly
  below its parent's), *covering* (a child on level `i` lies within `2^(i+1)`
  of its parent), and *separation* (two nodes of `C_i` are more than `2^i`
  apart). An insert puts the point under its nearest node whose `2^level`
  cover contains it, on the level just below `ceil(log2 d)`, which is the only
  level both invariants allow; a point outside the root's cover raises the
  root's level. Deletion tombstones the entry while its node keeps routing, so
  the invariants hold throughout, and the rebuild once tombstones dominate
  reinserts the live entries. Points at distance 0 from a center share its
  bucket. Each node stores its exact maximum descendant distance as its radius
  for exact pruning under any metric, plus its distance to its parent, which
  skips children without evaluating the metric. Insert and `nearest` costs
  depend on the data's expansion constant `c` (the classical bounds are
  `O(c^6 log n)` insertion and `O(c^12 log n)` nearest neighbour); levels span
  the whole double range, so coordinates from `1e-300` to `1e300` need no
  empty levels.
- **spatial hash:** maps fixed-size cells to buckets; performance depends on
  cell size and distribution. Long thin or clustered data can degrade to linear
  scans. A cell-count budget falls back to an exact linear scan for large boxes,
  and nearest-neighbour search is always linear.
- The `leafSize` option sets BallTree leaf capacity and defaults to 1. The other
  point indexes accept it for API compatibility; `SpatialHash` uses `cellSize`
  instead.

## Example

```js
import { BallTree, KdTree, SpatialHash } from 'ds-app/spatial';

const tree = new KdTree({ dimensions: 2 });
tree.insert([1, 2], 'a');
tree.insert([4, 5], 'b');
tree.insert([2, 8], 'c');

tree.search({ min: [0, 0], max: [3, 3] }); // ['a']
tree.nearest([3, 4], 1);                   // [{ value: 'b', distance: 1.41 }]
tree.validate();                           // true

const ball = new BallTree({ dimensions: 2, leafSize: 4 });
ball.build([[[1, 2], 'a'], [[4, 5], 'b'], [[2, 8], 'c']]);
ball.nearest([3, 4], 2); // ['b', 'a']

const hash = new SpatialHash({ dimensions: 2, cellSize: 4 });
hash.insert([1, 2], 'a');
hash.insert([4, 5], 'b');
hash.search({ min: [0, 0], max: [3, 3] }); // ['a']
```

## Conformance checklist

- Every index is differential-tested against a linear scan for range and
  nearest queries on random and clustered point sets.
- Dimensionality mismatches throw `RangeError`.
- Duplicate points and coincident coordinates are covered.
- `nearest(k)` returns at most `k` results sorted by distance, with stable ties.
- `validate()` detects an out-of-bounds point and a broken split invariant.
- Build and query are benchmarked for 2D, 3D, and a high-dimensional case.

## Phase 6 implementation coverage

`tests/unit/spatial.test.ts` covers the checklist for all seven indexes,
including duplicate-point ties, BallTree leaf buckets, CoverTree duplicate
buckets, SpatialHash cell boundaries, 2D and 3D queries, custom metrics,
serialization, malformed input, and deliberate structural corruption.
`npm run benchmark:phase6-spatial` reports 2D, 3D, and 4D build, k-NN,
box-search, and radius-query times against a linear scan.
