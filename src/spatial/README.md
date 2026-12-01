# spatial — kd-trees, ball trees, cover trees, and spatial hashing

Point indexes from Part 15. This phase ships `KdTree`, `RangeTreeD`,
`VantagePointTree`, `MetricTree` (a Burkhard-Keller tree, also exported as
`BKTree` and `BurkhardKellerTree`), `BallTree`, `CoverTree`, and `SpatialHash`.
Every implementation uses the shared `PointIndex<T>` contract and the `Point`,
`Bounds`, and `NearestResult` types from `ds-app/core`.

## Contract

```ts
interface PointIndex<T> extends Container<T> {
  readonly dimensions: number;
  readonly metric: Metric;
  insert(point: Point, value: T): void;
  delete(point: Point, value?: T): boolean;
  search(bounds: Bounds): T[];
  nearest(point: Point, k?: number): NearestResult<T>[];
  range(point: Point, radius: number): NearestResult<T>[];
  build(points: Iterable<readonly [Point, T]>): void;
}
```

Constructors take a `PointIndexOptions` object; `SpatialHash` additionally
accepts `cellSize`:

```ts
new KdTree<string>({ dimensions: 2 });
new RangeTreeD<string>({ dimensions: 3 });
new VantagePointTree<string>({ dimensions: 2, metric: manhattan });
new MetricTree<string>({ dimensions: 2 });
new BallTree<string>({ dimensions: 2, leafSize: 8 });
new CoverTree<string>({ dimensions: 2 });
new SpatialHash<string>({ dimensions: 2, cellSize: 4 });
```

- `dimensions` is required, must be a positive integer, and fixes the length of
  every point and bounds corner.
- `metric` defaults to Euclidean distance. Ball, cover, vantage-point, and
  metric-tree pruning uses the triangle inequality, so a supplied function must
  be a true metric. Kd-tree nearest and radius queries with a custom metric fall
  back to an exact linear scan because Euclidean split-plane bounds do not apply.
- `leafSize` sets the BallTree leaf bucket capacity and defaults to 1. Every
  other index accepts it for API compatibility; their nodes store one point and
  `SpatialHash` uses `cellSize` instead.
- `cellSize` sets the SpatialHash cell edge length and defaults to 1. It must be
  finite and positive and is preserved by serialization.
- `search(bounds)` is an exact axis-aligned closed-box query. Results are
  returned in insertion order.
- `nearest(point, k = 1)` returns at most `k` results sorted by increasing
  distance, with ties broken by insertion order.
- `range(point, radius)` returns every entry within the closed metric ball,
  sorted the same way.
- Duplicate points are allowed. `delete(point, value)` removes the first active
  matching value; `delete(point)` removes the first active matching point.
- `RangeTreeD` additionally supports the Part 17 orthogonal spelling
  `range(min, max)` and the `orthogonalRange(min, max)` alias. When the second
  argument is a number, `range` is the metric-radius form.
- `toArray()` and iteration yield active values in insertion order. Mutating an
  index invalidates a live snapshot iterator with `ConcurrentModificationError`.
- Invalid dimensions, non-finite coordinates, reversed bounds, negative radii,
  invalid cell sizes, malformed `k`, and `undefined` values throw `TypeError` or
  `RangeError`.

## Complexity

`n` entries, `k` reported results, `d` dimensions, `h` structure height, `c`
occupied hash cells.

| Operation | `KdTree` | `RangeTreeD` | `VantagePointTree` | `MetricTree` | `BallTree` | `CoverTree` | `SpatialHash` |
|-----------|----------|--------------|--------------------|--------------|------------|-------------|---------------|
| `build` | O(n log n) expected | O(n log^{d-1} n) | O(n log² n) expected | O(n·h) expected, O(n²) worst | O(n log n) expected | O(n·h) expected | O(n) |
| `insert` | O(log n) average, O(n) worst, plus periodic rebuild | O(1) recorded; rebuild on next query | O(1) recorded; rebuild on next query | O(1) recorded; rebuild on next query | O(h) average, O(n) worst | O(h) expected | O(1) average, O(n) worst |
| `delete` | O(log n) amortized, O(n) worst | O(1) recorded; rebuild on next query | O(1) recorded; rebuild on next query | O(1) recorded; rebuild on next query | O(1) recorded; rebuild when tombstones dominate | O(1) recorded; rebuild when tombstones dominate | O(1) average, O(n) worst |
| Box `search` | O(n^{1-1/d} + k) balanced | O(log^d n + k) | O(n) | O(n) | O(n), pruned by ball-box distance | O(n), pruned by ball-box distance | O(c + k) average, O(n) worst |
| `nearest` | O(log n) average, O(n) worst | O(n) | O(log n) average, O(n) worst | O(log n) average, O(n) worst | O(log n) average, O(n) worst | O(log n) average, O(n) worst | O(n log k) |
| Metric `range` | O(n) worst | O(n) | O(log n + k) average, O(n) worst | O(log n + k) average, O(n) worst | O(log n + k) average, O(n) worst | O(log n + k) average, O(n) worst | O(c + k) average Euclidean, O(n log n) custom |
| Space | O(n) | O(n log^{d-1} n) | O(n) | O(n) | O(n) | O(n) | O(n + c) |

The kd-tree keeps one point per node and splits on `depth % d`. Incremental
insertion triggers a balanced median rebuild as the tree grows; deleted entries
are tombstoned and rebuilt away once they dominate. The range tree, vantage-point
tree, and metric tree record mutations against the entry set and rebuild on the
next distance query; this keeps their structural invariants simple and exact at
the cost of an amortized rebuild after each batch of updates.

The ball tree stores up to `leafSize` entries per leaf and splits with the
farthest pair from the first entry, which works in any metric space. The cover
tree descends through children whose `2^level` cover contains a new point and
shares a bucket for exactly coincident points. Both store conservative cover
radii, tombstone deletions, and rebuild once tombstones dominate. SpatialHash
enumerates only the cells intersecting a box or a Euclidean bounding box; when
the cell enumeration would exceed the scan budget it falls back to an exact
linear scan. Its nearest-neighbour search is always linear because cell distance
is not a metric lower bound in arbitrary dimensions.

## Invariants

1. **kd-tree:** a node at depth `depth` splits on axis `depth % d`; every point
   in its left subtree has coordinate at most the split coordinate and every
   point in its right subtree has coordinate at least it. The active node count
   equals `size`, every stored point has `dimensions` finite coordinates, and
   every value is defined.
2. **range tree:** the primary tree is a balanced BST on its split dimension;
   each node's `min`/`max` box covers its whole subtree; left and right subtrees
   stay on their side of the split; every internal node carries a secondary range
   tree over its subtree entries; last-dimension nodes carry sorted arrays.
3. **vantage-point tree:** every point in an inside subtree is at distance at
   most the node radius from the vantage point, and every point in an outside
   subtree is strictly farther. Radii are finite and non-negative.
4. **metric tree:** each child is keyed by the exact distance from its parent
   pivot to every point in the child subtree, so triangle-inequality bounds never
   discard a valid result.
5. **ball tree:** every leaf entry lies within its node radius, every internal
   radius covers each child center plus the child radius, leaf buckets respect
   `leafSize` at insertion time, and the active count matches `size`.
6. **cover tree:** child levels are strictly below their parent, every bucket
   entry is coincident with its center, every child ball lies inside its parent
   radius, and the active count matches `size`.
7. **spatial hash:** every active entry is indexed by exactly one cell whose key
   is the quantized form of its point; cells never contain inactive, unknown, or
   duplicated entries.
8. Nearest and radius results are ordered by `(distance, insertion sequence)`;
   box results are ordered by insertion sequence.

`validate()` checks the size counter, stored points and values, and the
structure-specific invariants above. It returns the first failure as a string
and never mutates the index. For the lazily rebuilt structures it validates the
entry set while a rebuild is pending and the full tree once it is built.
`KdTree` validation is O(n·d); `RangeTreeD` validation is O(n log^{d-1} n)
because it verifies every secondary structure. The vantage-point, metric,
ball-tree, and cover-tree checks re-verify ancestor distance constraints, so
they cost O(n·h) on a balanced tree and O(n²) in the worst case.
`SpatialHash` validation is O(n).

## Serialization

Every index serializes to the shared shape; `SpatialHash` adds `cellSize`:

```json
{
  "type": "KdTree",
  "version": 1,
  "dimensions": 2,
  "entries": [[[1, 2], "a"], [[4, 5], "b"]]
}
```

```json
{
  "type": "SpatialHash",
  "version": 1,
  "dimensions": 2,
  "cellSize": 4,
  "entries": [[[1, 2], "a"]]
}
```

Metrics are functions and are not serialized. `deserialize(json, options?)`
rebuilds the index; pass the same `metric` through `options` when it is not
Euclidean. Supplying `options.dimensions` or `options.cellSize` that differs from
the payload throws `TypeError`. Malformed payloads never produce a partially
populated index.

## Example

```js
import {
  BallTree,
  CoverTree,
  KdTree,
  MetricTree,
  RangeTreeD,
  SpatialHash,
} from 'ds-app/spatial';

const kd = new KdTree({ dimensions: 2 });
kd.insert([1, 2], 'a');
kd.insert([4, 5], 'b');
kd.insert([2, 8], 'c');

kd.search({ min: [0, 0], max: [3, 3] }); // ['a']
kd.nearest([3, 4], 1);                   // [{ value: 'b', distance: Math.SQRT2 }]
kd.validate();                           // true

const ball = new BallTree({ dimensions: 2, leafSize: 4 });
ball.build([[[1, 2], 'a'], [[4, 5], 'b'], [[2, 8], 'c']]);
ball.nearest([3, 4], 2);                 // [{ value: 'b', ... }, { value: 'a', ... }]

const cover = new CoverTree({ dimensions: 2 });
cover.build([[[1, 2], 'a'], [[4, 5], 'b'], [[2, 8], 'c']]);
cover.range([3, 4], 2);                  // [{ value: 'b', distance: Math.SQRT2 }]

const range = new RangeTreeD({ dimensions: 2 });
range.build([[[1, 2], 'a'], [[4, 5], 'b'], [[2, 8], 'c']]);
range.search({ min: [0, 0], max: [3, 3] }); // ['a']
range.range([0, 0], [3, 3]);                // ['a']

const metric = new MetricTree({ dimensions: 2 });
metric.insert([0, 0], 'origin');
metric.nearest([1, 0], 1); // [{ value: 'origin', distance: 1 }]

const hash = new SpatialHash({ dimensions: 2, cellSize: 4 });
hash.insert([1, 2], 'a');
hash.insert([4, 5], 'b');
hash.search({ min: [0, 0], max: [3, 3] }); // ['a']
hash.range([3, 4], 2);                     // [{ value: 'b', distance: Math.SQRT2 }]
```

## Testing and benchmarks

- `tests/unit/spatial.test.ts` runs one shared contract suite over all seven
  indexes, randomized differential checks against a linear model, duplicate
  points and insertion-order ties, 2D and 3D searches, custom metrics, ball-tree
  leaf buckets, cover-tree duplicate buckets, hash cell boundaries, malformed
  arguments and payloads, serialization round trips, and deliberate structural
  corruption for `validate()`.
- `npm run benchmark:phase6-spatial` compares build, k-NN, box-search, and
  radius-query times for 2D and 3D point sets against a linear scan.

## Deferred Phase 6 work

Parts 15, 16, 17, and 18 are complete. Parts 19-21 — `bsp`, `r-trees`, and
`approximate` — remain deferred to later Phase 6 work. Part 16 `pslg` ships in
`src/pslg/`, Part 17 `interval-trees` ships in `src/interval-trees/`, and Part 18
`quadtrees` ships in `src/quadtrees/`.
