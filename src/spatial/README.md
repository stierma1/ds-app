# spatial — kd-trees, ball trees, cover trees, and spatial hashing

Point indexes from Part 15. This phase ships `KdTree`, `RangeTreeD`,
`VantagePointTree`, `MetricTree` (a balanced median-split metric tree; it is not a
Burkhard–Keller tree, so no `BKTree` alias is exported), `BallTree`, `CoverTree`, and
`SpatialHash`.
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
| `build` | O(n log n) worst case | O(n log^{d-1} n) | O(n log n) worst case | O(n log n) expected | O(n log n) expected | O(n·h) expected | O(n) |
| `insert` | O(log n) average (random order), O(log² n) amortized for adversarial orders, O(n log n) worst for one insert that rebuilds the root | O(1) recorded; rebuild on next query | O(1) recorded; rebuild on next query | O(1) recorded; rebuild on next query | O(h) average, O(n) worst | O(h) expected | O(1) average, O(n) worst |
| `delete` | O(log n) amortized, O(n log n) worst (the tombstone rebuild) | O(1) recorded; rebuild on next query | O(1) recorded; rebuild on next query | O(1) recorded; rebuild on next query | O(1) recorded; rebuild when tombstones dominate | O(1) recorded; rebuild when tombstones dominate | O(1) average, O(n) worst |
| Box `search` | O(n^{1-1/d} + k) balanced | O(log^d n + k) | O(n) | O(n) | O(n), pruned by ball-box distance | O(n), pruned by ball-box distance | O(c + k) average, O(n) worst |
| `nearest` | O(log n) average, O(n) worst | O(n) | O(log n) average, O(n) worst | O(log n) average, O(n) worst | O(log n) average, O(n) worst | O(log n) average, O(n) worst | O(n log k) |
| Metric `range` | O(n) worst | O(n) | O(log n + k) average, O(n) worst | O(log n + k) average, O(n) worst | O(log n + k) average, O(n) worst | O(log n + k) average, O(n) worst | O(c + k) average Euclidean, O(n log n) custom |
| Space | O(n) | O(n log^{d-1} n) | O(n) | O(n) | O(n) | O(n) | O(n + c) |

The kd-tree keeps one point per node and splits on `depth % d`. Incremental
insertion rebuilds the highest unbalanced subtree on the insertion path
(scapegoat style), so the height stays logarithmic for sorted or duplicate
loads. Measured with that rebuild, a random insertion order costs O(log n) per
insert on average (about 1.35·log2 n coordinate comparisons and one rebuilt
point per insert from 10k to 640k points), while sorted, clustered, or
duplicated sequences rebuild subtrees repeatedly: each rebuild of `m` points
costs O(m log m) median selection, and the rebuilt points per insert grow by
about one per doubling of `n`, so such sequences cost O(log² n) amortized per
insert. Deleted entries are tombstoned and rebuilt away once they dominate. The range tree, vantage-point
tree, and metric tree record mutations against the entry set and rebuild on the
next distance query; this keeps their structural invariants simple and exact at
the cost of an amortized rebuild after each batch of updates. Vantage-point
and metric trees select the median pivot distance with a linear-worst-case
introselect (O(n log n) worst-case construction) and stop splitting at depth `2·⌈log2(n+1)⌉ + 8`, keeping the
remaining entries in a leaf bucket, so adversarial inputs such as a duplicated
orthonormal basis cannot build an O(n)-deep chain.

Every index deletes through an exact-coordinate map whose buckets keep an
insertion-ordered queue plus one queue per value, so `delete(point)` and
`delete(point, value)` cost O(d) amortized however many duplicates share the
coordinate; tombstoned entries are compacted from the shared entry list once
they number at least the live count, which is O(1) amortized per delete.
Linear-scan k-NN (`RangeTreeD`, `SpatialHash`, and custom metrics, including
`KdTree` with a custom metric) keeps a bounded max-heap, so it costs
O(n log k + k log k). Median-split builds (kd-tree, range tree, vantage-point and
metric trees, ball-tree fallback) use an introselect whose median-of-medians
fallback makes selection O(n) worst case.

Pruning never trusts a distance that overflowed to `Infinity` (coordinates near
±1.8e308): such a node yields no lower bound and is visited, and `validate()`
accepts an `Infinity` radius as a valid (if useless) cover.

`euclideanDistance` sums the squared differences in ascending order, so a
distance depends only on the multiset of coordinate differences and permuted
coordinates give bit-identical distances. When the sum overflows or falls below
the smallest normal double, the differences are rescaled by the largest one
first, so distances stay accurate from subnormal to near-maximal coordinates.

The ball tree stores up to `leafSize` entries per leaf and splits between two
far-apart poles (`a` farthest from the first entry, `b` farthest from `a`), which
works in any metric space: each entry joins the nearer pole unless that leaves
one side with more than 95% of the entries, in which case the entries are
divided at the median of `d(a, x) - d(b, x)`. A node's center is the entry
minimizing `max(d(a, x), d(b, x))` and its radius is the exact maximum distance
to any entry of its subtree. Insertion descends to the nearest leaf, growing the
radius of every node on the path, and rebuilds the highest ancestor whose larger
child exceeds that 95% share; the whole tree is rebuilt each time the size
doubles (O(log n) amortized per insert), so centers chosen early keep describing
the data. The cover tree is the compressed explicit-level cover tree of
Beygelzimer, Kakade, and Langford with base 2 (see invariant 6). An insert finds
the nearest node whose `2^level` cover contains the point with a radius-pruned
search, attaches the point under it on the level just below `ceil(log2 d)` (the
only level that keeps both covering and separation), raises the root's level
when the point lies outside the root's cover, and grows each ancestor's radius
to the exact maximum descendant distance. Every node also caches its exact
distance to its parent, so searches skip a child whose ball
`|d(q, parent) - d(parent, child)| - radius` cannot reach without evaluating
the metric. Points at distance 0 from a center share its bucket. Both trees
tombstone deletions and rebuild once tombstones dominate; a tombstoned cover-tree
center keeps routing, so the invariants hold between rebuilds, and the rebuild
reinserts the live entries. SpatialHash
enumerates only the cells intersecting a box or a Euclidean bounding box; when
the box spans more cells than there are stored entries (or more than the 200k
cell budget) it falls back to an exact linear scan, so a query costs
O(min(cells, n) + k). Its nearest-neighbour search is always linear because cell distance
is not a metric lower bound in arbitrary dimensions.

## Invariants

1. **kd-tree:** a node at depth `depth` splits on axis `depth % d`; every point
   in its left subtree has coordinate at most the split coordinate and every
   point in its right subtree has coordinate at least it. The active node count
   equals `size`, every stored point has `dimensions` finite coordinates, and
   every value is defined.
2. **range tree:** the primary tree is a balanced BST on its split dimension;
   each node's `min`/`max` box covers its whole subtree; left and right subtrees
   stay on their side of the split; nodes on coordinates `0 .. d-3` carry a
   secondary range tree, nodes on coordinate `d-2` carry their subtree sorted by
   the last coordinate, and a 1-D index stores no auxiliary arrays (O(n) space).
3. **vantage-point tree:** every point in an inside subtree is at distance at
   most the node radius from the vantage point, and every point in an outside
   subtree is strictly farther. Radii are finite and non-negative. A leaf may
   keep a bucket of entries within its radius (all equidistant, or cut off by
   the depth limit); a node never has both a bucket and children.
4. **metric tree:** the inside child holds points at distance at most the
   pivot's split radius and the outside child holds points beyond it; entries
   that remain equidistant across a level (or reach the depth limit) share a leaf
   bucket within the pivot radius, and triangle-inequality bounds never discard a
   valid result.
5. **ball tree:** every stored entry lies within the radius of its leaf and of
   every ancestor, leaf buckets respect `leafSize` at insertion time, and every
   node's stored count matches its subtree.
6. **cover tree:** base 2, levels are integers in [-1075, 1024] (so `2^level`
   spans 0 to Infinity and any double distance has a level), and the cover set
   `C_i` is every node on level `>= i`. *Nesting:* `C_i ⊆ C_{i-1}`, i.e. every
   child's level is strictly below its parent's. *Covering:* a child on level
   `i` lies within `2^(i+1)` of its parent. *Separation:* any two nodes of `C_i`
   are more than `2^i` apart. Every bucket entry is at distance 0 from its
   center, every node lies within the radius of each ancestor, leaves have
   radius 0, and each cached parent distance and parent link is exact.
7. **spatial hash:** every active entry is indexed by exactly one cell whose key
   is the quantized form of its point; cells never contain inactive, unknown, or
   duplicated entries.
8. Nearest and radius results are ordered by `(distance, insertion sequence)`;
   box results are ordered by insertion sequence.
9. **membership (every tree):** the live entries a structure stores are exactly
   the index's live entries, each stored once; range-tree sorted arrays are the
   merge of their children's arrays, and each secondary tree indexes exactly its
   node's subtree. The shared exact-coordinate delete index files every live
   entry once under its own coordinates and value, and entries stay in strictly
   increasing insertion order.

`validate()` checks the size counter, stored points and values, and the
structure-specific invariants above. It returns the first failure as a string
and never mutates the index. For the lazily rebuilt structures it validates the
entry set while a rebuild is pending and the full tree once it is built.
`KdTree` validation is O(n·d); `RangeTreeD` validation is O(n log^{d-1} n)
because it verifies every secondary structure and sorted array. The vantage-point, metric,
ball-tree, and cover-tree checks re-verify ancestor distance constraints, so
they cost O(n·h) on a balanced tree and O(n²) in the worst case; the cover
tree adds a separation check per node, a radius-pruned search over the nodes on
its level or above (O(n²) worst case, near O(n log n) on low-dimensional data).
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

## Phase 6 status

Part 15 is implemented as described above. The other Phase 6 parts ship as
separate modules (Part 16 `src/pslg/`, Part 17 `src/interval-trees/`, Part 18
`src/quadtrees/`, Part 19 `src/bsp/`, Part 20 `src/r-trees/`, Part 21
`src/approximate/`); see their own READMEs and `docs/api/` parts for their status.
