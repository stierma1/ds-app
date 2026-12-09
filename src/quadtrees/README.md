# quadtrees — point, PR, and linear quadtrees plus octrees

Space-decomposition point indexes from Part 18. This module ships four structures:

- `PointQuadtree` — one pivot point per node; quadrants split at that point. Deleting a pivot
  never rebuilds its subtree (see Invariants).
- `PRQuadtree` — bucket PR quadtree: the fixed region is split into four equal quadrants when a
  leaf exceeds `leafCapacity` (1 gives the classic PR quadtree), and siblings merge back after
  deletions. It replaces the former `RegionQuadtree`, which ran the identical algorithm under
  another name (see Serialization for its legacy payloads).
- `LinearQuadtree` — occupied leaves stored as Morton-coded cells in a code-to-bucket map; the
  ascending code order is materialized lazily.
- `Octree` — the three-dimensional analogue with eight octant children.

Raster (image) region quadtrees are not provided; every structure here indexes points.
Every structure implements the shared `Quadtree<T>` contract. A quadtree is a
`PointIndex<T>` with a fixed closed universe, a bounded subdivision depth, and a
leaf bucket capacity.

## Contract

```ts
interface QuadtreeOptions {
  dimensions: 2 | 3;
  bounds: Bounds;
  maxDepth?: number;      // default 16
  leafCapacity?: number;  // default 4
  metric?: Metric;        // default Euclidean
}

interface Quadtree<T> extends PointIndex<T> {
  readonly bounds: Bounds;
  readonly maxDepth: number;
  readonly leafCapacity: number;
  readonly depth: number;
}
```

Constructors take a `QuadtreeOptions` object. `PointQuadtree`,
`PRQuadtree`, and `LinearQuadtree` require `dimensions: 2`; `Octree` requires
`dimensions: 3`.

```ts
new PointQuadtree<string>({ dimensions: 2, bounds, maxDepth: 10 });
new PRQuadtree<string>({ dimensions: 2, bounds, leafCapacity: 8 });
new LinearQuadtree<string>({ dimensions: 2, bounds });
new Octree<string>({ dimensions: 3, bounds3d });
```

### Semantics

- The universe is the closed box supplied at construction. `insert` and `build`
  throw `RangeError` for any point outside it; boundary points are included.
- `maxDepth` is an integer from `0` to `30` and bounds subdivision. A leaf that
  cannot split further keeps every point it receives, so duplicate or collinear
  distributions terminate.
- `leafCapacity` is a positive integer. PR-quadtree and octree leaves split when an
  insertion would exceed it; the point quadtree splits at its pivot and uses a
  duplicate/overflow bucket only when `maxDepth` is reached.
- `search(bounds)` is an exact closed orthogonal query and returns values in
  insertion order.
- `nearest(point, k = 1)` returns at most `k` results sorted by increasing
  distance, with ties broken by insertion order. `range(point, radius)` returns
  every entry within the closed metric ball in the same order.
- Duplicate points are allowed. `delete(point, value)` removes the first active
  matching value; `delete(point)` removes the first active matching point.
- `toArray()` and iteration yield active values in insertion order. Mutating a
  tree invalidates a live snapshot iterator with `ConcurrentModificationError`.
- The deepest occupied cell depth is exposed as `depth`; an empty tree reports
  `0`. It is computed by a walk over the nodes (O(nodes)); the linear quadtree
  answers in O(1) because every cell sits at `maxDepth`.
- The `LinearQuadtree` resolves the universe at `maxDepth` bits per axis and
  ignores `leafCapacity`. Its cells live in a code-to-bucket map;
  `codesInOrder()` returns them in ascending Morton-code order (re-sorted in
  O(c log c) only after the cell set changed), and `mortonCode(point)` exposes
  the encoding. Its public query results match the
  pointer-based variants.

## Complexity

`n` entries, `k` reported results, `d` dimensions, `h` occupied tree depth.

| Structure | `insert` | `delete` | Region query | `nearest` | Space |
|-----------|----------|----------|--------------|-----------|-------|
| `PointQuadtree` | O(h) average, O(n) worst | O(h + b) amortized, O(n) worst | O(h + n^0.56 + k) average, O(n) worst | O(n) worst | O(n) |
| `PRQuadtree` | O(h) average, O(n) worst | O(h) average, O(n) worst | O(h + n^{1-1/d} + k) average, O(n) worst | O(n) worst | O(n) |
| `LinearQuadtree` | O(1) average | O(bucket) | O(c + k) | O(c + bucket) | O(n + c) |
| `Octree` | O(h) average, O(n) worst | O(h) average, O(n) worst | O(h + n^{2/3} + k) average, O(n) worst | O(n) worst | O(n) |

`c` is the number of occupied cells, `b` a bucket's size, and `h <= maxDepth`.
Region-query averages assume uniformly distributed points (random insertion order for the
point quadtree). A box search visits every cell its box intersects: O(h) on the way down, cells
holding reported points (O(k)), and cells the box boundary crosses without reporting anything.
That last term is n^{1-1/d} for the bucket trees and the partial-match exponent
(√17 − 3)/2 ≈ 0.56 for the point quadtree, and long thin boxes reach it; boxes of bounded aspect
ratio cost O(h + k). Measured on uniform data (200 random queries each, `leafCapacity` 4):
square/cube boxes with sides from 0.1% to 50% of the universe visit at most ≈ 3·(k + h) nodes
at every n from 1k to 256k in all three pointer trees, while a full-width slab of thickness 1e-9 (k ≈ 0) visits ≈ 1.37·√n nodes in the PR
quadtree (43 at n = 1k, 693 at 256k), ≈ 1.0–1.3·n^{2/3} in the octree, and ≈ 2.2–3.1·√n in the
point quadtree.
Nearest-neighbour and radius search use the cell-to-query distance as a lower
bound for Euclidean queries and fall back to an exact linear scan for a custom
metric. The box distance is computed in a scaled, allocation-free form, and the
pruning slack is purely relative (about 2^-40 of the compared distances, plus a
few subnormal ulps), so pruning works identically in universes from subnormal
size to 1e308; reported results always use the exact closed predicate. The
linear quadtree's queries measure every occupied cell because Morton cells are not
range-separable by ordinary coordinate order; `nearest` then visits cells in
increasing box distance through an O(c)-heapified queue and stops at the first
prunable cell, so it scans O(c) cell boxes plus the buckets that can still hold a
result, independent of the order in which cells were created. Bucket-tree cell
midpoints are computed as `min + (max - min) / 2` (or `min / 2 + max / 2` when the
span overflows), so a universe such as `[1e308, 1.7e308]` still splits evenly.

## Invariants

1. Every stored point and every cell lies inside the construction universe.
2. A node depth is at most `maxDepth`; a node below `maxDepth` splits rather
   than holding more than `leafCapacity` entries in a PR quadtree or octree.
3. Internal PR/octree nodes hold no entries; child cells are exactly the
   `2^d` equal halves of their parent. The point quadtree splits at its pivot
   point and keeps coincident points in a duplicate bucket.
4. The active entry count equals `size`, and the shared entry list is compacted
   once tombstones reach the live count. PR/octree leaves hold only live
   entries and merge back after deletions, so every internal node holds more than
   `leafCapacity` live entries. A deleted point-quadtree pivot is
   replaced by a coincident duplicate or, at `maxDepth`, an overflow entry;
   otherwise it stays as an unreported "ghost" pivot that only routes its live
   children, is revived by an equal insert, and is dropped when its subtree
   empties. Ghosts never exceed `max(32, size)`: past that the tree is rebuilt,
   which is O(n·h) charged to at least `size` deletions.
5. Linear quadtree cells are unique, non-empty, sorted by strictly increasing
   Morton code, and every entry re-encodes to its cell's code.
6. Query results are ordered by `(distance, insertion sequence)` for nearest and
   radius queries and by insertion sequence for region queries.

`validate()` checks the size counter, stored points, universe containment, cell
bounds (the root cell must equal the universe), recorded node depths, depth limits,
child counts, parent/child consistency, leaf occupancy, merged subdivisions (no
internal node with `leafCapacity` or fewer entries), exact routing (cells are
half-open: a point on a split plane must sit in the high-side cell), entry identity
(each live entry stored exactly once and nothing else stored),
ghost pivots (each must still have children and hold no entries, and their count
must match), and the linear code index (a stale cached order is checked against
a fresh sort rather than refreshed). It returns the first failure as a string and never mutates
the structure.

## Serialization

Every structure serializes its active entries in insertion order together with
the universe and subdivision limits:

```json
{
  "type": "PRQuadtree",
  "version": 1,
  "dimensions": 2,
  "bounds": { "min": [0, 0], "max": [16, 16] },
  "maxDepth": 16,
  "leafCapacity": 4,
  "entries": [[[2, 3], "a"], [[10, 10], "b"]]
}
```

Metrics are functions and are not serialized. `deserialize(json, options?)`
validates the payload and rebuilds the structure in insertion order. A
conflicting `options.dimensions` throws `TypeError`; `bounds`, `maxDepth`, and
`leafCapacity` may be overridden. `PRQuadtree.deserialize` also accepts the legacy
`"RegionQuadtree"` tag written by the removed class (same payload shape) and rebuilds it as a
PR quadtree, which re-serializes as `"PRQuadtree"`; every other class rejects foreign tags. Malformed payloads never produce a partially
populated tree.

## Example

```js
import { Octree, PRQuadtree } from 'ds-app/quadtrees';

const tree = new PRQuadtree({
  dimensions: 2,
  bounds: { min: [0, 0], max: [16, 16] },
});
tree.insert([2, 3], 'a');
tree.insert([10, 10], 'b');

tree.search({ min: [0, 0], max: [4, 4] }); // ['a']
tree.nearest([9, 9], 1);                   // [{ value: 'b', distance: Math.SQRT2 }]
tree.validate();                           // true

const octree = new Octree({
  dimensions: 3,
  bounds: { min: [0, 0, 0], max: [8, 8, 8] },
});
octree.insert([1, 2, 3], 'near');
octree.nearest([0, 0, 0], 1); // [{ value: 'near', distance: Math.sqrt(14) }]
```

## Testing and benchmarks

- `tests/unit/quadtrees.test.ts` runs one shared contract suite over all four
  structures, randomized differential checks against a linear model in 2D and
  3D, duplicate and collinear distributions at a depth limit, linear-versus-PR
  parity, malformed options and payloads, serialization round trips, custom
  metrics, and deliberate structural corruption for `validate()`.
- `npm run benchmark:phase6-quadtrees` compares build, k-NN, and box-search
  times against a linear scan for 2D quadtrees and the octree.
