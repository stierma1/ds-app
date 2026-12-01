# quadtrees — region, point, PR, and linear quadtrees plus octrees

Space-decomposition point indexes from Part 18. This module ships five structures:

- `RegionQuadtree` — bucket leaves with uniform-sibling compression after deletion.
- `PointQuadtree` — one pivot point per node; quadrants split at that point.
- `PRQuadtree` — the fixed region is split into four equal quadrants on leaf overflow.
- `LinearQuadtree` — occupied leaves stored as Morton-coded cells in a sorted code index.
- `Octree` — the three-dimensional analogue with eight octant children.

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

Constructors take a `QuadtreeOptions` object. `RegionQuadtree`, `PointQuadtree`,
`PRQuadtree`, and `LinearQuadtree` require `dimensions: 2`; `Octree` requires
`dimensions: 3`.

```ts
new RegionQuadtree<string>({ dimensions: 2, bounds });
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
- `leafCapacity` is a positive integer. Region and PR leaves split when an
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
  `0`.
- The `LinearQuadtree` resolves the universe at `maxDepth` bits per axis. Its
  cells are stored in ascending Morton-code order, and `mortonCode(point)` /
  `codesInOrder()` expose the encoding. Its public query results match the
  pointer-based variants.

## Complexity

`n` entries, `k` reported results, `d` dimensions, `h` occupied tree depth.

| Structure | `insert` | `delete` | Region query | `nearest` | Space |
|-----------|----------|----------|--------------|-----------|-------|
| `RegionQuadtree` | O(h) average, O(n) worst | O(h) average, O(n) worst | O(n^{1-1/d} + k) balanced, O(n) worst | O(n) worst | O(n + cells) |
| `PointQuadtree` | O(h) average, O(n) worst | O(h) average, O(n) worst | O(h + k) average, O(n) worst | O(n) worst | O(n) |
| `PRQuadtree` | O(h) average, O(n) worst | O(h) average, O(n) worst | O(n^{1-1/d} + k) balanced, O(n) worst | O(n) worst | O(n) |
| `LinearQuadtree` | O(log c + n) code-index insertion | O(log c + bucket) | O(c + k) | O(c + bucket) | O(n + c) |
| `Octree` | O(h) average, O(n) worst | O(h) average, O(n) worst | O(n^{2/3} + k) balanced, O(n) worst | O(n) worst | O(n) |

`c` is the number of occupied cells and `h <= maxDepth`. Nearest-neighbour
search uses cell-to-query distance as a lower bound for Euclidean queries and
falls back to an exact linear scan for a custom metric. The linear quadtree's
cell index is sorted for deterministic serialization and code-range inspection;
its queries still need to visit candidate cells because Morton cells are not
range-separable by ordinary coordinate order.

## Invariants

1. Every stored point and every cell lies inside the construction universe.
2. A node depth is at most `maxDepth`; a node below `maxDepth` splits rather
   than holding more than `leafCapacity` entries in a region or PR quadtree.
3. Internal region/PR/octree nodes hold no entries; child cells are exactly the
   `2^d` equal halves of their parent. The point quadtree splits at its pivot
   point and keeps coincident points in a duplicate bucket.
4. The active entry count equals `size`. Deleted entries are removed from the
   tree, not left as visible tombstones.
5. Linear quadtree cells are unique, non-empty, sorted by strictly increasing
   Morton code, and every entry re-encodes to its cell's code.
6. Query results are ordered by `(distance, insertion sequence)` for nearest and
   radius queries and by insertion sequence for region queries.

`validate()` checks the size counter, stored points, universe containment, cell
bounds, depth limits, child counts, parent/child consistency, leaf occupancy, and
the linear code index. It returns the first failure as a string and never mutates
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
`leafCapacity` may be overridden. Malformed payloads never produce a partially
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

- `tests/unit/quadtrees.test.ts` runs one shared contract suite over all five
  structures, randomized differential checks against a linear model in 2D and
  3D, duplicate and collinear distributions at a depth limit, linear-versus-PR
  parity, malformed options and payloads, serialization round trips, custom
  metrics, and deliberate structural corruption for `validate()`.
- `npm run benchmark:phase6-quadtrees` compares build, k-NN, and box-search
  times against a linear scan for 2D quadtrees and the octree.
