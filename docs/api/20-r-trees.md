# Part 20 — R Trees

**Module:** `ds-app/r-trees` · **Source:** `src/r-trees/` · **Status:** done

## Scope

Balanced bounding-box indexes for rectangles in `d` dimensions: R-trees,
R+-trees, R*-trees, Hilbert R-trees, and STR bulk loading. They support
insertion, deletion, window queries, and nearest-neighbor search. The
bounding-volume hierarchy (BVH) is the build-once, traverse-often variant
used by ray tracing (A6) and collision broad phases (A8).

The module ships `RTree` (quadratic, linear, and R\* splits), `RPlusTree`,
`RStarTree`, `HilbertRTree`, the packed `STRTree`, and `BVH`.

## Common API

```ts
import type { Bounds, NearestResult, Point, SpatialIndex } from 'ds-app/core';

export interface RTreeOptions {
  dimensions: number;
  maxEntries?: number;
  minEntries?: number;
  split?: 'quadratic' | 'linear' | 'rstar';
}

export interface RTree<T> extends SpatialIndex<T> {
  readonly dimensions: number;
  readonly maxEntries: number;
  readonly minEntries: number;
  readonly split: 'quadratic' | 'linear' | 'rstar';
  readonly height: number;
  bulkLoad(entries: Iterable<readonly [Bounds, T]>): void;
  build(entries: Iterable<readonly [Bounds, T]>): void;
  nearest(point: Point, k?: number): NearestResult<T>[];
  range(point: Point, radius: number): NearestResult<T>[];
}

// RPlusTree, RStarTree, and HilbertRTree take { dimensions, maxEntries?,
// minEntries? } and expose the RTree surface without `split`.

export interface STRTreeOptions {
  dimensions: number;
  maxEntries?: number;
}

export interface STRTree<T> extends SpatialIndex<T> {
  readonly dimensions: number;
  readonly maxEntries: number;
  readonly height: number;
  bulkLoad(entries: Iterable<readonly [Bounds, T]>): void;
  build(entries: Iterable<readonly [Bounds, T]>): void;
  nearest(point: Point, k?: number): NearestResult<T>[];
  range(point: Point, radius: number): NearestResult<T>[];
}

export interface BVHOptions {
  dimensions: number;
  build?: 'sah' | 'median' | 'lbvh';
  leafSize?: number;
}

export interface RayHit<T> {
  value: T;
  tMin: number;
  tMax: number;
}

export interface BVH<T> extends SpatialIndex<T> {
  readonly dimensions: number;
  readonly buildMethod: 'sah' | 'median' | 'lbvh';
  readonly leafSize: number;
  readonly height: number;
  build(entries: Iterable<readonly [Bounds, T]>): void;
  refit(entries: Iterable<readonly [Bounds, T]>): void;
  raycast(origin: Point, direction: Point, maxDistance?: number): RayHit<T>[];
  overlaps(other: BVH<T>): Array<[T, T]>;
  selfOverlaps(): Array<[T, T]>;
}
```

Shared members come from [`Container`](./00-common-contract.md#container); the
`insert/delete/search/nearest` surface comes from
[`SpatialIndex`](./00-common-contract.md#spatial-index).

### Semantics

- `maxEntries` is the node capacity `B` (default 8, at least 2); `minEntries`
  is the minimum fill `m` (default `ceil(B/2)`, between 1 and `ceil(B/2)`).
  When `B >= 3`, every split group holds at least two items even if `m` is 1, so
  repeated splits cannot build a chain of single-child nodes. With `B = 2` a
  split of three items must be 1 + 2, so the height is not logarithmic in the
  worst case (nested boxes reach height `n - 1`).
- `insert` takes a closed bounding box and a value; `undefined` values throw
  `TypeError`. `delete(bounds, value)` removes the earliest inserted entry with
  exactly equal bounds and the same value (`===`), or the earliest entry with
  equal bounds when `value` is omitted.
- `search` returns values whose boxes intersect the closed query box, in
  insertion order.
- `nearest(point, k = 1)` returns up to `k` values sorted by Euclidean distance
  from the point to each entry's **box** (zero inside), ties in insertion
  order. `range(point, radius)` returns every box within the closed radius,
  ordered the same way.
- `bulkLoad` (alias `build`) replaces the contents, requires no sorted input,
  and validates the whole input first, so a failed load changes nothing.
- Iteration, `toArray`, `size`, and serialization count each logical entry
  once in insertion order, even when an R+-tree stores physical copies.
- `validate()` checks node occupancy, subtree containment (exact MBRs), equal
  leaf depth, and size, plus the variant invariants below.

**`RTree`** descends by least MBR area enlargement and splits overfull nodes
with Guttman's quadratic or linear split, or with the R\* split
(`split: 'rstar'`, the `RStarTree` split without forced reinsertion).
Deletion dissolves underfull nodes and, as in Guttman's CondenseTree, reinserts
the entries of a dissolved leaf and the children of a dissolved internal node
as whole subtrees at their own level (`RStarTree` and `HilbertRTree` do the
same). `bulkLoad`
packs with Sort-Tile-Recursive tiling, and the tree stays fully dynamic.

**`RPlusTree`** (Sellis, Roussopoulos, and Faloutsos) forbids overlap:

- Every node owns a closed region of space (the root owns all of space), and
  the children's regions tile the parent's region without interior overlap.
  Sibling MBRs, which are the node contents clipped to the node's region,
  therefore never overlap, and a point query away from region boundaries
  follows a single root-to-leaf path.
- A box is stored in every leaf whose region it intersects. Searches
  deduplicate the copies, so results list each logical entry once.
- An overfull leaf is cut by the axis-aligned plane, strictly between two box
  coordinates, that keeps both sides within `B`, then copies the fewest boxes,
  then balances the sides. A cut may copy at most a quarter of the leaf's
  boxes. A leaf with no legal cut stays oversized; this is always the case when
  its boxes share a common point. The limit bounds the copy blow-up of heavily
  overlapping data.
- An overfull internal node is cut along a child-region boundary. A boundary
  that crosses no child always exists, because the child regions form a
  guillotine tiling, and the code always picks one. A crossing child would be
  split down to its leaves (downward split propagation), so all leaves stay at
  one depth.
- Deletion removes every copy and re-examines the leaves it touched. Disjoint
  regions cannot guarantee a minimum fill, so `minEntries` is accepted and
  reported for interface compatibility but not enforced. As Sellis et al.
  prescribe, the tree is reorganized periodically: once the deletions since the
  last reorganization reach half of the entries present then or inserted since,
  it is rebuilt from the live entries.
- `bulkLoad` inserts the entries in Sort-Tile-Recursive order, which keeps each
  insertion local.
- `validate()` additionally checks that the root region is all of space, that
  child regions tile each parent as a guillotine partition, that every copy
  lies in a leaf whose region it meets, that every entry is stored in every leaf
  whose region it meets, and that only leaves without a legal cut exceed `B`.

**`RStarTree`** stores each entry once:

- Insertion descends by least overlap enlargement at the leaf-parent level and
  least area enlargement above it.
- A first overflow at a non-root level removes the 30% of entries or children
  farthest from the node center and reinserts them at the same level. As in the
  R\* paper, each level reinserts at most once per top-level insertion, and a
  later overflow at that level splits. One insertion therefore triggers fewer
  reinsertions than the tree height.
- The R\* split picks the axis with the least total group margin, then the
  distribution with the least overlap, then area.
- `bulkLoad` packs with STR, and `validate()` also checks node levels.

**`HilbertRTree`** keys each entry by the Hilbert distance of its box center
on a grid of `2^32` cells per axis laid over the tree's key frame (exact
`BigInt` arithmetic). The key frame is the extent of the box centers after
`bulkLoad`, `build`, or deserialization, so packing does not depend on the
data's scale or offset. Inserts outside the frame get clamped keys; once they
reach `size / 8` since the last rekey, the frame is reset to the widened extent
of all centers and every key is recomputed and the tree repacked. Each node stores the largest
Hilbert value (LHV) of its subtree. Insertion follows the child with the
smallest LHV at least as large as the new key. Splits cut the Hilbert-sorted
items at the legal boundary with the least total group area. `bulkLoad` sorts
the entries by key and packs consecutive runs into leaves. `validate()` checks
the key frame and recomputes every key and LHV.

**`STRTree`** is the packed, static R-tree. `build` sorts the entries by box
center and tiles them into slabs of whole leaves, recursing on each later axis,
then packs every parent level the same way. All leaves sit at one depth, and
every non-root node holds between `ceil(B/2)` and `B` items. `insert` and
`delete` throw `UnsupportedError`; rebuild to change the contents.

**`BVH`** is a binary tree of boxes. Unlike an R-tree it is neither balanced nor
minimally filled: internal nodes have exactly two children and leaves hold 1 to
`leafSize` entries (default 4).

- `build` replaces the contents with the configured strategy:
  - `sah` (default) chooses each split from 16 centroid bins per axis to
    minimize surface-area-heuristic cost.
  - `median` splits at the median centroid on the widest centroid axis.
  - `lbvh` sorts Morton codes of the centroids and splits at the highest
    differing bit.
- `refit(entries)` keeps the topology and recomputes every box bottom-up from
  new bounds for the same values (matched by value; duplicate values match in
  insertion order). This is how moving geometry is updated between rebuilds. A
  set of values that differs from the current one throws `RangeError`, and
  nothing changes.
- `insert` descends by least surface-area growth and splits an overflowing
  leaf. `delete` replaces an emptied leaf's parent with its sibling. Both work
  but degrade query quality until the next `build`.
- `raycast(origin, direction, maxDistance = Infinity)` covers the ray
  `origin + t·direction` with `t >= 0`. It returns every entry whose box the ray
  enters within `maxDistance` (measured in `t`, so in units of `direction`) as `{ value, tMin, tMax }`, sorted by `tMin` then
  insertion order. Grazing a face or edge counts as a hit. A zero direction
  throws `RangeError`.
- `overlaps(other)` reports every `[a, b]` with `a` from this hierarchy and `b`
  from `other` whose boxes intersect, found by descending both trees together.
  `selfOverlaps()` reports each intersecting pair of distinct entries once, as
  `[earlier, later]`. Both are sorted by insertion order.
- `validate()` checks binary shape, leaf capacity, exact boxes, reachability,
  and size.

## Implementations and complexity

`n` entries, `k` reported results, `B` max entries per node, `h` height. For
the R-tree family `h = O(log n)` whenever `B >= 3` (see Semantics).

| Structure | `insert` | `delete` | Window query | `nearest` | `bulkLoad` | Space |
|-----------|----------|----------|--------------|-----------|------------|-------|
| `RTree` | O(log n) avg, O(n) worst | O(log n) avg, O(n) worst | O(log n + k) avg, O(n) worst | O(log n) avg, O(n) worst | O(n log n) | O(n) |
| `RPlusTree` | O(log n) avg, O(n) worst | O(log n) amortized avg, O(n) worst | O(log n + k) avg, O(n) worst | O(log n) avg, O(n) worst | O(n log n) avg | O(n) to O(n log n) |
| `RStarTree` | O(log n) avg, O(n) worst | O(log n) avg, O(n) worst | O(log n + k) avg, O(n) worst | O(log n) avg, O(n) worst | O(n log n) | O(n) |
| `HilbertRTree` | O(log n) amortized avg | O(log n) avg | O(log n + k) avg | O(log n) avg | O(n log n) | O(n) |
| `STRTree` (packed) | — | — | O(log n + k) avg, O(n) worst | O(log n) avg | O(n log n) | O(n) |
| `BVH` (SAH or median build) | O(log n) avg, degrades quality | O(log n) avg | O(log n + k) avg, O(n) worst | O(log n) avg | `build` O(n log n), `refit` O(n) | O(n) |
| `BVH` (LBVH build) | as above | as above | as above | as above | `build` O(n log n) by sort | O(n) |

All query bounds are average under a reasonable distribution; the worst-case
window query is O(n) for every variant because bounding boxes may all overlap.
Reporting `k` results in insertion order adds an O(k log k) sort. `B`, `d`, and
the R\* reinsertion count are constants in this table. Per-node costs are
O(B·d) for descent, O(B²·d) for the quadratic and R\* splits, O(B·d) for the
linear split, O(B log B + B·d) for Hilbert splits, and O(d·B log B) for R+
cuts.

- `RPlusTree` space depends on how large the boxes are relative to the data:
  at constant density it is linear (about 1.5 to 3 copies per entry in the test
  suite). Boxes that share a common point beyond `B` are kept in one oversized
  leaf instead of being copied. Deletion is amortized because of the periodic
  reorganization, which costs O(n log n) after Θ(n) deletions.
- `BVH` `raycast` is O(log n + hits) on average. `overlaps` and `selfOverlaps`
  are O(n + m + p log p) on average for `p` reported pairs, and O(n·m) in the
  worst case.

### Notes

- **R-tree:** groups nearby boxes; insertion chooses the child whose box needs
  the least enlargement, then splits on overflow. The default split is
  quadratic; `linear` is faster but packs worse; `rstar` uses the R\* split.
- **R+-tree:** forbids overlap by duplicating entries across nodes. Window
  queries descend a single path to each match, but storage can grow.
- **R\*-tree:** chooses splits by minimizing margin and overlap, and reinserts
  some entries instead of splitting. It usually gives the best query
  performance at higher insert cost.
- **Hilbert R-tree:** orders entries by Hilbert curve position; bulk loading
  groups consecutive entries into packed nodes. Keys come from box centers
  normalized per axis to the key frame (not from the floating-point bit
  pattern), so `1e9 + x` packs exactly like `x`. The quantization is monotone,
  centers outside the frame clamp to its boundary, and a zero-width axis keys
  every center to 0. Rekeying after `size / 8` out-of-frame inserts costs
  O(n log n), so `insert` is amortized.
- **STR (Sort-Tile-Recursive):** sorts by one coordinate, tiles into slabs of
  whole leaves, sorts each slab by the next coordinate, and packs leaves; it
  produces nearly full nodes in `O(n log n)`. Points with distinct coordinates
  pack into pairwise disjoint leaves. `RTree`, `RStarTree`, and `STRTree` share
  the packing.
- Nearest-neighbor search visits children in increasing box distance; once
  `k` results are known, subtrees farther than the current k-th result are
  pruned. A small relative tolerance protects only the pruning comparison, and
  reported results use the exact closed predicate.
- **BVH:** a binary tree of boxes over geometry; unlike an R-tree it is not
  kept balanced or minimally filled, so it can be built to minimize traversal
  cost instead. The surface-area-heuristic build chooses each split from
  binned candidates to minimize expected ray cost (a plane must leave at least
  1/32 of a node above `leafSize` on each side, otherwise the node takes the
  median split, so skewed centroids cannot make the tree deep); the median
  build splits at the median centroid by linear-time selection; the LBVH build sorts Morton codes and emits the tree in
  one pass, trading quality for build speed. `overlaps` between two hierarchies
  descends both trees together.

## Example

```js
import { BVH, RPlusTree, RTree, STRTree } from 'ds-app/r-trees';

const tree = new RTree({ dimensions: 2, maxEntries: 8 });
tree.insert({ min: [0, 0], max: [2, 2] }, 'a');
tree.insert({ min: [5, 5], max: [7, 7] }, 'b');

tree.search({ min: [1, 1], max: [6, 6] }); // ['a', 'b']
tree.nearest([8, 8], 1);                   // [{ value: 'b', distance: Math.SQRT2 }]
tree.validate();                           // true

const plus = new RPlusTree({ dimensions: 2, maxEntries: 4 });
plus.insert({ min: [0, 0], max: [100, 1] }, 'bar'); // copied into every leaf it crosses

const packed = new STRTree({ dimensions: 2 });
packed.build([[{ min: [0, 0], max: [1, 1] }, 'p']]);
// packed.insert(...) throws UnsupportedError

const bvh = new BVH({ dimensions: 3, build: 'sah' });
bvh.build([[{ min: [0, 0, 5], max: [1, 1, 6] }, 'tri']]);
bvh.raycast([0.5, 0.5, 0], [0, 0, 1]);     // [{ value: 'tri', tMin: 5, tMax: 6 }]
```

## Conformance checklist

- Window queries are differential-tested against a linear scan on random boxes,
  clustered boxes, and highly overlapping boxes.
- Node occupancy and equal leaf depth hold after random insert/delete logs.
- `bulkLoad` matches repeated insertion and produces valid packed nodes;
  `STRTree` nodes below the root hold between `ceil(B/2)` and `B` items, and
  STR leaves of points with distinct coordinates are pairwise disjoint.
- `raycast`, `overlaps`, and `selfOverlaps` match a brute-force box test on
  random and clustered boxes; `refit` after random motion keeps every leaf
  inside its ancestors, and the SAH build traverses fewer nodes than the median
  build on a benchmark mesh.
- Nearest-neighbor results match a brute-force sort, with deterministic ties.
- R+ duplication is invisible to `size`, iteration, and deletion. Sibling
  regions and MBRs never overlap after random inserts and deletes, point
  queries on distinct points follow a single path, a spanning box is copied
  into every leaf region it crosses, and space stays linear at constant
  density and after mass deletion.
- The R\*-tree inserts 10,000 diagonal boxes with fewer reinsertions per
  insertion than the tree height; `minEntries: 1` keeps nested-box insertion at
  logarithmic height.
- `validate()` detects a box outside its parent and an underfull or overfull
  node.
- Serialization round-trips every structure and rejects malformed payloads
  atomically.
