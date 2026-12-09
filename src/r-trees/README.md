# r-trees — R-trees, R+-tree, R*-tree, Hilbert R-tree, STR packing, and BVH

Bounding-box indexes from Part 20. The module ships the generic `RTree`
(quadratic, linear, and R\* splits), the `RPlusTree`, the `RStarTree`, the
`HilbertRTree`, the packed `STRTree`, and the bounding-volume hierarchy `BVH`.

An R-tree stores each logical entry once, even when its box overlaps another
entry. An R+-tree partitions space into disjoint regions and duplicates an entry
into every leaf region it intersects, so a
logical entry may have several physical copies while still counting once in
`size`, iteration, and serialization. An R\*-tree keeps one copy per entry but
uses overlap-aware insertion, forced reinsertion, and a margin/overlap split to
produce better-shaped nodes. A Hilbert R-tree keeps one copy per entry, orders
entries and nodes by the Hilbert distance of their box centers, and splits along
that order. The R-tree, R\*-tree, and Hilbert R-tree hold up to `maxEntries`
boxes or children per node, every non-root node is at least half full by
default, and all leaves are at the same depth. The R+-tree keeps equal leaf
depth but has no minimum fill.

## Contract

```ts
interface RTreeOptions {
  dimensions: number;               // required, >= 1
  maxEntries?: number;              // default 8, >= 2
  minEntries?: number;              // default ceil(maxEntries / 2)
  split?: "quadratic" | "linear" | "rstar";   // default "quadratic"
}

interface RTree<T> extends SpatialIndex<T> {
  readonly dimensions: number;
  readonly maxEntries: number;
  readonly minEntries: number;
  readonly split: "quadratic" | "linear" | "rstar";
  readonly height: number;          // 0 empty, 1 root leaf
  bulkLoad(entries: Iterable<[Bounds, T]>): void;
  build(entries: Iterable<[Bounds, T]>): void;   // alias for bulkLoad
  nearest(point: Point, k?: number): NearestResult<T>[];
  range(point: Point, radius: number): NearestResult<T>[];
}
```

```ts
const tree = new RTree<string>({
  dimensions: 2,
  maxEntries: 8,
  split: "quadratic",
});
```

### R+-tree contract

```ts
interface RPlusTreeOptions {
  dimensions: number;     // required, >= 1
  maxEntries?: number;    // default 8, >= 2
  minEntries?: number;    // default ceil(maxEntries / 2)
}

interface RPlusTree<T> extends SpatialIndex<T> {
  readonly dimensions: number;
  readonly maxEntries: number;
  readonly minEntries: number;
  readonly height: number;          // 0 empty, 1 root leaf
  bulkLoad(entries: Iterable<[Bounds, T]>): void;
  build(entries: Iterable<[Bounds, T]>): void;
  nearest(point: Point, k?: number): NearestResult<T>[];
  range(point: Point, radius: number): NearestResult<T>[];
}
```

```ts
const tree = new RPlusTree<string>({
  dimensions: 2,
  maxEntries: 8,
});
```

### R*-tree contract

```ts
interface RStarTreeOptions {
  dimensions: number;     // required, >= 1
  maxEntries?: number;    // default 8, >= 2
  minEntries?: number;    // default ceil(maxEntries / 2)
}

interface RStarTree<T> extends SpatialIndex<T> {
  readonly dimensions: number;
  readonly maxEntries: number;
  readonly minEntries: number;
  readonly height: number;          // 0 empty, 1 root leaf
  bulkLoad(entries: Iterable<[Bounds, T]>): void;
  build(entries: Iterable<[Bounds, T]>): void;
  nearest(point: Point, k?: number): NearestResult<T>[];
  range(point: Point, radius: number): NearestResult<T>[];
}
```

```ts
const tree = new RStarTree<string>({
  dimensions: 2,
  maxEntries: 8,
});
```

### Hilbert R-tree contract

```ts
interface HilbertRTreeOptions {
  dimensions: number;     // required, >= 1
  maxEntries?: number;    // default 8, >= 2
  minEntries?: number;    // default ceil(maxEntries / 2)
}

interface HilbertRTree<T> extends SpatialIndex<T> {
  readonly dimensions: number;
  readonly maxEntries: number;
  readonly minEntries: number;
  readonly height: number;          // 0 empty, 1 root leaf
  bulkLoad(entries: Iterable<[Bounds, T]>): void;
  build(entries: Iterable<[Bounds, T]>): void;
  nearest(point: Point, k?: number): NearestResult<T>[];
  range(point: Point, radius: number): NearestResult<T>[];
}
```

```ts
const tree = new HilbertRTree<string>({
  dimensions: 2,
  maxEntries: 8,
});
```

### Semantics

- `insert(bounds, value)` inserts an exact closed box. Bounds are validated and
  copied; reversed or non-finite corners throw `RangeError`/`TypeError`, and an
  `undefined` value throws `TypeError`.
- Insertion descends to the child whose MBR needs the least area enlargement
  and splits an overfull node. The `quadratic` split maximizes dead space
  between the seed pair; `linear` picks seeds from normalized axis separation.
  Both use Guttman's `PickNext` rule for the remaining entries and never create
  a split group below `minEntries`. When `B >= 3` every split group also holds
  at least two items, even with `minEntries: 1`; this stops nested boxes from
  building a chain of single-child nodes. `B = 2` must split three items as
  1 + 2, so its height is not logarithmic in the worst case.
- `delete(bounds, value?)` removes the earliest inserted entry with exactly
  equal bounds and, when supplied, the same value. Underfull nodes are
  dissolved; a dissolved leaf's entries are reinserted as records and a dissolved
  internal node's children as whole subtrees at their own level (Guttman's
  CondenseTree), so the occupancy invariant survives
  arbitrary deletion patterns.
- `search(query)` returns every value whose box intersects the closed query box,
  in insertion order.
- `nearest(point, k = 1)` measures Euclidean distance from the query point to
  each entry's **box** (zero when the point lies inside it), not to the box
  center. Results are ordered by `(distance, insertion sequence)`; `k = 0`
  returns an empty array.
- `range(point, radius)` returns every entry whose box distance is at most the
  closed radius, using the same ordering.
- `bulkLoad(entries)` replaces the contents. It validates the whole input first,
  then orders entries with Sort-Tile-Recursive tiling, packs balanced leaves,
  and builds balanced parent levels. Each slab holds whole leaves, so no leaf
  straddles two slabs, and parent levels are tiled the same way. The replacement is O(n log n); iteration
  still follows the caller's input order. `build` is an alias.
- `toArray()` and iteration yield active values in insertion order. Mutating the
  tree invalidates a live snapshot iterator with `ConcurrentModificationError`.
- Duplicate boxes and nested boxes are supported. `size`, iteration, queries,
  deletion, and serialization treat each logical entry independently.

### R+-tree semantics

- `RPlusTree` follows Sellis, Roussopoulos, and Faloutsos. Every node owns a
  closed region of space (the root owns all of space), and the children's
  regions tile the parent's region as a guillotine partition with no interior
  overlap. A node's MBR is its contents clipped to its region, so sibling MBRs
  never overlap and a point query away from region boundaries follows a single
  root-to-leaf path.
- A box is stored in every leaf whose region it intersects, so a box spanning a
  region boundary is found from either side.
- An overfull leaf is cut by an axis-aligned plane placed strictly between two
  box coordinates. The cut is chosen to keep both sides within `B`, then to
  copy the fewest boxes, then to balance the sides. A cut may copy at most a
  quarter of the leaf. A leaf with no legal cut stays oversized; this always
  happens when its boxes share a common point (Helly), and it stops heavily
  overlapping data from being sliced into ever more copies.
- An overfull internal node is cut along a child-region boundary that crosses
  no child; the guillotine tiling guarantees one exists. Crossing children
  would be split down to the leaves (downward split propagation), so all leaves
  stay at one depth.
- `delete(bounds, value?)` removes the earliest logical entry with exactly equal
  bounds and, when supplied, the same value, removes every copy, and re-examines
  the touched leaves. Disjoint regions cannot guarantee a minimum fill, so
  `minEntries` is accepted for interface compatibility but not enforced. As
  Sellis et al. prescribe, the tree is reorganized periodically: once deletions
  since the last reorganization reach half of the entries present or inserted
  in that period, it is rebuilt from the live entries. That costs O(n log n)
  after Θ(n) deletions, O(log n) amortized each.
- `search`, `nearest`, and `range` deduplicate copies by record identity, so
  results contain each logical entry once in insertion-order ties.
- `bulkLoad` validates the entire input first, then inserts it in
  Sort-Tile-Recursive order. `build` is an alias.
- `validate()` checks that the root region is all of space, that regions tile
  each parent, that every copy lies in a leaf whose region it meets, that every
  entry is stored in every such leaf, exact clipped MBRs, equal leaf depth, and
  that only leaves without a legal cut exceed `B`.

### STRTree and BVH

- `STRTree` is the packed, static R-tree. `build`/`bulkLoad` tile the entries
  into slabs of whole leaves by box center, one axis at a time, and pack every
  parent level the same way. Every non-root node holds `ceil(B/2)..B` items and
  all leaves sit at one depth. `insert` and `delete` throw `UnsupportedError`.
- `BVH` is a binary, unbalanced hierarchy. Leaves hold 1..`leafSize` entries
  (default 4). `build` uses the configured strategy:
  - `sah`: binned surface-area heuristic over 16 bins per axis. Above
    `leafSize` a plane must leave at least `floor(m/32)` of a node's `m` items
    on each side; when none does (sharply skewed centroids) the node takes the
    median split, so the depth stays O(log n).
  - `median`: median centroid on the widest axis, found by linear-time
    selection and applied as a stable partition (no per-node re-sort).
  - `lbvh`: sorted Morton codes, split at the highest differing bit.
  - Every strategy builds in O(n log n) worst case.
- `refit` recomputes every box bottom-up for the same values, keeping the
  topology. `insert`/`delete` work but degrade quality until the next `build`.
- `raycast(origin, direction, maxDistance?)` returns `{ value, tMin, tMax }`
  hits sorted by `tMin`. `overlaps(other)` and `selfOverlaps()` report
  intersecting box pairs by simultaneous descent.

### R*-tree semantics

- `RStarTree` stores each logical entry once and exposes the same insertion,
  deletion, query, bulk-load, iteration, and serialization semantics as
  `RTree`.
- Insertion at the leaf-parent level chooses the child with the least **overlap
  enlargement**, breaking ties by area enlargement, MBR area, and occupancy.
  Above the leaf level it chooses the least area enlargement with the same ties.
- When a non-root node overflows, it first removes the 30% of its entries or
  children whose centers are farthest from the node center and reinserts them at
  the same level. As in the R* paper, the level is marked for the current
  insertion, so any later overflow at that level splits instead of reinserting
  again; one insertion reinserts at most once per non-root level.
- If reinsertion cannot absorb the overflow, the node splits with the R* rule:
  the split axis minimizes the total margin of both groups over all legal
  distributions, and the split point minimizes group overlap, then group area,
  then group margin. Splits propagate upward and never create a group below
  `minEntries` (or below two items when `B >= 3`).
- `bulkLoad` packs with Sort-Tile-Recursive tiling exactly like `RTree`, so a
  loaded R\*-tree is valid and remains fully dynamic; subsequent insertions and
  deletions use the R* algorithms.
- `validate()` additionally checks that every leaf has level zero and that each
  parent is exactly one level above its children.

### Hilbert R-tree semantics

- `HilbertRTree` stores each logical entry once and exposes the same insertion,
  deletion, query, bulk-load, iteration, and serialization semantics as
  `RTree`.
- Every entry receives a Hilbert key from the center of its box, quantized to a
  grid of `2^32` cells per axis laid over the tree's *key frame*, with exact
  `BigInt` arithmetic in any dimension. Each axis is normalized separately, so
  data at `1e9 + x` or at a `1e-6` scale packs exactly like data in `[0, 1]`.
  The quantization is monotone per axis; centers outside the frame clamp to
  its boundary cells and a zero-width axis maps every center to cell 0.
- The key frame is the tight extent of the box centers after `bulkLoad`,
  `build`, and `deserialize` (payloads carry no frame; it is derived on load,
  so older payloads load unchanged). The first insert into an empty tree
  frames its own center. An insert outside the frame is keyed with clamping;
  once such inserts since the last rekey reach `size / 8`, the frame is reset
  to the extent of every live center widened by half its width on each side,
  every key is recomputed, and the tree is repacked in O(n log n). Each rekey
  is paid for by Θ(n) inserts, so `insert` stays O(log n) amortized. Deleting
  the last entry or `clear()` drops the frame.
- Every node stores its largest Hilbert value (LHV). Insertion descends through
  the child with the smallest LHV at least as large as the new key; when no
  child qualifies it follows the largest LHV. This keeps consecutive Hilbert
  keys in nearby leaves without scanning the whole level.
- An overfull node sorts its entries or children by `(Hilbert key, insertion
  sequence)` and splits at the legal boundary with the smallest total group
  area. Ties prefer less group overlap, then a smaller total margin, then a more
  balanced split, then keeps the group containing the just-inserted item
  smallest, and finally takes the later boundary. Isolating the hot edge keeps
  monotonic insertion patterns balanced. Both groups respect `minEntries`, and
  hold at least two items when `B >= 3`.
- `bulkLoad` frames the input's centers, sorts it by Hilbert key, packs balanced leaves, and
  builds balanced parent levels in `O(n log n)`. Iteration and serialization
  still follow the caller's insertion order, and the tree remains fully dynamic
  afterward.
- `validate()` checks the key frame (finite, `lo <= hi` per axis, absent
  exactly when empty), recomputes every entry key from it, and checks the
  exact LHV of every subtree, in addition to the usual occupancy, MBR, depth, placement, and
  reachability checks.

## Complexity

`n` entries, `k` reported results, `B = maxEntries`, `d` dimensions, `h` tree
height.

| Operation | Average | Worst | Notes |
|-----------|---------|-------|-------|
| `insert` | O(h·B + split) | O(n) | Split work is O(B²·d) quadratic, O(B·d) seeds for linear. |
| `delete` | O(h·B + reinserted·h) | O(n) | Underfull path nodes are dissolved; fewer than `m` items per level are reinserted, subtrees at their own level. |
| Window `search` | O(h + k) | O(n) | Every MBR may overlap the query. |
| `nearest` | O(h log B + k log k) | O(n log k) | Depth-first, children in increasing box distance, branch-and-bound. |
| `range` | O(h + k) | O(n) | Pruned by box distance. |
| `bulkLoad` | O(n log n) | O(n log n) | Sort-Tile-Recursive packing. |
| Space | O(n) | O(n) | One logical entry per value plus node MBRs. |

For `RPlusTree`, `c` is the number of physical copies of an entry (the leaf
regions its box meets).

| Operation | Average | Worst | Notes |
|-----------|---------|-------|-------|
| `insert` | O(log n + c) | O(n) | Copies into every intersecting leaf, then cuts overfull nodes. |
| `delete` | O(log n + c) amortized | O(n) | Removes every copy; periodic reorganization is O(n log n) after Θ(n) deletions. |
| Window `search` | O(log n + c·k) | O(n) | Disjoint siblings: one path per point away from region boundaries. |
| `nearest` | O(log n + c·k log k) | O(n log k) | Branch-and-bound with copy deduplication. |
| `range` | O(log n + c·k) | O(n) | Pruned by box distance and deduplicated. |
| `bulkLoad` | O(n log n) | O(n²) | STR-ordered insertion. |
| Space | O(n) to O(n log n) | O(n²) | Linear at constant density; oversized leaves cap the copies of heavily overlapping data. |

`STRTree` builds in O(n log n), answers window queries in O(log n + k) average,
and uses O(n) space. `BVH` `build` is O(n log n) worst case for every strategy, `refit` O(n), `raycast`
O(log n + hits) average, and `insert`/`delete` O(log n) average on a built tree.

The R\*-tree performs more insertion work per node but keeps one copy per entry.
`p = max(1, round(0.3·B))` entries are reinserted after a first overflow.

| Operation | Average | Worst | Notes |
|-----------|---------|-------|-------|
| `insert` | O(h·B²·d + p·h·B) | O(n) | Overlap-aware descent, forced reinsertion, then R* split. |
| `delete` | O(h·B + reinserted·h) | O(n) | Same condensation and orphan reinsertion as `RTree`. |
| Window `search` | O(h + k) | O(n) | Every MBR may overlap the query. |
| `nearest` | O(h log B + k log k) | O(n log k) | Depth-first, children in increasing box distance, branch-and-bound. |
| `range` | O(h + k) | O(n) | Pruned by box distance. |
| `bulkLoad` | O(n log n) | O(n log n) | Sort-Tile-Recursive packing. |
| Space | O(n) | O(n) | One logical entry per value plus node MBRs. |

The Hilbert R-tree computes one `O(d)` key per insertion and sorts only an
overfull node, so its per-operation cost matches the generic tree, plus an
amortized O(log n) share of the occasional O(n log n) rekey:

| Operation | Average | Worst | Notes |
|-----------|---------|-------|-------|
| `insert` | O(h·B + B log B + B·d) amortized | O(n log n) | LHV descent, then a Hilbert-order split; a rekey costs O(n log n). |
| `delete` | O(h·B + reinserted·h) | O(n) | Same condensation and orphan reinsertion as `RTree`. |
| Window `search` | O(h + k) | O(n) | Every MBR may overlap the query. |
| `nearest` | O(h log B + k log k) | O(n log k) | Depth-first, children in increasing box distance, branch-and-bound. |
| `range` | O(h + k) | O(n) | Pruned by box distance. |
| `bulkLoad` | O(n log n) | O(n log n) | Hilbert-sorted packing. |
| Space | O(n) | O(n) | One logical entry per value plus node MBRs and LHVs. |

The R-tree keeps one record object per logical entry and stores it in exactly
one leaf. The R+-tree shares one logical record object across its physical
copies, so value storage stays O(n) while placement metadata is O(n·c). Deleted
records are marked inactive and compacted from the shared list once tombstones
outnumber live entries. Node splits are local, so a split never scans the whole
tree.

Nearest and radius queries prune a subtree when the query-to-MBR distance
exceeds the current k-th distance (or the radius) by more than a small relative
tolerance. The tolerance only protects pruning comparisons; reported results
always use the exact closed predicate, so a box on the boundary is never
dropped.

## Invariants

1. The root is null exactly when `size` is zero; an empty tree has height zero.
2. Leaves hold 1..`B` entries and internal nodes hold 1..`B` children. Every
   non-root node holds at least `minEntries`. (`RPlusTree`: no minimum fill,
   and a leaf may exceed `B` only when no legal cut exists.)
3. Every leaf is at the same depth. In `RTree`, `RStarTree`, and
   `HilbertRTree` every entry occurs in exactly one leaf; in `RPlusTree` an
   entry occurs in exactly the leaves whose regions it meets, never twice in
   one leaf, and sibling regions never overlap.
4. A node's MBR is exactly the union of its entries or children; every child is
   contained in its parent MBR.
5. `minEntries` is between 1 and `ceil(B/2)`, which guarantees that a node with
   more than `B` items can always be split into two groups that satisfy it.
6. `size` equals the number of active records in the shared insertion-order list
   and the number of distinct active records reachable from the root.
7. Query results are ordered by insertion sequence for `search`, and by
   `(distance, insertion sequence)` for `nearest` and `range`.
8. In `HilbertRTree`, every entry key equals the Hilbert distance of its box
   center, and every node LHV equals the largest key in its subtree.

`validate()` checks records and values, the size counter, parent links, MBR
containment, node occupancy, equal leaf depth, duplicate placement, and that
every active record is reachable. It returns the first failure as a string and
never mutates the tree.

## Split heuristics

- **Quadratic** (default) examines every pair of entries and chooses the pair
  with the largest dead space `area(union) - area(a) - area(b)`. It costs
  O(B²·d) per split but usually produces better-shaped nodes.
- **Linear** examines each axis once to find the highest low side and lowest
  high side, normalizes that gap by the total axis span, and uses the best axis
  as the seed pair. It costs O(B·d) before the common `PickNext` phase.

- **R\*** (`split: "rstar"`) uses the `RStarTree` split described below,
  without forced reinsertion.

`RPlusTree` does not group items: it cuts space. Leaf cuts sit strictly between
box coordinates and prefer both sides within `B`, then fewest copies (at most a
quarter of the leaf), then balance. Internal cuts follow a child-region boundary
that crosses no child.

`RStarTree` uses the R* split. For every axis it sorts the overflow items by
lower and upper corner, sums the margins of both group MBRs over every legal
distribution, and keeps the axis with the smallest total. Along that axis it
chooses the distribution with minimum group overlap, then minimum total area,
then minimum total margin. Before splitting, a first overflow of a non-root node
reinserts its farthest 30% of items at the same level, which lets the tree
change earlier placement decisions instead of forcing a bad split.

`HilbertRTree` uses a separate split: it sorts the overflow by Hilbert key and
insertion sequence, then scans every legal boundary and keeps the one with the
smallest total group area, breaking ties by group overlap, total margin, and
split balance, then keeping the group with the just-inserted item smallest and
taking the later boundary. It is a different structure, not an alias of `RTree`
or `RStarTree`.

## Serialization

```json
{
  "type": "RTree",
  "version": 1,
  "dimensions": 2,
  "maxEntries": 8,
  "minEntries": 4,
  "split": "quadratic",
  "entries": [
    [{ "min": [0, 0], "max": [2, 2] }, "a"],
    [{ "min": [5, 5], "max": [7, 7] }, "b"]
  ]
}
```

`split` may be `"quadratic"`, `"linear"`, or `"rstar"`.
`deserialize(json, options?)` validates the payload, then rebuilds by insertion
in the recorded order. `dimensions` may not conflict with the payload; the
capacity and split options may be overridden. Malformed payloads never produce
a partially populated tree.

`RPlusTree` serializes the same way without a split field, under the type tag
`"RPlusTree"`. Only logical entries are written; regions and copies are rebuilt,
so size and insertion order survive the round trip. `STRTree` writes
`dimensions`, `maxEntries`, and `entries` under `"STRTree"`; `BVH` writes
`dimensions`, `build`, `leafSize`, and `entries` under `"BVH"`. Both rebuild on
deserialization.

```json
{
  "type": "RPlusTree",
  "version": 1,
  "dimensions": 2,
  "maxEntries": 8,
  "minEntries": 4,
  "entries": [
    [{ "min": [0, 0], "max": [2, 2] }, "a"],
    [{ "min": [5, 5], "max": [7, 7] }, "b"]
  ]
}
```

`RStarTree` serializes the same way without a split field, under the type tag
`"RStarTree"`. Rebuilding replays the same R* insertion and reinsertion rules,
so `size`, insertion order, and query results survive the round trip.

```json
{
  "type": "RStarTree",
  "version": 1,
  "dimensions": 2,
  "maxEntries": 8,
  "minEntries": 4,
  "entries": [
    [{ "min": [0, 0], "max": [2, 2] }, "a"],
    [{ "min": [5, 5], "max": [7, 7] }, "b"]
  ]
}
```

`HilbertRTree` serializes the same way without a split field, under the type tag
`"HilbertRTree"`. Hilbert keys and LHVs are recomputed while replaying the
recorded insertion order, so `size`, iteration, and query results survive the
round trip.

```json
{
  "type": "HilbertRTree",
  "version": 1,
  "dimensions": 2,
  "maxEntries": 8,
  "minEntries": 4,
  "entries": [
    [{ "min": [0, 0], "max": [2, 2] }, "a"],
    [{ "min": [5, 5], "max": [7, 7] }, "b"]
  ]
}
```

## Example

```js
import { RTree } from 'ds-app/r-trees';

const tree = new RTree({ dimensions: 2, maxEntries: 8 });
tree.insert({ min: [0, 0], max: [2, 2] }, 'a');
tree.insert({ min: [5, 5], max: [7, 7] }, 'b');

tree.search({ min: [1, 1], max: [6, 6] }); // ['a', 'b']
tree.nearest([8, 8], 1);                   // [{ value: 'b', distance: Math.SQRT2 }]
tree.validate();                           // true

import { RPlusTree } from 'ds-app/r-trees';

const plus = new RPlusTree({ dimensions: 2, maxEntries: 8 });
plus.insert({ min: [0, 0], max: [2, 2] }, 'a');
plus.insert({ min: [1, 1], max: [6, 6] }, 'spanning');
plus.search({ min: [0, 0], max: [6, 6] }); // ['a', 'spanning']
plus.validate();                           // true

import { RStarTree } from 'ds-app/r-trees';

const star = new RStarTree({ dimensions: 2, maxEntries: 8 });
star.insert({ min: [0, 0], max: [2, 2] }, 'a');
star.insert({ min: [5, 5], max: [7, 7] }, 'b');
star.nearest([0, 0], 1); // [{ value: 'a', distance: 0 }]
star.validate();         // true

import { HilbertRTree } from 'ds-app/r-trees';

const hilbert = new HilbertRTree({ dimensions: 2, maxEntries: 8 });
hilbert.insert({ min: [0, 0], max: [2, 2] }, 'a');
hilbert.insert({ min: [5, 5], max: [7, 7] }, 'b');
hilbert.search({ min: [1, 1], max: [6, 6] }); // ['a', 'b']
hilbert.nearest([8, 8], 1);                   // [{ value: 'b', distance: Math.SQRT2 }]
hilbert.validate();                           // true
```

## Testing and benchmarks

- `tests/unit/r-trees.test.ts` runs the shared spatial-index contract, option
  and payload validation, both split heuristics across small node capacities,
  randomized differential insert/delete/search/nearest/range checks against a
  linear model in 2D and 3D, bulk-load parity and dynamic updates after packing,
  serialization round trips, duplicate/tie ordering, and deliberate structural
  corruption.
- `tests/unit/r-plus-trees.test.ts` covers the R+-tree contract, disjoint
  sibling regions and MBRs, single-path point queries, copies of a spanning box
  in every leaf region it crosses, oversized leaves, reorganization and linear
  space, duplicate-free query results,
  randomized differential insert/delete/search/nearest/range checks in 2D and
  3D, bulk-load parity and post-load updates, serialization, and structural
  corruption.
- `tests/unit/r-star-trees.test.ts` covers the R\*-tree contract and argument
  validation, forced reinsertion across capacities 2 through 8, randomized
  differential insert/delete/search/nearest/range checks in 2D and 3D,
  bulk-load parity and post-load updates, serialization, and structural
  corruption.
- `tests/unit/hilbert-r-trees.test.ts` covers the Hilbert R-tree contract and
  argument validation, Hilbert-order splits across capacities 2 through 8,
  randomized differential insert/delete/search/nearest/range checks in 2D and
  3D, bulk-load parity and post-load updates, serialization, exact LHV and key
  validation, structural corruption, packing quality at large offsets and tiny
  scales, the key frame and its amortized rekeying, and degenerate, huge,
  subnormal, and NaN coordinates.
- `tests/unit/str-trees.test.ts` covers the packed tree's fill, depth,
  disjoint packing, query parity, static-mutation errors, and serialization;
  `tests/unit/bvh.test.ts` checks every BVH build against brute force for
  search, nearest, range, raycast, overlaps, and selfOverlaps, refit after
  motion, randomized insert/delete, serialization, that SAH visits fewer
  nodes than the median build on a benchmark mesh, that the median build sorts
  no more than `n` elements in total, and that every build keeps O(log n)
  height on geometrically spaced centroids.
- `npm run benchmark:phase6-r-trees` compares incremental and bulk-loaded
  R-trees with both split heuristics against a linear scan for window search and
  nearest-neighbour queries in 2D and 3D. `npm run benchmark:phase6-r-plus-trees`
  reports the same workloads for the R+-tree,
  `npm run benchmark:phase6-r-star-trees` compares the R\*-tree with the
  quadratic R-tree baseline, and `npm run benchmark:phase6-hilbert-r-trees`
  compares the Hilbert R-tree with the same baseline.
