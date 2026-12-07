# Part 20 — R Trees

**Module:** `ds-app/r-trees` · **Source:** `src/r-trees/` · **Status:** done
(generic `RTree`, `RPlusTree`, `RStarTree`, and `HilbertRTree`; packed STR and
BVH variants deferred)

## Scope

Balanced bounding-box indexes for rectangles in `d` dimensions. This phase ships
the generic R-tree, the R+-tree, the R\*-tree, and the Hilbert R-tree. `RTree`
provides the shared insertion, split, deletion, query, and bulk-load machinery.
`RPlusTree` stores an entry in every overlapping sibling leaf, so a spanning box
is found from either side while `size`, iteration, and serialization still count
each logical entry once. `RStarTree` stores each entry once but chooses insertion
paths by overlap, reinserts entries after a first overflow, and splits by margin
and overlap to produce better-shaped nodes. `HilbertRTree` keys each entry by the
Hilbert distance of its box center, tracks each subtree's largest Hilbert value,
and splits along Hilbert order. The packed `STRTree` class and the
bounding-volume hierarchy (BVH) are deferred and are not aliases of `RTree`.

## Common API

```ts
import type { Bounds, NearestResult, Point, SpatialIndex } from 'ds-app/core';

export interface RTreeOptions {
  dimensions: number;
  maxEntries?: number;
  minEntries?: number;
  split?: 'quadratic' | 'linear';
}

export interface RTree<T> extends SpatialIndex<T> {
  readonly dimensions: number;
  readonly maxEntries: number;
  readonly minEntries: number;
  readonly split: 'quadratic' | 'linear';
  readonly height: number;
  bulkLoad(entries: Iterable<readonly [Bounds, T]>): void;
  build(entries: Iterable<readonly [Bounds, T]>): void;
  nearest(point: Point, k?: number): NearestResult<T>[];
  range(point: Point, radius: number): NearestResult<T>[];
}

export interface RPlusTreeOptions {
  dimensions: number;
  maxEntries?: number;
  minEntries?: number;
}

export interface RPlusTree<T> extends SpatialIndex<T> {
  readonly dimensions: number;
  readonly maxEntries: number;
  readonly minEntries: number;
  readonly height: number;
  bulkLoad(entries: Iterable<readonly [Bounds, T]>): void;
  build(entries: Iterable<readonly [Bounds, T]>): void;
  nearest(point: Point, k?: number): NearestResult<T>[];
  range(point: Point, radius: number): NearestResult<T>[];
}

export interface RStarTreeOptions {
  dimensions: number;
  maxEntries?: number;
  minEntries?: number;
}

export interface RStarTree<T> extends SpatialIndex<T> {
  readonly dimensions: number;
  readonly maxEntries: number;
  readonly minEntries: number;
  readonly height: number;
  bulkLoad(entries: Iterable<readonly [Bounds, T]>): void;
  build(entries: Iterable<readonly [Bounds, T]>): void;
  nearest(point: Point, k?: number): NearestResult<T>[];
  range(point: Point, radius: number): NearestResult<T>[];
}

export interface HilbertRTreeOptions {
  dimensions: number;
  maxEntries?: number;
  minEntries?: number;
}

export interface HilbertRTree<T> extends SpatialIndex<T> {
  readonly dimensions: number;
  readonly maxEntries: number;
  readonly minEntries: number;
  readonly height: number;
  bulkLoad(entries: Iterable<readonly [Bounds, T]>): void;
  build(entries: Iterable<readonly [Bounds, T]>): void;
  nearest(point: Point, k?: number): NearestResult<T>[];
  range(point: Point, radius: number): NearestResult<T>[];
}
```

Shared members come from [`Container`](./00-common-contract.md#container); the
`insert/delete/search/nearest` surface comes from
[`SpatialIndex`](./00-common-contract.md#spatial-index).

### Semantics

- `maxEntries` is the node capacity `B` and defaults to 8; `minEntries` is the
  minimum non-root fill `m` and defaults to `ceil(B/2)`. `B` must be at least 2
  and `m` must be between 1 and `ceil(B/2)`.
- `insert` takes a closed bounding box and a value. It chooses the child whose
  MBR needs the least area enlargement and splits an overfull node with the
  configured heuristic. `quadratic` is the default; `linear` is cheaper per
  split but usually packs worse.
- `delete(bounds, value)` removes the earliest inserted entry with exactly equal
  bounds and, when supplied, the same value. Underfull nodes are dissolved and
  their entries reinserted, so occupancy survives deletion.
- `search` returns values whose boxes intersect the closed query box, in
  insertion order.
- `nearest(point, k = 1)` measures Euclidean distance to each entry's **box**
  (zero inside), not to its center, and returns up to `k` results sorted by
  distance then insertion order. `range(point, radius)` uses the same box
  distance and ordering.
- `bulkLoad` replaces the contents and requires no sorted input; it validates
  the whole input first, sorts and packs leaves with Sort-Tile-Recursive tiling,
  and builds balanced parent levels in `O(n log n)`. `build` is an alias.
- Logical entries are stored once. `size`, iteration, deletion, queries, and
  serialization count each entry once regardless of box overlap.
- `validate()` checks node occupancy, exact subtree MBR containment, equal leaf
  depth, unique placement, the size counter, and that every active record is
  reachable.

`RPlusTree` shares the constructor and query surface without a split option:

- Insertion copies a logical entry into every intersecting sibling leaf and
  follows one least-enlargement path above the leaf level, which bounds the
  physical copy count when ancestor MBRs overlap. Searches deduplicate copies by
  record identity, so results contain each logical entry once in insertion
  order, with the same box-distance ordering as `RTree`.
- Deletion removes every physical copy of the earliest matching logical entry,
  dissolves underfull nodes, and reinserts their unique records.
- Overflow splits minimize overlap between the two group MBRs across lower,
  upper, and center orderings on every axis, then break ties by total area,
  perimeter, balance, axis, and position. Coincident, touching, and nested boxes
  are accepted; unavoidable overlap is minimized.
- `bulkLoad` validates first, then rebuilds by R+-tree insertion in the caller's
  order. `validate()` accepts duplicate placement across leaves and requires
  every active logical record to be reachable.

`RStarTree` shares the constructor surface, queries, deletion, bulk loading, and
serialization semantics of `RTree`, with R\*-specific insertion and overflow
handling:

- Descent minimizes overlap enlargement at the leaf-parent level and area
  enlargement above it, breaking ties by MBR area and occupancy.
- A first overflow of a non-root node removes the 30% of entries or children
  farthest from the node center and reinserts them at the same level. A node
  reinserts at most once per top-level insertion before it splits, which
  terminates even when reinserted items land back in the same node.
- The R* split chooses the axis minimizing total group margins across all legal
  lower- and upper-corner distributions, then the split point minimizing group
  overlap, then total area, then total margin. Both groups respect `minEntries`.
- `bulkLoad` packs with STR tiling and remains fully dynamic; later insertions
  and deletions use the R* rules. `validate()` checks occupancy, exact MBRs,
  equal leaf depth, unique placement, reachability, and node levels.

`HilbertRTree` shares the constructor surface, queries, deletion, bulk loading,
and serialization semantics of `RTree`, with Hilbert-specific ordering:

- Every entry receives a Hilbert key from its box center, computed with 32 bits
  per dimension and exact `BigInt` arithmetic. The key is deterministic and
  independent of insertion order.
- Each node stores the largest Hilbert value (LHV) in its subtree. Insertion
  follows the child with the smallest LHV at least as large as the new key, or
  the largest LHV when no child qualifies.
- An overfull node sorts by `(Hilbert key, insertion sequence)` and splits at
  the legal boundary minimizing total group area, then group overlap, total
  margin, and split balance. Remaining ties keep the group containing the
  just-inserted item smallest, then take the later boundary. Both groups respect
  `minEntries`.
- `bulkLoad` sorts the whole input by Hilbert key and packs balanced leaves and
  parent levels in `O(n log n)`. Iteration and serialization keep insertion
  order, and later insertions and deletions remain fully dynamic.
- `validate()` checks the exact LHV and entry key of every node and record, in
  addition to occupancy, exact MBRs, equal leaf depth, unique placement, and
  reachability.

## Implementation and complexity

`n` entries, `k` reported results, `B = maxEntries`, `d` dimensions, `h` tree
height.

| Operation | Average | Worst | Notes |
|-----------|---------|-------|-------|
| `insert` | O(h·B + split) | O(n) | Split is O(B²·d) for quadratic and O(B·d) for linear seeds. |
| `delete` | O(h·B + reinserted·h) | O(n) | Underfull paths are dissolved and reinserted. |
| Window query | O(h + k) | O(n) | MBRs may all overlap the query. |
| `nearest` | O(h log B + k log k) | O(n log k) | Branch-and-bound on query-to-MBR distance. |
| `range` | O(h + k) | O(n) | Pruned by box distance. |
| `bulkLoad` | O(n log n) | O(n log n) | Sort-Tile-Recursive packing. |
| Space | O(n) | O(n) | One record per value plus node MBRs. |

For `RPlusTree`, `c` is the number of physical copies of an entry:

| Operation | Average | Worst | Notes |
|-----------|---------|-------|-------|
| `insert` | O(h·B + c·B + split) | O(n) | Duplicates across overlapping sibling leaves. |
| `delete` | O(n + reinserted·h) | O(n) | Removes every copy, then condenses. |
| Window query | O(h + c·k) | O(n) | Deduplicates physical copies by record. |
| `nearest` | O(h log B + c·k log k) | O(n log k) | Branch-and-bound with record deduplication. |
| `range` | O(h + c·k) | O(n) | Pruned by box distance and deduplicated. |
| `bulkLoad` | O(n·h·B) | O(n²) | Builds by R+-tree insertion. |
| Space | O(n·c) | O(n·B) | Shared logical records plus physical placement. |

For `RStarTree`, `p = max(1, round(0.3·B))` items are reinserted after a first overflow:

| Operation | Average | Worst | Notes |
|-----------|---------|-------|-------|
| `insert` | O(h·B²·d + p·h·B) | O(n) | Overlap-aware descent, forced reinsertion, then R* split. |
| `delete` | O(h·B + reinserted·h) | O(n) | Condensation and orphan reinsertion match `RTree`. |
| Window query | O(h + k) | O(n) | MBRs may all overlap the query. |
| `nearest` | O(h log B + k log k) | O(n log k) | Branch-and-bound on query-to-MBR distance. |
| `range` | O(h + k) | O(n) | Pruned by box distance. |
| `bulkLoad` | O(n log n) | O(n log n) | Sort-Tile-Recursive packing. |
| Space | O(n) | O(n) | One record per value plus node MBRs. |

For `HilbertRTree`, each insertion computes one `O(d)` key and sorts only the
overfull node:

| Operation | Average | Worst | Notes |
|-----------|---------|-------|-------|
| `insert` | O(h·B + B log B + B·d) | O(n) | LHV descent, then Hilbert-order split. |
| `delete` | O(h·B + reinserted·h) | O(n) | Condensation and orphan reinsertion match `RTree`. |
| Window query | O(h + k) | O(n) | MBRs may all overlap the query. |
| `nearest` | O(h log B + k log k) | O(n log k) | Branch-and-bound on query-to-MBR distance. |
| `range` | O(h + k) | O(n) | Pruned by box distance. |
| `bulkLoad` | O(n log n) | O(n log n) | Hilbert-sorted packing. |
| Space | O(n) | O(n) | One record per value plus node MBRs and LHVs. |

### Notes

- **Insertion** descends by least MBR area enlargement, breaking ties by smaller
  child area and then occupancy. Splits are local and propagate upward until the
  root, where a new root is created if necessary.
- **Quadratic split** examines every seed pair and maximizes the dead space
  `area(union(a,b)) - area(a) - area(b)`. **Linear split** derives seeds from the
  best normalized axis separation. Both assign the remaining items with
  Guttman's `PickNext` rule and enforce `minEntries` on both groups.
- **Deletion** removes the record physically, walks to the root, detaches any
  underfull node, collects its orphaned records, collapses a unary root, and
  reinserts the orphans. Deleted records are tombstoned in the shared
  insertion-order list and compacted once they outnumber live entries.
- **Nearest and radius search** visit children in increasing box distance and
  prune when the query-to-MBR distance exceeds the current k-th distance or
  radius. A small relative tolerance protects the pruning comparison; reported
  results always use the exact closed predicate, so boxes on the boundary are
  never discarded.
- **R+-tree duplication** stores one shared record object in several leaves.
  `size`, iteration, search, nearest, range, deletion, and serialization operate
  on logical records, while `validate()` checks both occupancy and reachability.
- **R\*-tree insertion** pairs overlap-aware descent with forced reinsertion and
  the margin/overlap split. The reinsertion set is rebuilt for every top-level
  insertion, so a node can absorb one overflow by moving its farthest items
  rather than immediately splitting; a second overflow at the same node and
  level splits. Node levels are stored explicitly and validated, so reinserting
  internal children at their original level cannot change leaf depth.
- **Hilbert ordering** assigns each box a deterministic key from the Hilbert
  distance of its center, uses 32 bits per dimension with exact `BigInt`
  arithmetic, and keeps every subtree's largest key. Insertion follows the
  smallest qualifying LHV and splits sort by Hilbert key, so spatially adjacent
  boxes tend to remain in the same leaf. `validate()` recomputes every key and
  LHV, catching both ordering drift and forged keys.

## Example

```js
import { RTree } from 'ds-app/r-trees';

const tree = new RTree({ dimensions: 2, maxEntries: 8 });
tree.insert({ min: [0, 0], max: [2, 2] }, 'a');
tree.insert({ min: [5, 5], max: [7, 7] }, 'b');

tree.search({ min: [1, 1], max: [6, 6] }); // ['a', 'b']
tree.nearest([8, 8], 1);                   // [{ value: 'b', distance: Math.SQRT2 }]
tree.validate();                           // true

const plus = new RPlusTree({ dimensions: 2, maxEntries: 8 });
plus.insert({ min: [0, 0], max: [2, 2] }, 'a');
plus.insert({ min: [1, 1], max: [6, 6] }, 'spanning');
plus.search({ min: [0, 0], max: [6, 6] }); // ['a', 'spanning']
plus.validate();                           // true

const star = new RStarTree({ dimensions: 2, maxEntries: 8 });
star.insert({ min: [0, 0], max: [2, 2] }, 'a');
star.insert({ min: [5, 5], max: [7, 7] }, 'b');
star.nearest([0, 0], 1); // [{ value: 'a', distance: 0 }]
star.validate();         // true

const hilbert = new HilbertRTree({ dimensions: 2, maxEntries: 8 });
hilbert.insert({ min: [0, 0], max: [2, 2] }, 'a');
hilbert.insert({ min: [5, 5], max: [7, 7] }, 'b');
hilbert.search({ min: [1, 1], max: [6, 6] }); // ['a', 'b']
hilbert.nearest([8, 8], 1);                   // [{ value: 'b', distance: Math.SQRT2 }]
hilbert.validate();                           // true
```

## Conformance checklist

- Window queries are differential-tested against a linear scan on random boxes,
  clustered boxes, nested boxes, and duplicate boxes in 2D and 3D.
- Node occupancy, exact MBR containment, equal leaf depth, unique placement, and
  the size counter hold after randomized insert/delete logs for both split
  heuristics and capacities 2 through 8.
- `bulkLoad` produces a valid packed tree whose iteration, search, and nearest
  results match a model; the tree remains fully dynamic afterward.
- Nearest-neighbour and radius results match a brute-force box-distance sort,
  with deterministic insertion-order ties.
- Serialization round-trips dimensions, capacities, split heuristic, and
  insertion-ordered entries; malformed payloads are rejected atomically.
- `validate()` detects a modified node MBR and a record removed from the tree
  without updating `size`.
- The R+-tree runs the same randomized query conformance and additionally
  verifies that overlapping boxes are physically duplicated across leaves while
  query results remain duplicate-free; deleting one logical entry removes every
  physical copy.
- The R\*-tree runs the same randomized query conformance, checks that forced
  reinsertion occurs across node capacities 2 through 8, and verifies that
  bulk-loaded trees remain valid and dynamic. Its serialized type tag is
  `"RStarTree"`; malformed payloads are rejected atomically.
- The Hilbert R-tree runs the same randomized query conformance, checks
  Hilbert-order splits across node capacities 2 through 8, verifies that
  bulk-loaded trees remain valid and dynamic, and checks every entry key and
  subtree LHV. Its serialized type tag is `"HilbertRTree"`; malformed payloads
  are rejected atomically.
