# Part 17 — Interval, Segment, Range, and Priority Search Trees

**Module:** `ds-app/interval-trees` · **Source:** `src/interval-trees/` · **Status:** done

## Scope

Indexes for intervals, points, and orthogonal ranges: interval trees, segment
trees, range trees, and priority search trees, plus the one-dimensional
prefix and range-minimum helpers (Fenwick tree and sparse table RMQ) that other
parts reuse. These structures answer stabbing, overlap,
window, three-sided, prefix, and range-minimum queries.

**Proposed (Part 41):** the 2-D forms `FenwickTree2D` and `SparseTable2D` are
planned for this module and specified in
[Part 41](./41-vision.md#extensions-to-existing-parts). They are not yet
implemented.

## Common API

```ts
import type { Container, Point } from 'ds-app/core';

export interface Interval {
  lo: number;
  hi: number;
}

export interface IntervalIndex<T> extends Container<[Interval, T]> {
  insert(interval: Interval, value: T): void;
  delete(interval: Interval, value?: T): boolean;
  stab(point: number): T[];
  overlap(interval: Interval): T[];
  enclosing(point: number): T[];
}

export interface SegmentTree<T> extends Container<T> {
  build(values: Iterable<T>): void;
  update(index: number, value: T): void;
  query(lo: number, hi: number): T;
  rangeUpdate(lo: number, hi: number, value: T): void;
}

export interface RangeTree<T> extends Container<T> {
  build(points: Iterable<[number, T]>): void;
  range(lo: number, hi: number): T[];
}

export interface RangeTreeD<T> extends Container<T> {
  readonly dimensions: number;
  build(points: Iterable<[Point, T]>): void;
  insert(point: Point, value: T): void;
  delete(point: Point, value?: T): boolean;
  range(min: Point, max: Point): T[];
}

export interface PrioritySearchTree<T> extends Container<[number, number, T]> {
  insert(x: number, y: number, value: T): void;
  delete(x: number, y: number): boolean;
  query3Sided(xMin: number, xMax: number, yMax: number): T[];
}

export interface FenwickTree<T> extends Container<T> {
  build(values: Iterable<T>): void;
  update(index: number, delta: T): void;
  prefix(end: number): T;
  query(lo: number, hi: number): T;
  lowerBound(target: T): number;
}

export interface RangeMinimumQuery<T> {
  readonly length: number;
  build(values: Iterable<T>): void;
  query(lo: number, hi: number): number;
  validate(): true | string;
}
```

### Semantics

- Intervals are closed: `[lo, hi]` with `lo <= hi`.
- `stab(p)` reports intervals containing `p`; `overlap(q)` reports intervals
  intersecting `q`; `enclosing(p)` reports intervals strictly containing `p`.
- Segment-tree query/update ranges are half-open `[lo, hi)`.
- `query` returns a combined aggregate; the aggregate function is supplied at
  construction (default: sum).
- `RangeTree` is 1D. `RangeTreeD` is the d-dimensional variant, with
  `RangeTree2D` as its two-dimensional alias; both use closed box queries.
- Priority-search-tree queries are three-sided: `xMin <= x <= xMax` and
  `y <= yMax`.
- `FenwickTree` requires an invertible aggregate (a group, default addition);
  `prefix(end)` folds `[0, end)`, `query` folds `[lo, hi)`, and `lowerBound`
  returns the smallest index whose prefix reaches `target`, which requires
  non-negative values. The default numeric group accepts only finite numbers
  (`NaN` and infinities have no inverse) and throws `TypeError` otherwise.
- `RangeMinimumQuery.query(lo, hi)` returns the index of the leftmost minimum
  in `[lo, hi)` under the comparator supplied at construction; `SparseTable`
  generalizes it to any idempotent aggregate.
- `SegmentTree` is the aggregate array tree (point update, range query, lazy
  range update). The Handbook's segment tree over intervals is
  `IntervalSegmentTree`, which implements `IntervalIndex<T>` over a fixed set of
  elementary intervals supplied at construction.
- `validate()` checks interval ordering, stored maxima, segment-tree aggregates,
  and size.

## Implementations and complexity

| Structure | Build | `insert` / `update` | `delete` | Query | Space |
|-----------|-------|---------------------|----------|-------|-------|
| `IntervalTree` (centered) | O(n log n) | O(1) recorded | O(1) recorded; next query rebuilds in O(n log n) | O(log n + k) `stab`; O(n) worst `overlap`; O(log n + k) `enclosing` | O(n) |
| `AugmentedIntervalTree` | O(n log n) | O(log n) | O(log n) | O(min(n, k log n)) stab/overlap | O(n) |
| `IntervalSegmentTree` | O(m) over `m` coordinates | O(log m) | O(log m) | O(log m + k) `stab`; O(n) `overlap`/`enclosing` | O(m + n log m) |
| `SegmentTree` (aggregate) | O(n) | O(log n) point and range | — | O(log n) range aggregate | O(n) |
| `RangeTree` (1D, sorted array) | O(n log n) | O(n) sorted splice | O(log n) lookup plus O(n) splice | O(log n + k) `range` | O(n) |
| `RangeTreeD` (d-dim) | O(n log^{d-1} n) | O(1) recorded, O(n log^{d-1} n) rebuild | O(1) recorded, rebuild | O(log^d n + k) | O(n log^{d-1} n) |
| `PrioritySearchTree` | O(n log n) expected | O(log n) expected | O(log n) expected plus O(m) for same-`x` points | O(log n + k) typical three-sided | O(n) |
| `FenwickTree` | O(n) | O(log n) | — | O(log n) prefix, range, and `lowerBound` | O(n) |
| `SparseTable` | O(n log n) | — | — | O(1) idempotent range query | O(n log n) |
| `RangeMinimumQuery` (sparse table) | O(n log n) | — | — | O(1) | O(n log n) |

Definitions: `n` elements, `m` elementary coordinates for
`IntervalSegmentTree`, `k` reported results, `d` dimensions. A `SegmentTree`
supports lazy range updates in `O(log n)`. A range tree with fractional
cascading answers `O(log^{d-1} n + k)`.

### Notes

- **Interval tree (centered):** a balanced tree over endpoint values; each
  interval is stored at the highest node whose split value it contains, in two
  lists sorted by `lo` and by `hi` (Edelsbrunner, McCreight). A stabbing query
  walks one root-to-leaf path and scans each node's list only as far as the
  matches, giving `O(log n + k)`. The completed implementation records
  insertions and deletions immediately and rebuilds the centered tree on the
  next query; `AugmentedIntervalTree` is the fully incremental variant.
- **Augmented interval tree:** a balanced BST keyed by `lo`, augmented with the
  maximum `hi` in each subtree. Pruning on the subtree maximum finds one
  overlap in `O(log n)` but reports all `k` in `O(min(n, k log n))`. It is kept
  as a simple reference implementation.
- **Interval segment tree:** the classic segment tree; each interval is stored
  at `O(log n)` canonical nodes, so space is `O(n log n)`. Stabbing walks one
  path and reports every interval stored on it.
- **Segment tree (aggregate):** stores canonical segments in an array tree.
  `build` is linear; point updates and range queries are logarithmic. Lazy
  propagation defers range assignments/additions to children.
- **Range tree:** a balanced tree on the primary coordinate; each node stores a
  sorted secondary structure. Fractional cascading is optional. The 1D
  `RangeTree` degenerates to a sorted array of `(key, insertion order)` kept
  current on every update: `insert` splices into place (O(n) element moves),
  `delete(key, value?)` removes the earliest live insertion with that key and,
  when given, that value (compared like a `Map` key, so `NaN` matches `NaN`),
  found in O(1) expected time through a per-key, per-value deletion index and
  located in the array by binary search, then spliced out (O(n) moves).
- **Priority search tree:** a treap on `x` whose nodes satisfy heap order on
  `y` and whose subtrees cache their minimum `y`. A three-sided query prunes
  subtrees outside `[xMin, xMax]` or entirely above `yMax`.
- **Fenwick tree:** implicit binary indexed tree over an array; each prefix
  decomposes into O(log n) stored partial sums. `lowerBound` walks the tree
  top-down.
- **Sparse table:** stores the aggregate of every power-of-two window; an
  idempotent query overlaps two windows.
- **Range minimum query:** a sparse table over the array indexes; an idempotent
  query overlaps two power-of-two windows. Part 23 uses the same sparse-table
  technique for `lcp(i, j)`.
- All structures use O(n) or O(n log n) space; the range tree's extra factor is
  the dominant memory cost for high dimensions.

## Example

```js
import { IntervalTree } from 'ds-app/interval-trees';

const tree = new IntervalTree();
tree.insert({ lo: 1, hi: 5 }, 'a');
tree.insert({ lo: 4, hi: 9 }, 'b');
tree.insert({ lo: 12, hi: 15 }, 'c');

tree.stab(4);    // ['a', 'b']
tree.overlap({ lo: 6, hi: 13 }); // ['b', 'c']
tree.validate(); // true
```

## Conformance checklist

- Interval queries are differential-tested against a linear scan on random
  interval sets, including empty, touching, nested, and duplicate intervals.
- Segment-tree aggregates match a brute-force fold after random point and range
  updates.
- Range-tree queries match a nested-loop reference for 2D and 3D.
- Priority-search-tree three-sided queries match a filtered scan.
- Fenwick prefix sums and `lowerBound` match a brute-force fold after random
  updates; RMQ and sparse-table answers match a linear scan on random and
  monotone arrays.
- `validate()` detects a wrong subtree maximum, a stale lazy tag, and a
  misordered range-tree node.
