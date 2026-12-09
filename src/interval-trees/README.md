# interval-trees — interval, segment, range, and priority search trees

One-dimensional interval and range indexes from Part 17. The module ships:

- `IntervalTree` (centered; alias `CenteredIntervalTree`)
- `AugmentedIntervalTree` (dynamic AVL tree keyed by `lo` with subtree `hi` bounds)
- `IntervalSegmentTree` (classic interval segment tree over fixed elementary intervals)
- `SegmentTree` (aggregate array tree with lazy range updates)
- `RangeTree` (one-dimensional range tree)
- `RangeTreeD` / `RangeTree2D` (re-exported d-dimensional range tree from Part 15)
- `PrioritySearchTree` (three-sided queries)
- `FenwickTree` (alias `BinaryIndexedTree`)
- `SparseTable` (idempotent range aggregates)
- `RangeMinimumQuery` (alias `RMQ`)

All interval indexes implement the shared `IntervalIndex<T>` contract. The
support structures implement `Container<T>` where the Part 17 contract says so,
expose `validate()`, and serialize through the common record format.

## Contracts

```ts
interface Interval {
  lo: number;
  hi: number;
}

interface IntervalIndex<T> extends Container<[Interval, T]> {
  insert(interval: Interval, value: T): void;
  delete(interval: Interval, value?: T): boolean;
  stab(point: number): T[];
  overlap(interval: Interval): T[];
  enclosing(point: number): T[];
}

interface SegmentTree<T> extends Container<T> {
  build(values: Iterable<T>): void;
  update(index: number, value: T): void;
  query(lo: number, hi: number): T;
  rangeUpdate(lo: number, hi: number, value: T): void;
}

interface RangeTree<T> extends Container<T> {
  build(points: Iterable<readonly [number, T]>): void;
  range(lo: number, hi: number): T[];
}

interface PrioritySearchTree<T> extends Container<[number, number, T]> {
  insert(x: number, y: number, value: T): void;
  delete(x: number, y: number): boolean;
  query3Sided(xMin: number, xMax: number, yMax: number): T[];
}

interface FenwickTree<T> extends Container<T> {
  build(values: Iterable<T>): void;
  update(index: number, delta: T): void;
  prefix(end: number): T;
  query(lo: number, hi: number): T;
  lowerBound(target: T): number;
}

interface RangeMinimumQuery<T> {
  readonly length: number;
  build(values: Iterable<T>): void;
  query(lo: number, hi: number): number;
  validate(): true | string;
}
```

### Semantics

- Intervals are closed `[lo, hi]` with finite endpoints and `lo <= hi`.
- `stab(p)` reports intervals containing `p`, endpoints included.
- `overlap(q)` reports intervals intersecting `q`, including touching endpoints.
- `enclosing(p)` reports intervals strictly containing `p`: `lo < p < hi`.
- Every interval query and every `PrioritySearchTree` query returns values in
  insertion order. `RangeTree.range` returns ascending key order (see below).
- `delete(interval, value?)` removes the earliest live insertion with those
  endpoints and, when given, that value (compared like a `Map` key, so `NaN`
  matches `NaN`).
- `SegmentTree` and `FenwickTree` ranges are half-open `[lo, hi)`.
- `SegmentTree.query` returns the aggregate; the constructor supplies `combine`
  (default numeric addition) and `identity`. Lazy `rangeUpdate` needs `apply`
  and `compose`; numeric addition is the default.
- `RangeTree.range(lo, hi)` is closed and returns active values in ascending key
  order, with insertion order breaking ties.
- `PrioritySearchTree.query3Sided` selects `xMin <= x <= xMax` and `y <= yMax`.
- `FenwickTree` requires an invertible aggregate: `add`, `subtract`, and
  `identity` default to numeric addition, subtraction, and `0`. The default
  numeric group accepts only finite numbers (`TypeError`; `NaN` and infinities
  have no inverse), and an `update` whose result would overflow throws
  `RangeError` without changing anything. A range is a prefix difference, so
  with floats it inherits cancellation error from large neighbouring values. `lowerBound`
  returns the smallest zero-based index whose prefix reaches `target`, or `size`
  when the whole array is below `target`; it is numeric and requires
  non-negative values.
- `SparseTable` requires an idempotent `combine` (default numeric minimum). An
  empty range returns `identity` (default `Infinity`). The default minimum
  accepts only numbers other than `NaN`; the default `SegmentTree` sum accepts
  only numbers. Other values throw `TypeError`.
- `build` is atomic in `SegmentTree`, `FenwickTree`, `SparseTable`, and
  `RangeMinimumQuery`: if a value or a callback throws, the previous contents
  stay in place.
- `RangeMinimumQuery.query(lo, hi)` returns the index of the leftmost minimum in
  `[lo, hi)` under the constructor comparator. An empty range throws
  `RangeError`; `minimum(lo, hi)` returns the value.
- `IntervalSegmentTree` fixes its coordinates at construction. Inserted closed
  intervals must have both endpoints among those coordinates; a degenerate point
  interval is stored in a per-coordinate bucket.
- Invalid intervals, non-finite coordinates, reversed bounds, out-of-range
  indexes, and `undefined` values throw `TypeError` or `RangeError`.

## Complexity

`n` stored elements, `k` reported results, `h` tree height.

| Structure | Build | `insert` / `update` | `delete` | Query | Space |
|-----------|-------|---------------------|----------|-------|-------|
| `IntervalTree` (centered) | O(n log n) | O(1) recorded | O(1) recorded; next query rebuilds in O(n log n) | O(log n + k) `stab`; O(n) worst `overlap`; O(log n + k) `enclosing` | O(n) |
| `AugmentedIntervalTree` | O(n log n) | O(log n) | O(log n) | O(min(n, k log n)) stab/overlap | O(n) |
| `IntervalSegmentTree` | O(m) over `m` coordinates | O(log m) | O(log m) | O(log m + k) `stab`; O(n) `overlap`/`enclosing` | O(m + n log m) |
| `SegmentTree` | O(n) | O(log n) point and range | — | O(log n) range | O(n) |
| `RangeTree` (1D) | O(n log n) | O(n) sorted insert | O(log n) lookup plus O(n) splice | O(log n + k) | O(n) |
| `PrioritySearchTree` | O(n log n) expected | O(log n) expected | O(log n) expected plus O(m) for `m` identical `(x, y)` points | O(log n + k) typical, O(k log n) worst | O(n) |
| `FenwickTree` | O(n) | O(log n) | — | O(log n) prefix, range, `lowerBound` | O(n) |
| `SparseTable` | O(n log n) | — | — | O(1) idempotent | O(n log n) |
| `RangeMinimumQuery` | O(n log n) | — | — | O(1) | O(n log n) |
| `RangeTreeD` (d-dim) | O(n log^{d-1} n) | O(1) recorded, rebuild | O(1) recorded, rebuild | O(log^d n + k) | O(n log^{d-1} n) |

Interval-index deletions also do one hash lookup in the deletion index (O(1)
expected), however many duplicates share the endpoints. The interval queries
sort their `k` matches into insertion order, which adds O(k log k) when the
matches come from many nodes.

Implementation notes:

- The centered tree rebuilds after mutations. The rebuild sorts the intervals
  once by `lo` and once by `hi`; each level finds its median endpoint by merging
  those orders and partitions them stably, so it is O(n log n) in total. A
  stabbing query then walks one root-to-leaf path and scans one sorted center
  list only as far as matches.
  Overlap queries prune by the subtree `lo`/`hi` bounds and, at each node, scan
  only the prefix of the `byLo` or `byHi` list that can intersect the query.
- `AugmentedIntervalTree` is an AVL tree keyed by `(lo, hi, seq)` with subtree
  `minLo`/`maxHi` bounds, so its height is at most about `1.44 log2 n`; the
  `seed` option is accepted and ignored. All three queries prune on those
  bounds, so the dynamic variant is the fully incremental reference
  implementation.
- `IntervalSegmentTree` decomposes each interval into canonical elementary cells.
  Deletions remove the entry from those cells immediately: each entry records
  its slot in every node list, and removal swaps the last list element into the
  freed slot, so a deletion costs O(log m) however crowded the nodes are. A
  stabbing query visits the cell containing the point and, at an exact
  coordinate, the adjacent cell so intervals ending there are reported.
- `SegmentTree` stores four-node-per-leaf aggregates and lazily defers range
  updates. `validate()` checks every internal aggregate against its children and
  every leaf against its base value plus its own lazy tag. Numeric comparisons
  are exact while every value and update is a safe integer (and the running
  absolute total stays below 2^53); otherwise they allow only the rounding error
  that the recorded magnitudes and operation count can explain. `FenwickTree`
  uses the same rule.
- `RangeTree` keeps the sorted view current: an insertion splices into its key
  order, and a deletion removes the earliest live entry with that key (and, when
  given, that value, compared like a `Map` key so `NaN` matches `NaN`), so
  queries never re-sort. Like the interval indexes it keeps a deletion index —
  per key, a linked list of live entries in insertion order plus one such list
  per value — so `delete` never scans duplicates of its key; it then finds the
  entry in the sorted view by binary search on `(key, insertion order)`.
  `validate()` checks that index.
- The interval indexes keep a deletion index: per endpoint pair, a linked list
  of live entries in insertion order plus one such list per value, so `delete`
  never scans duplicates.
- The interval indexes, `PrioritySearchTree`, and `RangeTree` keep an
  insertion-order entry list for iteration and serialization. Deleted entries are
  dropped from it once they outnumber the live ones, so storage stays `O(n)`.
- `PrioritySearchTree` is a treap keyed by `(x, seq)`, one node per point, so
  random priorities keep it balanced for sorted, reversed, equal-`x`, and
  duplicate input. Every node caches the minimum-`y` entry of its subtree (heap
  order on `y`) and its `x` bounds, so a three-sided query prunes subtrees outside
  the `x` window or entirely above `yMax`. It is not McCreight's leaf-oriented
  tree: thinly spread matches can cost `O(k log n)` node visits. A per-point
  index finds the earliest insertion for `delete(x, y)`.
- `FenwickTree` stores partial aggregates and walks index bits for prefix sums.
  `lowerBound` walks the implicit tree top-down.
- `SparseTable` answers any idempotent aggregate from two overlapping
  power-of-two windows. `RangeMinimumQuery` stores index minima and chooses the
  leftmost on ties.

## Invariants

1. **Centered tree:** every live interval is stored at exactly one node whose
   center it contains, in both of that node's lists; `byLo` is ascending by `lo`; `byHi` is descending by `hi`; left
   subtree intervals end before the center and right subtree intervals start
   after it; subtree `lo`/`hi` bounds are correct.
2. **Augmented tree:** AVL search order is `(lo, hi, seq)`, every node stores
   its height and children's heights differ by at most one, every node caches
   its subtree `minLo`/`maxHi`, and every stored entry is active.
3. **Interval segment tree:** coordinates are strictly increasing; every active
   interval waits at exactly its canonical nodes (or its point bucket), no
   interval is stored twice in one node, and every recorded slot is correct.
4. **Aggregate segment tree:** every node aggregate equals the combined
   aggregates of its children plus its own pending tag; every leaf equals its
   base value plus its pending tag.
5. **Range tree:** the active entries appear in ascending `(key, seq)` order in
   the sorted view.
6. **Priority search tree:** treap search order is `(x, seq)` with one node per
   point, parent priority is at least each child's priority, every node caches
   the minimum-`y` entry of its subtree (ties by insertion order) and its
   `minX`/`maxX`, the per-point deletion index holds exactly the live points in
   insertion order, and the node count matches `size`.
7. **Fenwick tree:** every stored partial aggregate equals the fold of the
   corresponding implicit range of base values.
8. **Sparse table / RMQ:** there is one level per power-of-two width up to `n`,
   and every window stores the aggregate (or leftmost minimum index) of exactly
   that window.
9. **Interval deletion index:** it links exactly the live entries, each under
   its endpoints and its value, in insertion order.

`validate()` checks the size counter, stored values, and the invariants above.
It returns the first failure as a string and never mutates the structure. The
centered and range trees validate their entries while a rebuild is pending and
the full structure once it is built.

## Serialization

Interval indexes serialize their active intervals in insertion order:

```json
{
  "type": "AugmentedIntervalTree",
  "version": 1,
  "entries": [[1, 5, "a"], [4, 9, "b"]]
}
```

`IntervalSegmentTree` adds its fixed coordinates. A payload whose entries are not
on its coordinates is malformed and throws `TypeError`:

```json
{
  "type": "IntervalSegmentTree",
  "version": 1,
  "coordinates": [0, 5, 10],
  "entries": [[0, 10, "all"]]
}
```

`SegmentTree`, `RangeTree`, `PrioritySearchTree`, `FenwickTree`, `SparseTable`,
and `RangeMinimumQuery` use their own `{ type, version, values }` or
`{ type, version, entries }` payloads. Aggregates, comparators, metrics, and
apply/compose callbacks are functions and are not serialized; pass them through
`options` to `deserialize`. Malformed payloads never produce a partially
populated structure.

## Example

```js
import {
  AugmentedIntervalTree,
  FenwickTree,
  IntervalTree,
  PrioritySearchTree,
  RangeMinimumQuery,
  RangeTree,
  SegmentTree,
  SparseTable,
} from 'ds-app/interval-trees';

const intervals = new IntervalTree();
intervals.insert({ lo: 1, hi: 5 }, 'a');
intervals.insert({ lo: 4, hi: 9 }, 'b');
intervals.insert({ lo: 12, hi: 15 }, 'c');

intervals.stab(4);               // ['a', 'b']
intervals.overlap({ lo: 6, hi: 13 }); // ['b', 'c']
intervals.enclosing(4);          // []
intervals.validate();            // true

const dynamic = new AugmentedIntervalTree({ seed: 1 });
dynamic.insert({ lo: 0, hi: 10 }, 'x');
dynamic.stab(5);                 // ['x']

const sums = new SegmentTree();
sums.build([1, 2, 3, 4, 5]);
sums.query(1, 4);                // 9
sums.rangeUpdate(0, 5, 2);       // add 2 to every element
sums.query(0, 5);                // 25

const keys = new RangeTree();
keys.build([[1, 'a'], [4, 'b'], [8, 'c']]);
keys.range(2, 8);                // ['b', 'c']

const points = new PrioritySearchTree();
points.insert(3, 9, 'low');
points.insert(7, 2, 'high');
points.query3Sided(0, 10, 5);    // ['high']

const fenwick = new FenwickTree([1, 2, 3, 4]);
fenwick.prefix(3);               // 6
fenwick.query(1, 3);             // 5
fenwick.lowerBound(4);           // 2

const sparse = new SparseTable([4, 1, 9, 3]);
sparse.query(0, 4);              // 1

const rmq = new RangeMinimumQuery([4, 1, 9, 3, 1]);
rmq.query(2, 5);                 // 3 (leftmost minimum)
rmq.minimum(2, 5);               // 1
```

## Testing and benchmarks

- `tests/unit/interval-trees.test.ts` runs every interval index against a
  linear model over randomized insert/delete sequences, covers empty, touching,
  nested, point, and duplicate intervals, differential-tests the aggregate
  segment tree under point and lazy range updates, and checks the range tree,
  priority search tree, Fenwick tree, sparse table, and RMQ.
- `npm run benchmark:phase6-interval` compares stabbing, range aggregates,
  closed key ranges, and three-sided queries against linear scans at two sizes.
