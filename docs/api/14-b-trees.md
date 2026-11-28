# Part 14 — B Trees

**Module:** `ds-app/b-trees` · **Source:** `src/b-trees/` · **Status:** done

## Scope

Multiway search trees with high fan-out, designed for block storage and
cache-efficient ordered dictionaries: B-trees, B+-trees, B*-trees, and 2-3-4
trees. All use the ordered-map surface plus bulk loading and height access.

Current implementation: `BTree`, the general order-parameterized tree,
`BPlusTree`, the linked-leaf B+-tree, `BStarTree`, the two-to-three-split
B*-tree, and `TwoThreeFourTree`, the order-4 special case. All ship the full
ordered-map surface, top-down search with split-on-overflow insertion,
borrow/merge underflow repair, linear-time `bulkLoad`, cached subtree counts
for `at`/`indexOf`, and serialization. `BPlusTree` stores separator keys only
in internal nodes and all entries in doubly linked leaves, so range scans and
sequential iteration follow the leaf chain after one root descent. `BStarTree`
redistributes an overflowing node with a sibling before splitting and turns two
full siblings into three nodes, which raises the average fill factor.

## Common API

```ts
import type { Comparator, OrderedMap } from 'ds-app/core';

export interface BTreeOptions<K> {
  order?: number;
  compare?: Comparator<K>;
}

export interface BTreePageStats {
  readonly pageReads: number;
  readonly pageWrites: number;
  readonly reads: number;
  readonly writes: number;
  readonly blockTransfers: number;
  resetPageCounters(): void;
}

export interface BTree<K, V = K> extends OrderedMap<K, V>, BTreePageStats {
  readonly order: number;
  readonly height: number;
  readonly minFill: number;
  bulkLoad(entries: Iterable<[K, V]>): void;
  asPromise(): PromiseBTree<K, V>;
}
```

`PromiseBTree` (also exported as `AsyncBTree`) exposes the same operations
with Promise results: `get/set/delete/min/max/predecessor/successor/at/indexOf`,
`range/keys/values/entries/toArray`, `bulkLoad`, `clear`, `validate`, and
`serialize`. Every concrete B-tree also exposes `getAsync`, `setAsync`, and the
other `*Async` methods directly.

Shared members come from [`Container`](./00-common-contract.md#container);
`set/get/has/delete/min/max/predecessor/successor/range` come from
[`OrderedMap`](./00-common-contract.md#ordered-map--ordered-set).

### Semantics

- `order` is the maximum number of children per internal node; it must be at
  least 3. `TwoThreeFourTree` fixes it to 4 and throws `RangeError` for any
  other explicit value. `minFill` is `ceil(order / 2)` for B-trees and
  B+-trees; B*-trees report the nominal two-thirds target `ceil(2 · order / 3)`
  but enforce `ceil(order / 2)`. The 2-3-4 tree reports 2.
- Every leaf is at the same depth; `height` is the number of edges from root to
  leaf.
- In a B+-tree, internal nodes store separator keys only; all entries live in
  linked leaves. In a B-tree, entries may live in internal nodes.
- `bulkLoad` requires entries sorted by key ascending and replaces the current
  contents. Unsorted input throws `RangeError` before the tree is changed;
  comparator-equal keys keep the last value, matching repeated `set`.
- `validate()` checks node occupancy, key order, child-range containment, equal
  leaf depth, parent links, cached subtree counts, leaf links (B+-tree), and
  size. It never mutates the tree, so it can be called repeatedly in tests.
- Each node is treated as one disk page. The tree counts simulated block
  transfers: `pageReads` increments once per node visited. `pageWrites` uses a
  path-write model: a successful `set` or `delete` records `height + 1` pages,
  one for each node on the root-to-leaf path; `clear` records one page for the
  discarded root and `bulkLoad` records every page it builds. A split's new
  sibling page and the sibling pages touched by delete's borrow/merge are not
  counted separately, so this is a lower bound on physical writes that still
  expresses the `O(log_B n)` bound. `blockTransfers` is their sum, and
  `resetPageCounters()` starts a fresh measurement window.
- `MemoryBlockStore` (aliases `MemoryPageStore`, `DiskPageStore`) is a
  dependency-free page store with configurable `blockSize`, `memorySize`, and
  asynchronous `readAsync`/`writeAsync` methods for modelling disk latency. It
  counts `reads`, `writes`, and `blockTransfers` independently of the tree.

## Implementations and complexity

| Operation | B-tree | B+-tree | B*-tree | 2-3-4 tree |
|-----------|--------|---------|---------|------------|
| `get` / `has` | O(log n) | O(log n) | O(log n) | O(log n) |
| `set` | O(log n) | O(log n) | O(log n) | O(log n) |
| `delete` | O(log n) | O(log n) | O(log n) | O(log n) |
| `min` / `max` | O(log n) | O(log n) | O(log n) | O(log n) |
| `predecessor` / `successor` | O(log n) | O(log n) | O(log n) | O(log n) |
| `range` | O(log n + k) | O(log n + k), O(k) sequential scan | O(log n + k) | O(log n + k) |
| `bulkLoad` (sorted) | O(n) | O(n) | O(n) | O(n) |
| `height` | O(1) | O(1) | O(1) | O(1) |
| Point lookup transfers | O(log_B n) | O(log_B n) | O(log_B n) | O(log_B n) |
| Range transfers | O(log_B n + k/B) | O(log_B n + k/B) | O(log_B n + k/B) | O(log_B n + k/B) |
| Promise API overhead | O(1) microtask | O(1) microtask | O(1) microtask | O(1) microtask |
| Space | O(n) | O(n) | O(n) | O(n) |

Definitions: `n` entries, `k` reported entries. With node capacity `B`, a search
touches `O(log_B n)` nodes. On block storage, B+-tree range scans cost
`O(log_B n + k/B)` block transfers because leaves are linked. The table lists
the full family; every column is implemented.

### Notes

- `BTree`, `BPlusTree`, and `BStarTree` use split-on-overflow insertion and
  merge/borrow-on-underflow deletion. Each node caches its subtree entry count,
  so `at` and `indexOf` are `O(log n)` and stay consistent through splits,
  borrows, merges, and `bulkLoad`.
- The general `BTree`, `BPlusTree`, and `BStarTree` accept any integer `order`
  of at least 3, defaulting to 4. `TwoThreeFourTree` is the same algorithm with
  `order` fixed to 4.
- The B+-tree keeps all values in leaves and links leaves in key order; this
  makes range scans and sequential iteration cache-friendly.
- The B*-tree uses two-to-three redistribution before splitting, raising measured
  average occupancy above the nominal two-thirds target and reducing space
  overhead. The average-fill test in `tests/unit/b-trees-bstar.test.ts` and
  `npm run benchmark:phase4-b-trees` report the measured values. An overflowing
  node first rebalances with a sibling that has room; when both are full, the
  pair and its parent separator become three nodes.
- The 2-3-4 tree is the order-4 special case; it is isomorphic to a red-black
  tree and is included for teaching and cross-checking.
- `bulkLoad` constructs the tree directly in linear time from sorted input. The
  2-3-4 tree chooses the smallest height that fits the input, then fills each
  node with a feasible number of separator entries and recursively partitions
  the remaining entries across its children, so every subtree lands inside its
  occupancy window. Repeated `set` on sorted input costs `O(n log n)`.
- `validate()` is O(n) and is intended for tests, not hot paths.
- Page counters are logical, not wall-clock measurements: one node equals one
  block. They make the `O(log_B n)` and `O(log_B n + k/B)` bounds observable in
  tests and in `npm run benchmark:phase4-b-trees`. `MemoryBlockStore` adds real
  asynchronous page I/O on top of the same model.

## Example

```js
import { BTree } from 'ds-app/b-trees';

const wide = new BTree({ order: 8 });
[3, 1, 4, 1, 5, 9, 2, 6].forEach((k) => wide.set(k, k * 10));

wide.get(4);              // 40
wide.order;               // 8
wide.minFill;             // 4
wide.height;              // 0
wide.validate();          // true
```

```js
import { BPlusTree } from 'ds-app/b-trees';

const index = new BPlusTree({ order: 8 });
[3, 1, 4, 1, 5, 9, 2, 6].forEach((k) => index.set(k, k * 10));

index.get(4);             // 40
[...index.range(2, 5)];   // [[2, 20], [3, 30], [4, 40], [5, 50]]
index.height;             // 0
index.validate();         // true
```

```js
import { BStarTree } from 'ds-app/b-trees';

const dense = new BStarTree({ order: 8 });
[3, 1, 4, 1, 5, 9, 2, 6].forEach((k) => dense.set(k, k * 10));

dense.get(4);             // 40
dense.minFill;            // 6
[...dense.keys()];        // [1, 2, 3, 4, 5, 6, 9]
dense.validate();         // true
```

```js
import { TwoThreeFourTree } from 'ds-app/b-trees';

const tree = new TwoThreeFourTree((a, b) => a - b);
[3, 1, 4, 1, 5, 9, 2, 6].forEach((k) => tree.set(k, k * 10));

tree.get(4);              // 40
[...tree.keys()];         // [1, 2, 3, 4, 5, 6, 9]
tree.range(2, 5);         // entries for 2, 3, 4, 5
tree.validate();          // true

tree.bulkLoad([[10, 100], [20, 200]]);
tree.height;              // 0
```

```js
import { BPlusTree, MemoryBlockStore, PromiseBTree } from 'ds-app/b-trees';

const tree = new BPlusTree({ order: 8 });
const asyncTree = new PromiseBTree(tree);
await asyncTree.set(1, 'one');
await asyncTree.set(2, 'two');
await asyncTree.range(1, 2);  // [[1, 'one'], [2, 'two']]

tree.resetPageCounters();
await asyncTree.get(2);
tree.pageReads;               // height + 1 logical page reads
tree.blockTransfers;          // reads + writes

const store = new MemoryBlockStore({ blockSize: 4096 });
const page = store.allocate();
await store.writeAsync(page, new Uint8Array([1, 2, 3]).buffer);
await store.readAsync(page);
store.blockTransfers;         // 2
```

## Conformance checklist

- All Phase 4 ordered trees, including the B-tree variants, pass the shared
  suite in `tests/unit/ordered-map-conformance.ts` through
  `tests/unit/phase4-conformance.test.ts`; the B-tree-specific files
  `tests/unit/b-trees.test.ts`, `tests/unit/b-trees-bplus.test.ts`,
  `tests/unit/b-trees-bstar.test.ts`, and `tests/unit/b-trees-234.test.ts`
  cover implementation details.
- `tests/unit/phase4-validate.test.ts` verifies that `validate()` accepts intact
  trees without mutating them and reports deliberate corruption (underfull or
  overfull nodes, unordered keys, out-of-range keys, stale counts, bad parent
  links, wrong size/height, mismatched values, and broken B+-tree leaf links).
- Occupancy bounds hold after random insert/delete sequences, including
  underflow at the root.
- B*-tree insertion rebalances with a sibling when possible and still validates
  after two-to-three splits at every level; its measured average occupancy
  exceeds the nominal two-thirds target.
- All leaves stay at the same depth; B+-tree leaf links match key order.
- `bulkLoad` matches repeated `set` and rejects unsorted input.
- `validate()` detects overfull/underfull nodes, an out-of-range key, a stale
  subtree count, and a broken leaf link.
- Page-traffic tests in `tests/unit/b-trees-disk.test.ts` assert point reads,
  range transfers, bulk-load writes, Promise API parity, and that wider orders
  reduce lookup transfers.
- Large loads are benchmarked for block-transfer counts as well as time; run
  `npm run benchmark:phase4-b-trees` for the current B-tree comparisons.
