# b-trees — B-tree, B+-tree, B*-tree, and 2-3-4 tree

Multiway ordered dictionaries for cache-friendly storage. This module ships
`BTree`, the general order-parameterized B-tree, `BPlusTree`, the linked-leaf
B+-tree, `BStarTree`, the two-to-three-split B*-tree, and `TwoThreeFourTree`,
its order-4 special case.

## Contract

`BTree<K, V>`, `BPlusTree<K, V>`, `BStarTree<K, V>`, and
`TwoThreeFourTree<K, V>` implement the `BTree<K, V>` contract from
[`docs/api/14-b-trees.md`](../../docs/api/14-b-trees.md), which extends
`OrderedMap<K, V>`:

- `set/get/has/delete`, `min/max`, `predecessor/successor`, `at/indexOf`, and
  ascending `range/keys/values/entries` iteration.
- `BTree`, `BPlusTree`, and `BStarTree` accept any integer `order` of at least
  3 and default to 4; `TwoThreeFourTree` always uses order 4 and rejects any
  other explicit value with `RangeError`. `minFill` is `ceil(order / 2)` for
  `BTree` and `BPlusTree`; `BStarTree` reports the nominal two-thirds target
  `ceil(2 * order / 3)` but enforces `ceil(order / 2)`. `TwoThreeFourTree`
  reports 2. `height` is the number of edges from the root to a leaf (`-1` when
  empty). The constructor accepts either a comparator or `BTreeOptions`.
- `BPlusTree` stores separator keys in internal nodes and all entries in
  linked leaves. `range` performs one root descent and then follows the leaf
  chain, so sequential scans never revisit internal nodes.
- `BStarTree` redistributes an overflowing node with a sibling that has room;
  when both siblings are full it splits the pair and its parent separator into
  three nodes, which raises the average fill factor.
- `bulkLoad(entries)` requires ascending keys, replaces the contents in linear
  time, and throws `RangeError` before modifying the tree when a key is smaller
  than its predecessor. Comparator-equal keys keep the last value, matching
  repeated `set`.
- `validate()` checks occupancy, strict separator and leaf key order,
  child-range containment, parent links, equal leaf depth, cached subtree
  counts, size, and the doubly linked leaf chain.
- `serialize()` / `deserialize(json, compareOrOptions?)` use the stable
  `{ type: "BTree" | "BPlusTree" | "BStarTree" | "TwoThreeFourTree", version: 1, entries }`
  shape.
- Every variant exposes a Promise API: `PromiseBTree` (alias `AsyncBTree`) and
  the direct `getAsync/setAsync/deleteAsync/rangeAsync/...` methods on each
  class. `asPromise()` returns the Promise-only wrapper.
- Each node is one logical disk page. `pageReads`, `pageWrites`, and
  `blockTransfers` count simulated block transfers, and
  `resetPageCounters()` starts a fresh measurement window. `MemoryBlockStore`
  (aliases `MemoryPageStore`, `DiskPageStore`) models real pages with
  `readAsync`/`writeAsync` and its own transfer counters.

## Complexity

`n` entries, `k` reported entries.

| Operation | Time | Notes |
|-----------|------|-------|
| `get` / `has` | O(log n) | Root descent through up to `order - 1` keys per node. |
| `set` | O(log n) | B-tree splits at most one node per level on overflow; B*-tree may promote through a two-to-three split. |
| `delete` | O(log n) | B+-tree removes from the leaf; B-tree, B*-tree, and 2-3-4 tree replace an internal entry with its predecessor. Then borrow/merge up the path. |
| `min` / `max` | O(log n) | Leftmost or rightmost spine. |
| `predecessor` / `successor` | O(log n) | Works for absent keys. |
| `at` / `indexOf` | O(log n) | Cached subtree entry counts. |
| `range` | O(log n + k) | B-tree prunes an in-order walk; B+-tree follows linked leaves in O(k). |
| `bulkLoad` | O(n) | Direct construction from sorted entries. |
| `height` | O(1) | Cached and updated on root splits/collapses. |
| Iteration / `toArray` | O(n) | Ascending by key; B+-tree follows the leaf chain. |
| Point lookup transfers | O(log_B n) | One page read per visited node. |
| Range transfers | O(log_B n + k/B) | B+-tree reads linked leaf pages sequentially. |
| Promise API | O(1) microtask | Delegates to the synchronous operation. |
| Space | O(n) | One parent pointer and one count per node. |

## Invariants

1. In-order traversal is strictly increasing under `compare`.
2. Every node holds at most `order - 1` entries, and an internal node has
   exactly one more child than it has entries. The 2-3-4 tree therefore holds
   1-3 entries per node.
3. Every non-root node holds at least `ceil(order / 2) - 1` entries; B*-tree
   redistribution and two-to-three splits normally keep nodes at or above the
   split threshold. The root may hold a single entry but never zero.
4. All leaves are at the same depth, and that depth equals `height`.
5. Every child pointer agrees with its parent pointer, and the root's parent is
   `null`.
6. Every cached subtree count equals the number of entries below it, and the
   root count equals `size`.
7. In a B+-tree, internal nodes hold no values; every entry lives in a leaf,
   and the leaves form a doubly linked list in ascending key order. An internal
   separator is at most the smallest key of its right subtree and greater than
   every key of its left subtree; a delete may leave it below the current
   minimum.
8. In a B*-tree, an overflowing node is first rebalanced with a sibling that
   has room. When the sibling is full, the pair and the parent separator become
   three nodes, with two separators promoted into the parent. Cached counts are
   refreshed through the parent on every redistribution.
9. `bulkLoad` produces the same ordered content as repeated `set` over the same
   deduplicated keys.
10. Simulated page counters are observational only: `validate()` and the
    Promise API do not change the stored entries, and `resetPageCounters()`
    never changes the tree.

## Example

```js
import { BTree } from 'ds-app/b-trees';

const wide = new BTree({ order: 8 });
[3, 1, 4, 1, 5, 9, 2, 6].forEach((key) => wide.set(key, key * 10));

wide.get(4);          // 40
wide.order;           // 8
wide.minFill;         // 4
wide.validate();      // true
```

```js
import { BPlusTree } from 'ds-app/b-trees';

const index = new BPlusTree({ order: 8 });
for (const key of [3, 1, 4, 1, 5, 9, 2, 6]) {
  index.set(key, key * 10);
}

index.get(4);         // 40
[...index.range(2, 5)]; // [[2, 20], [3, 30], [4, 40], [5, 50]]
index.height;         // 0
index.validate();     // true

index.bulkLoad([[10, 100], [20, 200]]);
index.size;           // 2
index.height;         // 0
```

```js
import { BStarTree } from 'ds-app/b-trees';

const dense = new BStarTree({ order: 8 });
for (const key of [3, 1, 4, 1, 5, 9, 2, 6]) {
  dense.set(key, key * 10);
}

dense.get(4);          // 40
dense.minFill;         // 6
[...dense.keys()];     // [1, 2, 3, 4, 5, 6, 9]
dense.height;          // 0
dense.validate();      // true

dense.bulkLoad([[10, 100], [20, 200]]);
dense.size;            // 2
dense.height;          // 0
```

```js
import { TwoThreeFourTree } from 'ds-app/b-trees';

const tree = new TwoThreeFourTree((a, b) => a - b);
for (const key of [3, 1, 4, 1, 5, 9, 2, 6]) {
  tree.set(key, key * 10);
}

tree.get(4);          // 40
[...tree.keys()];     // [1, 2, 3, 4, 5, 6, 9]
tree.at(2);           // [3, 30]
tree.range(2, 5);     // entries for 2, 3, 4, 5
tree.height;          // 1
tree.validate();      // true

tree.bulkLoad([[10, 100], [20, 200]]);
tree.size;            // 2
tree.height;          // 0
```


## Disk-page simulation and Promise API

```js
import {
  BPlusTree,
  MemoryBlockStore,
  PromiseBTree,
} from 'ds-app/b-trees';

const tree = new BPlusTree({ order: 16 });
for (let key = 0; key < 10_000; key++) {
  tree.set(key, key * 2);
}

tree.resetPageCounters();
tree.get(5000);
tree.pageReads;        // logical pages visited by one lookup
tree.pageWrites;       // pages rewritten by the lookup (0)
tree.blockTransfers;   // reads + writes

const asyncTree = new PromiseBTree(tree);
await asyncTree.set(10_001, 20_002);
await asyncTree.range(100, 105);   // [[100, 200], ...]

const store = new MemoryBlockStore({ blockSize: 4096 });
const page = store.allocate();
await store.writeAsync(page, new ArrayBuffer(4096));
await store.readAsync(page);
store.blockTransfers;  // 2
```

## Tests and benchmarks

- `tests/unit/ordered-map-conformance.ts` is the shared ordered-map suite;
  `tests/unit/phase4-conformance.test.ts` runs it against every Phase 4 search
  tree, including all four B-tree variants.
- `tests/unit/phase4-validate.test.ts` checks that `validate()` accepts intact
  trees without mutating them and detects deliberate node, count, parent,
  height, size, and B+-tree leaf-link corruption.
- `tests/unit/b-trees-disk.test.ts` covers transfer counts, the Promise API,
  page-store accounting, and the effect of order on lookup traffic.
- `npm run benchmark:phase4-b-trees` reports time, comparisons, heights, and
  simulated page reads/writes for point lookups, range scans, and bulk loads.
