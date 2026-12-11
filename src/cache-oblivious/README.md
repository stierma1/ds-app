# cache-oblivious — van Emde Boas layouts, packed-memory arrays, and funnels

Structures whose memory-transfer cost is optimal for every cache size and block
size without knowing either. The module ships:

- `VebLayoutTree` — the static van Emde Boas layout: a complete search tree
  stored by recursively splitting at half height, so every root-to-leaf path
  crosses `O(log_B n)` blocks for every `B`.
- `PackedMemoryArray` — a sorted array with gaps and a density hierarchy; an
  overflowing window is spread instead of shifted, keeping density in
  `[1/4, 3/4]`.
- `CacheObliviousBTree` — a van Emde Boas index over a packed-memory array,
  implementing the shared `OrderedMap` contract.
- `FunnelHeap` — the portable funnel-heap reference, a `PriorityQueue<T>` with
  duplicate support.
- `funnelSort` — a `k`-way funnel sort with `k ≈ sqrt(n)` and a tournament
  merger; matches `Array.prototype.sort` with the same comparator.
- `SimulatedBlockModel` — ideal-cache bookkeeping: callers report the positions
  they touch and the model counts block misses under a configurable `B` and `M`.

Bounds are stated in memory transfers in the ideal-cache model with block size
`B` and cache size `M`, under the tall-cache assumption `M = Ω(B²)`.

## Contract

```ts
interface StaticSearchTree<K, V = K> {
  readonly size: number;
  readonly compare: Comparator<K>;
  get(key: K): V | undefined;
  predecessor(key: K): [K, V] | undefined;
  successor(key: K): [K, V] | undefined;
  range(lo?: K, hi?: K): IterableIterator<[K, V]>;
  validate(): true | string;
}

interface PackedMemoryArray<T> {
  readonly size: number;
  readonly capacity: number;
  readonly compare: Comparator<T>;
  insert(value: T): void;
  delete(value: T): boolean;
  scan(lo?: T, hi?: T): IterableIterator<T>;
  validate(): true | string;
}

interface CacheObliviousBTree<K, V = K> extends OrderedMap<K, V> {
  readonly transfers: number;   // simulated, 0 without a block model
}

interface FunnelHeap<T> extends PriorityQueue<T> {
  readonly compare: Comparator<T>;
}

function funnelSort<T>(values: ArrayLike<T>, compare?: Comparator<T>): T[];
```

The static tree is built once from sorted input and throws `UnsupportedError`
on `set`, `delete`, and `clear`. A packed-memory array reserves `undefined` as
its gap sentinel. `transfers` is the counter of the `SimulatedBlockModel`
attached to a tree and is `0` when no model is supplied. Every container
serializes to a `{ type, version, ... }` record and offers a static
`deserialize`.

## Example

```js
import {
  CacheObliviousBTree,
  PackedMemoryArray,
  VebLayoutTree,
  funnelSort,
} from 'ds-app/cache-oblivious';

const staticTree = VebLayoutTree.fromEntries([[9, 'nine'], [2, 'two'], [7, 'seven']]);
staticTree.get(7);           // 'seven'
staticTree.predecessor(7);   // [2, 'two']
[...staticTree.range(2, 9)]; // [[2, 'two'], [7, 'seven'], [9, 'nine']]

const array = new PackedMemoryArray((a, b) => a - b);
[9, 2, 7, 4].forEach((value) => array.insert(value));
[...array.scan(3, 8)];       // [4, 7]
array.validate();            // true

const tree = new CacheObliviousBTree((a, b) => a - b);
for (const k of [9, 2, 7, 4]) tree.set(k, k * 10);
tree.get(7);                 // 70
[...tree.range(3, 8)];       // [[4, 40], [7, 70]]
tree.validate();             // true

funnelSort([3, 1, 2]);       // [1, 2, 3]
```

## Complexity

`n` stored elements, `k` reported elements, `B` block size, `M` cache size.

| Structure | Build | Search | Insert / delete | Range scan of k | Space |
|-----------|-------|--------|-----------------|-----------------|-------|
| `VebLayoutTree` | O(n log n) sort + O(n) layout | O(log_B n) | — | O(log_B n + k/B) | O(n) |
| `PackedMemoryArray` | O(n log n) insertions | O(log n) comparisons | O(log n) comparisons, amortized `O(log n)` moves | O(log n + k) | O(n) |
| `CacheObliviousBTree` | O(n log n) insertions | O(log_B n) | O(log n + log² n / B) amortized | O(log_B n + k/B) | O(n) |
| `FunnelHeap` | O(n) | `peek` O(1) | O(log n) | — | O(n) |
| `funnelSort` | — | — | — | O(n log n) comparisons | O(n) |

The portable `FunnelHeap` keeps a binary heap rather than the Brodal-Fagerberg
sequence of funnels; its `O(log n)` bounds are those of the reference
representation, while `funnelSort`, the van Emde Boas layout, and the packed
array realize the cache-oblivious layouts and transfer counts.

## Notes

- **van Emde Boas layout:** the complete tree of `n` nodes is filled in-order
  from the sorted input and then written out by recursively laying the top tree
  and each bottom subtree. Search compares at the current slot and follows the
  stored child indices, so the physical addresses walked are contiguous at
  every scale.
- **Packed-memory array:** elements are stored in a power-of-two array of gaps.
  An insertion that finds an adjacent gap costs one move; otherwise the
  enclosing power-of-two window is rebalanced by spreading its elements, and
  the global density is restored by doubling or halving the array.
- **Cache-oblivious B-tree:** the packed array is the source of truth and the
  van Emde Boas index maps keys to ranks. An update rebalances the array and
  invalidates the index, which is rebuilt on the next read.
- **Simulated block model:** `SimulatedBlockModel` keeps an LRU set of block
  ids and counts a transfer on every miss. Attach one to `VebLayoutTree` or
  `CacheObliviousBTree`; `transfers` then reflects its counter.
- **Validation:** the static tree checks slot counts, parent/child links, and
  in-order ordering; the packed array checks gap bookkeeping, ordering, and the
  density thresholds; the B-tree checks both layers and index ranks; the heap
  checks the parent-before-child invariant.

## Tests and benchmarks

`tests/unit/cache-oblivious.test.ts` differential-tests the static tree, the
packed-memory array, and the B-tree against sorted reference models over
randomized operations, runs the shared ordered-map conformance suite, checks
the simulated transfer counts shrink as `B` grows, verifies `funnelSort` on
random, sorted, reversed, duplicate-heavy, and string input, and exercises
serialization, corruption detection, and iterator invalidation. Run
`npm run benchmark:phase7-cache-oblivious` for build, search, range, rebalance,
heap, and sort timings plus transfer counts across block sizes.
