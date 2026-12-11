# cache-oblivious — van Emde Boas layouts, packed-memory arrays, and funnels

Structures whose memory-transfer cost is optimal for every cache size and block
size without knowing either. The module ships:

- `VebLayoutTree` — the static van Emde Boas layout: a complete search tree
  stored by recursively splitting at half height, so every root-to-leaf path
  crosses `O(log_B n)` blocks for every `B`.
- `PackedMemoryArray` — a sorted array with gaps, cut into `Θ(log n)`-slot
  segments under a window hierarchy of density thresholds (`[1/8, 1]` per
  segment up to `[1/4, 3/4]` for the whole array); an overflowing window is
  spread evenly instead of shifted.
- `CacheObliviousBTree` — a van Emde Boas index over the segments of a
  packed-memory array, patched in place on every rebalance, implementing the
  shared `OrderedMap` contract.
- `FunnelHeap` — the portable funnel-heap reference, a `PriorityQueue<T>` with
  duplicate support.
- `funnelSort` — lazy funnelsort: `n^(1/3)` runs merged by an `n^(1/3)`-funnel
  of binary mergers with recursively laid-out buffers; stable, and matches
  `Array.prototype.sort` with the same comparator.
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

function funnelSort<T>(
  values: ArrayLike<T>,
  compare?: Comparator<T>,
  options?: { blockModel?: SimulatedBlockModel },
): T[];
```

The static tree is built once from sorted input and throws `UnsupportedError`
on `set`, `delete`, and `clear`. A packed-memory array rejects `undefined`
elements and stores numbers in a `Float64Array` (switching to a plain array at
the first non-number). `transfers` is the counter of the `SimulatedBlockModel`
attached to a structure and is `0` when no model is supplied. Every container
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
| `VebLayoutTree` | O(n) from sorted input (O(n log n) otherwise) | O(log_B n) | — | O(log_B n + k/B) | O(n) |
| `PackedMemoryArray` | O(n) and O(n/B) from sorted input | O(log n) comparisons and transfers | O(log n) comparisons, O(log² n) amortized moves, O(log n + log² n / B) amortized transfers | O(log n + k/B) | O(n) |
| `CacheObliviousBTree` | O(n) and O(n/B) from sorted input | O(log_B n) | O(log_B n + log² n / B) amortized | O(log_B n + k/B) | O(n) |
| `FunnelHeap` | O(n) | `peek` O(1) | O(log n) | — | O(n) |
| `funnelSort` | — | — | — | O((n/B) log_{M/B}(n/B)) transfers, O(n log n) comparisons | O(n) |

`at` and `indexOf` on the packed array and the B-tree use a Fenwick tree over
segment counts, `O(log n)`.

The portable `FunnelHeap` keeps a binary heap rather than the Brodal-Fagerberg
sequence of funnels, so it does not meet the part document's
`O((1/B) log_{M/B}(n/B))` amortized bound (an open gap); `funnelSort`, the van
Emde Boas layout, the packed array, and the B-tree realize the cache-oblivious
layouts and transfer counts.

## Notes

- **van Emde Boas layout:** the complete tree of `n` nodes is filled in-order
  from the sorted input and then written out by recursively laying the top tree
  and each bottom subtree. Search compares at the current slot and follows the
  stored child indices, so the physical addresses walked are contiguous at
  every scale.
- **Packed-memory array:** a power-of-two array of slots cut into
  power-of-two segments of at least `max(8, log2 capacity)` slots, each packed
  to its left end and never empty while the array is not. An insertion or
  deletion shifts within its segment (`O(log n)` moves); when that breaks the
  segment's threshold, the smallest enclosing window within its own
  thresholds is spread evenly, and the root thresholds `[1/4, 3/4]` double or
  halve the array.
- **Cache-oblivious B-tree:** the packed array is the source of truth. The van
  Emde Boas index is a perfect tree over the segments whose internal node
  splitting at segment `m` stores the key at the head of `m`; a search descends
  it to one segment, and a rebalance of segments `[lo, hi)` rewrites only
  their routers.
- **Funnel sort:** a `k`-funnel's buffers between the top and bottom trees of
  its van Emde Boas split hold `ceil(k^(3/2))` elements; a merger fills its
  output buffer completely before returning and refills an input only when it
  runs dry.
- **Simulated block model:** `SimulatedBlockModel` keeps an LRU set of block
  ids and counts a transfer on every miss; `access(index, region)` keeps
  separate arrays in separate address spaces. Attach one to `VebLayoutTree`,
  `PackedMemoryArray`, `CacheObliviousBTree`, or `funnelSort`.
- **Validation:** the static tree checks slot counts, occupancy,
  parent/child links, and in-order ordering; the packed array checks segment
  counts, the Fenwick tree, non-empty packed segments, ordering, and the root
  density thresholds; the B-tree checks both layers and every index router; the
  heap checks the parent-before-child invariant. None of them touches the block
  model.

## Tests and benchmarks

`tests/unit/cache-oblivious.test.ts` differential-tests the static tree, the
packed-memory array, and the B-tree against sorted reference models over
randomized operations, runs the shared ordered-map conformance suite, checks
comparison counts and simulated transfer counts against the bounds and as `B`
grows, verifies `funnelSort` on
random, sorted, reversed, duplicate-heavy, and string input, and exercises
serialization, corruption detection, and iterator invalidation. Run
`npm run benchmark:phase7-cache-oblivious` for build, search, range, rebalance,
heap, and sort timings plus transfer counts across block sizes.
