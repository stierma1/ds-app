# external-memory — buffer trees, external priority queues, and block-aware indexes

Structures analyzed in the I/O model, where cost is measured in block transfers
between a memory of `M` elements and storage read in blocks of `B` elements.
Unlike Part 30, `B` and `M` are known, so every node, leaf, and buffer is sized
from them. The module ships:

- `MemoryBlockStore` — an in-memory block device with `allocate`, `read`,
  `write`, `free`, a non-counting `peek`, and `reads`/`writes` transfer
  counters. Freed block ids are reused; `M >= 2B` is enforced.
- `BufferTree` — an `(M/B)`-ary tree whose internal nodes buffer up to `M`
  pending operations; a full buffer is pushed one level down, so updates and
  batched queries cost `O((1/B) log_{M/B}(n/B))` amortized transfers.
- `ExternalPriorityQueue` — Arge's buffer-tree priority queue: an in-memory
  min-buffer of the `max(B, M/4)` smallest elements, refilled from the leftmost
  leaves after emptying the leftmost path; equal values pop in push order.
- `ExternalIntervalTree` — the Arge–Vitter external interval tree: a
  weight-balanced B-tree of fan-out `Θ(√B)` over endpoint keys, with left and
  right slab lists, multislab lists, and a per-node underflow (corner)
  structure for small multislab lists; `stab` is `O(log_B n + k/B)`.
- `ExternalPrioritySearchTree` — the Arge–Samoladas–Vitter external priority
  search tree: a weight-balanced B-tree of fan-out `Θ(B)` over x, with a Y-set
  of the `B` lowest points per child and a per-node sweep query structure over
  the children's Y-sets; three-sided queries are `O(log_B n + k/B)`.
- `externalSort` — stable multiway merge sort with runs of `M` and a fan-in of
  `M/B - 1`, matching a stable `Array.prototype.sort` with the same comparator.

**All data lives in the store.** Every node, leaf, buffer, and sort run is
encoded into an `ArrayBuffer` (`codec.ts`) and written with `store.write`;
between operations a structure keeps only a constant-size superblock (root id,
counters, the root's staging block, and the priority queue's min-buffer). The
`reads`/`writes` counters therefore count real transfers, and overwriting the
blocks through the store is detected by `validate()`.

External structures are **not** `Container`s: enumerating one is itself an
external operation. Each publishes `size` and `validate()`.

## Contract

```ts
interface BlockStore {
  readonly blockSize: number;   // B, in elements
  readonly memorySize: number;  // M, in elements
  readonly reads: number;
  readonly writes: number;
  allocate(): number;
  read(block: number): ArrayBuffer;
  write(block: number, data: ArrayBuffer): void;
  free(block: number): void;
  peek?(block: number): ArrayBuffer;  // optional non-counting read used by validate()
}

interface BufferTree<K, V = K> {
  readonly size: number;
  readonly compare: Comparator<K>;
  insert(key: K, value: V): void;
  delete(key: K): void;
  query(key: K): Promise<V | undefined>;
  rangeQuery(lo: K, hi: K): Promise<Array<[K, V]>>;
  flush(): void;
  validate(): true | string;
}

interface ExternalPriorityQueue<T> {
  readonly size: number;
  readonly compare: Comparator<T>;
  push(value: T): void;
  pop(): T | undefined;
  peek(): T | undefined;
  validate(): true | string;
}

interface ExternalIntervalIndex<T> {
  readonly size: number;
  insert(lo: number, hi: number, value: T): void;
  delete(lo: number, hi: number, value?: T): boolean;
  stab(point: number): T[];
  validate(): true | string;
}

interface ExternalPrioritySearchTree<T> {
  readonly size: number;
  insert(x: number, y: number, value: T): void;
  delete(x: number, y: number): boolean;
  query3Sided(xMin: number, xMax: number, yMax: number): T[];
  validate(): true | string;
}

function externalSort<T>(
  values: Iterable<T>,
  compare: Comparator<T>,
  options: { store: BlockStore },
): T[];
```

`MemoryBlockStore.blockSize` is `B` in **elements**, not bytes: the structures
enforce at most `B` items per block, and the store accepts any payload size
unless `maxBlockBytes` is set. The byte-oriented
`BlockStore` exported by Part 14 is a different type with the same name; import
the external-memory one from `ds-app/external-memory` (the package root aliases
it as `ExternalMemoryBlockStore`).

## Example

```js
import { BufferTree, MemoryBlockStore } from 'ds-app/external-memory';

const store = new MemoryBlockStore({ blockSize: 64, memorySize: 4096 });
const tree = new BufferTree((a, b) => a - b, { store });
for (let i = 0; i < 100000; i++) tree.insert(i, i * 2);

const value = await tree.query(500); // 1000, after the automatic batch flush
store.reads;                         // far fewer than 100000
tree.validate();                     // true
```

## Complexity

Bounds are block transfers. `n` elements, `k` reported, block size `B`,
memory size `M`, with `M >= 2B`.

| Structure | Update | Query | Range of `k` | Space |
|-----------|--------|-------|--------------|-------|
| `BufferTree` | O((1/B) log_{M/B}(n/B)) amortized | O((1/B) log_{M/B}(n/B)) amortized, batched | O((1/B) log_{M/B}(n/B) + k/B) amortized | O(n/B) |
| `ExternalPriorityQueue` | `push` O((1/B) log_{M/B}(n/B)) amortized | `pop`/`peek` O((1/B) log_{M/B}(n/B)) amortized | — | O(n/B) |
| `ExternalIntervalTree` | O(log_B n) amortized | `stab` O(log_B n + k/B) | — | O(n/B) |
| `ExternalPrioritySearchTree` | O(log_B n) amortized | three-sided O(log_B n + k/B) | — | O(n/B) |
| `externalSort` | — | — | O((n/B) log_{M/B}(n/B)) total | O(n/B) |

Node fan-out, leaf capacity, and buffer capacity are all derived from `B` and
`M`. Working memory is `O(M)` elements: one chunk of `M` buffered operations,
the leaves it touches, and one node record per level of the emptying path.

## Notes

- **Values:** keys and values must be encodable plain data — `null`, booleans,
  numbers (including `NaN`, infinities, `-0`), strings, bigints, `Date`s, dense
  arrays, and plain objects. Anything else (`undefined`, functions, symbols,
  class instances, cycles) throws `TypeError` at the call that supplies it.
  Results read back from the store are structural copies, and
  `ExternalIntervalTree.delete(lo, hi, value)` matches values structurally. A
  block that does not decode makes `validate()` report it (other operations
  throw `TypeError`).
- **Buffer tree:** leaves hold at most `B` sorted entries and internal nodes
  have up to `f = max(4, floor(M/B))` children (a fan-out of at least 4 keeps
  split halves at two or more children, so the height stays logarithmic when
  `M/B` is 2 or 3). A node record spans `ceil(children / B)` blocks; each child
  descriptor stores the child's buffer location (a FIFO list of blocks), so a
  parent appends to a child's buffer in `O(1 + ops/B)` transfers. Operations
  are timestamped; a buffer holding more than `M` operations is emptied in
  chunks of `M`. At the leaves each chunk is applied per key in timestamp
  order, so same-key updates take effect in issue order. Emptied leaves and
  nodes are freed, and when leaf and node blocks exceed `8 ceil(n/B) + 8` the
  tree is flushed and rebuilt from its leaves.
- **Batched queries:** `query` and `rangeQuery` travel down the buffers like
  updates and resolve with the state as of the call when they reach the
  leaves. Queries issued in one synchronous batch share a single automatic
  `flush()` scheduled as a microtask; awaiting each query before issuing the
  next forces one flush per query. `size` and `validate` flush; `minimum` and
  `takeMinimum` empty only the leftmost path.
- **External priority queue:** pushes smaller than the min-buffer's maximum go
  into the min-buffer (its maximum is evicted to the tree when it overflows);
  others are buffered in the tree. An empty min-buffer is refilled with the
  smallest `max(B, M/4)` tree entries after the leftmost path is emptied.
- **External interval tree (Arge–Vitter):** endpoints become distinct keys
  `[lo, 0, seq]` and `[hi, 2, seq]` and a query point `[q, 1, 0]`, so closed
  intervals, duplicates, and `[a, a]` need no special cases. The base tree is
  weight-balanced (branching `a = max(2, floor(√B))`, leaf parameter
  `k = max(B, 8)`; a level-`l` node splits at a child boundary once it holds
  more than `2 k a^l` endpoint keys), so fan-out is at most about `2a + 3`.
  An interval lives at the highest node separating its endpoints (slabs
  `i < j`): in the left slab list of `i` (B+-tree by `lo`), the right slab list
  of `j` (by `hi` descending), and the multislab list `[i+1, j-1]`. Multislab
  lists of at least `B` members are B+-trees; smaller ones share the node's
  underflow structure (a checkpointed corner structure with a one-block update
  buffer, rebuilt in `O(B)` transfers every `B` updates). A stab scans one
  root-to-leaf path: two list prefixes, every big multislab list covering the
  slab, and the underflow structure per node; cached per-slab counters and
  list bounds skip empty work. A node split moves only intervals with an
  endpoint in the node's range (filters and merges of sorted lists plus one
  external sort of their multislab records). A global `(lo, hi, seq)` index
  finds the earliest match for `delete` and drives the global rebuild.
- **External priority search tree (Arge–Samoladas–Vitter):** a weight-balanced
  base tree over keys `[x, y, seq]` (branching `max(2, floor(B/2))`, leaf
  parameter `max(B, 8)`). Each child has a Y-set block of its subtree's lowest
  points (by `(y, x, seq)`) not stored higher; a non-full Y-set means nothing
  is stored below it. The node's sweep query structure over its children's
  Y-sets (blocks created by sweeping a line downward and merging adjacent x-slabs
  holding fewer than `B/2` points below it, plus a catalog of block lifetimes)
  reports an x-range with `y <= yMax` in `O(1 + k/B)`. Inserts swap the point
  down through Y-sets; deletes refill the Y-set from below along one path;
  query-structure changes are buffered (one block) and merged in `O(K/B)`.
- **Deletes and rebuilding (both trees):** weights count keys ever inserted
  since the last rebuild, so deleted entries leave dead keys in the leaves;
  when deletions outnumber live entries the tree is rebuilt by reinserting from
  the index (`O(n log_B n)` transfers, `O(log_B n)` amortized per deletion),
  and an emptied structure frees every block. Measured space is about
  `10n/B` blocks for the interval tree and `7n/B` for the priority search tree
  (each interval is kept in its index, two slab lists, and possibly a multislab
  list), at most twice that with dead keys.
- **External sort:** runs of `M` are sorted in memory, written as linked block
  runs, and merged `M/B - 1` at a time with one block per run in memory; the
  final merge streams into the returned array. Run blocks are freed as they are
  read, and all of them are freed if the comparator throws. Input of at most
  `M` elements is sorted in memory without transfers. Ties keep their original
  positions, so the result is stable.
- **Validation:** `BufferTree.validate()` first checks the buffers (timestamps
  increase along each buffer and are newer than every buffer below; operations
  are routed inside their node), then flushes, then checks leaf order,
  occupancy, separators, uniform depth, the size counter, and that every
  allocated block is reachable. The interval and priority search trees check
  every list, slab boundary, cached weight, counter, and bound, the underflow
  and sweep structures against their contents, the Y-set heap order, and
  that the tree matches the index. Inspections use the store's `peek`, so on a flushed tree
  `validate()` leaves `reads` and `writes` unchanged.

## Tests and benchmarks

`tests/unit/external-memory.test.ts` differential-tests the buffer tree against
`Map` (with buffered queries resolved as of their issue time), the priority
queue against a sorted array, the interval tree against a brute-force scan, and
the priority-search tree against a brute-force three-sided filter, at block
sizes down to `B = 1` and `M = 2B`; it also checks that data really lives in
the store (zeroed blocks are detected), block reuse and freeing, encoding
errors, corruption detection through rewritten blocks, transfer scaling
against the sorting bound as `n`, `B`, and `M` vary, logarithmic height at
`B = 2`, measured stab and three-sided-query reads against
`c (log_B n + k/B)` on scattered layouts, amortized update transfers and
space after many inserts and deletes, a brute-force fuzz at `B = 1..6`, stable external sorting beyond `M` with comparator failures, and the
documented argument errors. Run
`npm run benchmark:phase7-external-memory` for buffer-tree, queue, interval,
three-sided, and sort timings plus transfer counts across block sizes,
including reads against `log_B n + k/B` for results scattered one per leaf.
