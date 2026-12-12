# Part 34 — External-Memory Data Structures

**Module:** `ds-app/external-memory` · **Source:** `src/external-memory/` · **Status:** done

## Scope

Structures analyzed in the I/O model, where cost is the number of block
transfers between a memory of `M` elements and storage read in blocks of `B`:
the buffer tree, external priority queue, external interval tree, external
priority search tree, and external sorting. Unlike Part 30, `B` and `M` are
known and tuned. Part 14 B-trees and Part 20 R-trees run over the same block
store.

## Common API

```ts
import type { Comparator } from 'ds-app/core';

export interface BlockStore {
  readonly blockSize: number;        // B, in elements
  readonly memorySize: number;       // M, in elements
  readonly reads: number;
  readonly writes: number;
  allocate(): number;
  read(block: number): ArrayBuffer;
  write(block: number, data: ArrayBuffer): void;
  free(block: number): void;
  peek?(block: number): ArrayBuffer;  // optional non-counting read used by validate()
}

export interface ExternalOptions {
  store: BlockStore;
}

export interface BufferTree<K, V = K> {
  readonly size: number;
  readonly compare: Comparator<K>;
  insert(key: K, value: V): void;
  delete(key: K): void;
  query(key: K): Promise<V | undefined>;
  rangeQuery(lo: K, hi: K): Promise<Array<[K, V]>>;
  flush(): void;
  validate(): true | string;
}

export interface ExternalPriorityQueue<T> {
  readonly size: number;
  readonly compare: Comparator<T>;
  push(value: T): void;
  pop(): T | undefined;
  peek(): T | undefined;
  validate(): true | string;
}

export interface ExternalIntervalIndex<T> {
  readonly size: number;
  insert(lo: number, hi: number, value: T): void;
  delete(lo: number, hi: number, value?: T): boolean;
  stab(point: number): T[];
  validate(): true | string;
}

export interface ExternalPrioritySearchTree<T> {
  readonly size: number;
  insert(x: number, y: number, value: T): void;
  delete(x: number, y: number): boolean;            // earliest matching insertion
  query3Sided(xMin: number, xMax: number, yMax: number): T[];
  validate(): true | string;
}

export function externalSort<T>(values: Iterable<T>, compare: Comparator<T>, options: ExternalOptions): Iterable<T>;
```

External structures are not `Container`s: enumerating them is itself an
external operation. Each exposes `size` and `validate()`.

### Semantics

- A `BlockStore` is in-memory by default (`MemoryBlockStore`) and counts
  transfers; other stores (file-backed, IndexedDB) implement the same
  interface. Bounds are in transfers against that store. Every structure keeps
  its nodes, leaves, buffers, and runs in the store as encoded blocks of at
  most `B` items; between operations only a constant-size superblock (and the
  priority queue's `O(M)` min-buffer) stays in memory. Structures require
  `M >= 2B` and throw `RangeError` otherwise; `MemoryBlockStore` enforces the
  same, reuses freed block ids, and accepts any payload size unless
  `maxBlockBytes` is given.
- Keys and values must be encodable plain data: `null`, booleans, numbers,
  strings, bigints, `Date`s, dense arrays, and plain objects. Anything else
  throws `TypeError` when supplied. Values read back from the store are
  structural copies, and `ExternalIntervalIndex.delete(lo, hi, value)` matches
  values structurally. A block that fails to decode throws `TypeError`.
- Buffer-tree operations are batched: updates and queries are buffered, and a
  query resolves with the state as of its call when the buffer that holds it is
  emptied, which is why query methods return a promise. `flush()` empties every
  buffer. Queries issued in one synchronous batch share one automatic `flush()`
  scheduled as a microtask, so an awaited query always settles.
- `ExternalPriorityQueue.pop` is synchronous and amortizes buffer emptying over
  operations.
- `validate()` checks that buffered operations are in order (before
  flushing), flushes, then checks tree invariants. Its block inspections use
  the store's optional `peek`, so they do not change `reads` or `writes`; only
  the flush is counted.

## Implementations and complexity

Bounds are block transfers.

| Structure | Update | Query | Range of k | Space (blocks) |
|-----------|--------|-------|------------|----------------|
| `BufferTree` | O((1/B) log_{M/B}(n/B)) amortized | O((1/B) log_{M/B}(n/B)) amortized, batched | O((1/B) log_{M/B}(n/B) + k/B) amortized | O(n/B) |
| `ExternalPriorityQueue` | `push` O((1/B) log_{M/B}(n/B)) amortized | `pop` O((1/B) log_{M/B}(n/B)) amortized | — | O(n/B) |
| `ExternalIntervalTree` | O(log_B n) amortized | `stab` O(log_B n + k/B) | — | O(n/B) |
| `ExternalPrioritySearchTree` | O(log_B n) amortized | three-sided O(log_B n + k/B) | — | O(n/B) |
| `externalSort` | — | — | O((n/B) log_{M/B}(n/B)) total | O(n/B) |
| B-tree (Part 14) over a `BlockStore` | O(log_B n) | O(log_B n) | O(log_B n + k/B) | O(n/B) |

Definitions: `n` elements, `k` reported elements, `B` block size, `M` memory
size in elements, with `M ≥ 2B`. The buffer-tree bounds are optimal for batched
workloads and match sorting; the B-tree bounds are optimal for online queries.

### Notes

- **Buffer tree:** a `max(4, M/B)`-ary tree whose nodes carry buffers of `M`
  pending operations; a full buffer is pushed one level down in O(M/B)
  transfers, so each operation pays O(1/B) per level. (The fan-out floor of 4
  keeps the height logarithmic when `M/B` is 2 or 3.)
- **External priority queue:** a buffer tree plus an in-memory buffer of the
  `Θ(M)` smallest elements, refilled from the leftmost leaves after the
  buffers on the leftmost path are emptied (Arge); it achieves the sorting
  bound.
- **External interval tree:** a weight-balanced base tree of fan-out
  `Θ(√B)` over the endpoints, with left and right slab lists, multislab lists,
  and an underflow (corner) structure holding the multislab lists with fewer
  than `B` members (Arge and Vitter). A stab reads one root-to-leaf path and
  `O(1 + k_v/B)` blocks per node. A node split touches only intervals with an
  endpoint in the node's range, so insertion is `O(log_B n)` amortized;
  deletions leave dead endpoint weight and the tree is rebuilt globally once
  deletions outnumber live intervals.
- **External priority search tree:** a weight-balanced base tree of fan-out
  `Θ(B)` over x whose nodes keep, per child, a Y-set of the `B` lowest points
  not stored higher, plus a query structure over those `O(B^2)` points that
  answers three-sided queries in `O(1 + k/B)` (Arge, Samoladas, and Vitter).
  Inserts swap points down through Y-sets, deletes refill from below, and
  query-structure updates are buffered; deletions trigger the same global
  rebuilding.
- **External sort:** multiway merge sort with runs of `M` and `(M/B - 1)`-way
  merges holding one block per run; input of at most `M` elements is sorted in
  memory without transfers. The result is a stable array (an `Iterable<T>`).
- The in-memory block store makes every bound measurable in tests by reading
  `reads` and `writes`.

## Example

```js
import { MemoryBlockStore, BufferTree } from 'ds-app/external-memory';

const store = new MemoryBlockStore({ blockSize: 64, memorySize: 4096 });
const tree = new BufferTree((a, b) => a - b, { store });
for (let i = 0; i < 100000; i++) tree.insert(i, i * 2);

const value = await tree.query(500);  // 1000, once the batch flushes (automatically)
store.reads;                          // far fewer than 100000
tree.validate();                      // true
```

## Conformance checklist

- Results match in-memory references after every `flush()`.
- Transfer counts scale as documented when `B` and `M` are varied.
- Buffered operations on the same key are applied in insertion order.
- External sort matches `Array.prototype.sort` on inputs larger than `M`.
- `validate()` detects an out-of-order buffer and an underfull node.
