# external-memory — buffer trees, external priority queues, and block-aware indexes

Structures analyzed in the I/O model, where cost is measured in block transfers
between a memory of `M` elements and storage read in blocks of `B` elements.
Unlike Part 30, `B` and `M` are known, so every node, leaf, and buffer is sized
from them. The module ships:

- `MemoryBlockStore` — an in-memory block device with `allocate`, `read`,
  `write`, `free`, and `reads`/`writes` transfer counters.
- `BufferTree` — an `(M/B)`-ary tree whose internal nodes buffer up to `M`
  pending operations; a full buffer is pushed one level down, so updates and
  batched queries cost `O((1/B) log_{M/B}(n/B))` amortized transfers.
- `ExternalPriorityQueue` — a buffer tree over `(value, sequence)` keys; pushes
  batch and `pop`/`peek` expose the minimum while preserving stable duplicates.
- `ExternalIntervalTree` — a blocked augmented B-tree over intervals; a stabbing
  query prunes blocks with no `lo <= p` or `hi >= p`.
- `ExternalPrioritySearchTree` — the three-sided analogue: blocked B-tree over
  `(x, y)` points, pruned by the `x` window and the minimum `y` in a subtree.
- `externalSort` — stable multiway merge sort with runs of `M` and a fan-in of
  `M/B`, matching a stable `Array.prototype.sort` with the same comparator.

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

`MemoryBlockStore.blockSize` is `B` in **elements**, not bytes. The byte-oriented
`BlockStore` exported by Part 14 is a different type with the same name; import
the external-memory one from `ds-app/external-memory` (the package root aliases
it as `ExternalMemoryBlockStore`).

## Example

```js
import { BufferTree, MemoryBlockStore } from 'ds-app/external-memory';

const store = new MemoryBlockStore({ blockSize: 64, memorySize: 4096 });
const tree = new BufferTree((a, b) => a - b, { store });
for (let i = 0; i < 100000; i++) tree.insert(i, i * 2);

const value = await tree.query(500); // 1000, after the batch flushes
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
| `ExternalPrioritySearchTree` | O(log_B n) amortized | O(log_B n + k/B) | — | O(n/B) |
| `externalSort` | — | — | O((n/B) log_{M/B}(n/B)) total | O(n/B) |

Node fan-out, leaf capacity, and buffer capacity are all derived from `B` and
`M`. Every structure counts its simulated transfers through the supplied store;
the counters are the same values tests and benchmarks assert against.

## Notes

- **Buffer tree:** leaves hold at most `B` sorted entries and internal nodes
  have `floor(M/B)` children. Insert and delete operations enter the root
  buffer; when it reaches `M` it is routed to the children and each child buffer
  that reaches its capacity is emptied in turn. The tree splits overflowing
  leaves and internal nodes, and drops leaves emptied by deletes.
- **Batched queries:** `query` and `rangeQuery` are promises because a buffered
  update is visible only after the buffer that holds it is emptied. `flush()`
  empties every buffer synchronously. `size`, `validate`, and `minimum` flush so
  they never report stale state.
- **External priority queue:** keys are `(value, sequence)` so equal values keep
  insertion order. `pop` reads the leftmost leaf, deletes that key through the
  buffer tree, and returns its value.
- **Blocked augmented B-tree:** interval and priority-search entries live in
  leaves ordered by `(key, sequence)`. Every node caches its key interval and
  both the minimum and maximum secondary measure; interval stabbing uses the
  maximum `hi` and three-sided queries use the minimum `y`. Splits and deletes
  maintain the caches, and validation recomputes and compares them.
- **External sort:** runs of `M` are sorted in memory and merged `floor(M/B)` at
  a time. Ties keep their original positions, so the result is stable.
- **Validation:** `BufferTree` checks buffer emptiness, leaf order, occupancy,
  separators, and the size counter; the blocked B-tree additionally checks
  cached intervals/measures and entry validity. `validate()` may itself move
  blocks because it flushes and walks storage.

## Tests and benchmarks

`tests/unit/external-memory.test.ts` differential-tests the buffer tree against
`Map`, the interval tree against a brute-force scan, and the priority-search
tree against a brute-force three-sided filter after randomized inserts and
deletes; it also checks stable duplicates, same-key update order, corruption
detection, transfer scaling with `B`, stable external sorting beyond `M`, and
the documented argument errors. Run
`npm run benchmark:phase7-external-memory` for buffer-tree, queue, interval,
three-sided, and sort timings plus transfer counts across block sizes.
