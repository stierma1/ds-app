# integer-keys — van Emde Boas trees, fast tries, and integer priority queues

Ordered dictionaries and priority queues over a fixed integer universe `U = 2^bits`.
Numeric order replaces a comparator, so the comparison lower bound does not
apply: lookups, predecessor/successor, and pop-min run in `o(log n)` when the
word size is fixed. The module ships:

- `VanEmdeBoasTree` — recursive high/low decomposition with bitmask leaves and a
  hashed cluster map.
- `XFastTrie` — a binary trie with one hash table per level and threaded leaves.
- `YFastTrie` — an x-fast trie over bucket representatives plus sorted
  `Θ(bits)`-key buckets with splitting and merging.
- `FusionTree` — the static word-RAM reference. Portable JavaScript has no
  parallel word comparison, so this teaching implementation stores a packed
  sorted directory; it is immutable and answers queries by binary search.
- `IntegerPriorityQueue` — a van Emde Boas tree of key counts with duplicate
  support and `decreaseKey`.

Every mutable map implements `IntegerMap<V>` (an `OrderedMap<number, V>` with
`bits` and `universe`). The priority queue implements `PriorityQueue<number>`
plus `bits`, `universe`, and `decreaseKey`.

## Contract

```ts
interface IntegerOptions {
  bits: number;                 // w in [1, 32]
  rng?: RandomSource | number;  // accepted by the hashed tries
}

interface IntegerMap<V = number> extends OrderedMap<number, V> {
  readonly bits: number;
  readonly universe: number;
}

interface IntegerPriorityQueue extends PriorityQueue<number> {
  readonly bits: number;
  readonly universe: number;
  decreaseKey(oldKey: number, newKey: number): boolean;
}
```

Keys are integers in `[0, 2^bits)`; a non-integer or out-of-range key throws
`RangeError` on every operation, including range endpoints. `bits` must be an
integer in `[1, 32]`. `at` and `indexOf` throw `UnsupportedError` in every
implementation in this part. Iteration, `toArray`, `min`, `max`, `range`,
`predecessor`, and `successor` use ascending numeric order; predecessor and
successor are strict.

```js
import { VanEmdeBoasTree, IntegerPriorityQueue } from 'ds-app/integer-keys';

const veb = new VanEmdeBoasTree({ bits: 16 });
[5, 300, 42, 7].forEach((k) => veb.set(k, k));
veb.successor(8);    // [42, 42]
veb.predecessor(5);  // undefined
veb.min();           // [5, 5]
veb.validate();      // true

const pq = new IntegerPriorityQueue({ bits: 16 });
pq.push(9);
pq.push(3);
pq.push(3);
pq.decreaseKey(9, 1); // true
pq.pop();             // 1
```

`FusionTree` is built through `fromEntries`, `fromSortedEntries`, `build`, or
`fromKeys`; `set` and `delete` throw `UnsupportedError`.

## Complexity

`n` stored keys, `U = 2^w` universe, `w = bits`, `k` reported keys. Hashed
bounds are expected; y-fast updates are amortized.

| Operation | `VanEmdeBoasTree` | `XFastTrie` | `YFastTrie` | `FusionTree` |
|-----------|-------------------|-------------|-------------|--------------|
| `get` / `has` | O(log log U) | O(1) expected | O(log log U) expected | O(log n) |
| `set` / `delete` | O(log log U) | O(log U) expected | O(log log U) expected amortized | — |
| `min` / `max` | O(1) | O(1) | O(1) | O(1) |
| `predecessor` / `successor` | O(log log U) | O(log log U) expected | O(log log U) expected | O(log n) |
| `range` | O(k log log U) | O(k log log U) expected | O(k log log U) expected | O(log n + k) |
| `build` | O(n log log U) | O(n log U) expected | O(n log log U) expected | O(n log n) |
| Space | O(n log U) | O(n log U) expected | O(n) expected | O(n) |

The `O(log n)` bounds for the portable `FusionTree` are the reference
implementation's binary search; the word-RAM fusion tree reaches
`O(log_w n)` by packing `w^(1/5)` keys into a node and comparing them with
constant-word sketches.

For `IntegerPriorityQueue`, `push`, `peek`, and `pop` are `O(log log U)`;
`decreaseKey` is `O(log log U)` and returns `false` when the old key is absent
or the new key is not strictly smaller.

## Notes

- **van Emde Boas:** nodes with at most five bits store a 32-key bitmask; larger
  nodes keep a summary tree over the high half and a hash map of low-half
  clusters. The minimum is stored lazily at each node, so it is not duplicated
  in a cluster.
- **x-fast trie:** a node is indexed by its prefix at each of the `w + 1` levels;
  leaves are threaded in sorted order. A predecessor/successor lookup binary
  searches the levels for the deepest existing prefix and then uses the thread
  or the subtree endpoint.
- **y-fast trie:** bucket representatives live in an x-fast trie. A
  representative is a lower boundary (the first bucket's is `0`), so ordinary
  inserts and deletes never re-key the x-fast trie. A bucket splits above twice
  the target size; a bucket below half the target merges with a neighbour (or
  rebalances with it when the merge would exceed 1.5× the target), keeping
  `Θ(bits)` keys per bucket, linear space, and `O(1)` amortized x-fast updates.
- **Serialization:** every structure emits `{ type, version, bits, entries }`
  (the priority queue emits sorted `values`). Deserialization validates the type,
  version, bit width, key range, strict ordering, and rejects `undefined`
  values with `TypeError`.
- **Validation:** vEB checks summary/cluster consistency and leaf bitmasks;
  x-fast checks level tables, parent/child pointers, descendant bounds, and the
  threaded leaf list; y-fast checks minimum and maximum bucket sizes,
  representative boundaries, and global ordering; the
  priority queue checks that positive counts sum to `size`.

## Tests and benchmarks

`tests/unit/integer-keys.test.ts` differential-tests all three mutable maps
against a sorted `Map` over randomized operations, covers 32-bit boundary keys,
range inclusivity, serialization, invalid payloads, and corruption detection.
Run `npm run benchmark:phase7-integer-keys` for build, lookup, predecessor,
successor, deletion, validation, static-build, and priority-queue timings.
