# persistent — shared lists, vectors, deques, and versioned maps

Structures whose previous states remain readable after an update. Every
persistent operation returns a new value and shares the untouched parts with
the receiver; nothing is copied wholesale and the receiver is never mutated.
The module ships:

- `PersistentList` — shared cons cells; `push`, `pop`, and `peek` are O(1) and
  iteration yields newest-first.
- `PersistentVector` — Clojure-style 32-ary trie with a tail buffer; `get` and
  `set` are O(log₃₂ n), `push`/`pop` copy only the right spine and tail.
- `PersistentDeque` — Okasaki's real-time deque (two memoized lazy halves
  with scheduled rotation); every push, pop, and endpoint read is O(1) worst
  case, even when an old version is reused.
- `PersistentMap` — path-copied AVL tree with cached heights and subtree
  sizes; `get`, `set`, and `delete` are O(log n) worst case and old maps stay
  reachable.
- `PartiallyPersistentMap` — one object holds every version; old versions are
  readable but only the latest can be updated.
- `FullyPersistentMap` — same version store, but updates may branch from any
  earlier version, forming a version tree.

## Contract

```ts
interface PersistentList<T> extends Container<T> {
  push(value: T): PersistentList<T>;
  pop(): PersistentList<T>;
  peek(): T | undefined;
  get(index: number): T | undefined;
}

interface PersistentVector<T> extends Container<T> {
  get(index: number): T | undefined;
  set(index: number, value: T): PersistentVector<T>;
  push(value: T): PersistentVector<T>;
  pop(): PersistentVector<T>;
}

interface PersistentDeque<T> extends Container<T> {
  pushFront(value: T): PersistentDeque<T>;
  pushBack(value: T): PersistentDeque<T>;
  popFront(): PersistentDeque<T>;
  popBack(): PersistentDeque<T>;
  front(): T | undefined;
  back(): T | undefined;
}

interface PersistentMap<K, V = K> extends Container<[K, V]> {
  readonly compare: Comparator<K>;
  get(key: K): V | undefined;
  has(key: K): boolean;
  set(key: K, value: V): PersistentMap<K, V>;
  delete(key: K): PersistentMap<K, V>;
  min(): [K, V] | undefined;
  max(): [K, V] | undefined;
  range(lo?: K, hi?: K): IterableIterator<[K, V]>;
  keys(): IterableIterator<K>;
  values(): IterableIterator<V>;
  entries(): IterableIterator<[K, V]>;
}

type VersionId = number;

interface VersionedMap<K, V = K> {
  readonly compare: Comparator<K>;
  readonly latest: VersionId;
  readonly versionCount: number;
  get(key: K, version?: VersionId): V | undefined;
  set(key: K, value: V, from?: VersionId): VersionId;
  delete(key: K, from?: VersionId): VersionId;
  size(version?: VersionId): number;
  entries(version?: VersionId): IterableIterator<[K, V]>;
  validate(): true | string;
}
```

`undefined` is reserved as the absent sentinel: keys, values, and pushed
elements must not be `undefined`. `clear()` throws `UnsupportedError`; use an
empty instance instead. Popping an empty persistent list, vector, or deque
returns the receiver. `range` is inclusive at both endpoints; `PersistentMap`
iteration is ascending key order.

```js
import {
  FullyPersistentMap,
  PersistentMap,
  PersistentVector,
} from 'ds-app/persistent';

const v0 = PersistentVector.empty();
const v1 = v0.push('a').push('b');
const v2 = v1.set(0, 'z');
v1.toArray(); // ['a', 'b']
v2.toArray(); // ['z', 'b']

const m0 = PersistentMap.empty((a, b) => a - b);
const m1 = m0.set(2, 'two');
const m2 = m1.set(1, 'one');
m1.has(1); // false
m2.toArray(); // [[1, 'one'], [2, 'two']]

const history = new FullyPersistentMap((a, b) => a - b);
const a = history.set(1, 'one');
const b = history.set(2, 'two');
const c = history.set(9, 'nine', a); // branch from version a
history.get(2, b); // 'two'
history.get(2, c); // undefined
history.versionCount; // 4, including the initial empty version
history.validate();   // true
```

Version `0` is the initial empty version; `set`/`delete` return the id of the
new version and default `from` to `latest`. `PartiallyPersistentMap` rejects
`from !== latest` with `UnsupportedError`. Versions are never removed, so
`versionCount` only grows.

## Complexity

`n` elements in the version being updated. All bounds are worst case.

| Structure | Update | Read | Extra space per update |
|-----------|--------|------|------------------------|
| `PersistentList` | O(1) | `peek` O(1), `get(i)` O(i) | O(1) cell |
| `PersistentVector` | O(log₃₂ n) | O(log₃₂ n) | O(log₃₂ n) nodes |
| `PersistentDeque` | O(1) | `front`/`back` O(1) | O(1) cells and suspensions |
| `PersistentMap` | O(log n) | O(log n) | O(log n) nodes |
| `PartiallyPersistentMap` | O(log n) | O(log n) at any version | O(log n) nodes per version |
| `FullyPersistentMap` | O(log n) | O(log n) at any version | O(log n) nodes per version |

## Notes

- **Shared lists:** the cons cell caches its chain length, so `validate()`
  can check every cell's cached size.
- **Persistent vector:** the trie is full on the left, with a tail buffer of up
  to 32 values. `push` copies the tail; when the tail is full it is pushed down
  the right spine, adding a level only when the root is full. `pop` reverses
  that, moving the rightmost leaf back into the tail and shrinking the root
  when a level empties.
- **Deque balancing:** the front half is a memoized lazy stream in order and
  the back half one in reverse, so both endpoints are stream heads. When one
  half exceeds three times the other plus one, the halves are rotated into
  balance lazily (`take` for the kept half, an incremental
  drop-and-reverse for the other). Each half carries a schedule, a suffix of
  itself that every operation forces by one or two cells, so the rotation is
  finished before any pop reaches it. Memoization makes forced work shared by
  every version, which is why reusing an old version cannot repeat an O(n)
  rebuild (a split-on-empty deque would).
- **AVL balancing:** inserts and deletes rebuild the search path bottom-up,
  applying at most a single or double rotation per level, so the height stays
  below ~1.44 log2 n regardless of key order. Deserialization rebuilds each
  tree perfectly balanced in O(n).
- **Versioned maps:** a version is an immutable shared AVL root plus its
  parent id. An update copies the O(log n) nodes on the modified path and
  appends the new root; earlier versions still point at the old roots, so they
  remain readable. `PartiallyPersistentMap` additionally rejects updates whose
  source is not `latest`.
- **Validation:** versioned maps check the version list (one root per version,
  version 0 parentless, each parent strictly earlier), every version's BST
  order, AVL balance, cached heights and sizes, and node timestamps (a node may
  not be newer than its version or its parent). Subtrees shared between
  versions are checked once, so versioned validation is linear in the stored
  history rather than versions × n. Immutable containers check their sharing
  invariants and cached counts; the deque also checks its balance invariant
  and that each schedule is a suffix of its half.
- **Serialization:** each immutable container emits
  `{ type, version, values }` (maps emit sorted `entries`). Versioned maps emit
  every version's sorted entries plus the parent list; deserialization rebuilds
  the versions and preserves ids and parents (but not structural sharing, so
  a restored history uses O(total entries) space).

## Tests and benchmarks

`tests/unit/persistent.test.ts` differential-tests the list, vector, deque,
map, and both versioned maps against array/`Map` snapshots over randomized
operation sequences, verifies that old versions never change, crosses the
32-ary vector boundaries, checks version branching and partial-persistence
rejection, exercises serialization round-trips and malformed payloads,
corrupts a timestamp or version parent to confirm `validate()` reports it,
measures nodes copied per update, and pins adversarial cases (keys in treap
priority order, repeated pops of one old deque version). Run
`npm run benchmark:phase7-persistent` for build, read, update, deletion,
validation, version-history, and branching measurements.
