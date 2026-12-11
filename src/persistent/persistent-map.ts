import {
  assertDefined,
  assertSortedEntries,
  parseSerialized,
  readArray,
  readValue,
  resolveComparator,
  serializeRecord,
  UnsupportedError,
} from "../core/index.ts";
import type { Comparator } from "../core/index.ts";
import {
  buildRootFromEntries,
  entriesOf,
  findNode,
  insertNode,
  maxNode,
  minNode,
  rangeOf,
  removeNode,
  validateTree,
  widePriorityFor,
} from "./tree.ts";
import type { PersistentNode } from "./tree.ts";
import type { PersistentMap as PersistentMapContract } from "./types.ts";

/**
 * Persistent ordered map backed by a path-copied treap. `set` and `delete`
 * copy only the O(log n) nodes on the search path (plus a rotation), so every
 * old map remains valid and shares all untouched subtrees. Balance is
 * expected over the deterministic priority stream; no balance invariant is
 * stored, only BST order, heap order, and cached sizes.
 */
export class PersistentMap<K, V = K> implements PersistentMapContract<K, V> {
  readonly compare: Comparator<K>;
  private readonly _root: PersistentNode<K, V> | null;
  private readonly _counter: number;

  private constructor(
    compare: Comparator<K>,
    root: PersistentNode<K, V> | null,
    counter: number,
  ) {
    this.compare = compare;
    this._root = root;
    this._counter = counter;
  }

  /** O(1): the empty map with the resolved comparator. */
  static empty<K, V = K>(compare?: Comparator<K>): PersistentMap<K, V> {
    return new PersistentMap<K, V>(resolveComparator(compare), null, 0);
  }

  /** O(n log n) expected: inserts each entry in iteration order. */
  static fromEntries<K, V = K>(
    entries: Iterable<readonly [K, V]>,
    compare?: Comparator<K>,
  ): PersistentMap<K, V> {
    let map = PersistentMap.empty<K, V>(compare);
    for (const [key, value] of entries) {
      map = map.set(key, value);
    }
    return map;
  }

  /** O(size of json log n): restores a map serialized by {@link serialize}. */
  static deserialize<K, V = K>(
    json: unknown,
    compare?: Comparator<K>,
  ): PersistentMap<K, V> {
    const record = parseSerialized(json, "PersistentMap");
    const raw = readArray(record, "entries");
    const entries: Array<[K, V]> = [];
    for (let index = 0; index < raw.length; index++) {
      const item = raw[index];
      if (!Array.isArray(item) || item.length !== 2) {
        throw new TypeError(`entries[${index}] must be a [key, value] pair`);
      }
      entries.push([
        readValue<K>(item[0], `entries[${index}][0]`),
        readValue<V>(item[1], `entries[${index}][1]`),
      ]);
    }
    const resolved = resolveComparator(compare);
    assertSortedEntries(entries, resolved);
    const built = buildRootFromEntries(resolved, entries, 0, 0);
    return new PersistentMap<K, V>(resolved, built.root, built.nextCounter);
  }

  /** O(1). */
  get size(): number {
    return this._root === null ? 0 : this._root.size;
  }

  /** O(1). */
  isEmpty(): boolean {
    return this._root === null;
  }

  /** O(log n) expected: the value for `key`, or undefined when absent. */
  get(key: K): V | undefined {
    assertDefined(key, "key");
    return findNode(this.compare, this._root, key)?.value;
  }

  /** O(log n) expected: membership test. */
  has(key: K): boolean {
    assertDefined(key, "key");
    return findNode(this.compare, this._root, key) !== null;
  }

  /** O(log n) expected: a new map with `key` replaced or inserted. */
  set(key: K, value: V): PersistentMap<K, V> {
    assertDefined(key, "key");
    assertDefined(value, "value");
    const inserted = insertNode(
      this.compare,
      this._root,
      key,
      value,
      widePriorityFor(this._counter),
      0,
    );
    return new PersistentMap<K, V>(
      this.compare,
      inserted.root,
      inserted.added ? this._counter + 1 : this._counter,
    );
  }

  /** O(log n) expected: a new map without `key`; the receiver is returned when absent. */
  delete(key: K): PersistentMap<K, V> {
    assertDefined(key, "key");
    const removed = removeNode(this.compare, this._root, key, 0);
    if (!removed.deleted) {
      return this;
    }
    return new PersistentMap<K, V>(this.compare, removed.root, this._counter);
  }

  /** O(log n) expected: the least entry. */
  min(): [K, V] | undefined {
    const node = minNode(this._root);
    return node === null ? undefined : [node.key, node.value];
  }

  /** O(log n) expected: the greatest entry. */
  max(): [K, V] | undefined {
    const node = maxNode(this._root);
    return node === null ? undefined : [node.key, node.value];
  }

  /** O(log n + k): ascending entries in the closed range [lo, hi]. */
  range(lo?: K, hi?: K): IterableIterator<[K, V]> {
    return rangeOf(this.compare, this._root, lo, hi);
  }

  /** O(n): ascending keys. */
  *keys(): IterableIterator<K> {
    for (const [key] of this.entries()) {
      yield key;
    }
  }

  /** O(n): ascending values. */
  *values(): IterableIterator<V> {
    for (const [, value] of this.entries()) {
      yield value;
    }
  }

  /** O(n): ascending entries. */
  entries(): IterableIterator<[K, V]> {
    return entriesOf(this._root);
  }

  /** O(n) snapshot in ascending key order; the map is immutable. */
  [Symbol.iterator](): IterableIterator<[K, V]> {
    return this.entries();
  }

  /** O(n): ascending entries. */
  toArray(): [K, V][] {
    return Array.from(this.entries());
  }

  /** O(n): BST order, heap order, cached sizes, and timestamps. */
  validate(): true | string {
    return validateTree(this.compare, this._root);
  }

  /** O(n): `{ type, version, entries }` in ascending key order. */
  serialize(): string {
    return serializeRecord("PersistentMap", { entries: this.toArray() });
  }

  /** O(1): immutable structures have no mutable clear. */
  clear(): void {
    throw new UnsupportedError("PersistentMap is immutable");
  }
}
