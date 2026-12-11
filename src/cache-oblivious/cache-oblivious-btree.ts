import {
  assertDefined,
  assertInteger,
  ContainerBase,
  parseSerialized,
  readArray,
  readValue,
  resolveComparator,
  serializeRecord,
} from "../core/index.ts";
import type {
  Comparator,
  OrderedMap,
  RangeOptions,
} from "../core/index.ts";
import { PackedMemoryArray } from "./packed-memory-array.ts";
import type { SimulatedBlockModel } from "./block-model.ts";
import { VebLayoutTree } from "./veb-layout-tree.ts";
import type { CacheObliviousBTreeOptions } from "./types.ts";

interface Entry<K, V> {
  key: K;
  value: V;
}

function readRangeBound<K>(
  options: RangeOptions<K>,
  key: "lo" | "hi",
): boolean {
  const value = options[key];
  if (value === undefined || value === "inclusive") {
    return true;
  }
  if (value === "exclusive") {
    return false;
  }
  throw new TypeError(`${key} must be "inclusive" or "exclusive"`);
}

/**
 * Cache-oblivious B-tree: a van Emde Boas layout index over a packed-memory
 * array. The packed array stores the entries in order with gaps; the index maps
 * keys to their current logical rank, so a search follows one root-to-leaf path
 * of the van Emde Boas layout. Every update rebalances the packed array and
 * invalidates the index, which is rebuilt on the next read.
 *
 * The class implements the shared `OrderedMap` contract, so `at` and `indexOf`
 * are available, and `transfers` reports the simulated block loads made by the
 * index (it is `0` unless a `blockModel` was supplied).
 */
export class CacheObliviousBTree<K, V = K>
  extends ContainerBase<[K, V]>
  implements OrderedMap<K, V> {
  readonly compare: Comparator<K>;
  private readonly _entryCompare: Comparator<Entry<K, V>>;
  private readonly _array: PackedMemoryArray<Entry<K, V>>;
  private readonly _blockModel: SimulatedBlockModel | undefined;
  private _index: VebLayoutTree<K, number> | null = null;
  private _indexVersion = -1;

  constructor(
    compare?: Comparator<K>,
    options: CacheObliviousBTreeOptions = {},
  ) {
    super();
    this.compare = resolveComparator(compare);
    this._entryCompare = (a, b) => this.compare(a.key, b.key);
    this._blockModel = options.blockModel;
    this._array = new PackedMemoryArray<Entry<K, V>>(
      this._entryCompare,
      { capacity: options.capacity },
    );
  }

  /** O(n log n): inserts every entry in turn, keeping the last value per key. */
  static fromEntries<K, V>(
    entries: Iterable<readonly [K, V]>,
    compare?: Comparator<K>,
    options: CacheObliviousBTreeOptions = {},
  ): CacheObliviousBTree<K, V> {
    const tree = new CacheObliviousBTree<K, V>(compare, options);
    for (const [key, value] of entries) {
      tree.set(key, value);
    }
    return tree;
  }

  /**
   * O(n): builds from entries already in strictly increasing key order; throws
   * `RangeError` otherwise.
   */
  static fromSortedEntries<K, V>(
    entries: ReadonlyArray<readonly [K, V]>,
    compare?: Comparator<K>,
    options: CacheObliviousBTreeOptions = {},
  ): CacheObliviousBTree<K, V> {
    const resolved = resolveComparator(compare);
    for (let index = 1; index < entries.length; index++) {
      if (
        resolved(
          (entries[index - 1] as readonly [K, V])[0],
          (entries[index] as readonly [K, V])[0],
        ) >= 0
      ) {
        throw new RangeError("entries must be sorted and strictly increasing");
      }
    }
    const tree = new CacheObliviousBTree<K, V>(compare, options);
    for (const [key, value] of entries) {
      tree.set(key, value);
    }
    return tree;
  }

  /** O(1): number of entries. */
  override get size(): number {
    return this._array.size;
  }

  /** O(1): true when the packed array is empty. */
  override isEmpty(): boolean {
    return this._array.size === 0;
  }

  /** O(1): current packed-array capacity. */
  get capacity(): number {
    return this._array.capacity;
  }

  /** O(1): simulated block transfers, or `0` without a block model. */
  get transfers(): number {
    return this._blockModel?.transfers ?? 0;
  }

  /** O(log n) expected: replaces or inserts an entry. */
  set(key: K, value: V): this {
    assertDefined(key, "key");
    assertDefined(value, "value");
    const probe: Entry<K, V> = { key, value: undefined as unknown as V };
    const rank = this._array.indexOf(probe);
    if (rank >= 0) {
      this._array.setAt(rank, { key, value });
    } else {
      this._array.insert({ key, value });
    }
    this._index = null;
    this.touch();
    return this;
  }

  /** O(log n): the value stored under `key`, or `undefined`. */
  get(key: K): V | undefined {
    assertDefined(key, "key");
    const rank = this._indexForKey(key);
    if (rank < 0) {
      return undefined;
    }
    return this._array.at(rank)?.value;
  }

  /** O(log n): true when `key` is present. */
  has(key: K): boolean {
    assertDefined(key, "key");
    return this._indexForKey(key) >= 0;
  }

  /** O(log n): removes `key` and returns whether it was present. */
  delete(key: K): boolean {
    assertDefined(key, "key");
    const probe: Entry<K, V> = { key, value: undefined as unknown as V };
    const rank = this._array.indexOf(probe);
    if (rank < 0) {
      return false;
    }
    this._array.deleteAt(rank);
    this._index = null;
    this.touch();
    return true;
  }

  /** O(1): the smallest entry. */
  min(): [K, V] | undefined {
    return this._entryAt(0);
  }

  /** O(1): the largest entry. */
  max(): [K, V] | undefined {
    return this._entryAt(this._array.size - 1);
  }

  /** O(log n): the largest entry strictly below `key`. */
  predecessor(key: K): [K, V] | undefined {
    assertDefined(key, "key");
    const found = this._ensureIndex().predecessor(key);
    if (found === undefined) {
      return undefined;
    }
    return this._entryAt(found[1]);
  }

  /** O(log n): the smallest entry strictly above `key`. */
  successor(key: K): [K, V] | undefined {
    assertDefined(key, "key");
    const found = this._ensureIndex().successor(key);
    if (found === undefined) {
      return undefined;
    }
    return this._entryAt(found[1]);
  }

  /** O(log n): the entry at `index`, or `undefined` outside `[0, size)`. */
  at(index: number): [K, V] | undefined {
    assertInteger(index, "index");
    return this._entryAt(index);
  }

  /** O(log n): rank of `key`, or `-1`. */
  indexOf(key: K): number {
    assertDefined(key, "key");
    return this._indexForKey(key);
  }

  /** O(log n + k): entries in the requested range, ascending. */
  range(
    lo?: K,
    hi?: K,
    options: RangeOptions<K> = {},
  ): IterableIterator<[K, V]> {
    if (lo !== undefined) {
      assertDefined(lo, "lo");
    }
    if (hi !== undefined) {
      assertDefined(hi, "hi");
    }
    const loInclusive = readRangeBound(options, "lo");
    const hiInclusive = readRangeBound(options, "hi");
    const entries = this.toArray().filter(([key]) => {
      if (lo !== undefined && (loInclusive ? this.compare(key, lo) < 0 : this.compare(key, lo) <= 0)) {
        return false;
      }
      if (hi !== undefined && (hiInclusive ? this.compare(key, hi) > 0 : this.compare(key, hi) >= 0)) {
        return false;
      }
      return true;
    });
    return this.snapshotIterator(entries);
  }

  /** O(n): keys in ascending order. */
  keys(): IterableIterator<K> {
    return this.snapshotIterator(this.toArray().map(([key]) => key));
  }

  /** O(n): values in ascending key order. */
  values(): IterableIterator<V> {
    return this.snapshotIterator(this.toArray().map(([, value]) => value));
  }

  /** O(n): entries in ascending key order. */
  entries(): IterableIterator<[K, V]> {
    return this.snapshotIterator(this.toArray());
  }

  /** O(n): entries in ascending key order. */
  override toArray(): Array<[K, V]> {
    return this._array.toArray().map(
      (entry): [K, V] => [entry.key, entry.value],
    );
  }

  /** O(n): snapshot iterator; a later mutation throws on the next step. */
  override [Symbol.iterator](): IterableIterator<[K, V]> {
    return this.snapshotIterator(this.toArray());
  }

  /** O(1): drops every entry. */
  override clear(): void {
    this._array.clear();
    this._index = null;
    this.touch();
  }

  /**
   * O(n): checks the packed-array layout, strict key ordering, and, when it is
   * not stale, the van Emde Boas index against the array.
   */
  override validate(): true | string {
    if (!Number.isInteger(this._array.size) || this._array.size < 0) {
      return "size is not a non-negative integer";
    }
    const arrayCheck = this._array.validate();
    if (arrayCheck !== true) {
      return `packed-memory array: ${arrayCheck}`;
    }
    const entries = this._array.toArray();
    for (let index = 1; index < entries.length; index++) {
      if (
        this.compare(
          (entries[index - 1] as Entry<K, V>).key,
          (entries[index] as Entry<K, V>).key,
        ) >= 0
      ) {
        return "keys are not strictly increasing";
      }
    }
    if (this._index !== null) {
      const indexCheck = this._index.validate();
      if (indexCheck !== true) {
        return `van Emde Boas index: ${indexCheck}`;
      }
      if (this._index.size !== entries.length) {
        return "index size does not match the packed array";
      }
      for (let rank = 0; rank < entries.length; rank++) {
        const entry = entries[rank] as Entry<K, V>;
        const found = this._index.get(entry.key);
        if (found !== rank) {
          return `index rank for key at ${rank} is incorrect`;
        }
      }
    }
    return true;
  }

  /** O(n): stable JSON payload with the sorted entries. */
  override serialize(): string {
    return serializeRecord("CacheObliviousBTree", { entries: this.toArray() });
  }

  /** O(n log n): rebuilds the tree from a serialized payload. */
  static deserialize<K, V>(
    json: unknown,
    compare?: Comparator<K>,
    options: CacheObliviousBTreeOptions = {},
  ): CacheObliviousBTree<K, V> {
    const resolved = resolveComparator(compare);
    const record = parseSerialized(json, "CacheObliviousBTree");
    const raw = readArray(record, "entries");
    const entries: Array<[K, V]> = new Array(raw.length);
    for (let index = 0; index < raw.length; index++) {
      const item = raw[index];
      if (!Array.isArray(item) || item.length !== 2) {
        throw new TypeError(`entries[${index}] must be a [key, value] pair`);
      }
      const key = readValue<K>(item[0], `entries[${index}][0]`);
      const value = readValue<V>(item[1], `entries[${index}][1]`);
      if (index > 0) {
        const previous = entries[index - 1] as [K, V];
        if (resolved(previous[0], key) >= 0) {
          throw new TypeError("entries must be sorted and strictly increasing");
        }
      }
      entries[index] = [key, value];
    }
    const tree = CacheObliviousBTree.fromSortedEntries(entries, compare, options);
    if (tree.validate() !== true) {
      throw new TypeError(`Invalid CacheObliviousBTree payload: ${tree.validate()}`);
    }
    return tree;
  }

  private _entryAt(index: number): [K, V] | undefined {
    const entry = this._array.at(index);
    return entry === undefined ? undefined : [entry.key, entry.value];
  }

  private _indexForKey(key: K): number {
    const found = this._ensureIndex().get(key);
    if (found === undefined) {
      return -1;
    }
    const entry = this._array.at(found);
    if (entry === undefined || this.compare(entry.key, key) !== 0) {
      return -1;
    }
    return found;
  }

  private _ensureIndex(): VebLayoutTree<K, number> {
    if (this._index !== null && this._indexVersion === this._version) {
      return this._index;
    }
    const entries = this._array.toArray();
    this._index = VebLayoutTree.fromSortedEntries(
      entries.map((entry, rank): [K, number] => [entry.key, rank]),
      { compare: this.compare, blockModel: this._blockModel },
    );
    this._indexVersion = this._version;
    return this._index;
  }
}
