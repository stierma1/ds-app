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
import type { SlotRef } from "./packed-memory-array.ts";
import type { SimulatedBlockModel } from "./block-model.ts";
import { vebPositions } from "./veb-layout.ts";
import type { CacheObliviousBTreeOptions } from "./types.ts";

interface Entry<K, V> {
  key: K;
  value: V;
}

/** Block-model address space of the van Emde Boas index. */
const INDEX_REGION = 1;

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

function trailingZeros(value: number): number {
  return 31 - Math.clz32(value & -value);
}

/**
 * The packed-memory array of a {@link CacheObliviousBTree} together with its
 * van Emde Boas index. The index is a perfect binary tree over the array's
 * segments, stored in van Emde Boas order; the internal node that splits its
 * segment range at segment `m` stores the key at the head of segment `m`
 * (segments are never empty in a non-empty array). A search descends one
 * root-to-leaf path, `O(log_B n)` transfers, to the segment that holds the
 * key. A rebalance of segments `[lo, hi)` rewrites only the routers of those
 * segments, `O(hi - lo)` writes, so the index is patched rather than rebuilt;
 * it is rebuilt in `O(n / log n)` only when the array doubles or halves.
 */
class IndexedPackedArray<K, V> extends PackedMemoryArray<Entry<K, V>> {
  private readonly _keyCompare: Comparator<K>;
  private _routers: Array<K | undefined> = [];
  private _layout: Int32Array = new Int32Array(0);

  constructor(
    keyCompare: Comparator<K>,
    capacity: number | undefined,
    blockModel: SimulatedBlockModel | undefined,
  ) {
    super((a, b) => keyCompare(a.key, b.key), { capacity, blockModel });
    this._keyCompare = keyCompare;
    this._resized();
  }

  get segmentCount(): number {
    return this._segments;
  }

  /** O(log n) comparisons, O(log_B n + log n / B) transfers. */
  locateKey(key: K): SlotRef {
    return this._locate({ key, value: undefined as unknown as V });
  }

  /** The first slot holding a key `>= key` (or `> key` when `strict`), or `undefined`. */
  lowerRef(key: K, strict: boolean): SlotRef | undefined {
    if (this._size === 0) {
      return undefined;
    }
    let ref = this._normalize(this.locateKey(key));
    if (strict && ref !== undefined && this._keyCompare(this.entry(ref).key, key) === 0) {
      ref = this._next(ref);
    }
    return ref;
  }

  /** The slot holding `key`, or `undefined`. */
  findRef(key: K): SlotRef | undefined {
    const ref = this.lowerRef(key, false);
    if (ref === undefined || this._keyCompare(this.entry(ref).key, key) !== 0) {
      return undefined;
    }
    return ref;
  }

  normalize(ref: SlotRef): SlotRef | undefined {
    return this._normalize(ref);
  }

  entry(ref: SlotRef): Entry<K, V> {
    return this._slotValue(ref);
  }

  replace(ref: SlotRef, entry: Entry<K, V>): void {
    this._write(ref.segment * this._segmentSize + ref.offset, entry);
    if (ref.offset === 0) {
      this._segmentsChanged(ref.segment, ref.segment + 1);
    }
  }

  insertAt(ref: SlotRef, entry: Entry<K, V>): void {
    this._insertAt(ref.segment, ref.offset, entry);
  }

  removeAt(ref: SlotRef): void {
    this._removeAt(ref.segment, ref.offset);
  }

  next(ref: SlotRef): SlotRef | undefined {
    return this._next(ref);
  }

  previous(ref: SlotRef): SlotRef | undefined {
    return this._previous(ref);
  }

  first(): SlotRef | undefined {
    return this._size === 0 ? undefined : { segment: 0, offset: 0 };
  }

  last(): SlotRef | undefined {
    if (this._size === 0) {
      return undefined;
    }
    const segment = this._segments - 1;
    return { segment, offset: (this._counts[segment] as number) - 1 };
  }

  rank(ref: SlotRef): number {
    return this._rankOf(ref.segment) + ref.offset;
  }

  refAt(index: number): SlotRef {
    return this._refAtRank(index);
  }

  /** Loads entries already in strictly increasing key order. */
  load(entries: Array<Entry<K, V>>): void {
    let capacity = 4;
    while (capacity < 2 * entries.length) {
      capacity *= 2;
    }
    this._resize(capacity, entries);
  }

  /** O(n / log n): checks every router against its segment head, without touching the model. */
  validateIndex(): true | string {
    if (this._size === 0) {
      return true;
    }
    if (this._routers.length !== this._segments - 1) {
      return "index node count does not match the segment count";
    }
    for (let segment = 1; segment < this._segments; segment++) {
      const router = this._routers[this._layout[this._nodeOf(segment)] as number];
      const head = (this._data[segment * this._segmentSize] as Entry<K, V>).key;
      if (router === undefined || this._keyCompare(router, head) !== 0) {
        return `index router for segment ${segment} is stale`;
      }
    }
    return true;
  }

  /** Descends the van Emde Boas index to the last segment whose head is `< value`. */
  protected override _findSegment(value: Entry<K, V>): number {
    let node = 0;
    let low = 0;
    let width = this._segments;
    while (width > 1) {
      const position = this._layout[node] as number;
      this._blockModel?.access(position, INDEX_REGION);
      const half = width >> 1;
      if (this._keyCompare(this._routers[position] as K, value.key) < 0) {
        low += half;
        node = 2 * node + 2;
      } else {
        node = 2 * node + 1;
      }
      width = half;
    }
    return low;
  }

  protected override _segmentsChanged(from: number, to: number): void {
    if (this._size === 0) {
      return;
    }
    for (let segment = Math.max(from, 1); segment < to; segment++) {
      this._setRouter(segment);
    }
  }

  protected override _resized(): void {
    if (this._layout === undefined) {
      // Called from the base constructor before the fields exist.
      return;
    }
    this._layout = vebPositions(this._height);
    this._routers = new Array(Math.max(0, this._segments - 1));
    if (this._size === 0) {
      return;
    }
    for (let segment = 1; segment < this._segments; segment++) {
      this._setRouter(segment);
    }
  }

  /** Heap index of the internal node whose range splits at `segment` (> 0). */
  private _nodeOf(segment: number): number {
    const shift = trailingZeros(segment);
    const depth = this._height - shift - 1;
    return 2 ** depth - 1 + (segment >> (shift + 1));
  }

  private _setRouter(segment: number): void {
    const position = this._layout[this._nodeOf(segment)] as number;
    this._blockModel?.access(position, INDEX_REGION);
    this._routers[position] = this._read(segment * this._segmentSize).key;
  }
}

/**
 * Cache-oblivious B-tree (Bender, Demaine, and Farach-Colton; in the simplified
 * form of Brodal, Fagerberg, and Jacob): a van Emde Boas layout index over the
 * segments of a packed-memory array. The packed array stores the entries in
 * order with gaps; a search follows one root-to-leaf path of the index to a
 * `Θ(log n)`-sized segment, `O(log_B n)` transfers. An update edits the
 * segment, rebalances a window of the packed array when the density
 * thresholds require it (`O(log² n / B)` amortized transfers), and patches the
 * index routers of the rewritten segments.
 *
 * The class implements the shared `OrderedMap` contract; `at` and `indexOf`
 * use a Fenwick tree over segment counts (O(log n)). `transfers` reports the
 * simulated block loads of the packed array and the index (`0` unless a
 * `blockModel` was supplied).
 */
export class CacheObliviousBTree<K, V = K>
  extends ContainerBase<[K, V]>
  implements OrderedMap<K, V> {
  readonly compare: Comparator<K>;
  private readonly _array: IndexedPackedArray<K, V>;
  private readonly _blockModel: SimulatedBlockModel | undefined;

  constructor(
    compare?: Comparator<K>,
    options: CacheObliviousBTreeOptions = {},
  ) {
    super();
    this.compare = resolveComparator(compare);
    this._blockModel = options.blockModel;
    this._array = new IndexedPackedArray<K, V>(
      this.compare,
      options.capacity,
      options.blockModel,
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
   * O(n) comparisons and O(n/B) transfers: bulk-loads entries already in
   * strictly increasing key order; throws `RangeError` otherwise.
   */
  static fromSortedEntries<K, V>(
    entries: ReadonlyArray<readonly [K, V]>,
    compare?: Comparator<K>,
    options: CacheObliviousBTreeOptions = {},
  ): CacheObliviousBTree<K, V> {
    const tree = new CacheObliviousBTree<K, V>(compare, options);
    const loaded: Array<Entry<K, V>> = new Array(entries.length);
    for (let index = 0; index < entries.length; index++) {
      const [key, value] = entries[index] as readonly [K, V];
      assertDefined(key, "key");
      assertDefined(value, "value");
      if (
        index > 0 &&
        tree.compare((entries[index - 1] as readonly [K, V])[0], key) >= 0
      ) {
        throw new RangeError("entries must be sorted and strictly increasing");
      }
      loaded[index] = { key, value };
    }
    tree._array.load(loaded);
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

  /**
   * O(log n) comparisons; O(log_B n + log² n / B) amortized transfers:
   * replaces or inserts an entry.
   */
  set(key: K, value: V): this {
    assertDefined(key, "key");
    assertDefined(value, "value");
    const entry: Entry<K, V> = { key, value };
    if (this._array.size === 0) {
      this._array.insert(entry);
    } else {
      const located = this._array.locateKey(key);
      const ref = this._array.normalize(located);
      if (ref !== undefined && this.compare(this._array.entry(ref).key, key) === 0) {
        this._array.replace(ref, entry);
      } else {
        this._array.insertAt(located, entry);
      }
    }
    this.touch();
    return this;
  }

  /** O(log n) comparisons, O(log_B n) transfers: the value under `key`, or `undefined`. */
  get(key: K): V | undefined {
    assertDefined(key, "key");
    const ref = this._array.findRef(key);
    return ref === undefined ? undefined : this._array.entry(ref).value;
  }

  /** O(log n) comparisons, O(log_B n) transfers: true when `key` is present. */
  has(key: K): boolean {
    assertDefined(key, "key");
    return this._array.findRef(key) !== undefined;
  }

  /**
   * O(log n) comparisons; O(log_B n + log² n / B) amortized transfers: removes
   * `key` and returns whether it was present.
   */
  delete(key: K): boolean {
    assertDefined(key, "key");
    const ref = this._array.findRef(key);
    if (ref === undefined) {
      return false;
    }
    this._array.removeAt(ref);
    this.touch();
    return true;
  }

  /** O(1): the smallest entry. */
  min(): [K, V] | undefined {
    return this._pair(this._array.first());
  }

  /** O(1): the largest entry. */
  max(): [K, V] | undefined {
    return this._pair(this._array.last());
  }

  /** O(log n) comparisons, O(log_B n) transfers: the largest entry strictly below `key`. */
  predecessor(key: K): [K, V] | undefined {
    assertDefined(key, "key");
    if (this._array.size === 0) {
      return undefined;
    }
    const ref = this._array.lowerRef(key, false);
    return this._pair(
      ref === undefined ? this._array.last() : this._array.previous(ref),
    );
  }

  /** O(log n) comparisons, O(log_B n) transfers: the smallest entry strictly above `key`. */
  successor(key: K): [K, V] | undefined {
    assertDefined(key, "key");
    return this._pair(this._array.lowerRef(key, true));
  }

  /** O(log n): the entry at `index`, or `undefined` outside `[0, size)`. */
  at(index: number): [K, V] | undefined {
    assertInteger(index, "index");
    if (index < 0 || index >= this._array.size) {
      return undefined;
    }
    return this._pair(this._array.refAt(index));
  }

  /** O(log n): rank of `key`, or `-1`. */
  indexOf(key: K): number {
    assertDefined(key, "key");
    const ref = this._array.findRef(key);
    return ref === undefined ? -1 : this._array.rank(ref);
  }

  /**
   * O(log n + k) comparisons, O(log_B n + k/B) transfers: entries in the
   * requested range, ascending. Bounds are inclusive unless `options` says
   * otherwise; the result is a snapshot iterator invalidated by mutation.
   */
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
    const entries: Array<[K, V]> = [];
    let ref =
      lo === undefined
        ? this._array.first()
        : this._array.lowerRef(lo, !loInclusive);
    while (ref !== undefined) {
      const entry = this._array.entry(ref);
      if (hi !== undefined) {
        const order = this.compare(entry.key, hi);
        if (order > 0 || (order === 0 && !hiInclusive)) {
          break;
        }
      }
      entries.push([entry.key, entry.value]);
      ref = this._array.next(ref);
    }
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
    this.touch();
  }

  /**
   * O(n): checks the packed-array layout and density, strict key ordering, and
   * every index router against its segment head. Never touches the block model.
   */
  override validate(): true | string {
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
    const indexCheck = this._array.validateIndex();
    if (indexCheck !== true) {
      return `van Emde Boas index: ${indexCheck}`;
    }
    return true;
  }

  /** O(n): stable JSON payload with the sorted entries. */
  override serialize(): string {
    return serializeRecord("CacheObliviousBTree", { entries: this.toArray() });
  }

  /** O(n): rebuilds the tree from a serialized payload; malformed input throws `TypeError`. */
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
    const check = tree.validate();
    if (check !== true) {
      throw new TypeError(`Invalid CacheObliviousBTree payload: ${check}`);
    }
    return tree;
  }

  private _pair(ref: SlotRef | undefined): [K, V] | undefined {
    if (ref === undefined) {
      return undefined;
    }
    const entry = this._array.entry(ref);
    return [entry.key, entry.value];
  }
}
