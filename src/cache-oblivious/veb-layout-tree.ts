import {
  assertDefined,
  parseSerialized,
  readArray,
  readValue,
  resolveComparator,
  serializeRecord,
  UnsupportedError,
} from "../core/index.ts";
import type { Comparator } from "../core/index.ts";
import type { SimulatedBlockModel } from "./block-model.ts";
import type { StaticSearchTree, VebLayoutTreeOptions } from "./types.ts";
import { vebPositions } from "./veb-layout.ts";

type KeyStorage<K> = Array<K | undefined> | Float64Array;

/**
 * Static ordered search tree stored in van Emde Boas layout.
 *
 * `fromEntries`, `fromSortedEntries`, `fromKeys`, and `build` are the only ways
 * to add data; `set`, `delete`, and `clear` throw `UnsupportedError`. The
 * complete tree of `n` nodes occupies heap slots `0..n-1`; those slots are
 * filled in-order from the sorted input and written out in van Emde Boas order
 * (see `vebPositions`). Keys are stored in a `Float64Array` when every key is a
 * number. `compare` defaults to the shared natural comparator. Searches and
 * range walks report every layout slot they read to the optional block model.
 */
export class VebLayoutTree<K, V = K> implements StaticSearchTree<K, V> {
  readonly compare: Comparator<K>;
  private readonly _blockModel: SimulatedBlockModel | undefined;
  private _keys: KeyStorage<K>;
  private _present: Uint8Array;
  private _values: Array<V | undefined>;
  private _left: Int32Array;
  private _right: Int32Array;
  private _parent: Int32Array;
  private _size: number;
  private _height: number;
  private _slotCount: number;

  private constructor(
    compare: Comparator<K>,
    blockModel: SimulatedBlockModel | undefined,
  ) {
    this.compare = compare;
    this._blockModel = blockModel;
    this._keys = [];
    this._present = new Uint8Array(0);
    this._values = [];
    this._left = new Int32Array(0);
    this._right = new Int32Array(0);
    this._parent = new Int32Array(0);
    this._size = 0;
    this._height = 0;
    this._slotCount = 0;
  }

  /** O(n log n): sorts and deduplicates entries, keeping the last value per key. */
  static fromEntries<K, V>(
    entries: Iterable<readonly [K, V]>,
    options: VebLayoutTreeOptions<K, V> = {},
  ): VebLayoutTree<K, V> {
    return VebLayoutTree.build(entries, options);
  }

  /** O(n): builds from entries already in strictly increasing key order. */
  static fromSortedEntries<K, V>(
    entries: ReadonlyArray<readonly [K, V]>,
    options: VebLayoutTreeOptions<K, V> = {},
  ): VebLayoutTree<K, V> {
    const compare = resolveComparator(options.compare);
    for (let index = 0; index < entries.length; index++) {
      const entry = entries[index] as readonly [K, V];
      assertDefined(entry[0], "key");
      assertDefined(entry[1], "value");
      if (index > 0) {
        const previous = entries[index - 1] as readonly [K, V];
        if (compare(previous[0], entry[0]) >= 0) {
          throw new RangeError("entries must be sorted and strictly increasing");
        }
      }
    }
    const tree = new VebLayoutTree<K, V>(compare, options.blockModel);
    tree._load(entries);
    return tree;
  }

  /** O(n log n): keys become both key and value; duplicates collapse. */
  static fromKeys<K>(keys: Iterable<K>, options: VebLayoutTreeOptions<K, K> = {}): VebLayoutTree<K, K> {
    const entries: Array<[K, K]> = [];
    for (const key of keys) {
      entries.push([key, key]);
    }
    return VebLayoutTree.build(entries, options);
  }

  /**
   * O(n log n): entries are sorted (O(n) comparisons when already sorted) and
   * duplicates keep the last value.
   */
  static build<K, V>(
    entries: Iterable<readonly [K, V]>,
    options: VebLayoutTreeOptions<K, V> = {},
  ): VebLayoutTree<K, V> {
    const compare = resolveComparator(options.compare);
    const tree = new VebLayoutTree<K, V>(compare, options.blockModel);
    const sorted = [...entries];
    let ordered = true;
    for (let index = 0; index < sorted.length; index++) {
      const entry = sorted[index] as readonly [K, V];
      assertDefined(entry[0], "key");
      assertDefined(entry[1], "value");
      if (
        ordered &&
        index > 0 &&
        compare((sorted[index - 1] as readonly [K, V])[0], entry[0]) > 0
      ) {
        ordered = false;
      }
    }
    if (!ordered) {
      // Array.prototype.sort is stable, so "last value wins" below is preserved.
      sorted.sort((a, b) => compare(a[0], b[0]));
    }
    const unique: Array<[K, V]> = [];
    for (const entry of sorted) {
      const last = unique[unique.length - 1];
      if (last !== undefined && compare(last[0], entry[0]) === 0) {
        last[1] = entry[1];
      } else {
        unique.push([entry[0], entry[1]]);
      }
    }
    tree._load(unique);
    return tree;
  }

  /** O(1): number of stored entries. */
  get size(): number {
    return this._size;
  }

  /** O(1): height in levels of the complete tree (0 when empty). */
  get height(): number {
    return this._height;
  }

  /** O(1): simulated transfers, or `0` when no block model was supplied. */
  get transfers(): number {
    return this._blockModel?.transfers ?? 0;
  }

  /** O(log n) comparisons, O(log_B n) transfers: the value stored under `key`, or `undefined`. */
  get(key: K): V | undefined {
    const position = this._find(key);
    return position < 0 ? undefined : (this._values[position] as V);
  }

  /** O(log n) comparisons, O(log_B n) transfers: the largest entry strictly below `key`. */
  predecessor(key: K): [K, V] | undefined {
    if (this._size === 0) {
      return undefined;
    }
    let position = 0;
    let best = -1;
    while (position >= 0) {
      const nodeKey = this._touch(position) as K;
      const order = this.compare(nodeKey, key);
      if (order < 0) {
        best = position;
        position = this._right[position];
      } else {
        position = this._left[position];
      }
    }
    return best < 0
      ? undefined
      : [this._keys[best] as K, this._values[best] as V];
  }

  /** O(log n) comparisons, O(log_B n) transfers: the smallest entry strictly above `key`. */
  successor(key: K): [K, V] | undefined {
    if (this._size === 0) {
      return undefined;
    }
    let position = 0;
    let best = -1;
    while (position >= 0) {
      const nodeKey = this._touch(position) as K;
      const order = this.compare(nodeKey, key);
      if (order > 0) {
        best = position;
        position = this._left[position];
      } else {
        position = this._right[position];
      }
    }
    return best < 0
      ? undefined
      : [this._keys[best] as K, this._values[best] as V];
  }

  /**
   * O(log n + k) comparisons, O(log_B n + k/B) transfers: entries with keys in the inclusive interval
   * `[lo, hi]`; either endpoint may be omitted.
   */
  range(lo?: K, hi?: K): IterableIterator<[K, V]> {
    const entries: Array<[K, V]> = [];
    if (this._size === 0) {
      return entries[Symbol.iterator]();
    }
    let position: number;
    if (lo === undefined) {
      position = this._leftmost(0, true);
    } else {
      position = this._lowerBound(lo);
    }
    while (position >= 0) {
      const key = this._touch(position) as K;
      if (hi !== undefined && this.compare(key, hi) > 0) {
        break;
      }
      entries.push([key, this._values[position] as V]);
      position = this._successorPosition(position, true);
    }
    return entries[Symbol.iterator]();
  }

  /** O(n): every entry in ascending key order. */
  toArray(): Array<[K, V]> {
    const entries: Array<[K, V]> = new Array(this._size);
    let position = this._size === 0 ? -1 : this._leftmost(0);
    let index = 0;
    while (position >= 0) {
      entries[index++] = [
        this._keys[position] as K,
        this._values[position] as V,
      ];
      position = this._successorPosition(position);
    }
    return entries;
  }

  /** Always throws `UnsupportedError`; the tree is immutable. */
  set(key: K, value: V): never {
    void key;
    void value;
    throw new UnsupportedError("VebLayoutTree is immutable");
  }

  /** Always throws `UnsupportedError`; the tree is immutable. */
  delete(key: K): never {
    void key;
    throw new UnsupportedError("VebLayoutTree is immutable");
  }

  /** Always throws `UnsupportedError`; the tree is immutable. */
  clear(): never {
    throw new UnsupportedError("VebLayoutTree is immutable");
  }

  /**
   * O(n): verifies the slot count, child/parent links, the in-order ordering,
   * and that every stored key is reachable from the root.
   */
  validate(): true | string {
    if (!Number.isInteger(this._size) || this._size < 0) {
      return "size is not a non-negative integer";
    }
    if (this._keys.length !== this._slotCount) {
      return "key storage length does not match the slot count";
    }
    if (this._values.length !== this._slotCount) {
      return "value storage length does not match the slot count";
    }
    if (this._height === 0) {
      return this._size === 0 ? true : "empty layout has a non-zero size";
    }
    if (this._slotCount !== 2 ** this._height - 1) {
      return "slot count is not one less than a power of two";
    }
    if (this._size > this._slotCount) {
      return "size exceeds the slot count";
    }
    if (this._present.length !== this._slotCount) {
      return "occupancy map length does not match the slot count";
    }
    let occupied = 0;
    for (let position = 0; position < this._slotCount; position++) {
      const present = this._present[position] === 1;
      if (present) {
        occupied++;
      }
      if (!(this._keys instanceof Float64Array) && present !== (this._keys[position] !== undefined)) {
        return `slot ${position} occupancy disagrees with its key`;
      }
    }
    if (occupied !== this._size) {
      return "occupied slot count does not match the size";
    }
    if (this._present[0] !== 1) {
      return "root slot is empty";
    }
    for (let position = 0; position < this._slotCount; position++) {
      if (this._present[position] !== 1) {
        if (this._left[position] >= 0 || this._right[position] >= 0) {
          return `empty slot ${position} has a child`;
        }
        continue;
      }
      const left = this._left[position];
      const right = this._right[position];
      if (left >= 0 && this._parent[left] !== position) {
        return `left child of slot ${position} has the wrong parent`;
      }
      if (right >= 0 && this._parent[right] !== position) {
        return `right child of slot ${position} has the wrong parent`;
      }
    }
    const entries = this.toArray();
    if (entries.length !== this._size) {
      return "in-order traversal does not reach every entry";
    }
    for (let index = 1; index < entries.length; index++) {
      if (
        this.compare(
          (entries[index - 1] as [K, V])[0],
          (entries[index] as [K, V])[0],
        ) >= 0
      ) {
        return "in-order keys are not strictly increasing";
      }
    }
    return true;
  }

  /** O(n): stable JSON payload with the sorted entries. */
  serialize(): string {
    return serializeRecord("VebLayoutTree", { entries: this.toArray() });
  }

  /**
   * O(n): rebuilds the layout from a serialized payload. Entries must be in
   * strictly increasing key order; malformed input throws `TypeError`.
   */
  static deserialize<K, V>(
    json: unknown,
    options: VebLayoutTreeOptions<K, V> = {},
  ): VebLayoutTree<K, V> {
    const record = parseSerialized(json, "VebLayoutTree");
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
    const compare = resolveComparator(options.compare);
    for (let index = 1; index < entries.length; index++) {
      if (compare((entries[index - 1] as [K, V])[0], (entries[index] as [K, V])[0]) >= 0) {
        throw new TypeError("entries must be sorted and strictly increasing");
      }
    }
    const tree = VebLayoutTree.fromSortedEntries(entries, options);
    const check = tree.validate();
    if (check !== true) {
      throw new TypeError(`Invalid VebLayoutTree payload: ${check}`);
    }
    return tree;
  }

  private _load(entries: ReadonlyArray<readonly [K, V]>): void {
    const size = entries.length;
    this._size = size;
    if (size === 0) {
      this._height = 0;
      this._slotCount = 0;
      this._keys = [];
      this._present = new Uint8Array(0);
      this._values = [];
      this._left = new Int32Array(0);
      this._right = new Int32Array(0);
      this._parent = new Int32Array(0);
      return;
    }
    let height = 0;
    while (2 ** height - 1 < size) {
      height++;
    }
    const positions = vebPositions(height);
    const slotCount = positions.length;
    const numeric = entries.every((entry) => typeof entry[0] === "number");
    const keys: KeyStorage<K> = numeric
      ? new Float64Array(slotCount)
      : new Array<K | undefined>(slotCount);
    const present = new Uint8Array(slotCount);
    const values: Array<V | undefined> = new Array(slotCount);
    const left = new Int32Array(slotCount).fill(-1);
    const right = new Int32Array(slotCount).fill(-1);
    const parent = new Int32Array(slotCount).fill(-1);
    // In-order walk of the complete tree on heap indices 0..size-1, with an
    // explicit stack (depth is O(log n)); entry `cursor` lands at the walked
    // node's van Emde Boas slot.
    let cursor = 0;
    const stack: number[] = [];
    let heap = 0;
    while (stack.length > 0 || heap < size) {
      while (heap < size) {
        stack.push(heap);
        heap = 2 * heap + 1;
      }
      const node = stack.pop() as number;
      const position = positions[node] as number;
      const entry = entries[cursor++] as readonly [K, V];
      (keys as Array<K | undefined>)[position] = entry[0];
      values[position] = entry[1];
      present[position] = 1;
      const leftHeap = 2 * node + 1;
      const rightHeap = 2 * node + 2;
      if (leftHeap < size) {
        const child = positions[leftHeap] as number;
        left[position] = child;
        parent[child] = position;
      }
      if (rightHeap < size) {
        const child = positions[rightHeap] as number;
        right[position] = child;
        parent[child] = position;
      }
      heap = rightHeap;
    }
    this._height = height;
    this._slotCount = slotCount;
    this._keys = keys;
    this._present = present;
    this._values = values;
    this._left = left;
    this._right = right;
    this._parent = parent;
  }

  private _touch(position: number): K | undefined {
    this._blockModel?.access(position);
    return this._keys[position] as K | undefined;
  }

  private _find(key: K): number {
    if (this._size === 0) {
      return -1;
    }
    let position = 0;
    while (position >= 0) {
      const nodeKey = this._touch(position) as K;
      const order = this.compare(key, nodeKey);
      if (order === 0) {
        return position;
      }
      position = order < 0 ? this._left[position] : this._right[position];
    }
    return -1;
  }

  private _lowerBound(key: K): number {
    let position = 0;
    let best = -1;
    while (position >= 0) {
      const nodeKey = this._touch(position) as K;
      if (this.compare(nodeKey, key) >= 0) {
        best = position;
        position = this._left[position];
      } else {
        position = this._right[position];
      }
    }
    return best;
  }

  private _leftmost(position: number, touch = false): number {
    let current = position;
    if (touch) {
      this._blockModel?.access(current);
    }
    while (this._left[current] >= 0) {
      current = this._left[current];
      if (touch) {
        this._blockModel?.access(current);
      }
    }
    return current;
  }

  private _successorPosition(position: number, touch = false): number {
    const right = this._right[position];
    if (right >= 0) {
      return this._leftmost(right, touch);
    }
    let current = position;
    while (this._parent[current] >= 0) {
      const parent = this._parent[current];
      if (touch) {
        this._blockModel?.access(parent);
      }
      if (this._left[parent] === current) {
        return parent;
      }
      current = parent;
    }
    return -1;
  }
}
