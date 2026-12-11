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
import type { Comparator } from "../core/index.ts";
import type { SimulatedBlockModel } from "./block-model.ts";
import type {
  PackedMemoryArray as PackedMemoryArrayContract,
  PackedMemoryArrayOptions,
} from "./types.ts";

const MIN_CAPACITY = 4;
const MIN_SEGMENT = 8;

/** Root density thresholds; the whole array stays in `[1/4, 3/4]`. */
const ROOT_LOWER = 0.25;
const ROOT_UPPER = 0.75;
/** Leaf (segment) thresholds; window thresholds interpolate linearly. */
const LEAF_LOWER = 0.125;
const LEAF_UPPER = 1;

/** Block-model address space of the element slots. */
export const PMA_REGION = 0;

type Storage<T> = Array<T | undefined> | Float64Array;

function nextPowerOfTwo(value: number): number {
  let capacity = MIN_CAPACITY;
  while (capacity < value) {
    capacity *= 2;
  }
  return capacity;
}

/** Segment size: the smallest power of two `>= max(8, log2 capacity)`, capped at the capacity. */
function segmentSizeFor(capacity: number): number {
  const log = Math.log2(capacity);
  let size = MIN_SEGMENT;
  while (size < log) {
    size *= 2;
  }
  return Math.min(size, capacity);
}

/** A slot address inside the segmented array: segment `s`, offset `p` within it. */
export interface SlotRef {
  segment: number;
  offset: number;
}

/**
 * Packed-memory array: elements stay sorted in a gapped array of `capacity`
 * slots cut into `Θ(log n)`-sized segments, each packed to its left end. A
 * binary hierarchy of windows over the segments carries density thresholds
 * that interpolate from `[1/8, 1]` at a segment to `[1/4, 3/4]` at the root.
 * An insertion or deletion that pushes its segment out of bounds rebalances the
 * smallest enclosing window that is within its thresholds by spreading that
 * window's elements evenly; when even the root is out of bounds the array
 * doubles or halves. That costs `O(log² n)` amortized element moves, which are
 * contiguous, so `O(log² n / B)` amortized transfers in the ideal-cache model.
 *
 * Searches binary-search the segment heads (`O(log n)` comparisons and
 * transfers); `CacheObliviousBTree` replaces that step with a van Emde Boas
 * index. A Fenwick tree over segment counts gives `O(log n)` rank and `at`.
 * Numeric content is stored in a `Float64Array`; the first non-number switches
 * the storage to a plain array. `undefined` is rejected as an element.
 *
 * An optional `SimulatedBlockModel` is told about every element slot the
 * operations read or write; `validate`, `toArray`, iteration, and
 * serialization are not counted.
 */
export class PackedMemoryArray<T>
  extends ContainerBase<T>
  implements PackedMemoryArrayContract<T> {
  readonly compare: Comparator<T>;
  protected _data: Storage<T>;
  protected _counts: Int32Array;
  protected _fenwick: Int32Array;
  protected _capacity: number;
  protected _segmentSize: number;
  protected _segments: number;
  protected _height: number;
  protected _numeric = true;
  protected readonly _blockModel: SimulatedBlockModel | undefined;

  constructor(compare?: Comparator<T>, options: PackedMemoryArrayOptions = {}) {
    super();
    this.compare = resolveComparator(compare);
    const requested = options.capacity ?? MIN_CAPACITY;
    assertInteger(requested, "capacity");
    if (requested < 1) {
      throw new RangeError("capacity must be at least 1");
    }
    this._blockModel = options.blockModel;
    this._capacity = 0;
    this._segmentSize = 0;
    this._segments = 0;
    this._height = 0;
    this._data = new Float64Array(0);
    this._counts = new Int32Array(0);
    this._fenwick = new Int32Array(1);
    this._allocate(nextPowerOfTwo(requested));
  }

  /**
   * O(n log n) comparisons for unsorted input, O(n) for sorted input: sorts a
   * copy of `values` (stably) and lays it out at density about one half.
   */
  static from<T>(
    values: Iterable<T>,
    compare?: Comparator<T>,
    options: PackedMemoryArrayOptions = {},
  ): PackedMemoryArray<T> {
    const array = new PackedMemoryArray<T>(compare, options);
    array.build(values);
    return array;
  }

  /** O(1): number of slots, always a power of two of at least four. */
  get capacity(): number {
    return this._capacity;
  }

  /** O(1): simulated transfers, or `0` when no block model was supplied. */
  get transfers(): number {
    return this._blockModel?.transfers ?? 0;
  }

  /**
   * O(log n) comparisons; O(log² n) amortized moves and O(log n + log² n / B)
   * amortized transfers: inserts `value` in sorted position, after any equal
   * elements' first occurrence.
   */
  insert(value: T): void {
    assertDefined(value, "value");
    if (this._size === 0) {
      this._resize(MIN_CAPACITY, [value]);
      this.touch();
      return;
    }
    const ref = this._locate(value);
    this._insertAt(ref.segment, ref.offset, value);
    this.touch();
  }

  /** O(log n) comparisons, O(log² n) amortized moves: removes one occurrence of `value`. */
  delete(value: T): boolean {
    assertDefined(value, "value");
    if (this._size === 0) {
      return false;
    }
    const ref = this._normalize(this._locate(value));
    if (ref === undefined || this.compare(this._slotValue(ref), value) !== 0) {
      return false;
    }
    this._removeAt(ref.segment, ref.offset);
    this.touch();
    return true;
  }

  /** O(log n) plus O(log² n) amortized moves: removes the element at logical `index`. */
  deleteAt(index: number): boolean {
    assertInteger(index, "index");
    if (index < 0 || index >= this._size) {
      return false;
    }
    const ref = this._refAtRank(index);
    this._removeAt(ref.segment, ref.offset);
    this.touch();
    return true;
  }

  /** O(log n): the element at logical `index`, or `undefined` when out of range. */
  at(index: number): T | undefined {
    assertInteger(index, "index");
    if (index < 0 || index >= this._size) {
      return undefined;
    }
    return this._slotValue(this._refAtRank(index));
  }

  /**
   * O(log n): replaces the element at logical `index`. The caller must keep the
   * surrounding order; a different sort position is reported by `validate()`.
   */
  setAt(index: number, value: T): boolean {
    assertDefined(value, "value");
    assertInteger(index, "index");
    if (index < 0 || index >= this._size) {
      return false;
    }
    const ref = this._refAtRank(index);
    this._prepareFor(value);
    this._write(ref.segment * this._segmentSize + ref.offset, value);
    this.touch();
    return true;
  }

  /** O(log n): rank of the first element `>= value`. */
  lowerBound(value: T): number {
    assertDefined(value, "value");
    if (this._size === 0) {
      return 0;
    }
    const ref = this._locate(value);
    return this._rankOf(ref.segment) + ref.offset;
  }

  /** O(log n): rank of the first element equal to `value`, or `-1`. */
  indexOf(value: T): number {
    assertDefined(value, "value");
    if (this._size === 0) {
      return -1;
    }
    const ref = this._normalize(this._locate(value));
    if (ref === undefined || this.compare(this._slotValue(ref), value) !== 0) {
      return -1;
    }
    return this._rankOf(ref.segment) + ref.offset;
  }

  /**
   * O(log n + k) comparisons, O(log n + k/B) transfers: values in the inclusive
   * interval `[lo, hi]`, ascending; either endpoint may be omitted. The result
   * is a snapshot iterator that a later mutation invalidates.
   */
  scan(lo?: T, hi?: T): IterableIterator<T> {
    const values: T[] = [];
    if (this._size > 0) {
      let ref: SlotRef | undefined =
        lo === undefined ? { segment: 0, offset: 0 } : this._normalize(this._locate(lo));
      while (ref !== undefined) {
        const value = this._slotValue(ref);
        if (hi !== undefined && this.compare(value, hi) > 0) {
          break;
        }
        values.push(value);
        ref = this._next(ref);
      }
    }
    return this.snapshotIterator(values);
  }

  /**
   * O(n log n) comparisons (O(n) for sorted input) and O(n/B) layout
   * transfers: replaces the contents with `values`.
   */
  build(values: Iterable<T>): void {
    const items = [...values];
    for (const value of items) {
      assertDefined(value, "value");
    }
    let sorted = true;
    for (let index = 1; index < items.length && sorted; index++) {
      if (this.compare(items[index - 1] as T, items[index] as T) > 0) {
        sorted = false;
      }
    }
    if (!sorted) {
      items.sort(this.compare);
    }
    this._resize(nextPowerOfTwo(2 * items.length), items);
    this.touch();
  }

  /** O(n): elements in ascending order (not counted by the block model). */
  override toArray(): T[] {
    const values: T[] = new Array(this._size);
    let rank = 0;
    for (let segment = 0; segment < this._segments; segment++) {
      const base = segment * this._segmentSize;
      const count = this._counts[segment] as number;
      for (let offset = 0; offset < count; offset++) {
        values[rank++] = this._data[base + offset] as T;
      }
    }
    return values;
  }

  /** O(n): snapshot iterator; a later mutation throws on the next step. */
  override [Symbol.iterator](): IterableIterator<T> {
    return this.snapshotIterator(this.toArray());
  }

  /** O(1): drops every element and resets the capacity to four. */
  override clear(): void {
    this._numeric = true;
    this._resize(MIN_CAPACITY, []);
    this.touch();
  }

  /**
   * O(n): checks the storage shape, segment counts and the Fenwick tree, that
   * segments are packed left and non-empty, sorted order, and the root density
   * thresholds `[1/4, 3/4]` (the lower one is waived at the minimum capacity).
   * Never touches the block model.
   */
  override validate(): true | string {
    if (!Number.isInteger(this._size) || this._size < 0) {
      return "size is not a non-negative integer";
    }
    if (this._capacity < MIN_CAPACITY) {
      return "capacity is below the minimum";
    }
    if ((this._capacity & (this._capacity - 1)) !== 0) {
      return "capacity is not a power of two";
    }
    if (this._data.length !== this._capacity) {
      return "gap array length does not match the capacity";
    }
    if (
      this._segmentSize !== segmentSizeFor(this._capacity) ||
      this._segments * this._segmentSize !== this._capacity ||
      this._counts.length !== this._segments ||
      2 ** this._height !== this._segments
    ) {
      return "segment geometry does not match the capacity";
    }
    if (this._size > 0) {
      if (this._capacity > MIN_CAPACITY && this._size < this._capacity * ROOT_LOWER) {
        return `density is below the lower threshold (${this._size}/${this._capacity})`;
      }
      if (this._size > this._capacity * ROOT_UPPER) {
        return `density is above the upper threshold (${this._size}/${this._capacity})`;
      }
    }
    let total = 0;
    let previous: T | undefined;
    for (let segment = 0; segment < this._segments; segment++) {
      const count = this._counts[segment] as number;
      if (count < 0 || count > this._segmentSize) {
        return `segment ${segment} count ${count} is out of range`;
      }
      if (this._size > 0 && count === 0) {
        return `segment ${segment} is empty in a non-empty array`;
      }
      if (this._fenwickPrefix(segment) !== total) {
        return `rank index disagrees with the counts at segment ${segment}`;
      }
      const base = segment * this._segmentSize;
      for (let offset = 0; offset < this._segmentSize; offset++) {
        const value = this._data[base + offset];
        if (offset < count) {
          if (value === undefined) {
            return `slot ${base + offset} is a gap inside segment ${segment}`;
          }
          if (previous !== undefined && this.compare(previous, value as T) > 0) {
            return "layout is not ordered";
          }
          previous = value as T;
        } else if (!this._numeric && value !== undefined) {
          return `gap slot ${base + offset} still holds a value`;
        }
      }
      total += count;
    }
    if (total !== this._size) {
      return "occupied slot count does not match the size";
    }
    return true;
  }

  /** O(n): stable JSON payload with the sorted values. */
  override serialize(): string {
    return serializeRecord("PackedMemoryArray", { values: this.toArray() });
  }

  /**
   * O(n): rebuilds the packed array from a serialized payload. The values must
   * be in non-decreasing order under `compare`; otherwise `TypeError`.
   */
  static deserialize<T>(
    json: unknown,
    compare?: Comparator<T>,
  ): PackedMemoryArray<T> {
    const record = parseSerialized(json, "PackedMemoryArray");
    const raw = readArray(record, "values");
    const resolved = resolveComparator(compare);
    const values: T[] = new Array(raw.length);
    for (let index = 0; index < raw.length; index++) {
      values[index] = readValue<T>(raw[index], `values[${index}]`);
      if (index > 0 && resolved(values[index - 1] as T, values[index] as T) > 0) {
        throw new TypeError("values must be in non-decreasing order");
      }
    }
    const array = new PackedMemoryArray<T>(compare);
    array.build(values);
    const check = array.validate();
    if (check !== true) {
      throw new TypeError(`Invalid PackedMemoryArray payload: ${check}`);
    }
    return array;
  }

  // ---------------------------------------------------------------------------
  // Internals shared with CacheObliviousBTree.
  // ---------------------------------------------------------------------------

  /** Hook: segments `[from, to)` changed content (their heads may differ). */
  protected _segmentsChanged(from: number, to: number): void {
    void from;
    void to;
  }

  /** Hook: the segment geometry was rebuilt. */
  protected _resized(): void {}

  protected _touchSlot(slot: number): void {
    this._blockModel?.access(slot, PMA_REGION);
  }

  protected _read(slot: number): T {
    this._touchSlot(slot);
    return this._data[slot] as T;
  }

  protected _write(slot: number, value: T): void {
    this._touchSlot(slot);
    (this._data as Array<T | undefined>)[slot] = value;
  }

  /** Switches to object storage before a non-number is stored. */
  protected _prepareFor(value: T): void {
    if (this._numeric && typeof value !== "number") {
      this._toObjectStorage();
    }
  }

  protected _slotValue(ref: SlotRef): T {
    return this._read(ref.segment * this._segmentSize + ref.offset);
  }

  /**
   * The segment that holds the lower bound of `value`: the last segment whose
   * head is `< value`, or `0`. Binary search over segment heads; requires a
   * non-empty array. `CacheObliviousBTree` overrides it with its index.
   */
  protected _findSegment(value: T): number {
    let low = 0;
    let high = this._segments - 1;
    while (low < high) {
      const middle = (low + high + 1) >> 1;
      if (this.compare(this._read(middle * this._segmentSize), value) < 0) {
        low = middle;
      } else {
        high = middle - 1;
      }
    }
    return low;
  }

  /** Lower-bound position of `value`; `offset` may equal the segment count. */
  protected _locate(value: T): SlotRef {
    const segment = this._findSegment(value);
    const base = segment * this._segmentSize;
    let low = 0;
    let high = this._counts[segment] as number;
    while (low < high) {
      const middle = (low + high) >> 1;
      if (this.compare(this._read(base + middle), value) < 0) {
        low = middle + 1;
      } else {
        high = middle;
      }
    }
    return { segment, offset: low };
  }

  /** Moves a past-the-end position to the next segment head, or `undefined` at the end. */
  protected _normalize(ref: SlotRef): SlotRef | undefined {
    let { segment, offset } = ref;
    while (offset >= (this._counts[segment] as number)) {
      segment++;
      offset = 0;
      if (segment >= this._segments) {
        return undefined;
      }
    }
    return { segment, offset };
  }

  protected _next(ref: SlotRef): SlotRef | undefined {
    return this._normalize({ segment: ref.segment, offset: ref.offset + 1 });
  }

  protected _previous(ref: SlotRef): SlotRef | undefined {
    let { segment, offset } = ref;
    offset--;
    while (offset < 0) {
      segment--;
      if (segment < 0) {
        return undefined;
      }
      offset = (this._counts[segment] as number) - 1;
    }
    return { segment, offset };
  }

  /** O(log n): number of elements in segments before `segment`. */
  protected _rankOf(segment: number): number {
    return this._fenwickPrefix(segment);
  }

  /** O(log n): the slot reference of logical rank `rank` (in range). */
  protected _refAtRank(rank: number): SlotRef {
    let position = 0;
    let remaining = rank;
    for (let step = this._segments; step > 0; step >>= 1) {
      const next = position + step;
      if (next <= this._segments && (this._fenwick[next] as number) <= remaining) {
        position = next;
        remaining -= this._fenwick[next] as number;
      }
    }
    return { segment: position, offset: remaining };
  }

  /** Inserts `value` at `offset` of `segment`, rebalancing as the thresholds require. */
  protected _insertAt(segment: number, offset: number, value: T): void {
    this._prepareFor(value);
    if (this._size + 1 > ROOT_UPPER * this._capacity) {
      this._grow(segment, offset, value);
      return;
    }
    let level = 0;
    let lo = segment;
    let hi = segment + 1;
    let count = this._counts[segment] as number;
    while (count + 1 > this._upper(level) * (hi - lo) * this._segmentSize) {
      if (level === this._height) {
        this._grow(segment, offset, value);
        return;
      }
      [lo, hi, count] = this._parentWindow(lo, hi, count);
      level++;
    }
    if (level === 0) {
      const base = segment * this._segmentSize;
      const used = this._counts[segment] as number;
      for (let index = used; index > offset; index--) {
        this._write(base + index, this._read(base + index - 1));
      }
      this._write(base + offset, value);
      this._setCount(segment, used + 1);
      this._size++;
      this._segmentsChanged(segment, segment + 1);
      return;
    }
    const values = this._gather(lo, hi);
    let before = 0;
    for (let index = lo; index < segment; index++) {
      before += this._counts[index] as number;
    }
    values.splice(before + offset, 0, value);
    this._size++;
    this._spread(lo, hi, values);
    this._segmentsChanged(lo, hi);
  }

  /** Removes the element at `offset` of `segment`, rebalancing as the thresholds require. */
  protected _removeAt(segment: number, offset: number): void {
    const base = segment * this._segmentSize;
    const used = this._counts[segment] as number;
    for (let index = offset; index < used - 1; index++) {
      this._write(base + index, this._read(base + index + 1));
    }
    this._clearSlot(base + used - 1);
    this._setCount(segment, used - 1);
    this._size--;
    if (this._size === 0) {
      this._resize(MIN_CAPACITY, []);
      return;
    }
    if (this._capacity > MIN_CAPACITY && this._size < ROOT_LOWER * this._capacity) {
      this._resize(this._capacity >> 1, this._gather(0, this._segments));
      return;
    }
    let level = 0;
    let lo = segment;
    let hi = segment + 1;
    let count = used - 1;
    while (count < this._lower(level) * (hi - lo) * this._segmentSize) {
      if (level === this._height) {
        if (this._capacity > MIN_CAPACITY) {
          this._resize(this._capacity >> 1, this._gather(0, this._segments));
          return;
        }
        break;
      }
      [lo, hi, count] = this._parentWindow(lo, hi, count);
      level++;
    }
    if (level === 0 || hi - lo === 1) {
      this._segmentsChanged(segment, segment + 1);
      return;
    }
    this._spread(lo, hi, this._gather(lo, hi));
    this._segmentsChanged(lo, hi);
  }

  /** Rebuilds the whole array at `capacity` with the sorted `values`. */
  protected _resize(capacity: number, values: readonly T[]): void {
    if (this._numeric && values.some((value) => typeof value !== "number")) {
      this._numeric = false;
    }
    this._allocate(capacity);
    this._size = values.length;
    this._spread(0, this._segments, values);
    this._resized();
  }

  private _grow(segment: number, offset: number, value: T): void {
    const values = this._gather(0, this._segments);
    values.splice(this._rankOf(segment) + offset, 0, value);
    this._resize(this._capacity * 2, values);
  }

  private _upper(level: number): number {
    return this._height === 0
      ? ROOT_UPPER
      : LEAF_UPPER - ((LEAF_UPPER - ROOT_UPPER) * level) / this._height;
  }

  private _lower(level: number): number {
    return this._height === 0
      ? ROOT_LOWER
      : LEAF_LOWER + ((ROOT_LOWER - LEAF_LOWER) * level) / this._height;
  }

  private _parentWindow(lo: number, hi: number, count: number): [number, number, number] {
    const width = hi - lo;
    const parentLo = lo - (lo % (2 * width));
    const siblingLo = parentLo === lo ? hi : parentLo;
    let total = count;
    for (let index = siblingLo; index < siblingLo + width; index++) {
      total += this._counts[index] as number;
    }
    return [parentLo, parentLo + 2 * width, total];
  }

  private _gather(lo: number, hi: number): T[] {
    const values: T[] = [];
    for (let segment = lo; segment < hi; segment++) {
      const base = segment * this._segmentSize;
      const count = this._counts[segment] as number;
      for (let offset = 0; offset < count; offset++) {
        values.push(this._read(base + offset));
      }
    }
    return values;
  }

  /** Spreads sorted `values` evenly over segments `[lo, hi)`, each packed left. */
  private _spread(lo: number, hi: number, values: readonly T[]): void {
    const width = hi - lo;
    const total = values.length;
    let cursor = 0;
    for (let index = 0; index < width; index++) {
      const segment = lo + index;
      const take = Math.floor(((index + 1) * total) / width) - Math.floor((index * total) / width);
      const base = segment * this._segmentSize;
      for (let offset = 0; offset < take; offset++) {
        this._write(base + offset, values[cursor++] as T);
      }
      const old = this._counts[segment] as number;
      for (let offset = take; offset < old; offset++) {
        this._clearSlot(base + offset);
      }
      this._setCount(segment, take);
    }
  }

  private _clearSlot(slot: number): void {
    if (!this._numeric) {
      this._touchSlot(slot);
      (this._data as Array<T | undefined>)[slot] = undefined;
    }
  }

  private _setCount(segment: number, count: number): void {
    const delta = count - (this._counts[segment] as number);
    if (delta === 0) {
      return;
    }
    this._counts[segment] = count;
    for (let index = segment + 1; index <= this._segments; index += index & -index) {
      this._fenwick[index] = (this._fenwick[index] as number) + delta;
    }
  }

  private _fenwickPrefix(segment: number): number {
    let total = 0;
    for (let index = segment; index > 0; index -= index & -index) {
      total += this._fenwick[index] as number;
    }
    return total;
  }

  private _allocate(capacity: number): void {
    this._capacity = capacity;
    this._segmentSize = segmentSizeFor(capacity);
    this._segments = capacity / this._segmentSize;
    this._height = Math.round(Math.log2(this._segments));
    this._data = this._numeric ? new Float64Array(capacity) : new Array(capacity);
    this._counts = new Int32Array(this._segments);
    this._fenwick = new Int32Array(this._segments + 1);
    this._size = 0;
  }

  private _toObjectStorage(): void {
    const data: Array<T | undefined> = new Array(this._capacity);
    for (let segment = 0; segment < this._segments; segment++) {
      const base = segment * this._segmentSize;
      const count = this._counts[segment] as number;
      for (let offset = 0; offset < count; offset++) {
        data[base + offset] = this._data[base + offset] as T;
      }
    }
    this._data = data;
    this._numeric = false;
  }
}
