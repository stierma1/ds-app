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
import type {
  PackedMemoryArray as PackedMemoryArrayContract,
  PackedMemoryArrayOptions,
} from "./types.ts";

const MIN_CAPACITY = 4;

function nextPowerOfTwo(value: number): number {
  let capacity = MIN_CAPACITY;
  while (capacity < value) {
    capacity *= 2;
  }
  return capacity;
}

/**
 * Packed-memory array: elements stay sorted in a gapped array, and a hierarchy
 * of density windows decides where to spread elements when an insertion has no
 * adjacent gap. The density of the whole window is kept in `[1/4, 3/4]`, so the
 * array grows and shrinks by a factor of two and an insertion or deletion
 * costs amortized `O(log n)` element moves (`O(log n / B)` transfers in the
 * ideal-cache model). `undefined` is reserved as the gap sentinel.
 */
export class PackedMemoryArray<T>
  extends ContainerBase<T>
  implements PackedMemoryArrayContract<T> {
  readonly compare: Comparator<T>;
  private _data: Array<T | undefined>;
  private _positions: number[] = [];
  private _capacity: number;

  constructor(compare?: Comparator<T>, options: PackedMemoryArrayOptions = {}) {
    super();
    this.compare = resolveComparator(compare);
    const requested = options.capacity ?? MIN_CAPACITY;
    assertInteger(requested, "capacity");
    if (requested < 1) {
      throw new RangeError("capacity must be at least 1");
    }
    this._capacity = nextPowerOfTwo(requested);
    this._data = new Array(this._capacity);
  }

  /** O(n): builds by inserting every value in turn. */
  static from<T>(
    values: Iterable<T>,
    compare?: Comparator<T>,
    options: PackedMemoryArrayOptions = {},
  ): PackedMemoryArray<T> {
    const array = new PackedMemoryArray<T>(compare, options);
    array.build(values);
    return array;
  }

  /** O(n): usable capacity, always a power of two of at least four. */
  get capacity(): number {
    return this._capacity;
  }

  /** O(log n) comparisons: inserts `value` in sorted position. */
  insert(value: T): void {
    assertDefined(value, "value");
    if (this._size === 0) {
      const physical = this._capacity >> 1;
      this._data[physical] = value;
      this._positions.push(physical);
      this._size = 1;
      this._maintainDensity();
      this.touch();
      return;
    }
    const rank = this._lowerBound(value);
    const previous =
      rank > 0 ? (this._positions[rank - 1] as number) : -1;
    const next =
      rank < this._size
        ? (this._positions[rank] as number)
        : this._capacity;
    if (next - previous > 1) {
      const physical = previous + 1;
      this._data[physical] = value;
      this._positions.splice(rank, 0, physical);
      this._size++;
    } else {
      this._insertWithRebalance(rank, value);
    }
    this._maintainDensity();
    this.touch();
  }

  /** O(log n) comparisons: removes one occurrence of `value`. */
  delete(value: T): boolean {
    assertDefined(value, "value");
    const rank = this._lowerBound(value);
    if (
      rank >= this._size ||
      this.compare(this._data[this._positions[rank] as number] as T, value) !== 0
    ) {
      return false;
    }
    this.deleteAt(rank);
    return true;
  }

  /** O(log n + n/B): removes the element at logical `index`. */
  deleteAt(index: number): boolean {
    assertInteger(index, "index");
    if (index < 0 || index >= this._size) {
      return false;
    }
    const physical = this._positions[index] as number;
    this._data[physical] = undefined;
    this._positions.splice(index, 1);
    this._size--;
    this._maintainDensity();
    this.touch();
    return true;
  }

  /** O(1): the element at logical `index`, or `undefined` when out of range. */
  at(index: number): T | undefined {
    assertInteger(index, "index");
    if (index < 0 || index >= this._size) {
      return undefined;
    }
    return this._data[this._positions[index] as number];
  }

  /**
   * O(1): replaces the element at logical `index`. The caller must keep the
   * surrounding order; a different sort position is reported by `validate()`.
   */
  setAt(index: number, value: T): boolean {
    assertDefined(value, "value");
    assertInteger(index, "index");
    if (index < 0 || index >= this._size) {
      return false;
    }
    this._data[this._positions[index] as number] = value;
    this.touch();
    return true;
  }

  /** O(log n): rank of the first element `>= value`. */
  lowerBound(value: T): number {
    assertDefined(value, "value");
    return this._lowerBound(value);
  }

  /** O(log n): rank of the first element equal to `value`, or `-1`. */
  indexOf(value: T): number {
    assertDefined(value, "value");
    const rank = this._lowerBound(value);
    if (
      rank < this._size &&
      this.compare(this._data[this._positions[rank] as number] as T, value) === 0
    ) {
      return rank;
    }
    return -1;
  }

  /**
   * O(log n + k): values in the inclusive interval `[lo, hi]`, ascending; either
   * endpoint may be omitted.
   */
  scan(lo?: T, hi?: T): IterableIterator<T> {
    const values: T[] = [];
    for (let rank = 0; rank < this._size; rank++) {
      const value = this._data[this._positions[rank] as number] as T;
      if (lo !== undefined && this.compare(value, lo) < 0) {
        continue;
      }
      if (hi !== undefined && this.compare(value, hi) > 0) {
        break;
      }
      values.push(value);
    }
    return this.snapshotIterator(values);
  }

  /** O(n): build by inserting each value; keeps density invariants. */
  build(values: Iterable<T>): void {
    this.clear();
    for (const value of values) {
      this.insert(value);
    }
  }

  /** O(n): elements in ascending order. */
  override toArray(): T[] {
    const values: T[] = new Array(this._size);
    for (let rank = 0; rank < this._size; rank++) {
      values[rank] = this._data[this._positions[rank] as number] as T;
    }
    return values;
  }

  /** O(n): snapshot iterator; a later mutation throws on the next step. */
  override [Symbol.iterator](): IterableIterator<T> {
    return this.snapshotIterator(this.toArray());
  }

  /** O(1): drops every element and resets the capacity. */
  override clear(): void {
    this._data = new Array(MIN_CAPACITY);
    this._positions = [];
    this._capacity = MIN_CAPACITY;
    this._size = 0;
    this.touch();
  }

  /**
   * O(n): checks capacity, gap bookkeeping, sorted order, and the density
   * thresholds that the rebalancing guarantees.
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
    if (this._positions.length !== this._size) {
      return "position index length does not match the size";
    }
    let occupied = 0;
    for (let slot = 0; slot < this._capacity; slot++) {
      if (this._data[slot] !== undefined) {
        occupied++;
      }
    }
    if (occupied !== this._size) {
      return "occupied slot count does not match the size";
    }
    let previous = -1;
    for (let rank = 0; rank < this._positions.length; rank++) {
      const physical = this._positions[rank] as number;
      if (!Number.isInteger(physical) || physical < 0 || physical >= this._capacity) {
        return `position ${rank} is out of range`;
      }
      if (physical <= previous) {
        return "positions are not strictly increasing";
      }
      previous = physical;
      if (this._data[physical] === undefined) {
        return `position ${rank} points at a gap`;
      }
      if (rank > 0) {
        const before = this._data[
          this._positions[rank - 1] as number
        ] as T;
        const after = this._data[physical] as T;
        if (this.compare(before, after) > 0) {
          return "layout is not ordered";
        }
      }
    }
    if (this._size > 0) {
      if (this._size * 4 < this._capacity) {
        return `density is below the lower threshold (${this._size}/${this._capacity})`;
      }
      if (this._size * 4 > this._capacity * 3) {
        return `density is above the upper threshold (${this._size}/${this._capacity})`;
      }
    }
    return true;
  }

  /** O(n): stable JSON payload with the sorted values. */
  override serialize(): string {
    return serializeRecord("PackedMemoryArray", { values: this.toArray() });
  }

  /** O(n log n): rebuilds the packed array from a serialized payload. */
  static deserialize<T>(
    json: unknown,
    compare?: Comparator<T>,
  ): PackedMemoryArray<T> {
    const record = parseSerialized(json, "PackedMemoryArray");
    const raw = readArray(record, "values");
    const values: T[] = new Array(raw.length);
    for (let index = 0; index < raw.length; index++) {
      values[index] = readValue<T>(raw[index], `values[${index}]`);
    }
    const array = new PackedMemoryArray<T>(compare);
    array.build(values);
    if (array.validate() !== true) {
      throw new TypeError(`Invalid PackedMemoryArray payload: ${array.validate()}`);
    }
    return array;
  }

  private _lowerBound(value: T): number {
    let low = 0;
    let high = this._size;
    while (low < high) {
      const middle = (low + high) >> 1;
      const entry = this._data[this._positions[middle] as number] as T;
      if (this.compare(entry, value) < 0) {
        low = middle + 1;
      } else {
        high = middle;
      }
    }
    return low;
  }

  private _lowerBoundPosition(physical: number): number {
    let low = 0;
    let high = this._positions.length;
    while (low < high) {
      const middle = (low + high) >> 1;
      if ((this._positions[middle] as number) < physical) {
        low = middle + 1;
      } else {
        high = middle;
      }
    }
    return low;
  }

  private _insertWithRebalance(rank: number, value: T): void {
    let windowSize = MIN_CAPACITY;
    while (true) {
      if (windowSize > this._capacity) {
        windowSize = this._capacity;
      }
      const previous =
        rank > 0 ? (this._positions[rank - 1] as number) : -1;
      const next =
        rank < this._size
          ? (this._positions[rank] as number)
          : this._capacity;
      const low =
        previous < 0
          ? 0
          : Math.max(0, Math.min(previous, this._capacity - windowSize));
      const high = low + windowSize;
      const startRank = this._lowerBoundPosition(low);
      const endRank = this._lowerBoundPosition(high);
      const count = endRank - startRank;
      const coversBoundary = high >= next && low <= Math.max(previous, 0);
      if (coversBoundary && count + 1 <= windowSize) {
        const values: T[] = new Array(count);
        for (let index = 0; index < count; index++) {
          values[index] = this._data[
            this._positions[startRank + index] as number
          ] as T;
        }
        values.splice(rank - startRank, 0, value);
        for (let index = 0; index < count; index++) {
          this._data[this._positions[startRank + index] as number] = undefined;
        }
        const total = values.length;
        const placements: number[] = new Array(total);
        for (let index = 0; index < total; index++) {
          const slot = Math.min(
            high - 1,
            low + Math.floor(((index + 0.5) * windowSize) / total),
          );
          this._data[slot] = values[index];
          placements[index] = slot;
        }
        this._positions.splice(startRank, count, ...placements);
        this._size++;
        return;
      }
      if (windowSize >= this._capacity) {
        this._rebuild(this._capacity * 2);
        windowSize = MIN_CAPACITY;
        continue;
      }
      windowSize *= 2;
    }
  }

  private _maintainDensity(): void {
    if (this._size === 0) {
      if (this._capacity !== MIN_CAPACITY) {
        this._rebuild(MIN_CAPACITY);
      }
      return;
    }
    while (this._size * 4 > this._capacity * 3) {
      this._rebuild(this._capacity * 2);
    }
    while (
      this._capacity > MIN_CAPACITY &&
      this._size * 4 < this._capacity
    ) {
      this._rebuild(this._capacity >> 1);
    }
  }

  private _rebuild(capacity: number): void {
    const values = this.toArray();
    this._capacity = capacity;
    this._data = new Array(capacity);
    this._positions = [];
    this._size = 0;
    const count = values.length;
    if (count === 0) {
      return;
    }
    for (let index = 0; index < count; index++) {
      const slot = Math.min(
        capacity - 1,
        Math.floor(((index + 0.5) * capacity) / count),
      );
      this._data[slot] = values[index];
      this._positions.push(slot);
    }
    this._size = count;
  }
}
