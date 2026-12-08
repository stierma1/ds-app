import {
  assertDefined,
  assertInteger,
  ContainerBase,
  parseSerialized,
  readArray,
  readValue,
  serializeRecord,
} from "../core/index.ts";
import type { SparseTableOptions } from "./types.ts";

function isIterable<T>(value: unknown): value is Iterable<T> {
  return (
    value !== null &&
    typeof value === "object" &&
    typeof (value as { [Symbol.iterator]?: unknown })[Symbol.iterator] ===
      "function"
  );
}

function numericMin<T>(a: T, b: T): T {
  return ((a as unknown as number) <= (b as unknown as number)
    ? a
    : b) as T;
}

/** O(1): levels a sparse table over `length` values stores (window widths 1, 2, 4, ... <= length). */
export function levelCount(length: number): number {
  return length === 0 ? 1 : 32 - Math.clz32(length);
}

/**
 * Sparse table over an idempotent aggregate. Every power-of-two window aggregate is stored, so a
 * range query combines two overlapping windows in `O(1)` after `O(n log n)` construction. The default
 * aggregate is numeric minimum with identity `Infinity`.
 */
export class SparseTable<T>
  extends ContainerBase<T>
{
  private readonly _combine: (a: T, b: T) => T;
  private readonly _identity: T;
  private readonly _equals: (a: T, b: T) => boolean;
  private _values: T[] = [];
  private _levels: T[][] = [];
  private readonly _numeric: boolean;

  /** O(1); an iterable first argument is treated as the initial values. */
  constructor(options?: SparseTableOptions<T> | Iterable<T>);
  constructor(values: Iterable<T>, options: SparseTableOptions<T>);
  constructor(combine: (a: T, b: T) => T, options?: SparseTableOptions<T>);
  constructor(
    options: SparseTableOptions<T> | Iterable<T> | ((a: T, b: T) => T) = {},
    maybeOptions: SparseTableOptions<T> = {},
  ) {
    super();
    if (typeof options === "function") {
      const resolved: SparseTableOptions<T> = {
        ...maybeOptions,
        combine: options,
      };
      this._combine = resolved.combine as (a: T, b: T) => T;
      this._identity = resolved.identity !== undefined
        ? resolved.identity
        : (Number.POSITIVE_INFINITY as unknown as T);
      this._equals = resolved.equals ?? Object.is;
      this._numeric = false;
      return;
    }
    const iterable =
      isIterable<T>(options) && !("combine" in (options as object));
    const resolved = iterable ? maybeOptions : (options as SparseTableOptions<T>);
    this._combine = resolved.combine ?? numericMin;
    this._identity = resolved.identity !== undefined
      ? resolved.identity
      : (Number.POSITIVE_INFINITY as unknown as T);
    this._equals = resolved.equals ?? Object.is;
    this._numeric = resolved.combine === undefined;
    if (iterable) {
      this.build(options as Iterable<T>);
    }
  }

  /**
   * O(n log n): builds every power-of-two window aggregate. The default numeric minimum accepts only
   * numbers other than `NaN` (TypeError). A failed build leaves the previous contents untouched.
   */
  build(values: Iterable<T>): void {
    const collected: T[] = [];
    for (const value of values) {
      assertDefined(value, "value");
      if (
        this._numeric &&
        (typeof value !== "number" || Number.isNaN(value))
      ) {
        throw new TypeError("numeric SparseTable values must be numbers, not NaN");
      }
      collected.push(value);
    }
    // Build into locals so a throwing `combine` leaves the previous table untouched.
    const levels: T[][] = [collected.slice()];
    let width = 1;
    while (width * 2 <= collected.length) {
      const previous = levels[levels.length - 1] as T[];
      const next = new Array<T>(previous.length - width);
      for (let index = 0; index < next.length; index++) {
        next[index] = this._combine(
          previous[index] as T,
          previous[index + width] as T,
        );
      }
      levels.push(next);
      width *= 2;
    }
    this._values = collected;
    this._size = collected.length;
    this._levels = levels;
    this.touch();
  }

  /** O(1): idempotent aggregate over the half-open range `[lo, hi)`; empty returns the identity. */
  query(lo: number, hi: number): T {
    assertInteger(lo, "lo");
    assertInteger(hi, "hi");
    if (lo < 0 || hi > this._values.length || lo > hi) {
      throw new RangeError("range must satisfy 0 <= lo <= hi <= size");
    }
    const length = hi - lo;
    if (length === 0) {
      return this._identity;
    }
    // `Math.clz32` yields floor(log2(length)) in O(1); `length >= 1` here.
    const level = 31 - Math.clz32(length);
    const span = 1 << level;
    const table = this._levels[level] as T[];
    return this._combine(
      table[lo] as T,
      table[hi - span] as T,
    );
  }

  /** O(1): discards every value. */
  override clear(): void {
    this._values = [];
    this._levels = [];
    this._size = 0;
    this.touch();
  }

  /** O(n): a copy of the base values. */
  override toArray(): T[] {
    return this._values.slice();
  }

  /** O(n) to snapshot, O(1) per step; mutating the table invalidates the iterator. */
  override [Symbol.iterator](): IterableIterator<T> {
    return this.snapshotIterator(this.toArray());
  }

  /** O(n log n): checks the size counter and every stored window aggregate. */
  override validate(): true | string {
    if (this._size !== this._values.length) {
      return "size does not match the number of values";
    }
    if (this._levels.length === 0) {
      return this._values.length === 0 ? true : "sparse table has no base level";
    }
    if (this._levels.length !== levelCount(this._values.length)) {
      return "sparse table has the wrong number of levels";
    }
    const base = this._levels[0] as T[];
    if (base.length !== this._values.length) {
      return "base level length does not match the values";
    }
    for (let index = 0; index < base.length; index++) {
      if (!this._equals(base[index] as T, this._values[index] as T)) {
        return "base level does not match the values";
      }
    }
    let width = 1;
    for (let level = 1; level < this._levels.length; level++) {
      const previous = this._levels[level - 1] as T[];
      const current = this._levels[level] as T[];
      if (current.length !== previous.length - width) {
        return "a sparse table level has the wrong length";
      }
      for (let index = 0; index < current.length; index++) {
        const expected = this._combine(
          previous[index] as T,
          previous[index + width] as T,
        );
        if (!this._equals(current[index] as T, expected)) {
          return "a sparse table window aggregate is stale";
        }
      }
      width *= 2;
    }
    return true;
  }

  /** O(n): serializes the base values. */
  serialize(): string {
    return serializeRecord("SparseTable", { values: this._values.slice() });
  }

  /** O(n log n): validates a serialized sparse table; functions come from `options`. */
  static deserialize<T>(
    json: unknown,
    options: SparseTableOptions<T> = {},
  ): SparseTable<T> {
    const record = parseSerialized(json, "SparseTable");
    const raw = readArray(record, "values");
    const values: T[] = [];
    for (let index = 0; index < raw.length; index++) {
      values.push(readValue<T>(raw[index], `values[${index}]`));
    }
    const table = new SparseTable<T>(options);
    table.build(values);
    return table;
  }
}
