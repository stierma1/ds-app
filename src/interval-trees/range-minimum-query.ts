import {
  assertDefined,
  assertInteger,
  parseSerialized,
  readArray,
  readValue,
  resolveComparator,
  serializeRecord,
} from "../core/index.ts";
import type { Comparator } from "../core/index.ts";
import { levelCount } from "./sparse-table.ts";
import type { RangeMinimumQueryOptions } from "./types.ts";

function isIterable<T>(value: unknown): value is Iterable<T> {
  return (
    value !== null &&
    typeof value === "object" &&
    typeof (value as { [Symbol.iterator]?: unknown })[Symbol.iterator] ===
      "function"
  );
}

/**
 * Range-minimum query over a fixed array. A sparse table stores the index of the leftmost minimum of
 * every power-of-two window, so `query(lo, hi)` returns the zero-based index of the leftmost minimum
 * in the half-open range `[lo, hi)` in `O(1)` after `O(n log n)` construction.
 */
export class RangeMinimumQuery<T> {
  private readonly _compare: Comparator<T>;
  private readonly _numeric: boolean;
  private _values: T[] = [];
  private _levels: number[][] = [];

  constructor(options?: RangeMinimumQueryOptions<T>);
  constructor(values: Iterable<T>, options?: RangeMinimumQueryOptions<T>);
  constructor(compare: Comparator<T>);
  constructor(
    valuesOrOptions:
      | Iterable<T>
      | RangeMinimumQueryOptions<T>
      | Comparator<T> = {},
    options: RangeMinimumQueryOptions<T> = {},
  ) {
    if (typeof valuesOrOptions === "function") {
      this._compare = resolveComparator(valuesOrOptions);
      this._numeric = false;
      return;
    }
    if (
      isIterable<T>(valuesOrOptions) &&
      !("compare" in (valuesOrOptions as object))
    ) {
      this._compare = resolveComparator(options.compare);
      this._numeric = options.compare === undefined;
      this.build(valuesOrOptions);
      return;
    }
    const resolved = valuesOrOptions as RangeMinimumQueryOptions<T>;
    this._compare = resolveComparator(resolved.compare);
    this._numeric = resolved.compare === undefined;
  }

  /** O(1): number of indexed values. */
  get length(): number {
    return this._values.length;
  }

  /**
   * O(n log n): builds the index of the leftmost minimum of every power-of-two window. A failed build
   * (for example a comparator TypeError) leaves the previous contents untouched.
   */
  build(values: Iterable<T>): void {
    const collected: T[] = [];
    for (const value of values) {
      assertDefined(value, "value");
      if (this._numeric && typeof value === "number" && Number.isNaN(value)) {
        throw new TypeError("numeric RMQ values must not be NaN");
      }
      collected.push(value);
    }
    // Build into locals so a throwing comparator leaves the previous index untouched.
    const levels: number[][] = [collected.map((_value, index) => index)];
    let width = 1;
    while (width * 2 <= collected.length) {
      const previous = levels[levels.length - 1] as number[];
      const next = new Array<number>(previous.length - width);
      for (let index = 0; index < next.length; index++) {
        next[index] = this.choose(
          collected,
          previous[index] as number,
          previous[index + width] as number,
        );
      }
      levels.push(next);
      width *= 2;
    }
    this._values = collected;
    this._levels = levels;
  }

  /**
   * O(1): zero-based index of the leftmost minimum in `[lo, hi)`. Throws RangeError for an empty
   * range.
   */
  query(lo: number, hi: number): number {
    assertInteger(lo, "lo");
    assertInteger(hi, "hi");
    if (lo < 0 || hi > this._values.length || lo > hi) {
      throw new RangeError("range must satisfy 0 <= lo <= hi <= length");
    }
    if (lo === hi) {
      throw new RangeError("range must be non-empty");
    }
    // `Math.clz32` yields floor(log2(length)) in O(1); `length >= 1` here.
    const length = hi - lo;
    const level = 31 - Math.clz32(length);
    const span = 1 << level;
    const table = this._levels[level] as number[];
    return this.choose(this._values, table[lo] as number, table[hi - span] as number);
  }

  /** O(1): the leftmost minimum value in `[lo, hi)`. */
  minimum(lo: number, hi: number): T {
    return this._values[this.query(lo, hi)] as T;
  }

  /** O(n): a copy of the indexed values. */
  toArray(): T[] {
    return this._values.slice();
  }

  /** O(n log n): checks every level and every stored window minimum. */
  validate(): true | string {
    if (this._levels.length === 0) {
      return this._values.length === 0 ? true : "RMQ has no base level";
    }
    if (this._levels.length !== levelCount(this._values.length)) {
      return "RMQ has the wrong number of levels";
    }
    const base = this._levels[0] as number[];
    if (base.length !== this._values.length) {
      return "RMQ base level length does not match the values";
    }
    for (let index = 0; index < base.length; index++) {
      if (base[index] !== index) {
        return "RMQ base level is not the identity index sequence";
      }
    }
    let width = 1;
    for (let level = 1; level < this._levels.length; level++) {
      const previous = this._levels[level - 1] as number[];
      const current = this._levels[level] as number[];
      if (current.length !== previous.length - width) {
        return "an RMQ level has the wrong length";
      }
      for (let index = 0; index < current.length; index++) {
        const expected = this.choose(
          this._values,
          previous[index] as number,
          previous[index + width] as number,
        );
        if (current[index] !== expected) {
          return "an RMQ window minimum is stale";
        }
      }
      width *= 2;
    }
    return true;
  }

  /** O(n): serializes the indexed values. */
  serialize(): string {
    return serializeRecord("RangeMinimumQuery", {
      values: this._values.slice(),
    });
  }

  /** O(n log n): validates a serialized RMQ; the comparator comes from `options`. */
  static deserialize<T>(
    json: unknown,
    options: RangeMinimumQueryOptions<T> = {},
  ): RangeMinimumQuery<T> {
    const record = parseSerialized(json, "RangeMinimumQuery");
    const raw = readArray(record, "values");
    const values: T[] = [];
    for (let index = 0; index < raw.length; index++) {
      values.push(readValue<T>(raw[index], `values[${index}]`));
    }
    const query = new RangeMinimumQuery<T>(options);
    query.build(values);
    return query;
  }

  private choose(values: readonly T[], left: number, right: number): number {
    const order = this._compare(values[left] as T, values[right] as T);
    return order <= 0 ? left : right;
  }
}

/** Short alias for `RangeMinimumQuery`. */
export { RangeMinimumQuery as RMQ };
