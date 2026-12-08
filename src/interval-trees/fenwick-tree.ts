import {
  assertDefined,
  assertInRange,
  assertInteger,
  ContainerBase,
  parseSerialized,
  readArray,
  readValue,
  serializeRecord,
} from "../core/index.ts";
import { NumericErrorBudget } from "./numeric.ts";
import type {
  FenwickTree as FenwickTreeContract,
  FenwickTreeOptions,
} from "./types.ts";

function isIterable<T>(value: unknown): value is Iterable<T> {
  return (
    value !== null &&
    typeof value === "object" &&
    typeof (value as { [Symbol.iterator]?: unknown })[Symbol.iterator] ===
      "function"
  );
}

function numericAdd<T>(a: T, b: T): T {
  return ((a as unknown as number) + (b as unknown as number)) as unknown as T;
}

function numericSubtract<T>(a: T, b: T): T {
  return ((a as unknown as number) - (b as unknown as number)) as unknown as T;
}

/**
 * Fenwick tree (binary indexed tree) over an invertible additive aggregate. Each prefix is a sum of
 * `O(log n)` stored partial aggregates; `query(lo, hi)` subtracts two prefixes, and `lowerBound`
 * walks the implicit tree top-down in `O(log n)`.
 *
 * The defaults are numeric addition and subtraction. `lowerBound` is numeric only and requires every
 * value to be non-negative.
 */
export class FenwickTree<T>
  extends ContainerBase<T>
  implements FenwickTreeContract<T>
{
  private readonly _add: (a: T, b: T) => T;
  private readonly _subtract: (a: T, b: T) => T;
  private readonly _identity: T;
  /** True for the default numeric group, whose elements must be finite numbers. */
  private readonly _numeric: boolean;
  private _values: T[] = [];
  private _tree: T[] = [];
  /** Number of stored values that are not finite non-negative numbers; drives `lowerBound`. */
  private _invalidValues = 0;
  /** Rounding budget for `validate`; exact while every value and delta is a safe integer. */
  private readonly _budget = new NumericErrorBudget();

  /** O(1); an iterable first argument is treated as the initial values. */
  constructor(options?: FenwickTreeOptions<T> | Iterable<T>);
  constructor(
    values: Iterable<T>,
    options: FenwickTreeOptions<T>,
  );
  constructor(
    options: FenwickTreeOptions<T> | Iterable<T> = {},
    maybeOptions: FenwickTreeOptions<T> = {},
  ) {
    super();
    const iterable =
      isIterable<T>(options) && !("add" in (options as object));
    const resolved = iterable ? maybeOptions : (options as FenwickTreeOptions<T>);
    this._add = resolved.add ?? numericAdd;
    this._subtract = resolved.subtract ?? numericSubtract;
    this._identity = resolved.identity !== undefined
      ? resolved.identity
      : (0 as unknown as T);
    this._numeric = resolved.add === undefined && resolved.subtract === undefined;
    if (iterable) {
      this.build(options as Iterable<T>);
    }
  }

  /**
   * O(n): builds the tree from `values`. The default numeric group accepts only finite numbers
   * (TypeError otherwise): `NaN` and infinities have no inverse, so a range answer computed as a
   * prefix difference would be `NaN`. A failed build leaves the previous contents untouched.
   */
  build(values: Iterable<T>): void {
    const collected: T[] = [];
    for (const value of values) {
      assertDefined(value, "value");
      this.assertElement(value, "value");
      collected.push(value);
    }
    const tree = new Array<T>(collected.length + 1);
    tree[0] = this._identity;
    for (let index = 1; index <= collected.length; index++) {
      tree[index] = collected[index - 1] as T;
    }
    for (let index = 1; index <= collected.length; index++) {
      const parent = index + (index & -index);
      if (parent <= collected.length) {
        tree[parent] = this._add(tree[parent] as T, tree[index] as T);
      }
    }
    this._values = collected;
    this._tree = tree;
    this._size = collected.length;
    this._budget.reset();
    for (const value of collected) {
      this._budget.record(value);
    }
    this._invalidValues = collected.filter(
      (value) =>
        typeof value !== "number" || !Number.isFinite(value) || value < 0,
    ).length;
    this.touch();
  }

  /** O(1): the default numeric group admits only finite numbers. */
  private assertElement(value: T, name: string): void {
    if (
      this._numeric &&
      (typeof value !== "number" || !Number.isFinite(value))
    ) {
      throw new TypeError(`${name} must be a finite number`);
    }
  }

  /**
   * O(log n): adds `delta` to the element at `index`. With the default numeric group, `delta` must be
   * a finite number (TypeError) and the new element must stay finite (RangeError, nothing changes).
   */
  update(index: number, delta: T): void {
    assertDefined(delta, "delta");
    this.assertElement(delta, "delta");
    assertInteger(index);
    assertInRange(index, 0, this._values.length - 1);
    const previous = this._values[index];
    const next = this._add(previous as T, delta);
    if (this._numeric && !Number.isFinite(next as unknown as number)) {
      throw new RangeError("update would make the element overflow to a non-finite value");
    }
    this._values[index] = next;
    this._budget.record(delta);
    this._budget.countOperation();
    const current = this._values[index];
    const wasValid =
      typeof previous === "number" &&
      Number.isFinite(previous) &&
      previous >= 0;
    const isValid =
      typeof current === "number" &&
      Number.isFinite(current) &&
      current >= 0;
    if (wasValid && !isValid) {
      this._invalidValues++;
    } else if (!wasValid && isValid) {
      this._invalidValues--;
    }
    for (
      let position = index + 1;
      position <= this._values.length;
      position += position & -position
    ) {
      this._tree[position] = this._add(
        this._tree[position] as T,
        delta,
      );
    }
    this.touch();
  }

  /** O(log n): folds `[0, end)`. */
  prefix(end: number): T {
    assertInteger(end, "end");
    assertInRange(end, 0, this._values.length);
    let total = this._identity;
    for (let position = end; position > 0; position -= position & -position) {
      total = this._add(total, this._tree[position] as T);
    }
    return total;
  }

  /** O(log n): folds `[lo, hi)` as `prefix(hi) - prefix(lo)`. */
  query(lo: number, hi: number): T {
    assertInteger(lo, "lo");
    assertInteger(hi, "hi");
    if (lo < 0 || hi > this._values.length || lo > hi) {
      throw new RangeError("range must satisfy 0 <= lo <= hi <= size");
    }
    return this._subtract(this.prefix(hi), this.prefix(lo));
  }

  /**
   * O(log n): the smallest zero-based index whose prefix reaches `target`, or `size` when no prefix
   * reaches it. Requires numeric non-negative values; `target <= 0` returns 0.
   */
  lowerBound(target: T): number {
    if (typeof target !== "number" || !Number.isFinite(target)) {
      throw new TypeError("lowerBound requires a finite numeric target");
    }
    if (this._invalidValues > 0) {
      throw new TypeError(
        "lowerBound requires non-negative numeric values",
      );
    }
    let index = 0;
    let total = 0;
    let step = 1;
    while (step <= this._values.length) {
      step <<= 1;
    }
    step >>= 1;
    for (; step > 0; step >>= 1) {
      const next = index + step;
      if (
        next <= this._values.length &&
        total + (this._tree[next] as unknown as number) < target
      ) {
        index = next;
        total += this._tree[next] as unknown as number;
      }
    }
    return index;
  }

  /** O(1): discards every value. */
  override clear(): void {
    this._values = [];
    this._tree = [];
    this._size = 0;
    this._invalidValues = 0;
    this._budget.reset();
    this.touch();
  }

  /** O(n): a copy of the current element values. */
  override toArray(): T[] {
    return this._values.slice();
  }

  /** O(n) to snapshot, O(1) per step; mutating the tree invalidates the iterator. */
  override [Symbol.iterator](): IterableIterator<T> {
    return this.snapshotIterator(this.toArray());
  }

  /** O(n): checks the element values, the size counter, and every stored partial aggregate. */
  override validate(): true | string {
    if (this._size !== this._values.length) {
      return "size does not match the number of values";
    }
    if (this._values.length === 0) {
      return this._tree.length === 0 ||
        (this._tree.length === 1 && Object.is(this._tree[0], this._identity))
        ? true
        : "empty tree has unexpected partial aggregates";
    }
    if (this._tree.length !== this._values.length + 1) {
      return "tree array has the wrong size";
    }
    const depth = Math.ceil(Math.log2(this._values.length + 1)) + 1;
    const expected = new Array<T>(this._values.length + 1);
    expected[0] = this._identity;
    for (let index = 1; index <= this._values.length; index++) {
      expected[index] = this._values[index - 1] as T;
    }
    for (let index = 1; index <= this._values.length; index++) {
      const parent = index + (index & -index);
      if (parent <= this._values.length) {
        expected[parent] = this._add(
          expected[parent] as T,
          expected[index] as T,
        );
      }
    }
    for (let index = 0; index < this._tree.length; index++) {
      if (!this._budget.equal(expected[index], this._tree[index], depth)) {
        return "a stored partial aggregate is stale";
      }
    }
    return true;
  }

  /** O(n): serializes the current element values. */
  serialize(): string {
    return serializeRecord("FenwickTree", { values: this._values.slice() });
  }

  /** O(n): validates a serialized Fenwick tree and rebuilds it; functions come from `options`. */
  static deserialize<T>(
    json: unknown,
    options: FenwickTreeOptions<T> = {},
  ): FenwickTree<T> {
    const record = parseSerialized(json, "FenwickTree");
    const raw = readArray(record, "values");
    const values: T[] = [];
    for (let index = 0; index < raw.length; index++) {
      values.push(readValue<T>(raw[index], `values[${index}]`));
    }
    const tree = new FenwickTree<T>(options);
    tree.build(values);
    return tree;
  }
}

/** Descriptive alias for the Fenwick tree. */
export { FenwickTree as BinaryIndexedTree };
