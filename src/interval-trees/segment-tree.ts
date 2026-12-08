import {
  assertDefined,
  assertInRange,
  assertInteger,
  ContainerBase,
  parseSerialized,
  readArray,
  readValue,
  serializeRecord,
  UnsupportedError,
} from "../core/index.ts";
import { NumericErrorBudget } from "./numeric.ts";
import type { SegmentTree as SegmentTreeContract, SegmentTreeOptions } from "./types.ts";

function isIterable<T>(value: unknown): value is Iterable<T> {
  return (
    value !== null &&
    typeof value === "object" &&
    typeof (value as { [Symbol.iterator]?: unknown })[Symbol.iterator] ===
      "function"
  );
}

function numericCombine<T>(a: T, b: T): T {
  return ((a as unknown as number) + (b as unknown as number)) as unknown as T;
}

function numericApply<T>(aggregate: T, update: T, length: number): T {
  return ((aggregate as unknown as number) +
    (update as unknown as number) * length) as unknown as T;
}

/**
 * Aggregate segment tree over an array with point updates, half-open range queries, and lazy range
 * updates.
 *
 * Construction takes a `combine` function (default numeric addition) and, for range updates, an
 * `apply` callback that folds one pending update into a node aggregate of a given length plus a
 * `compose` callback that merges two pending updates. The defaults implement numeric addition:
 * `apply(a, d, len) = a + d * len` and `compose(a, b) = a + b`.
 */
export class SegmentTree<T>
  extends ContainerBase<T>
  implements SegmentTreeContract<T>
{
  private _combine: (a: T, b: T) => T = numericCombine;
  private _identity: T = 0 as unknown as T;
  private _apply: ((aggregate: T, update: T, length: number) => T) | undefined =
    numericApply;
  private _compose: ((previous: T, next: T) => T) | undefined = numericCombine;
  /** Custom `validate` equality; `undefined` uses the rounding-aware numeric budget. */
  private _equals: ((a: T, b: T) => boolean) | undefined = undefined;
  private readonly _budget = new NumericErrorBudget();

  private _values: T[] = [];
  private _tree: T[] = [];
  private _lazy: Array<T | undefined> = [];
  private _length = 0;

  /** O(1); an iterable first argument is treated as the initial values. */
  constructor(options?: SegmentTreeOptions<T> | Iterable<T>);
  constructor(values: Iterable<T>, options: SegmentTreeOptions<T>);
  constructor(combine: (a: T, b: T) => T, options?: SegmentTreeOptions<T>);
  constructor(
    options:
      | SegmentTreeOptions<T>
      | Iterable<T>
      | ((a: T, b: T) => T) = {},
    maybeOptions: SegmentTreeOptions<T> = {},
  ) {
    super();
    if (typeof options === "function") {
      this.applyOptions({ ...maybeOptions, combine: options });
      return;
    }
    if (isIterable<T>(options)) {
      this.applyOptions(maybeOptions);
      this.build(options as Iterable<T>);
      return;
    }
    this.applyOptions(options as SegmentTreeOptions<T>);
  }

  /** O(n): validates a serialized segment tree and rebuilds it; functions come from `options`. */
  static deserialize<T>(
    json: unknown,
    options: SegmentTreeOptions<T> = {},
  ): SegmentTree<T> {
    const record = parseSerialized(json, "SegmentTree");
    const raw = readArray(record, "values");
    const values: T[] = [];
    for (let index = 0; index < raw.length; index++) {
      values.push(readValue<T>(raw[index], `values[${index}]`));
    }
    const tree = new SegmentTree<T>(options);
    tree.build(values);
    return tree;
  }

  /**
   * O(n): builds the tree from `values`; throws TypeError for an undefined element or, with the
   * default numeric sum, a non-number. A failed build (including a throwing `combine`) leaves the
   * previous contents untouched.
   */
  build(values: Iterable<T>): void {
    const collected: T[] = [];
    for (const value of values) {
      assertDefined(value, "value");
      this.assertNumeric(value, "value", this._combine === numericCombine);
      collected.push(value);
    }
    const previous = {
      values: this._values,
      length: this._length,
      tree: this._tree,
      lazy: this._lazy,
    };
    this._values = collected;
    this._length = collected.length;
    this.resetArrays();
    try {
      if (this._length > 0) {
        this.buildNode(1, 0, this._length - 1);
      }
    } catch (error) {
      this._values = previous.values;
      this._length = previous.length;
      this._tree = previous.tree;
      this._lazy = previous.lazy;
      throw error;
    }
    this._size = collected.length;
    this._budget.reset();
    for (const value of collected) {
      this._budget.record(value);
    }
    this.touch();
  }

  /** O(1): the default numeric callbacks accept only numbers (no silent string concatenation). */
  private assertNumeric(value: T, name: string, numeric: boolean): void {
    if (numeric && typeof value !== "number") {
      throw new TypeError(`${name} must be a number for the default numeric aggregate`);
    }
  }

  /** O(log n): replaces the element at `index`; pushes pending lazy tags along the path. */
  update(index: number, value: T): void {
    assertDefined(value, "value");
    this.assertNumeric(value, "value", this._combine === numericCombine);
    assertInteger(index);
    assertInRange(index, 0, this._length - 1);
    this._values[index] = value;
    this._budget.record(value);
    this._budget.countOperation();
    this.updateNode(1, 0, this._length - 1, index, value);
    this.touch();
  }

  /** O(log n): folds the aggregate over the half-open range `[lo, hi)`. */
  query(lo: number, hi: number): T {
    this.assertRange(lo, hi);
    if (lo === hi) {
      return this._identity;
    }
    return this.queryNode(1, 0, this._length - 1, lo, hi);
  }

  /** O(log n): lazily applies `value` to every element in `[lo, hi)`. */
  rangeUpdate(lo: number, hi: number, value: T): void {
    assertDefined(value, "value");
    this.assertRange(lo, hi);
    if (lo === hi) {
      return;
    }
    if (this._apply === undefined || this._compose === undefined) {
      throw new UnsupportedError(
        "rangeUpdate requires apply and compose options",
      );
    }
    this.assertNumeric(value, "value", this._apply === numericApply);
    this._budget.record(value, hi - lo);
    this._budget.countOperation();
    this.rangeUpdateNode(1, 0, this._length - 1, lo, hi, value);
    this.touch();
  }

  /** O(1): discards every value and pending update. */
  override clear(): void {
    this._values = [];
    this._tree = [];
    this._lazy = [];
    this._length = 0;
    this._size = 0;
    this._budget.reset();
    this.touch();
  }

  /** O(n): the current logical leaf values after every pending range update. */
  override toArray(): T[] {
    if (this._length === 0) {
      return [];
    }
    const values: T[] = [];
    this.collectLeaves(1, 0, this._length - 1, undefined, values);
    return values;
  }

  /** O(n) to snapshot, O(1) per step; mutating the tree invalidates the iterator. */
  override [Symbol.iterator](): IterableIterator<T> {
    return this.snapshotIterator(this.toArray());
  }

  /** O(n): checks the size counter, every node aggregate, and every lazy tag. */
  override validate(): true | string {
    if (this._size !== this._length || this._values.length !== this._length) {
      return "size does not match the number of leaves";
    }
    if (this._length === 0) {
      return this._tree.length === 0 && this._lazy.length === 0
        ? true
        : "empty tree has allocated nodes";
    }
    if (this._tree.length !== 4 * this._length + 4) {
      return "tree array has the wrong size";
    }
    if (this._lazy.length !== this._tree.length) {
      return "lazy array has the wrong size";
    }
    for (let index = 0; index < this._length; index++) {
      if (this._values[index] === undefined) {
        return "a leaf value is undefined";
      }
    }
    return this.validateNode(1, 0, this._length - 1);
  }

  /** O(n): serializes the current logical leaf values. */
  serialize(): string {
    return serializeRecord("SegmentTree", { values: this.toArray() });
  }

  private applyOptions(options: SegmentTreeOptions<T>): void {
    const customCombine = options.combine !== undefined;
    this._combine = (options.combine ?? numericCombine) as (
      a: T,
      b: T,
    ) => T;
    this._identity =
      options.identity !== undefined
        ? options.identity
        : ((customCombine ? undefined : 0) as unknown as T);
    this._apply =
      options.apply ?? (customCombine ? undefined : numericApply);
    this._compose =
      options.compose ?? (customCombine ? undefined : numericCombine);
    this._equals = options.equals;
  }

  private resetArrays(): void {
    if (this._length === 0) {
      this._tree = [];
      this._lazy = [];
      return;
    }
    const size = 4 * this._length + 4;
    this._tree = new Array<T>(size);
    this._lazy = new Array<T | undefined>(size);
  }

  private buildNode(node: number, left: number, right: number): T {
    if (left === right) {
      const value = this._values[left] as T;
      this._tree[node] = value;
      return value;
    }
    const mid = (left + right) >> 1;
    const value = this._combine(
      this.buildNode(node * 2, left, mid),
      this.buildNode(node * 2 + 1, mid + 1, right),
    );
    this._tree[node] = value;
    return value;
  }

  private applyNode(node: number, update: T, length: number): void {
    const apply = this._apply as (aggregate: T, update: T, length: number) => T;
    const compose = this._compose as (previous: T, next: T) => T;
    this._tree[node] = apply(this._tree[node] as T, update, length);
    const existing = this._lazy[node];
    this._lazy[node] = existing === undefined
      ? update
      : compose(existing, update);
  }

  private pushNode(node: number, left: number, right: number): void {
    const tag = this._lazy[node];
    if (tag === undefined || left === right) {
      return;
    }
    const mid = (left + right) >> 1;
    this.applyNode(node * 2, tag, mid - left + 1);
    this.applyNode(node * 2 + 1, tag, right - mid);
    this._lazy[node] = undefined;
  }

  private updateNode(
    node: number,
    left: number,
    right: number,
    index: number,
    value: T,
  ): void {
    if (left === right) {
      this._tree[node] = value;
      this._lazy[node] = undefined;
      return;
    }
    this.pushNode(node, left, right);
    const mid = (left + right) >> 1;
    if (index <= mid) {
      this.updateNode(node * 2, left, mid, index, value);
    } else {
      this.updateNode(node * 2 + 1, mid + 1, right, index, value);
    }
    this._tree[node] = this._combine(
      this._tree[node * 2] as T,
      this._tree[node * 2 + 1] as T,
    );
  }

  private queryNode(
    node: number,
    left: number,
    right: number,
    queryLeft: number,
    queryRight: number,
  ): T {
    if (queryLeft <= left && right < queryRight) {
      return this._tree[node] as T;
    }
    this.pushNode(node, left, right);
    const mid = (left + right) >> 1;
    if (queryRight <= mid + 1) {
      return this.queryNode(node * 2, left, mid, queryLeft, queryRight);
    }
    if (queryLeft > mid) {
      return this.queryNode(node * 2 + 1, mid + 1, right, queryLeft, queryRight);
    }
    return this._combine(
      this.queryNode(node * 2, left, mid, queryLeft, queryRight),
      this.queryNode(node * 2 + 1, mid + 1, right, queryLeft, queryRight),
    );
  }

  private rangeUpdateNode(
    node: number,
    left: number,
    right: number,
    queryLeft: number,
    queryRight: number,
    value: T,
  ): void {
    if (queryLeft <= left && right < queryRight) {
      this.applyNode(node, value, right - left + 1);
      return;
    }
    this.pushNode(node, left, right);
    const mid = (left + right) >> 1;
    if (queryLeft <= mid) {
      this.rangeUpdateNode(node * 2, left, mid, queryLeft, queryRight, value);
    }
    if (queryRight > mid + 1) {
      this.rangeUpdateNode(
        node * 2 + 1,
        mid + 1,
        right,
        queryLeft,
        queryRight,
        value,
      );
    }
    this._tree[node] = this._combine(
      this._tree[node * 2] as T,
      this._tree[node * 2 + 1] as T,
    );
  }

  private collectLeaves(
    node: number,
    left: number,
    right: number,
    inherited: T | undefined,
    output: T[],
  ): void {
    if (left === right) {
      output.push(
        inherited === undefined
          ? (this._tree[node] as T)
          : (this._apply as (aggregate: T, update: T, length: number) => T)(
              this._tree[node] as T,
              inherited,
              1,
            ),
      );
      return;
    }
    const tag = this._lazy[node];
    let next = inherited;
    if (tag !== undefined) {
      // A node's own tag predates any still-pending ancestor tag: a later update that covered an
      // ancestor would have pushed the older tags down first. Compose the descendant tag first and
      // let the ancestor tag apply last.
      next =
        inherited === undefined
          ? tag
          : (this._compose as (previous: T, next: T) => T)(tag, inherited);
    }
    const mid = (left + right) >> 1;
    this.collectLeaves(node * 2, left, mid, next, output);
    this.collectLeaves(node * 2 + 1, mid + 1, right, next, output);
  }

  /** O(1): `validate` equality: the custom `equals` option, or the numeric error budget. */
  private valuesEqual(expected: T, actual: T): boolean {
    if (this._equals !== undefined) {
      return this._equals(expected, actual);
    }
    return this._budget.equal(
      expected,
      actual,
      Math.ceil(Math.log2(this._length + 1)) + 1,
    );
  }

  private validateNode(
    node: number,
    left: number,
    right: number,
  ): true | string {
    if (left === right) {
      const tag = this._lazy[node];
      let expected = this._values[left] as T;
      if (tag !== undefined) {
        if (this._apply === undefined) {
          return "a leaf has a lazy tag but no apply function";
        }
        expected = this._apply(expected, tag, 1);
      }
      return this.valuesEqual(expected, this._tree[node] as T)
        ? true
        : "a leaf aggregate does not match its value";
    }
    const leftChild = node * 2;
    const rightChild = node * 2 + 1;
    if (leftChild >= this._tree.length || rightChild >= this._tree.length) {
      return "an internal node is missing a child";
    }
    let expected = this._combine(
      this._tree[leftChild] as T,
      this._tree[rightChild] as T,
    );
    const tag = this._lazy[node];
    if (tag !== undefined) {
      if (this._apply === undefined) {
        return "an internal node has a lazy tag but no apply function";
      }
      expected = this._apply(expected, tag, right - left + 1);
    }
    if (!this.valuesEqual(expected, this._tree[node] as T)) {
      return "an internal aggregate does not match its children";
    }
    const mid = (left + right) >> 1;
    const leftResult = this.validateNode(leftChild, left, mid);
    if (leftResult !== true) {
      return leftResult;
    }
    return this.validateNode(rightChild, mid + 1, right);
  }

  private assertRange(lo: number, hi: number): void {
    assertInteger(lo, "lo");
    assertInteger(hi, "hi");
    if (lo < 0 || hi > this._length || lo > hi) {
      throw new RangeError("range must satisfy 0 <= lo <= hi <= size");
    }
  }
}
