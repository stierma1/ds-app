import {
  assertDefined,
  assertInteger,
  parseSerialized,
  readArray,
  readInteger,
  readValue,
  serializeRecord,
  UnsupportedError,
} from "../core/index.ts";
import { readRasterChannel, type RasterLike } from "../core/raster.ts";
import { NumericErrorBudget } from "./numeric.ts";

export interface FenwickTree2DOptions<T> {
  width: number;
  height: number;
  zero?: T;
  add?: (a: T, b: T) => T;
  subtract?: (a: T, b: T) => T;
}

function numericAdd<T>(a: T, b: T): T {
  return ((a as unknown as number) + (b as unknown as number)) as unknown as T;
}

function numericSubtract<T>(a: T, b: T): T {
  return ((a as unknown as number) - (b as unknown as number)) as unknown as T;
}

function assertPositiveDimension(value: unknown, name: string): number {
  if (typeof value !== "number" || !Number.isInteger(value)) {
    throw new TypeError(`${name} must be an integer`);
  }
  if (value < 1) {
    throw new RangeError(`${name} must be positive`);
  }
  return value;
}

export class FenwickTree2D<T = number> {
  readonly width: number;
  readonly height: number;
  private readonly _zero: T;
  private readonly _add: (a: T, b: T) => T;
  private readonly _subtract: ((a: T, b: T) => T) | undefined;
  private readonly _numeric: boolean;
  private _values: T[];
  private _tree: T[];
  private readonly _budget = new NumericErrorBudget();

  constructor(options: FenwickTree2DOptions<T>) {
    if (options === null || typeof options !== "object" || Array.isArray(options)) {
      throw new TypeError("options must be an object");
    }
    this.width = assertPositiveDimension(options.width, "width");
    this.height = assertPositiveDimension(options.height, "height");
    if (!Number.isSafeInteger(this.width * this.height)) {
      throw new RangeError("tree dimensions are too large");
    }
    if (options.add !== undefined && typeof options.add !== "function") {
      throw new TypeError("add must be a function");
    }
    if (options.subtract !== undefined && typeof options.subtract !== "function") {
      throw new TypeError("subtract must be a function");
    }
    this._numeric = options.add === undefined && options.subtract === undefined;
    this._add = options.add ?? numericAdd;
    this._subtract =
      options.subtract ?? (options.add === undefined ? numericSubtract : undefined);
    this._zero = options.zero !== undefined ? options.zero : (0 as unknown as T);
    this._values = new Array<T>(this.width * this.height).fill(this._zero);
    this._tree = new Array<T>((this.width + 1) * (this.height + 1)).fill(this._zero);
  }

  static from(source: RasterLike, channel = 0): FenwickTree2D<number> {
    const { width, height, values } = readRasterChannel(source, channel);
    const tree = new FenwickTree2D<number>({ width, height });
    tree._values = Array.from(values);
    tree._buildTree();
    tree._resetBudget();
    return tree;
  }

  private _resetBudget(): void {
    this._budget.reset();
    for (const value of this._values) {
      this._budget.record(value);
    }
  }

  private _buildTree(): void {
    const width = this.width;
    const height = this.height;
    const stride = height + 1;
    const tree = new Array<T>(stride * (width + 1)).fill(this._zero);
    for (let y = 0; y < height; y++) {
      for (let x = 0; x < width; x++) {
        tree[(x + 1) * stride + (y + 1)] = this._values[y * width + x] as T;
      }
    }
    for (let x = 1; x <= width; x++) {
      const nextX = x + (x & -x);
      if (nextX <= width) {
        for (let y = 1; y <= height; y++) {
          tree[nextX * stride + y] = this._add(
            tree[nextX * stride + y] as T,
            tree[x * stride + y] as T,
          );
        }
      }
    }
    for (let y = 1; y <= height; y++) {
      const nextY = y + (y & -y);
      if (nextY <= height) {
        for (let x = 1; x <= width; x++) {
          tree[x * stride + nextY] = this._add(
            tree[x * stride + nextY] as T,
            tree[x * stride + y] as T,
          );
        }
      }
    }
    this._tree = tree;
  }

  private _assertValue(value: T, name: string): void {
    if (
      this._numeric &&
      (typeof value !== "number" || !Number.isFinite(value))
    ) {
      throw new TypeError(`${name} must be a finite number`);
    }
  }

  private _assertCoordinates(x: number, y: number): void {
    assertInteger(x, "x");
    assertInteger(y, "y");
    if (x < 0 || x >= this.width || y < 0 || y >= this.height) {
      throw new RangeError("coordinate is out of range");
    }
  }

  update(x: number, y: number, delta: T): void {
    this._assertCoordinates(x, y);
    assertDefined(delta, "delta");
    this._assertValue(delta, "delta");
    const index = y * this.width + x;
    const nextValue = this._add(this._values[index] as T, delta);
    if (this._numeric && !Number.isFinite(nextValue as unknown as number)) {
      throw new RangeError("update would make an element non-finite");
    }
    const stride = this.height + 1;
    const positions: number[] = [];
    const nextValues: T[] = [];
    for (let i = x + 1; i <= this.width; i += i & -i) {
      for (let j = y + 1; j <= this.height; j += j & -j) {
        const position = i * stride + j;
        const value = this._add(this._tree[position] as T, delta);
        if (this._numeric && !Number.isFinite(value as unknown as number)) {
          throw new RangeError("update would make a partial aggregate non-finite");
        }
        positions.push(position);
        nextValues.push(value);
      }
    }
    this._values[index] = nextValue;
    for (let k = 0; k < positions.length; k++) {
      this._tree[positions[k] as number] = nextValues[k] as T;
    }
    this._budget.record(delta);
    this._budget.countOperation();
  }

  prefix(x: number, y: number): T {
    assertInteger(x, "x");
    assertInteger(y, "y");
    if (x < -1 || x >= this.width || y < -1 || y >= this.height) {
      throw new RangeError("coordinate is out of range");
    }
    if (x < 0 || y < 0) {
      return this._zero;
    }
    const stride = this.height + 1;
    let total = this._zero;
    for (let i = x + 1; i > 0; i -= i & -i) {
      for (let j = y + 1; j > 0; j -= j & -j) {
        total = this._add(total, this._tree[i * stride + j] as T);
      }
    }
    return total;
  }

  rangeSum(x0: number, y0: number, x1: number, y1: number): T {
    if (this._subtract === undefined) {
      throw new UnsupportedError(
        "rangeSum requires a subtract function for a custom group",
      );
    }
    this._assertCoordinates(x0, y0);
    this._assertCoordinates(x1, y1);
    if (x0 > x1 || y0 > y1) {
      return this._zero;
    }
    const subtract = this._subtract;
    const topRight = subtract(this.prefix(x1, y1), this.prefix(x0 - 1, y1));
    const bottom = subtract(this.prefix(x1, y0 - 1), this.prefix(x0 - 1, y0 - 1));
    return subtract(topRight, bottom);
  }

  get(x: number, y: number): T {
    if (this._subtract === undefined) {
      throw new UnsupportedError(
        "get requires a subtract function for a custom group",
      );
    }
    this._assertCoordinates(x, y);
    return this.rangeSum(x, y, x, y);
  }

  set(x: number, y: number, value: T): void {
    if (this._subtract === undefined) {
      throw new UnsupportedError(
        "set requires a subtract function for a custom group",
      );
    }
    this._assertCoordinates(x, y);
    assertDefined(value, "value");
    this._assertValue(value, "value");
    const current = this.get(x, y);
    this.update(x, y, this._subtract(value, current));
  }

  validate(): true | string {
    if (
      !Number.isInteger(this.width) ||
      !Number.isInteger(this.height) ||
      this.width < 1 ||
      this.height < 1
    ) {
      return "dimensions must be positive integers";
    }
    if (this._values.length !== this.width * this.height) {
      return "values length does not match dimensions";
    }
    if (this._tree.length !== (this.width + 1) * (this.height + 1)) {
      return "tree length does not match dimensions";
    }
    const width = this.width;
    const height = this.height;
    const stride = height + 1;
    const expected = new Array<T>(stride * (width + 1)).fill(this._zero);
    for (let y = 0; y < height; y++) {
      for (let x = 0; x < width; x++) {
        expected[(x + 1) * stride + (y + 1)] = this._values[y * width + x] as T;
      }
    }
    for (let x = 1; x <= width; x++) {
      const nextX = x + (x & -x);
      if (nextX <= width) {
        for (let y = 1; y <= height; y++) {
          expected[nextX * stride + y] = this._add(
            expected[nextX * stride + y] as T,
            expected[x * stride + y] as T,
          );
        }
      }
    }
    for (let y = 1; y <= height; y++) {
      const nextY = y + (y & -y);
      if (nextY <= height) {
        for (let x = 1; x <= width; x++) {
          expected[x * stride + nextY] = this._add(
            expected[x * stride + nextY] as T,
            expected[x * stride + y] as T,
          );
        }
      }
    }
    const depth = Math.ceil(Math.log2(width + 1)) + Math.ceil(Math.log2(height + 1)) + 1;
    for (let index = 0; index < expected.length; index++) {
      const matches = this._numeric
        ? this._budget.equal(expected[index], this._tree[index], depth)
        : Object.is(expected[index], this._tree[index]);
      if (!matches) {
        return "a stored partial aggregate is stale";
      }
    }
    return true;
  }

  serialize(): string {
    return serializeRecord("FenwickTree2D", {
      width: this.width,
      height: this.height,
      values: this._values.slice(),
    });
  }

  static deserialize<T>(
    json: unknown,
    options: Pick<FenwickTree2DOptions<T>, "add" | "subtract"> = {},
  ): FenwickTree2D<T> {
    const record = parseSerialized(json, "FenwickTree2D");
    const width = readInteger(record, "width");
    const height = readInteger(record, "height");
    if (width < 1 || height < 1) {
      throw new RangeError("dimensions must be positive integers");
    }
    const raw = readArray(record, "values");
    if (raw.length !== width * height) {
      throw new TypeError(`values must have length ${width * height}`);
    }
    const values: T[] = [];
    for (let index = 0; index < raw.length; index++) {
      values.push(readValue<T>(raw[index], `values[${index}]`));
    }
    const tree = new FenwickTree2D<T>({
      width,
      height,
      add: options.add,
      subtract: options.subtract,
    });
    tree._values = values;
    tree._buildTree();
    tree._resetBudget();
    return tree;
  }
}
