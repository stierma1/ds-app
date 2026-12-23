import { parseSerialized, serializeRecord } from "../core/index.ts";
import type { NumericMatrix } from "./types.ts";
import {
  assertDimension,
  assertFiniteNumber,
  assertFiniteVector,
  assertMatrixIndex,
  checkedLength,
  assertIndexValue,
  finishMatvecOutput,
  prepareMatvecOutput,
  readFiniteArray,
  readSerializedDimension,
  readSerializedNumbers,
  serializeNumbers,
  isArrayLike,
} from "./support.ts";

/** Contiguous floating-point vector with finite-number validation. */
export class DenseVector {
  private readonly _values: Float64Array;

  /** Validates dimensions and copies `values`; an omitted vector is zero-filled. */
  constructor(length: number, values?: ArrayLike<number>) {
    const size = assertDimension(length, "length");
    this._values =
      values === undefined
        ? new Float64Array(size)
        : readFiniteArray(values, "values", size);
  }

  static fromValues(values: unknown): DenseVector {
    const data = readFiniteArray(values, "values");
    return new DenseVector(data.length, data);
  }

  get length(): number {
    return this._values.length;
  }

  get(index: number): number {
    const position = assertIndexValue(index, this._values.length, "index");
    return this._values[position] as number;
  }

  set(index: number, value: number): void {
    const position = assertIndexValue(index, this._values.length, "index");
    this._values[position] = assertFiniteNumber(value, "value");
  }

  dot(other: ArrayLike<number>): number {
    assertFiniteVector(other, this._values.length, "other");
    let sum = 0;
    for (let index = 0; index < this._values.length; index++) {
      sum += (this._values[index] as number) * (other[index] as number);
    }
    return sum;
  }

  norm(): number {
    let scale = 0;
    let sumSquares = 1;
    for (let index = 0; index < this._values.length; index++) {
      const value = Math.abs(this._values[index] as number);
      if (value === 0) {
        continue;
      }
      if (scale < value) {
        const ratio = scale / value;
        sumSquares = 1 + sumSquares * ratio * ratio;
        scale = value;
      } else {
        const ratio = value / scale;
        sumSquares += ratio * ratio;
      }
    }
    return scale * Math.sqrt(sumSquares);
  }

  toArray(): Float64Array {
    return this._values.slice();
  }

  validate(): true | string {
    if (this._values.length < 0) {
      return "length must be non-negative";
    }
    for (let index = 0; index < this._values.length; index++) {
      if (!Number.isFinite(this._values[index])) {
        return `value at index ${index} must be finite`;
      }
    }
    return true;
  }

  serialize(): string {
    return serializeRecord("DenseVector", {
      length: this._values.length,
      values: serializeNumbers(this._values),
    });
  }

  static deserialize(json: unknown): DenseVector {
    const record = parseSerialized(json, "DenseVector");
    const length = readSerializedDimension(record, "length");
    const values = readSerializedNumbers(record, "values", length);
    return new DenseVector(length, values);
  }
}

/** Dense row-major matrix owning one contiguous `Float64Array`. */
export class DenseMatrix implements NumericMatrix {
  readonly rows: number;
  readonly columns: number;
  readonly format = "dense" as const;
  private readonly _values: Float64Array;

  /** Validates dimensions and copies `values`; an omitted payload is zero-filled. */
  constructor(rows: number, columns: number, values?: ArrayLike<number>) {
    this.rows = assertDimension(rows, "rows");
    this.columns = assertDimension(columns, "columns");
    const length = checkedLength(this.rows, this.columns);
    this._values =
      values === undefined
        ? new Float64Array(length)
        : readFiniteArray(values, "values", length);
  }

  static zeros(rows: number, columns: number): DenseMatrix {
    return new DenseMatrix(rows, columns);
  }

  static identity(size: number): DenseMatrix {
    const n = assertDimension(size, "size");
    const matrix = new DenseMatrix(n, n);
    for (let index = 0; index < n; index++) {
      matrix._values[index * n + index] = 1;
    }
    return matrix;
  }

  static diagonal(diagonal: ArrayLike<number>): DenseMatrix {
    const values = readFiniteArray(diagonal, "diagonal");
    const n = values.length;
    const matrix = new DenseMatrix(n, n);
    for (let index = 0; index < n; index++) {
      matrix._values[index * n + index] = values[index] as number;
    }
    return matrix;
  }

  static from(rows: unknown): DenseMatrix {
    return DenseMatrix.fromRows(rows);
  }

  static fromRows(rows: unknown): DenseMatrix {
    if (!isArrayLike(rows)) {
      throw new TypeError("rows must be an array of row arrays");
    }
    const rowCount = rows.length;
    if (!Number.isInteger(rowCount) || rowCount < 0) {
      throw new TypeError("rows length must be a non-negative integer");
    }
    if (rowCount === 0) {
      return new DenseMatrix(0, 0);
    }
    const first = rows[0];
    if (!isArrayLike(first)) {
      throw new TypeError("rows[0] must be an array-like of numbers");
    }
    const columns = first.length;
    const values = new Float64Array(checkedLength(rowCount, columns));
    for (let row = 0; row < rowCount; row++) {
      const current = rows[row];
      if (!isArrayLike(current)) {
        throw new TypeError(`rows[${row}] must be an array-like of numbers`);
      }
      if (current.length !== columns) {
        throw new RangeError("all rows must have the same length");
      }
      for (let column = 0; column < columns; column++) {
        const value = current[column];
        if (typeof value !== "number" || !Number.isFinite(value)) {
          throw new TypeError(`rows[${row}][${column}] must be a finite number`);
        }
        values[row * columns + column] = value;
      }
    }
    return new DenseMatrix(rowCount, columns, values);
  }

  get(row: number, column: number): number {
    assertMatrixIndex(row, column, this.rows, this.columns);
    return this._values[row * this.columns + column] as number;
  }

  set(row: number, column: number, value: number): void {
    assertMatrixIndex(row, column, this.rows, this.columns);
    this._values[row * this.columns + column] = assertFiniteNumber(value, "value");
  }

  /** Returns a zero-copy view into this matrix's storage. */
  view(
    startRow: number,
    startColumn: number,
    rows: number,
    columns: number,
  ): DenseMatrixView {
    assertSubmatrix(this, startRow, startColumn, rows, columns);
    const offset =
      startRow * this.columns + startColumn;
    return new DenseMatrixView(
      this._values,
      rows,
      columns,
      this.columns,
      1,
      offset,
    );
  }

  /** Zero-copy transposed view over the same storage. */
  transpose(): DenseMatrixView {
    return new DenseMatrixView(
      this._values,
      this.columns,
      this.rows,
      1,
      this.columns,
      0,
    );
  }

  matvec(x: ArrayLike<number>, out?: Float64Array): Float64Array {
    assertFiniteVector(x, this.columns);
    const { result, copyTo } = prepareMatvecOutput(x, out, this.rows);
    for (let row = 0; row < this.rows; row++) {
      const base = row * this.columns;
      let sum = 0;
      for (let column = 0; column < this.columns; column++) {
        sum += (this._values[base + column] as number) * (x[column] as number);
      }
      result[row] = sum;
    }
    return finishMatvecOutput(result, copyTo);
  }

  toArray(): Float64Array {
    return this._values.slice();
  }

  toRows(): number[][] {
    const rows: number[][] = [];
    for (let row = 0; row < this.rows; row++) {
      const entries: number[] = [];
      const base = row * this.columns;
      for (let column = 0; column < this.columns; column++) {
        entries.push(this._values[base + column] as number);
      }
      rows.push(entries);
    }
    return rows;
  }

  toDense(): DenseMatrix {
    return new DenseMatrix(this.rows, this.columns, this._values);
  }

  clone(): DenseMatrix {
    return this.toDense();
  }

  fill(value: number): this {
    const checked = assertFiniteNumber(value, "value");
    this._values.fill(checked);
    return this;
  }

  validate(): true | string {
    if (this.rows !== Math.floor(this.rows) || this.rows < 0) {
      return "rows must be a non-negative integer";
    }
    if (this.columns !== Math.floor(this.columns) || this.columns < 0) {
      return "columns must be a non-negative integer";
    }
    if (this._values.length !== checkedLength(this.rows, this.columns)) {
      return "storage length does not match rows * columns";
    }
    for (let index = 0; index < this._values.length; index++) {
      if (!Number.isFinite(this._values[index])) {
        return `value at flat index ${index} must be finite`;
      }
    }
    return true;
  }

  serialize(): string {
    return serializeRecord("DenseMatrix", {
      rows: this.rows,
      columns: this.columns,
      values: serializeNumbers(this._values),
    });
  }

  static deserialize(json: unknown): DenseMatrix {
    const record = parseSerialized(json, "DenseMatrix");
    const rows = readSerializedDimension(record, "rows");
    const columns = readSerializedDimension(record, "columns");
    const values = readSerializedNumbers(
      record,
      "values",
      checkedLength(rows, columns),
    );
    return new DenseMatrix(rows, columns, values);
  }
}

function assertSubmatrix(
  matrix: { rows: number; columns: number },
  startRow: number,
  startColumn: number,
  rows: number,
  columns: number,
): void {
  for (const [value, name] of [
    [startRow, "startRow"],
    [startColumn, "startColumn"],
    [rows, "rows"],
    [columns, "columns"],
  ] as const) {
    if (typeof value !== "number" || !Number.isInteger(value)) {
      throw new TypeError(`${name} must be an integer`);
    }
    if (value < 0) {
      throw new RangeError(`${name} must be non-negative`);
    }
  }
  if (startRow + rows > matrix.rows || startColumn + columns > matrix.columns) {
    throw new RangeError("submatrix exceeds matrix bounds");
  }
}

/**
 * Strided zero-copy view over a `Float64Array`. The view borrows storage;
 * `set` writes through to the underlying array and all views sharing it.
 */
export class DenseMatrixView implements NumericMatrix {
  readonly rows: number;
  readonly columns: number;
  readonly format = "view" as const;
  readonly rowStride: number;
  readonly columnStride: number;
  readonly offset: number;
  private readonly _storage: Float64Array;

  constructor(
    storage: Float64Array,
    rows: number,
    columns: number,
    rowStride?: number,
    columnStride?: number,
    offset = 0,
  ) {
    if (!(storage instanceof Float64Array)) {
      throw new TypeError("storage must be a Float64Array");
    }
    this.rows = assertDimension(rows, "rows");
    this.columns = assertDimension(columns, "columns");
    this.rowStride =
      rowStride === undefined
        ? assertDimension(columns, "rowStride")
        : assertDimension(rowStride, "rowStride");
    this.columnStride =
      columnStride === undefined
        ? assertDimension(1, "columnStride")
        : assertDimension(columnStride, "columnStride");
    this.offset = assertDimension(offset, "offset");
    if (this.rows > 1 && this.columns > 0 && this.rowStride === 0) {
      throw new RangeError("rowStride must be positive when rows > 1");
    }
    if (this.columns > 1 && this.rows > 0 && this.columnStride === 0) {
      throw new RangeError("columnStride must be positive when columns > 1");
    }
    this._storage = storage;
    if (this.rows > 0 && this.columns > 0) {
      const maxIndex =
        this.offset +
        (this.rows - 1) * this.rowStride +
        (this.columns - 1) * this.columnStride;
      if (maxIndex >= storage.length) {
        throw new RangeError("view exceeds its backing storage");
      }
    }
  }

  private indexUnchecked(row: number, column: number): number {
    return this.offset + row * this.rowStride + column * this.columnStride;
  }

  get(row: number, column: number): number {
    assertMatrixIndex(row, column, this.rows, this.columns);
    return this._storage[this.indexUnchecked(row, column)] as number;
  }

  set(row: number, column: number, value: number): void {
    assertMatrixIndex(row, column, this.rows, this.columns);
    const checked = assertFiniteNumber(value, "value");
    this._storage[this.indexUnchecked(row, column)] = checked;
  }

  view(
    startRow: number,
    startColumn: number,
    rows: number,
    columns: number,
  ): DenseMatrixView {
    assertSubmatrix(this, startRow, startColumn, rows, columns);
    const offset =
      this.offset +
      startRow * this.rowStride +
      startColumn * this.columnStride;
    return new DenseMatrixView(
      this._storage,
      rows,
      columns,
      this.rowStride,
      this.columnStride,
      offset,
    );
  }

  transpose(): DenseMatrixView {
    return new DenseMatrixView(
      this._storage,
      this.columns,
      this.rows,
      this.columnStride,
      this.rowStride,
      this.offset,
    );
  }

  matvec(x: ArrayLike<number>, out?: Float64Array): Float64Array {
    assertFiniteVector(x, this.columns);
    const { result, copyTo } = prepareMatvecOutput(x, out, this.rows);
    for (let row = 0; row < this.rows; row++) {
      let sum = 0;
      let position = this.offset + row * this.rowStride;
      for (let column = 0; column < this.columns; column++) {
        sum += (this._storage[position] as number) * (x[column] as number);
        position += this.columnStride;
      }
      result[row] = sum;
    }
    return finishMatvecOutput(result, copyTo);
  }

  toArray(): Float64Array {
    const result = new Float64Array(checkedLength(this.rows, this.columns));
    for (let row = 0; row < this.rows; row++) {
      const base = row * this.columns;
      for (let column = 0; column < this.columns; column++) {
        result[base + column] = this.get(row, column);
      }
    }
    return result;
  }

  toDense(): DenseMatrix {
    return new DenseMatrix(this.rows, this.columns, this.toArray());
  }

  validate(): true | string {
    for (const [value, name] of [
      [this.rows, "rows"],
      [this.columns, "columns"],
      [this.rowStride, "rowStride"],
      [this.columnStride, "columnStride"],
      [this.offset, "offset"],
    ] as const) {
      if (!Number.isInteger(value) || value < 0) {
        return `${name} must be a non-negative integer`;
      }
    }
    if (this.rowStride === 0 && this.rows > 1 && this.columns > 0) {
      return "rowStride must be positive when rows > 1 and columns > 0";
    }
    if (this.columnStride === 0 && this.columns > 1 && this.rows > 0) {
      return "columnStride must be positive when columns > 1 and rows > 0";
    }
    if (this.rows > 0 && this.columns > 0) {
      const maxIndex =
        this.offset +
        (this.rows - 1) * this.rowStride +
        (this.columns - 1) * this.columnStride;
      if (maxIndex >= this._storage.length) {
        return "view exceeds its backing storage";
      }
    }
    for (let row = 0; row < this.rows; row++) {
      for (let column = 0; column < this.columns; column++) {
        if (!Number.isFinite(this.get(row, column))) {
          return `value at (${row}, ${column}) must be finite`;
        }
      }
    }
    return true;
  }

  serialize(): string {
    return serializeRecord("DenseMatrixView", {
      rows: this.rows,
      columns: this.columns,
      values: serializeNumbers(this.toArray()),
    });
  }

  static deserialize(json: unknown): DenseMatrixView {
    const record = parseSerialized(json, "DenseMatrixView");
    const rows = readSerializedDimension(record, "rows");
    const columns = readSerializedDimension(record, "columns");
    const values = readSerializedNumbers(
      record,
      "values",
      checkedLength(rows, columns),
    );
    return new DenseMatrixView(values, rows, columns, columns, 1, 0);
  }
}
