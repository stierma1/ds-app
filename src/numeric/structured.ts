import { parseSerialized, serializeRecord } from "../core/index.ts";
import { DenseMatrix } from "./dense.ts";
import type { NumericMatrix } from "./types.ts";
import {
  assertDimension,
  assertFiniteNumber,
  assertFiniteVector,
  assertMatrixIndex,
  checkedLength,
  finishMatvecOutput,
  prepareMatvecOutput,
  readFiniteArray,
  readIndexArray,
  readSerializedDimension,
  readSerializedIndexArray,
  readSerializedNumbers,
  serializeNumbers,
} from "./support.ts";

/** Diagonal matrix stored as one O(n) vector. */
export class DiagonalMatrix implements NumericMatrix {
  readonly size: number;
  readonly rows: number;
  readonly columns: number;
  readonly format = "diagonal" as const;
  private readonly _diagonal: Float64Array;

  constructor(size: number, diagonal?: ArrayLike<number>);
  constructor(diagonal: ArrayLike<number>);
  constructor(
    sizeOrDiagonal: number | ArrayLike<number>,
    diagonal?: ArrayLike<number>,
  ) {
    if (typeof sizeOrDiagonal === "number") {
      this.size = assertDimension(sizeOrDiagonal, "size");
      this._diagonal =
        diagonal === undefined
          ? new Float64Array(this.size)
          : readFiniteArray(diagonal, "diagonal", this.size);
    } else {
      this._diagonal = readFiniteArray(sizeOrDiagonal, "diagonal");
      this.size = this._diagonal.length;
    }
    this.rows = this.size;
    this.columns = this.size;
  }

  static fromValues(values: unknown): DiagonalMatrix {
    const data = readFiniteArray(values, "values");
    return new DiagonalMatrix(data.length, data);
  }

  toDiagonal(): Float64Array {
    return this._diagonal.slice();
  }

  get(row: number, column: number): number {
    assertMatrixIndex(row, column, this.size, this.size);
    return row === column ? (this._diagonal[row] as number) : 0;
  }

  set(row: number, column: number, value: number): void {
    assertMatrixIndex(row, column, this.size, this.size);
    const checked = assertFiniteNumber(value, "value");
    if (row !== column) {
      if (checked === 0) {
        return;
      }
      throw new RangeError("off-diagonal entries must be zero");
    }
    this._diagonal[row] = checked;
  }

  matvec(x: ArrayLike<number>, out?: Float64Array): Float64Array {
    assertFiniteVector(x, this.size);
    const { result, copyTo } = prepareMatvecOutput(x, out, this.size);
    for (let index = 0; index < this.size; index++) {
      result[index] = (this._diagonal[index] as number) * (x[index] as number);
    }
    return finishMatvecOutput(result, copyTo);
  }

  toDense(): DenseMatrix {
    const values = new Float64Array(checkedLength(this.size, this.size));
    for (let index = 0; index < this.size; index++) {
      values[index * this.size + index] = this._diagonal[index] as number;
    }
    return new DenseMatrix(this.size, this.size, values);
  }

  transpose(): DiagonalMatrix {
    return this;
  }

  validate(): true | string {
    if (!Number.isInteger(this.size) || this.size < 0) {
      return "size must be a non-negative integer";
    }
    if (this._diagonal.length !== this.size) {
      return "diagonal length must equal size";
    }
    for (let index = 0; index < this._diagonal.length; index++) {
      if (!Number.isFinite(this._diagonal[index])) {
        return `diagonal[${index}] must be finite`;
      }
    }
    return true;
  }

  serialize(): string {
    return serializeRecord("DiagonalMatrix", {
      size: this.size,
      diagonal: serializeNumbers(this._diagonal),
    });
  }

  static deserialize(json: unknown): DiagonalMatrix {
    const record = parseSerialized(json, "DiagonalMatrix");
    const size = readSerializedDimension(record, "size");
    const diagonal = readSerializedNumbers(record, "diagonal", size);
    return new DiagonalMatrix(size, diagonal);
  }
}

/** Permutation matrix: row `i` has a 1 in column `permutation[i]`. */
export class PermutationMatrix implements NumericMatrix {
  readonly size: number;
  readonly rows: number;
  readonly columns: number;
  readonly format = "permutation" as const;
  private readonly _permutation: Int32Array;

  constructor(permutation: ArrayLike<number>);
  constructor(size: number, permutation?: ArrayLike<number>);
  constructor(
    permutationOrSize: ArrayLike<number> | number,
    permutation?: ArrayLike<number>,
  ) {
    let values: Int32Array;
    if (typeof permutationOrSize === "number") {
      const size = assertDimension(permutationOrSize, "size");
      if (permutation === undefined) {
        values = new Int32Array(size);
        for (let index = 0; index < size; index++) {
          values[index] = index;
        }
      } else {
        values = readIndexArray(permutation, "permutation", size);
      }
    } else {
      values = readIndexArray(permutationOrSize, "permutation");
    }
    const size = values.length;
    const seen = new Uint8Array(size);
    for (let index = 0; index < size; index++) {
      const target = values[index] as number;
      if (target >= size) {
        throw new RangeError(`permutation[${index}] is out of range`);
      }
      if (seen[target] === 1) {
        throw new RangeError("permutation must not contain duplicates");
      }
      seen[target] = 1;
    }
    this._permutation = values;
    this.size = size;
    this.rows = size;
    this.columns = size;
  }

  static identity(size: number): PermutationMatrix {
    const n = assertDimension(size, "size");
    const permutation = new Int32Array(n);
    for (let index = 0; index < n; index++) {
      permutation[index] = index;
    }
    return new PermutationMatrix(permutation);
  }

  get permutation(): Int32Array {
    return this._permutation.slice();
  }

  get(row: number, column: number): number {
    assertMatrixIndex(row, column, this.size, this.size);
    return (this._permutation[row] as number) === column ? 1 : 0;
  }

  matvec(x: ArrayLike<number>, out?: Float64Array): Float64Array {
    assertFiniteVector(x, this.size);
    const { result, copyTo } = prepareMatvecOutput(x, out, this.size);
    for (let index = 0; index < this.size; index++) {
      result[index] = x[this._permutation[index] as number] as number;
    }
    return finishMatvecOutput(result, copyTo);
  }

  inverse(): PermutationMatrix {
    const inverse = new Int32Array(this.size);
    for (let index = 0; index < this.size; index++) {
      inverse[this._permutation[index] as number] = index;
    }
    return new PermutationMatrix(inverse);
  }

  transpose(): PermutationMatrix {
    return this.inverse();
  }

  sign(): 1 | -1 {
    const visited = new Uint8Array(this.size);
    let cycles = 0;
    for (let index = 0; index < this.size; index++) {
      if (visited[index] === 1) {
        continue;
      }
      cycles++;
      let current = index;
      while (visited[current] !== 1) {
        visited[current] = 1;
        current = this._permutation[current] as number;
      }
    }
    return (this.size - cycles) % 2 === 0 ? 1 : -1;
  }

  toDense(): DenseMatrix {
    const values = new Float64Array(checkedLength(this.size, this.size));
    for (let row = 0; row < this.size; row++) {
      values[row * this.size + (this._permutation[row] as number)] = 1;
    }
    return new DenseMatrix(this.size, this.size, values);
  }

  validate(): true | string {
    if (!Number.isInteger(this.size) || this.size < 0) {
      return "size must be a non-negative integer";
    }
    if (this._permutation.length !== this.size) {
      return "permutation length must equal size";
    }
    const seen = new Uint8Array(this.size);
    for (let index = 0; index < this.size; index++) {
      const target = this._permutation[index] as number;
      if (!Number.isInteger(target) || target < 0 || target >= this.size) {
        return `permutation[${index}] is out of range`;
      }
      if (seen[target] === 1) {
        return "permutation contains duplicates";
      }
      seen[target] = 1;
    }
    return true;
  }

  serialize(): string {
    return serializeRecord("PermutationMatrix", {
      permutation: serializeNumbers(this._permutation),
    });
  }

  static deserialize(json: unknown): PermutationMatrix {
    const record = parseSerialized(json, "PermutationMatrix");
    const permutation = readSerializedIndexArray(record, "permutation");
    return new PermutationMatrix(permutation);
  }
}

/** Toeplitz matrix determined by its first column and first row. */
export class ToeplitzMatrix implements NumericMatrix {
  readonly rows: number;
  readonly columns: number;
  readonly format = "toeplitz" as const;
  private readonly _firstColumn: Float64Array;
  private readonly _firstRow: Float64Array;

  constructor(
    rows: number,
    columns: number,
    firstColumn: ArrayLike<number>,
    firstRow: ArrayLike<number>,
  );
  constructor(firstColumn: ArrayLike<number>, firstRow: ArrayLike<number>);
  constructor(
    rowsOrFirstColumn: number | ArrayLike<number>,
    columnsOrFirstRow: number | ArrayLike<number>,
    firstColumn?: ArrayLike<number>,
    firstRow?: ArrayLike<number>,
  ) {
    if (typeof rowsOrFirstColumn === "number") {
      this.rows = assertDimension(rowsOrFirstColumn, "rows");
      this.columns = assertDimension(columnsOrFirstRow as number, "columns");
      this._firstColumn = readFiniteArray(
        firstColumn,
        "firstColumn",
        this.rows,
      );
      this._firstRow = readFiniteArray(firstRow, "firstRow", this.columns);
    } else {
      this._firstColumn = readFiniteArray(rowsOrFirstColumn, "firstColumn");
      this._firstRow = readFiniteArray(
        columnsOrFirstRow as ArrayLike<number>,
        "firstRow",
      );
      this.rows = this._firstColumn.length;
      this.columns = this._firstRow.length;
    }
    if (
      this.rows > 0 &&
      this.columns > 0 &&
      (this._firstColumn[0] as number) !== (this._firstRow[0] as number)
    ) {
      throw new RangeError("firstColumn[0] and firstRow[0] must match");
    }
  }

  get(row: number, column: number): number {
    assertMatrixIndex(row, column, this.rows, this.columns);
    return row >= column
      ? (this._firstColumn[row - column] as number)
      : (this._firstRow[column - row] as number);
  }

  matvec(x: ArrayLike<number>, out?: Float64Array): Float64Array {
    assertFiniteVector(x, this.columns);
    const { result, copyTo } = prepareMatvecOutput(x, out, this.rows);
    for (let row = 0; row < this.rows; row++) {
      let sum = 0;
      for (let column = 0; column < this.columns; column++) {
        const value =
          row >= column
            ? (this._firstColumn[row - column] as number)
            : (this._firstRow[column - row] as number);
        sum += value * (x[column] as number);
      }
      result[row] = sum;
    }
    return finishMatvecOutput(result, copyTo);
  }

  toDense(): DenseMatrix {
    const values = new Float64Array(checkedLength(this.rows, this.columns));
    for (let row = 0; row < this.rows; row++) {
      for (let column = 0; column < this.columns; column++) {
        values[row * this.columns + column] =
          row >= column
            ? (this._firstColumn[row - column] as number)
            : (this._firstRow[column - row] as number);
      }
    }
    return new DenseMatrix(this.rows, this.columns, values);
  }

  transpose(): ToeplitzMatrix {
    return new ToeplitzMatrix(
      this.columns,
      this.rows,
      this._firstRow,
      this._firstColumn,
    );
  }

  validate(): true | string {
    if (!Number.isInteger(this.rows) || this.rows < 0) {
      return "rows must be a non-negative integer";
    }
    if (!Number.isInteger(this.columns) || this.columns < 0) {
      return "columns must be a non-negative integer";
    }
    if (this._firstColumn.length !== this.rows) {
      return "firstColumn length must equal rows";
    }
    if (this._firstRow.length !== this.columns) {
      return "firstRow length must equal columns";
    }
    if (
      this.rows > 0 &&
      this.columns > 0 &&
      this._firstColumn[0] !== this._firstRow[0]
    ) {
      return "firstColumn[0] and firstRow[0] must match";
    }
    for (let index = 0; index < this._firstColumn.length; index++) {
      if (!Number.isFinite(this._firstColumn[index])) {
        return `firstColumn[${index}] must be finite`;
      }
    }
    for (let index = 0; index < this._firstRow.length; index++) {
      if (!Number.isFinite(this._firstRow[index])) {
        return `firstRow[${index}] must be finite`;
      }
    }
    return true;
  }

  serialize(): string {
    return serializeRecord("ToeplitzMatrix", {
      rows: this.rows,
      columns: this.columns,
      firstColumn: serializeNumbers(this._firstColumn),
      firstRow: serializeNumbers(this._firstRow),
    });
  }

  static deserialize(json: unknown): ToeplitzMatrix {
    const record = parseSerialized(json, "ToeplitzMatrix");
    const rows = readSerializedDimension(record, "rows");
    const columns = readSerializedDimension(record, "columns");
    const firstColumn = readSerializedNumbers(record, "firstColumn", rows);
    const firstRow = readSerializedNumbers(record, "firstRow", columns);
    return new ToeplitzMatrix(rows, columns, firstColumn, firstRow);
  }
}

/** Hankel matrix whose entry `(i, j)` is the sequence value at `i + j`. */
export class HankelMatrix implements NumericMatrix {
  readonly rows: number;
  readonly columns: number;
  readonly format = "hankel" as const;
  private readonly _sequence: Float64Array;

  constructor(rows: number, columns: number, sequence: ArrayLike<number>) {
    this.rows = assertDimension(rows, "rows");
    this.columns = assertDimension(columns, "columns");
    const expected =
      this.rows > 0 && this.columns > 0
        ? this.rows + this.columns - 1
        : 0;
    this._sequence = readFiniteArray(sequence, "sequence", expected);
  }

  get(row: number, column: number): number {
    assertMatrixIndex(row, column, this.rows, this.columns);
    return this._sequence[row + column] as number;
  }

  matvec(x: ArrayLike<number>, out?: Float64Array): Float64Array {
    assertFiniteVector(x, this.columns);
    const { result, copyTo } = prepareMatvecOutput(x, out, this.rows);
    for (let row = 0; row < this.rows; row++) {
      let sum = 0;
      for (let column = 0; column < this.columns; column++) {
        sum +=
          (this._sequence[row + column] as number) * (x[column] as number);
      }
      result[row] = sum;
    }
    return finishMatvecOutput(result, copyTo);
  }

  toDense(): DenseMatrix {
    const values = new Float64Array(checkedLength(this.rows, this.columns));
    for (let row = 0; row < this.rows; row++) {
      for (let column = 0; column < this.columns; column++) {
        values[row * this.columns + column] = this._sequence[
          row + column
        ] as number;
      }
    }
    return new DenseMatrix(this.rows, this.columns, values);
  }

  transpose(): HankelMatrix {
    return new HankelMatrix(this.columns, this.rows, this._sequence);
  }

  validate(): true | string {
    if (!Number.isInteger(this.rows) || this.rows < 0) {
      return "rows must be a non-negative integer";
    }
    if (!Number.isInteger(this.columns) || this.columns < 0) {
      return "columns must be a non-negative integer";
    }
    const expected =
      this.rows > 0 && this.columns > 0
        ? this.rows + this.columns - 1
        : 0;
    if (this._sequence.length !== expected) {
      return `sequence length must be ${expected}`;
    }
    for (let index = 0; index < this._sequence.length; index++) {
      if (!Number.isFinite(this._sequence[index])) {
        return `sequence[${index}] must be finite`;
      }
    }
    return true;
  }

  serialize(): string {
    return serializeRecord("HankelMatrix", {
      rows: this.rows,
      columns: this.columns,
      sequence: serializeNumbers(this._sequence),
    });
  }

  static deserialize(json: unknown): HankelMatrix {
    const record = parseSerialized(json, "HankelMatrix");
    const rows = readSerializedDimension(record, "rows");
    const columns = readSerializedDimension(record, "columns");
    const expected = rows > 0 && columns > 0 ? rows + columns - 1 : 0;
    const sequence = readSerializedNumbers(record, "sequence", expected);
    return new HankelMatrix(rows, columns, sequence);
  }
}

/**
 * Circulant matrix defined by its first column: entry `(i, j)` is
 * `firstColumn[(i - j) mod n]`.
 */
export class CirculantMatrix implements NumericMatrix {
  readonly size: number;
  readonly rows: number;
  readonly columns: number;
  readonly format = "circulant" as const;
  private readonly _firstColumn: Float64Array;

  constructor(firstColumn: ArrayLike<number>);
  constructor(size: number, firstColumn?: ArrayLike<number>);
  constructor(
    firstColumnOrSize: ArrayLike<number> | number,
    firstColumn?: ArrayLike<number>,
  ) {
    let values: Float64Array;
    if (typeof firstColumnOrSize === "number") {
      const size = assertDimension(firstColumnOrSize, "size");
      values =
        firstColumn === undefined
          ? new Float64Array(size)
          : readFiniteArray(firstColumn, "firstColumn", size);
    } else {
      values = readFiniteArray(firstColumnOrSize, "firstColumn");
    }
    this._firstColumn = values;
    this.size = values.length;
    this.rows = values.length;
    this.columns = values.length;
  }

  static fromFirstRow(firstRow: ArrayLike<number>): CirculantMatrix {
    const row = readFiniteArray(firstRow, "firstRow");
    const size = row.length;
    const column = new Float64Array(size);
    for (let index = 0; index < size; index++) {
      column[index] = row[(size - index) % size] as number;
    }
    return new CirculantMatrix(column);
  }

  toFirstColumn(): Float64Array {
    return this._firstColumn.slice();
  }

  get(row: number, column: number): number {
    assertMatrixIndex(row, column, this.size, this.size);
    const diagonal = row - column;
    const index = diagonal < 0 ? diagonal + this.size : diagonal;
    return this._firstColumn[index] as number;
  }

  matvec(x: ArrayLike<number>, out?: Float64Array): Float64Array {
    assertFiniteVector(x, this.size);
    const { result, copyTo } = prepareMatvecOutput(x, out, this.size);
    for (let row = 0; row < this.size; row++) {
      let sum = 0;
      for (let column = 0; column < this.size; column++) {
        const diagonal = row - column;
        const index = diagonal < 0 ? diagonal + this.size : diagonal;
        sum +=
          (this._firstColumn[index] as number) * (x[column] as number);
      }
      result[row] = sum;
    }
    return finishMatvecOutput(result, copyTo);
  }

  toDense(): DenseMatrix {
    const values = new Float64Array(checkedLength(this.size, this.size));
    for (let row = 0; row < this.size; row++) {
      for (let column = 0; column < this.size; column++) {
        const diagonal = row - column;
        const index = diagonal < 0 ? diagonal + this.size : diagonal;
        values[row * this.size + column] = this._firstColumn[index] as number;
      }
    }
    return new DenseMatrix(this.size, this.size, values);
  }

  transpose(): CirculantMatrix {
    const column = new Float64Array(this.size);
    for (let index = 0; index < this.size; index++) {
      column[index] = this._firstColumn[(this.size - index) % this.size] as number;
    }
    return new CirculantMatrix(column);
  }

  validate(): true | string {
    if (!Number.isInteger(this.size) || this.size < 0) {
      return "size must be a non-negative integer";
    }
    if (this._firstColumn.length !== this.size) {
      return "firstColumn length must equal size";
    }
    for (let index = 0; index < this._firstColumn.length; index++) {
      if (!Number.isFinite(this._firstColumn[index])) {
        return `firstColumn[${index}] must be finite`;
      }
    }
    return true;
  }

  serialize(): string {
    return serializeRecord("CirculantMatrix", {
      firstColumn: serializeNumbers(this._firstColumn),
    });
  }

  static deserialize(json: unknown): CirculantMatrix {
    const record = parseSerialized(json, "CirculantMatrix");
    const firstColumn = readSerializedNumbers(record, "firstColumn");
    return new CirculantMatrix(firstColumn);
  }
}

/** Vandermonde matrix with entry `(i, j) = nodes[i]^j`. */
export class VandermondeMatrix implements NumericMatrix {
  readonly rows: number;
  readonly columns: number;
  readonly format = "vandermonde" as const;
  private readonly _nodes: Float64Array;

  constructor(nodes: ArrayLike<number>, columns?: number) {
    this._nodes = readFiniteArray(nodes, "nodes");
    this.rows = this._nodes.length;
    this.columns =
      columns === undefined
        ? this.rows
        : assertDimension(columns, "columns");
  }

  toNodes(): Float64Array {
    return this._nodes.slice();
  }

  get(row: number, column: number): number {
    assertMatrixIndex(row, column, this.rows, this.columns);
    return Math.pow(this._nodes[row] as number, column);
  }

  matvec(x: ArrayLike<number>, out?: Float64Array): Float64Array {
    assertFiniteVector(x, this.columns);
    const { result, copyTo } = prepareMatvecOutput(x, out, this.rows);
    if (this.columns === 0) {
      result.fill(0);
      return finishMatvecOutput(result, copyTo);
    }
    for (let row = 0; row < this.rows; row++) {
      const node = this._nodes[row] as number;
      let value = x[this.columns - 1] as number;
      for (let column = this.columns - 2; column >= 0; column--) {
        value = value * node + (x[column] as number);
      }
      result[row] = value;
    }
    return finishMatvecOutput(result, copyTo);
  }

  toDense(): DenseMatrix {
    const values = new Float64Array(checkedLength(this.rows, this.columns));
    for (let row = 0; row < this.rows; row++) {
      const node = this._nodes[row] as number;
      let power = 1;
      for (let column = 0; column < this.columns; column++) {
        values[row * this.columns + column] = power;
        power *= node;
      }
    }
    return new DenseMatrix(this.rows, this.columns, values);
  }

  transpose(): DenseMatrix {
    const values = new Float64Array(
      checkedLength(this.columns, this.rows),
    );
    for (let row = 0; row < this.rows; row++) {
      const node = this._nodes[row] as number;
      let power = 1;
      for (let column = 0; column < this.columns; column++) {
        values[column * this.rows + row] = power;
        power *= node;
      }
    }
    return new DenseMatrix(this.columns, this.rows, values);
  }

  validate(): true | string {
    if (!Number.isInteger(this.columns) || this.columns < 0) {
      return "columns must be a non-negative integer";
    }
    if (this.rows !== this._nodes.length) {
      return "rows must equal nodes.length";
    }
    for (let index = 0; index < this._nodes.length; index++) {
      if (!Number.isFinite(this._nodes[index])) {
        return `nodes[${index}] must be finite`;
      }
    }
    return true;
  }

  serialize(): string {
    return serializeRecord("VandermondeMatrix", {
      columns: this.columns,
      nodes: serializeNumbers(this._nodes),
    });
  }

  static deserialize(json: unknown): VandermondeMatrix {
    const record = parseSerialized(json, "VandermondeMatrix");
    const columns = readSerializedDimension(record, "columns");
    const nodes = readSerializedNumbers(record, "nodes");
    return new VandermondeMatrix(nodes, columns);
  }
}
