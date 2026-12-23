import { parseSerialized, serializeRecord } from "../core/index.ts";
import { DenseMatrix } from "./dense.ts";
import type { NumericMatrix } from "./types.ts";
import {
  assertDimension,
  assertFiniteNumber,
  assertFiniteVector,
  assertMatrixIndex,
  finishMatvecOutput,
  prepareMatvecOutput,
  readFiniteArray,
  readSerializedDimension,
  readSerializedNumbers,
  serializeNumbers,
} from "./support.ts";

function diagonalBounds(
  rows: number,
  columns: number,
  diagonal: number,
): { start: number; length: number } {
  const start = Math.max(0, -diagonal);
  const end = Math.min(rows - 1, columns - 1 - diagonal);
  return { start, length: Math.max(0, end - start + 1) };
}

function buildOffsets(
  rows: number,
  columns: number,
  lowerBandwidth: number,
  upperBandwidth: number,
): { offsets: Int32Array; total: number } {
  const diagonalCount = lowerBandwidth + upperBandwidth + 1;
  const offsets = new Int32Array(diagonalCount + 1);
  for (let index = 0; index < diagonalCount; index++) {
    const diagonal = index - lowerBandwidth;
    const { length } = diagonalBounds(rows, columns, diagonal);
    offsets[index + 1] = (offsets[index] as number) + length;
  }
  return { offsets, total: offsets[diagonalCount] as number };
}

function assertBandwidth(
  bandwidth: number,
  limit: number,
  name: string,
): number {
  const resolved = assertDimension(bandwidth, name);
  if (resolved > limit) {
    throw new RangeError(`${name} must not exceed ${limit}`);
  }
  return resolved;
}

/**
 * Banded matrix storing only diagonals `-lowerBandwidth..upperBandwidth` in one
 * contiguous array, diagonal by diagonal, each in increasing row order.
 */
export class BandedMatrix implements NumericMatrix {
  readonly rows: number;
  readonly columns: number;
  readonly lowerBandwidth: number;
  readonly upperBandwidth: number;
  readonly format = "banded" as const;
  private readonly _offsets: Int32Array;
  private readonly _values: Float64Array;

  constructor(
    rows: number,
    columns: number,
    lowerBandwidth: number,
    upperBandwidth: number,
    values?: ArrayLike<number>,
  ) {
    this.rows = assertDimension(rows, "rows");
    this.columns = assertDimension(columns, "columns");
    this.lowerBandwidth = assertBandwidth(
      lowerBandwidth,
      Math.max(0, this.rows - 1),
      "lowerBandwidth",
    );
    this.upperBandwidth = assertBandwidth(
      upperBandwidth,
      Math.max(0, this.columns - 1),
      "upperBandwidth",
    );
    const { offsets, total } = buildOffsets(
      this.rows,
      this.columns,
      this.lowerBandwidth,
      this.upperBandwidth,
    );
    this._offsets = offsets;
    this._values =
      values === undefined
        ? new Float64Array(total)
        : readFiniteArray(values, "values", total);
  }

  static fromDense(
    matrix: NumericMatrix,
    lowerBandwidth: number,
    upperBandwidth: number,
    options: { tolerance?: number } = {},
  ): BandedMatrix {
    const lower = assertBandwidth(
      lowerBandwidth,
      Math.max(0, matrix.rows - 1),
      "lowerBandwidth",
    );
    const upper = assertBandwidth(
      upperBandwidth,
      Math.max(0, matrix.columns - 1),
      "upperBandwidth",
    );
    const tolerance = options.tolerance ?? 0;
    if (typeof tolerance !== "number" || !Number.isFinite(tolerance)) {
      throw new TypeError("tolerance must be a finite number");
    }
    if (tolerance < 0) {
      throw new RangeError("tolerance must be non-negative");
    }
    const banded = new BandedMatrix(
      matrix.rows,
      matrix.columns,
      lower,
      upper,
    );
    for (let row = 0; row < matrix.rows; row++) {
      for (let column = 0; column < matrix.columns; column++) {
        const value = matrix.get(row, column);
        if (typeof value !== "number" || !Number.isFinite(value)) {
          throw new TypeError("matrix entries must be finite numbers");
        }
        const diagonal = column - row;
        if (diagonal < -lower || diagonal > upper) {
          if (Math.abs(value) > tolerance) {
            throw new RangeError(
              `entry at (${row}, ${column}) lies outside the band`,
            );
          }
        } else if (value !== 0) {
          banded.set(row, column, value);
        }
      }
    }
    return banded;
  }

  static tridiagonal(
    lower: ArrayLike<number>,
    main: ArrayLike<number>,
    upper: ArrayLike<number>,
  ): BandedMatrix {
    const mainValues = readFiniteArray(main, "main");
    const size = mainValues.length;
    const expectedOffDiagonal = Math.max(0, size - 1);
    const lowerValues = readFiniteArray(lower, "lower", expectedOffDiagonal);
    const upperValues = readFiniteArray(upper, "upper", expectedOffDiagonal);
    const banded = new BandedMatrix(
      size,
      size,
      size > 1 ? 1 : 0,
      size > 1 ? 1 : 0,
    );
    for (let index = 0; index < size; index++) {
      banded.set(index, index, mainValues[index] as number);
      if (index > 0) {
        banded.set(index, index - 1, lowerValues[index - 1] as number);
      }
      if (index + 1 < size) {
        banded.set(index, index + 1, upperValues[index] as number);
      }
    }
    return banded;
  }

  private storagePosition(row: number, column: number): number {
    const diagonal = column - row;
    const index = diagonal + this.lowerBandwidth;
    const start = Math.max(0, -diagonal);
    return (this._offsets[index] as number) + (row - start);
  }

  get(row: number, column: number): number {
    assertMatrixIndex(row, column, this.rows, this.columns);
    const diagonal = column - row;
    if (diagonal < -this.lowerBandwidth || diagonal > this.upperBandwidth) {
      return 0;
    }
    return this._values[this.storagePosition(row, column)] as number;
  }

  set(row: number, column: number, value: number): void {
    assertMatrixIndex(row, column, this.rows, this.columns);
    const checked = assertFiniteNumber(value, "value");
    const diagonal = column - row;
    if (diagonal < -this.lowerBandwidth || diagonal > this.upperBandwidth) {
      if (checked === 0) {
        return;
      }
      throw new RangeError(`entry at (${row}, ${column}) lies outside the band`);
    }
    this._values[this.storagePosition(row, column)] = checked;
  }

  matvec(x: ArrayLike<number>, out?: Float64Array): Float64Array {
    assertFiniteVector(x, this.columns);
    const { result, copyTo } = prepareMatvecOutput(x, out, this.rows);
    for (let row = 0; row < this.rows; row++) {
      let sum = 0;
      const columnStart = Math.max(0, row - this.lowerBandwidth);
      const columnEnd = Math.min(
        this.columns - 1,
        row + this.upperBandwidth,
      );
      for (let column = columnStart; column <= columnEnd; column++) {
        sum +=
          (this._values[this.storagePosition(row, column)] as number) *
          (x[column] as number);
      }
      result[row] = sum;
    }
    return finishMatvecOutput(result, copyTo);
  }

  toDense(): DenseMatrix {
    const dense = new DenseMatrix(this.rows, this.columns);
    for (let diagonal = -this.lowerBandwidth; diagonal <= this.upperBandwidth; diagonal++) {
      const { start, length } = diagonalBounds(this.rows, this.columns, diagonal);
      const sourceIndex = diagonal + this.lowerBandwidth;
      const sourceOffset = this._offsets[sourceIndex] as number;
      for (let offset = 0; offset < length; offset++) {
        const row = start + offset;
        const column = row + diagonal;
        dense.set(row, column, this._values[sourceOffset + offset] as number);
      }
    }
    return dense;
  }

  transpose(): BandedMatrix {
    const transposed = new BandedMatrix(
      this.columns,
      this.rows,
      this.upperBandwidth,
      this.lowerBandwidth,
    );
    for (
      let diagonal = -transposed.lowerBandwidth;
      diagonal <= transposed.upperBandwidth;
      diagonal++
    ) {
      const sourceDiagonal = -diagonal + this.lowerBandwidth;
      const targetDiagonal = diagonal + transposed.lowerBandwidth;
      const sourceOffset = this._offsets[sourceDiagonal] as number;
      const targetOffset = transposed._offsets[targetDiagonal] as number;
      const { length } = diagonalBounds(
        transposed.rows,
        transposed.columns,
        diagonal,
      );
      for (let offset = 0; offset < length; offset++) {
        transposed._values[targetOffset + offset] = this._values[
          sourceOffset + offset
        ] as number;
      }
    }
    return transposed;
  }

  validate(): true | string {
    for (const [value, name] of [
      [this.rows, "rows"],
      [this.columns, "columns"],
      [this.lowerBandwidth, "lowerBandwidth"],
      [this.upperBandwidth, "upperBandwidth"],
    ] as const) {
      if (!Number.isInteger(value) || value < 0) {
        return `${name} must be a non-negative integer`;
      }
    }
    if (this.lowerBandwidth > Math.max(0, this.rows - 1)) {
      return "lowerBandwidth exceeds rows - 1";
    }
    if (this.upperBandwidth > Math.max(0, this.columns - 1)) {
      return "upperBandwidth exceeds columns - 1";
    }
    const { offsets, total } = buildOffsets(
      this.rows,
      this.columns,
      this.lowerBandwidth,
      this.upperBandwidth,
    );
    if (this._offsets.length !== offsets.length) {
      return "offset table length mismatch";
    }
    for (let index = 0; index < offsets.length; index++) {
      if (this._offsets[index] !== offsets[index]) {
        return `offset table mismatch at ${index}`;
      }
    }
    if (this._values.length !== total) {
      return "storage length does not match the band";
    }
    for (let index = 0; index < this._values.length; index++) {
      if (!Number.isFinite(this._values[index])) {
        return `value at flat index ${index} must be finite`;
      }
    }
    return true;
  }

  serialize(): string {
    return serializeRecord("BandedMatrix", {
      rows: this.rows,
      columns: this.columns,
      lowerBandwidth: this.lowerBandwidth,
      upperBandwidth: this.upperBandwidth,
      values: serializeNumbers(this._values),
    });
  }

  static deserialize(json: unknown): BandedMatrix {
    const record = parseSerialized(json, "BandedMatrix");
    const rows = readSerializedDimension(record, "rows");
    const columns = readSerializedDimension(record, "columns");
    const lowerBandwidth = readSerializedDimension(record, "lowerBandwidth");
    const upperBandwidth = readSerializedDimension(record, "upperBandwidth");
    const lower = assertDimension(lowerBandwidth, "lowerBandwidth");
    const upper = assertDimension(upperBandwidth, "upperBandwidth");
    if (lower > Math.max(0, rows - 1) || upper > Math.max(0, columns - 1)) {
      throw new TypeError("serialized bandwidth exceeds matrix dimensions");
    }
    const { total } = buildOffsets(rows, columns, lower, upper);
    const values = readSerializedNumbers(record, "values", total);
    return new BandedMatrix(rows, columns, lower, upper, values);
  }
}
