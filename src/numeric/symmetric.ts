import { parseSerialized, readString, serializeRecord } from "../core/index.ts";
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

export type SymmetricStorage = "dense" | "banded";

export interface SymmetricMatrixOptions {
  storage?: SymmetricStorage;
  bandwidth?: number;
  data?: ArrayLike<number>;
}

export interface SymmetricFromDenseOptions {
  storage?: SymmetricStorage;
  bandwidth?: number;
  tolerance?: number;
}

function assertStorage(value: unknown): SymmetricStorage {
  if (value !== "dense" && value !== "banded") {
    throw new TypeError('storage must be "dense" or "banded"');
  }
  return value;
}

function denseStoredLength(size: number): number {
  const length = (size * (size + 1)) / 2;
  if (!Number.isSafeInteger(length)) {
    throw new RangeError("symmetric matrix dimensions are too large");
  }
  return length;
}

function bandedStoredLength(size: number, bandwidth: number): number {
  const length = (bandwidth + 1) * size - (bandwidth * (bandwidth + 1)) / 2;
  if (!Number.isSafeInteger(length)) {
    throw new RangeError("symmetric matrix dimensions are too large");
  }
  return length;
}

function storedLength(
  size: number,
  storage: SymmetricStorage,
  bandwidth: number,
): number {
  return storage === "dense"
    ? denseStoredLength(size)
    : bandedStoredLength(size, bandwidth);
}

function lowerOffset(
  size: number,
  storage: SymmetricStorage,
  lowerRow: number,
  lowerColumn: number,
): number {
  if (storage === "dense") {
    return (lowerRow * (lowerRow + 1)) / 2 + lowerColumn;
  }
  const diagonal = lowerRow - lowerColumn;
  return diagonal * size - (diagonal * (diagonal - 1)) / 2 + lowerColumn;
}

/** Symmetric matrix storing only its lower triangle, either densely or as diagonals. */
export class SymmetricMatrix implements NumericMatrix {
  readonly size: number;
  readonly rows: number;
  readonly columns: number;
  readonly storage: SymmetricStorage;
  readonly bandwidth: number;
  readonly format = "symmetric" as const;
  private readonly _values: Float64Array;

  constructor(size: number, options: SymmetricMatrixOptions = {}) {
    this.size = assertDimension(size, "size");
    this.rows = this.size;
    this.columns = this.size;
    this.storage = assertStorage(options.storage ?? "dense");
    const maxBandwidth = Math.max(0, this.size - 1);
    this.bandwidth =
      this.storage === "banded"
        ? assertDimension(options.bandwidth ?? maxBandwidth, "bandwidth")
        : maxBandwidth;
    if (this.bandwidth > maxBandwidth) {
      throw new RangeError("bandwidth must not exceed size - 1");
    }
    const length = storedLength(this.size, this.storage, this.bandwidth);
    this._values =
      options.data === undefined
        ? new Float64Array(length)
        : readFiniteArray(options.data, "data", length);
  }

  private storageOffset(lowerRow: number, lowerColumn: number): number {
    return lowerOffset(this.size, this.storage, lowerRow, lowerColumn);
  }

  private readUnchecked(row: number, column: number): number {
    const lowerRow = row >= column ? row : column;
    const lowerColumn = row >= column ? column : row;
    if (
      this.storage === "banded" &&
      lowerRow - lowerColumn > this.bandwidth
    ) {
      return 0;
    }
    return this._values[this.storageOffset(lowerRow, lowerColumn)] as number;
  }

  get(row: number, column: number): number {
    assertMatrixIndex(row, column, this.size, this.size);
    return this.readUnchecked(row, column);
  }

  set(row: number, column: number, value: number): void {
    assertMatrixIndex(row, column, this.size, this.size);
    const checked = assertFiniteNumber(value, "value");
    const lowerRow = row >= column ? row : column;
    const lowerColumn = row >= column ? column : row;
    if (
      this.storage === "banded" &&
      lowerRow - lowerColumn > this.bandwidth
    ) {
      if (checked === 0) {
        return;
      }
      throw new RangeError(
        `entry at (${row}, ${column}) lies outside the bandwidth`,
      );
    }
    this._values[this.storageOffset(lowerRow, lowerColumn)] = checked;
  }

  matvec(x: ArrayLike<number>, out?: Float64Array): Float64Array {
    assertFiniteVector(x, this.size);
    const { result, copyTo } = prepareMatvecOutput(x, out, this.size);
    for (let row = 0; row < this.size; row++) {
      let sum = 0;
      const columnStart =
        this.storage === "banded" ? Math.max(0, row - this.bandwidth) : 0;
      const columnEnd =
        this.storage === "banded"
          ? Math.min(this.size - 1, row + this.bandwidth)
          : this.size - 1;
      for (let column = columnStart; column <= columnEnd; column++) {
        sum += this.readUnchecked(row, column) * (x[column] as number);
      }
      result[row] = sum;
    }
    return finishMatvecOutput(result, copyTo);
  }

  toDense(): DenseMatrix {
    const values = new Float64Array(this.size * this.size);
    for (let row = 0; row < this.size; row++) {
      const columnStart =
        this.storage === "banded" ? Math.max(0, row - this.bandwidth) : 0;
      for (let column = columnStart; column <= row; column++) {
        const value = this.readUnchecked(row, column);
        values[row * this.size + column] = value;
        values[column * this.size + row] = value;
      }
    }
    return new DenseMatrix(this.size, this.size, values);
  }

  transpose(): SymmetricMatrix {
    return this;
  }

  static fromDense(
    matrix: NumericMatrix,
    options: SymmetricFromDenseOptions = {},
  ): SymmetricMatrix {
    const size = assertDimension(matrix.rows, "matrix.rows");
    const columns = assertDimension(matrix.columns, "matrix.columns");
    if (size !== columns) {
      throw new RangeError("matrix must be square");
    }
    const storage = assertStorage(options.storage ?? "dense");
    const tolerance = options.tolerance ?? 0;
    if (typeof tolerance !== "number" || !Number.isFinite(tolerance)) {
      throw new TypeError("tolerance must be a finite number");
    }
    if (tolerance < 0) {
      throw new RangeError("tolerance must be non-negative");
    }
    const maxBandwidth = Math.max(0, size - 1);
    let bandwidth = maxBandwidth;
    let inferBandwidth = false;
    if (storage === "banded") {
      if (options.bandwidth === undefined) {
        inferBandwidth = true;
      } else {
        bandwidth = assertDimension(options.bandwidth, "bandwidth");
        if (bandwidth > maxBandwidth) {
          throw new RangeError("bandwidth must not exceed size - 1");
        }
      }
    }
    let inferredBandwidth = 0;
    for (let row = 0; row < size; row++) {
      for (let column = 0; column <= row; column++) {
        const lower = matrix.get(row, column);
        const upper = matrix.get(column, row);
        if (
          typeof lower !== "number" ||
          !Number.isFinite(lower) ||
          typeof upper !== "number" ||
          !Number.isFinite(upper)
        ) {
          throw new TypeError("matrix entries must be finite numbers");
        }
        if (Math.abs(lower - upper) > tolerance) {
          throw new RangeError(
            `matrix is not symmetric at (${row}, ${column})`,
          );
        }
        if (storage === "banded") {
          const offset = row - column;
          if (inferBandwidth) {
            if (Math.abs(lower) > tolerance && offset > inferredBandwidth) {
              inferredBandwidth = offset;
            }
          } else if (offset > bandwidth && Math.abs(lower) > tolerance) {
            throw new RangeError(
              `entry at (${row}, ${column}) lies outside the bandwidth`,
            );
          }
        }
      }
    }
    if (inferBandwidth) {
      bandwidth = inferredBandwidth;
    }
    const data = new Float64Array(storedLength(size, storage, bandwidth));
    for (let row = 0; row < size; row++) {
      const columnStart =
        storage === "banded" ? Math.max(0, row - bandwidth) : 0;
      for (let column = columnStart; column <= row; column++) {
        data[lowerOffset(size, storage, row, column)] =
          matrix.get(row, column) as number;
      }
    }
    return new SymmetricMatrix(size, { storage, bandwidth, data });
  }

  validate(): true | string {
    if (!Number.isInteger(this.size) || this.size < 0) {
      return "size must be a non-negative integer";
    }
    if (this.rows !== this.size || this.columns !== this.size) {
      return "rows and columns must equal size";
    }
    if (this.storage !== "dense" && this.storage !== "banded") {
      return 'storage must be "dense" or "banded"';
    }
    const maxBandwidth = Math.max(0, this.size - 1);
    if (!Number.isInteger(this.bandwidth) || this.bandwidth < 0) {
      return "bandwidth must be a non-negative integer";
    }
    if (this.bandwidth > maxBandwidth) {
      return "bandwidth exceeds size - 1";
    }
    const expected = storedLength(this.size, this.storage, this.bandwidth);
    if (this._values.length !== expected) {
      return "storage length does not match the symmetric layout";
    }
    for (let index = 0; index < this._values.length; index++) {
      if (!Number.isFinite(this._values[index])) {
        return `value at flat index ${index} must be finite`;
      }
    }
    return true;
  }

  serialize(): string {
    return serializeRecord("SymmetricMatrix", {
      size: this.size,
      storage: this.storage,
      bandwidth: this.bandwidth,
      values: serializeNumbers(this._values),
    });
  }

  static deserialize(json: unknown): SymmetricMatrix {
    const record = parseSerialized(json, "SymmetricMatrix");
    const size = readSerializedDimension(record, "size");
    const storage = assertStorage(readString(record, "storage"));
    const bandwidth = readSerializedDimension(record, "bandwidth");
    const maxBandwidth = Math.max(0, size - 1);
    if (bandwidth > maxBandwidth) {
      throw new TypeError("serialized bandwidth exceeds size - 1");
    }
    const expected = storedLength(size, storage, bandwidth);
    const values = readSerializedNumbers(record, "values", expected);
    return new SymmetricMatrix(size, { storage, bandwidth, data: values });
  }
}
