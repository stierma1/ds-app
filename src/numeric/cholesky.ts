import { parseSerialized, serializeRecord } from "../core/index.ts";
import { DenseMatrix } from "./dense.ts";
import { NotPositiveDefiniteError } from "./errors.ts";
import {
  assertSymmetricData,
  finishSolveOutput,
  prepareSolveOutput,
  readMatrixInput,
  requireSquare,
  residualOf,
  symmetryToleranceFor,
} from "./linalg.ts";
import type { MatrixInput } from "./linalg.ts";
import {
  assertFiniteVector,
  readSerializedDimension,
  readSerializedNumbers,
  serializeNumbers,
} from "./support.ts";

export interface CholeskyOptions {
  /** Absolute symmetry tolerance; defaults to a size- and scale-scaled epsilon. */
  symmetryTolerance?: number;
  /** Pivots at or below this threshold are rejected; default zero. */
  tolerance?: number;
}

function resolveNonNegative(value: unknown, name: string, fallback: number): number {
  if (value === undefined) {
    return fallback;
  }
  if (typeof value !== "number" || !Number.isFinite(value)) {
    throw new TypeError(`${name} must be a finite number`);
  }
  if (value < 0) {
    throw new RangeError(`${name} must be non-negative`);
  }
  return value;
}

function packedIndex(row: number, column: number): number {
  return (row * (row + 1)) / 2 + column;
}

function packedLength(n: number): number {
  return (n * (n + 1)) / 2;
}

/**
 * Reusable Cholesky factorization `A = L Lᵀ` for a symmetric positive-definite
 * matrix. The lower triangular factor is stored packed by rows.
 */
export class CholeskyFactorization {
  readonly rows: number;
  readonly columns: number;
  readonly size: number;
  readonly tolerance: number;
  readonly symmetryTolerance: number;
  private readonly _lower: Float64Array;

  constructor(matrix: MatrixInput, options: CholeskyOptions = {}) {
    const data = readMatrixInput(matrix, "matrix");
    const n = requireSquare(data, "matrix");
    this.rows = n;
    this.columns = n;
    this.size = n;
    this.tolerance = resolveNonNegative(options.tolerance, "tolerance", 0);
    this.symmetryTolerance = resolveNonNegative(
      options.symmetryTolerance,
      "symmetryTolerance",
      symmetryToleranceFor(data),
    );
    assertSymmetricData(data, this.symmetryTolerance, "matrix");
    const lower = new Float64Array(packedLength(n));
    for (let row = 0; row < n; row++) {
      for (let column = 0; column <= row; column++) {
        let sum = data.values[row * n + column] as number;
        const rowBase = (row * (row + 1)) / 2;
        const columnBase = (column * (column + 1)) / 2;
        for (let k = 0; k < column; k++) {
          sum -=
            (lower[rowBase + k] as number) *
            (lower[columnBase + k] as number);
        }
        if (row === column) {
          if (!(sum > this.tolerance)) {
            throw new NotPositiveDefiniteError(
              `matrix is not positive definite at pivot ${row} (${sum})`,
            );
          }
          lower[rowBase + row] = Math.sqrt(sum);
        } else {
          lower[rowBase + column] =
            sum / (lower[columnBase + column] as number);
        }
      }
    }
    this._lower = lower;
  }

  static fromMatrix(
    matrix: MatrixInput,
    options?: CholeskyOptions,
  ): CholeskyFactorization {
    return new CholeskyFactorization(matrix, options);
  }

  static decompose(
    matrix: MatrixInput,
    options?: CholeskyOptions,
  ): CholeskyFactorization {
    return new CholeskyFactorization(matrix, options);
  }

  /** Diagonal of `L`; its squares are the pivots. */
  diagonal(): Float64Array {
    const result = new Float64Array(this.size);
    for (let index = 0; index < this.size; index++) {
      result[index] = this._lower[packedIndex(index, index)] as number;
    }
    return result;
  }

  /** Copy of the packed row-by-row lower triangular factor. */
  packedLower(): Float64Array {
    return this._lower.slice();
  }

  /** Dense copy of the lower triangular factor `L`. */
  lower(): DenseMatrix {
    const n = this.size;
    const values = new Float64Array(n * n);
    for (let row = 0; row < n; row++) {
      for (let column = 0; column <= row; column++) {
        values[row * n + column] = this._lower[packedIndex(row, column)] as number;
      }
    }
    return new DenseMatrix(n, n, values);
  }

  solve(b: ArrayLike<number>, out?: Float64Array): Float64Array {
    assertFiniteVector(b, this.size, "b");
    const { result, copyTo } = prepareSolveOutput(b, out, this.size);
    const n = this.size;
    const intermediate = new Float64Array(n);
    for (let row = 0; row < n; row++) {
      let sum = b[row] as number;
      const base = (row * (row + 1)) / 2;
      for (let column = 0; column < row; column++) {
        sum -= (this._lower[base + column] as number) * intermediate[column];
      }
      intermediate[row] = sum / (this._lower[base + row] as number);
    }
    for (let row = n - 1; row >= 0; row--) {
      let sum = intermediate[row] as number;
      for (let column = row + 1; column < n; column++) {
        sum -=
          (this._lower[packedIndex(column, row)] as number) * result[column];
      }
      result[row] = sum / (this._lower[packedIndex(row, row)] as number);
    }
    return finishSolveOutput(result, copyTo);
  }

  solveMatrix(matrix: MatrixInput): DenseMatrix {
    const data = readMatrixInput(matrix, "matrix");
    if (data.rows !== this.size) {
      throw new RangeError("right-hand side rows must match the factorization");
    }
    const values = new Float64Array(this.size * data.columns);
    for (let column = 0; column < data.columns; column++) {
      const rhs = new Float64Array(this.size);
      for (let row = 0; row < this.size; row++) {
        rhs[row] = data.values[row * data.columns + column] as number;
      }
      const solution = this.solve(rhs);
      for (let row = 0; row < this.size; row++) {
        values[row * data.columns + column] = solution[row] as number;
      }
    }
    return new DenseMatrix(this.size, data.columns, values);
  }

  inverse(): DenseMatrix {
    return this.solveMatrix(DenseMatrix.identity(this.size));
  }

  determinant(): number {
    let product = 1;
    for (let index = 0; index < this.size; index++) {
      const value = this._lower[packedIndex(index, index)] as number;
      product *= value * value;
    }
    return product;
  }

  logDeterminant(): number {
    let sum = 0;
    for (let index = 0; index < this.size; index++) {
      sum += 2 * Math.log(this._lower[packedIndex(index, index)] as number);
    }
    return sum;
  }

  residual(
    matrix: MatrixInput,
    b: ArrayLike<number>,
    x: ArrayLike<number>,
  ): number {
    const data = readMatrixInput(matrix, "A");
    if (data.rows !== this.size || data.columns !== this.size) {
      throw new RangeError("matrix dimensions must match the factorization");
    }
    return residualOf(matrix, b, x);
  }

  validate(): true | string {
    if (this.rows !== this.size || this.columns !== this.size) {
      return "rows and columns must equal size";
    }
    if (!Number.isInteger(this.size) || this.size < 0) {
      return "size must be a non-negative integer";
    }
    if (this._lower.length !== packedLength(this.size)) {
      return "lower storage length mismatch";
    }
    for (let index = 0; index < this._lower.length; index++) {
      if (!Number.isFinite(this._lower[index])) {
        return `entry at flat index ${index} must be finite`;
      }
    }
    for (let index = 0; index < this.size; index++) {
      if (!((this._lower[packedIndex(index, index)] as number) > 0)) {
        return `diagonal ${index} must be positive`;
      }
    }
    return true;
  }

  serialize(): string {
    return serializeRecord("CholeskyFactorization", {
      rows: this.rows,
      columns: this.columns,
      tolerance: this.tolerance,
      symmetryTolerance: this.symmetryTolerance,
      lower: serializeNumbers(this._lower),
    });
  }

  static deserialize(json: unknown): CholeskyFactorization {
    const record = parseSerialized(json, "CholeskyFactorization");
    const rows = readSerializedDimension(record, "rows");
    const columns = readSerializedDimension(record, "columns");
    if (rows !== columns) {
      throw new TypeError("serialized Cholesky matrix must be square");
    }
    const tolerance = resolveNonNegative(
      record.tolerance,
      "tolerance",
      0,
    );
    const symmetryTolerance = resolveNonNegative(
      record.symmetryTolerance,
      "symmetryTolerance",
      0,
    );
    const lower = readSerializedNumbers(
      record,
      "lower",
      packedLength(rows),
    );
    const instance = Object.assign(
      Object.create(CholeskyFactorization.prototype) as object,
      {
        rows,
        columns,
        size: rows,
        tolerance,
        symmetryTolerance,
        _lower: lower,
      },
    ) as unknown as CholeskyFactorization;
    const valid = instance.validate();
    if (valid !== true) {
      throw new TypeError(`invalid serialized CholeskyFactorization: ${valid}`);
    }
    return instance;
  }
}
