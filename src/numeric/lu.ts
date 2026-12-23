import { parseSerialized, serializeRecord } from "../core/index.ts";
import { DenseMatrix } from "./dense.ts";
import { SingularMatrixError } from "./errors.ts";
import {
  finishSolveOutput,
  prepareSolveOutput,
  readMatrixInput,
  requireSquare,
  residualOf,
} from "./linalg.ts";
import type { MatrixInput } from "./linalg.ts";
import {
  assertFiniteVector,
  readSerializedDimension,
  readSerializedIndexArray,
  readSerializedNumbers,
  serializeNumbers,
} from "./support.ts";

export interface LUOptions {
  /** Absolute pivot threshold; zero (default) treats only an exact zero pivot as singular. */
  tolerance?: number;
}

function resolveTolerance(value: unknown): number {
  if (value === undefined) {
    return 0;
  }
  if (typeof value !== "number" || !Number.isFinite(value)) {
    throw new TypeError("tolerance must be a finite number");
  }
  if (value < 0) {
    throw new RangeError("tolerance must be non-negative");
  }
  return value;
}

function permutationSign(pivot: Int32Array): number {
  let swaps = 0;
  for (let index = 0; index < pivot.length; index++) {
    for (let other = index + 1; other < pivot.length; other++) {
      if ((pivot[index] as number) > (pivot[other] as number)) {
        swaps++;
      }
    }
  }
  return swaps % 2 === 0 ? 1 : -1;
}

/**
 * Reusable LU factorization `P A = L U` computed with partial pivoting.
 * `L` is unit lower triangular and `U` is upper triangular; the source matrix is
 * not retained.
 */
export class LUFactorization {
  readonly rows: number;
  readonly columns: number;
  readonly size: number;
  readonly tolerance: number;
  private readonly _lu: Float64Array;
  private readonly _pivot: Int32Array;
  private readonly _sign: number;

  constructor(matrix: MatrixInput, options: LUOptions = {}) {
    this.tolerance = resolveTolerance(options.tolerance);
    const data = readMatrixInput(matrix, "matrix");
    const n = requireSquare(data, "matrix");
    this.rows = n;
    this.columns = n;
    this.size = n;
    const lu = new Float64Array(data.values);
    const pivot = new Int32Array(n);
    for (let index = 0; index < n; index++) {
      pivot[index] = index;
    }
    for (let column = 0; column < n; column++) {
      let bestRow = column;
      let bestValue = Math.abs(lu[column * n + column] as number);
      for (let row = column + 1; row < n; row++) {
        const magnitude = Math.abs(lu[row * n + column] as number);
        if (magnitude > bestValue) {
          bestValue = magnitude;
          bestRow = row;
        }
      }
      if (bestValue <= this.tolerance) {
        throw new SingularMatrixError(
          `matrix is singular at column ${column} (pivot ${bestValue})`,
        );
      }
      if (bestRow !== column) {
        for (let k = 0; k < n; k++) {
          const temporary = lu[column * n + k] as number;
          lu[column * n + k] = lu[bestRow * n + k] as number;
          lu[bestRow * n + k] = temporary;
        }
        const pivotTemporary = pivot[column] as number;
        pivot[column] = pivot[bestRow] as number;
        pivot[bestRow] = pivotTemporary;
      }
      const diagonal = lu[column * n + column] as number;
      for (let row = column + 1; row < n; row++) {
        const factor = (lu[row * n + column] as number) / diagonal;
        lu[row * n + column] = factor;
        if (factor === 0) {
          continue;
        }
        const rowBase = row * n;
        const columnBase = column * n;
        for (let k = column + 1; k < n; k++) {
          lu[rowBase + k] =
            (lu[rowBase + k] as number) - factor * (lu[columnBase + k] as number);
        }
      }
    }
    this._lu = lu;
    this._pivot = pivot;
    this._sign = permutationSign(pivot);
  }

  static fromMatrix(matrix: MatrixInput, options?: LUOptions): LUFactorization {
    return new LUFactorization(matrix, options);
  }

  static decompose(matrix: MatrixInput, options?: LUOptions): LUFactorization {
    return new LUFactorization(matrix, options);
  }

  /** Sign of the row permutation applied before elimination. */
  get sign(): number {
    return this._sign;
  }

  /** Copy of the row permutation `P`: row `i` of `P A` is row `pivot[i]` of `A`. */
  permutation(): Int32Array {
    return this._pivot.slice();
  }

  lower(): DenseMatrix {
    const n = this.size;
    const values = new Float64Array(n * n);
    for (let row = 0; row < n; row++) {
      values[row * n + row] = 1;
      for (let column = 0; column < row; column++) {
        values[row * n + column] = this._lu[row * n + column] as number;
      }
    }
    return new DenseMatrix(n, n, values);
  }

  upper(): DenseMatrix {
    const n = this.size;
    const values = new Float64Array(n * n);
    for (let row = 0; row < n; row++) {
      for (let column = row; column < n; column++) {
        values[row * n + column] = this._lu[row * n + column] as number;
      }
    }
    return new DenseMatrix(n, n, values);
  }

  permuted(matrix: MatrixInput = DenseMatrix.identity(this.size)): DenseMatrix {
    const data = readMatrixInput(matrix, "matrix");
    if (data.rows !== this.size || data.columns !== this.size) {
      throw new RangeError("matrix dimensions must match the factorization");
    }
    const values = new Float64Array(this.size * this.size);
    for (let row = 0; row < this.size; row++) {
      const source = this._pivot[row] as number;
      values.set(
        data.values.subarray(source * this.size, (source + 1) * this.size),
        row * this.size,
      );
    }
    return new DenseMatrix(this.size, this.size, values);
  }

  solve(b: ArrayLike<number>, out?: Float64Array): Float64Array {
    assertFiniteVector(b, this.size, "b");
    const { result, copyTo } = prepareSolveOutput(b, out, this.size);
    const n = this.size;
    const temporary = new Float64Array(n);
    for (let row = 0; row < n; row++) {
      let sum = b[this._pivot[row] as number] as number;
      for (let column = 0; column < row; column++) {
        sum -= (this._lu[row * n + column] as number) * temporary[column];
      }
      temporary[row] = sum;
    }
    for (let row = n - 1; row >= 0; row--) {
      let sum = temporary[row] as number;
      for (let column = row + 1; column < n; column++) {
        sum -= (this._lu[row * n + column] as number) * result[column];
      }
      result[row] = sum / (this._lu[row * n + row] as number);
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
    let product = this._sign;
    for (let index = 0; index < this.size; index++) {
      product *= this._lu[index * this.size + index] as number;
    }
    return product;
  }

  logDeterminant(): number {
    let sum = 0;
    for (let index = 0; index < this.size; index++) {
      sum += Math.log(Math.abs(this._lu[index * this.size + index] as number));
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
    if (this._lu.length !== this.size * this.size) {
      return "LU storage length mismatch";
    }
    if (this._pivot.length !== this.size) {
      return "pivot length mismatch";
    }
    const seen = new Uint8Array(this.size);
    for (let index = 0; index < this.size; index++) {
      const value = this._pivot[index] as number;
      if (!Number.isInteger(value) || value < 0 || value >= this.size) {
        return `pivot[${index}] is out of range`;
      }
      if (seen[value] === 1) {
        return "pivot is not a permutation";
      }
      seen[value] = 1;
      if (!Number.isFinite(this._lu[index * this.size + index])) {
        return `diagonal ${index} must be finite`;
      }
      if (Math.abs(this._lu[index * this.size + index] as number) <= this.tolerance) {
        return `diagonal ${index} is zero`;
      }
    }
    for (let index = 0; index < this._lu.length; index++) {
      if (!Number.isFinite(this._lu[index])) {
        return `entry at flat index ${index} must be finite`;
      }
    }
    return true;
  }

  serialize(): string {
    return serializeRecord("LUFactorization", {
      rows: this.rows,
      columns: this.columns,
      tolerance: this.tolerance,
      lu: serializeNumbers(this._lu),
      pivot: Array.from(this._pivot),
    });
  }

  static deserialize(json: unknown): LUFactorization {
    const record = parseSerialized(json, "LUFactorization");
    const rows = readSerializedDimension(record, "rows");
    const columns = readSerializedDimension(record, "columns");
    if (rows !== columns) {
      throw new TypeError("serialized LU matrix must be square");
    }
    const tolerance = record.tolerance === undefined
      ? 0
      : resolveTolerance(record.tolerance);
    const lu = readSerializedNumbers(
      record,
      "lu",
      rows * columns,
    );
    if (!Array.isArray(record.pivot)) {
      throw new TypeError("pivot must be an array");
    }
    const pivot = readSerializedIndexArray(record, "pivot", rows);
    const instance = Object.assign(
      Object.create(LUFactorization.prototype) as object,
      {
        rows,
        columns,
        size: rows,
        tolerance,
        _lu: lu,
        _pivot: pivot,
        _sign: permutationSign(pivot),
      },
    ) as unknown as LUFactorization;
    const valid = instance.validate();
    if (valid !== true) {
      throw new TypeError(`invalid serialized LUFactorization: ${valid}`);
    }
    return instance;
  }
}
