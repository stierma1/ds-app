import { parseSerialized, serializeRecord } from "../core/index.ts";
import { DenseMatrix } from "./dense.ts";
import { SingularMatrixError } from "./errors.ts";
import {
  defaultTolerance,
  finishSolveOutput,
  prepareSolveOutput,
  readMatrixInput,
  residualOf,
} from "./linalg.ts";
import type { MatrixInput } from "./linalg.ts";
import {
  assertFiniteVector,
  finishMatvecOutput,
  prepareMatvecOutput,
  readSerializedDimension,
  readSerializedIndexArray,
  readSerializedNumbers,
  serializeNumbers,
} from "./support.ts";

export interface QROptions {
  /** Use column pivoting for rank-revealing QR; default false. */
  columnPivoting?: boolean;
  /** Override the diagonal threshold used by rank and solve; default scaled epsilon. */
  rankTolerance?: number;
}

function resolveTolerance(value: unknown): number | undefined {
  if (value === undefined || value === null) {
    return undefined;
  }
  if (typeof value !== "number" || !Number.isFinite(value)) {
    throw new TypeError("rankTolerance must be a finite number");
  }
  if (value < 0) {
    throw new RangeError("rankTolerance must be non-negative");
  }
  return value;
}

function permutationSign(permutation: Int32Array): number {
  let parity = 0;
  for (let index = 0; index < permutation.length; index++) {
    for (let other = index + 1; other < permutation.length; other++) {
      if ((permutation[index] as number) > (permutation[other] as number)) {
        parity ^= 1;
      }
    }
  }
  return parity === 0 ? 1 : -1;
}

function stableNorm(
  values: Float64Array,
  startRow: number,
  column: number,
  columns: number,
  rows: number,
): number {
  let scale = 0;
  let sumSquares = 1;
  for (let row = startRow; row < rows; row++) {
    const magnitude = Math.abs(values[row * columns + column] as number);
    if (magnitude === 0) {
      continue;
    }
    if (scale < magnitude) {
      const ratio = scale / magnitude;
      sumSquares = 1 + sumSquares * ratio * ratio;
      scale = magnitude;
    } else {
      const ratio = magnitude / scale;
      sumSquares += ratio * ratio;
    }
  }
  return scale * Math.sqrt(sumSquares);
}

/**
 * Reusable Householder QR factorization, optionally with column pivoting.
 * For an `m × n` matrix with `k = min(m, n)`, the thin factors satisfy
 * `A[:, perm] = Q R` where `Q` is `m × m` (or `m × k` thin) and `R` is
 * upper trapezoidal.
 */
export class QRFactorization {
  readonly rows: number;
  readonly columns: number;
  readonly rank: number;
  readonly columnPivoting: boolean;
  readonly rankTolerance: number | undefined;
  private readonly _qr: Float64Array;
  private readonly _tau: Float64Array;
  private readonly _perm: Int32Array;

  constructor(matrix: MatrixInput, options: QROptions = {}) {
    const data = readMatrixInput(matrix, "matrix");
    const m = data.rows;
    const n = data.columns;
    const k = Math.min(m, n);
    this.rows = m;
    this.columns = n;
    this.columnPivoting = options.columnPivoting ?? false;
    if (typeof this.columnPivoting !== "boolean") {
      throw new TypeError("columnPivoting must be a boolean");
    }
    this.rankTolerance = resolveTolerance(options.rankTolerance);
    const qr = new Float64Array(data.values);
    const tau = new Float64Array(k);
    const perm = new Int32Array(n);
    for (let index = 0; index < n; index++) {
      perm[index] = index;
    }
    for (let column = 0; column < k; column++) {
      if (this.columnPivoting) {
        let bestColumn = column;
        let bestNorm = stableNorm(qr, column, column, n, m);
        for (let candidate = column + 1; candidate < n; candidate++) {
          const norm = stableNorm(qr, column, candidate, n, m);
          if (norm > bestNorm) {
            bestNorm = norm;
            bestColumn = candidate;
          }
        }
        if (bestColumn !== column) {
          for (let row = 0; row < m; row++) {
            const base = row * n;
            const temporary = qr[base + column] as number;
            qr[base + column] = qr[base + bestColumn] as number;
            qr[base + bestColumn] = temporary;
          }
          const temporary = perm[column] as number;
          perm[column] = perm[bestColumn] as number;
          perm[bestColumn] = temporary;
        }
      }
      const norm = stableNorm(qr, column, column, n, m);
      if (norm === 0 || column === m - 1) {
        tau[column] = 0;
        continue;
      }
      const x0 = qr[column * n + column] as number;
      const alpha = x0 >= 0 ? -norm : norm;
      const v0 = x0 - alpha;
      let vScale = Math.abs(v0);
      for (let row = column + 1; row < m; row++) {
        const magnitude = Math.abs(qr[row * n + column] as number);
        if (magnitude > vScale) {
          vScale = magnitude;
        }
      }
      if (vScale === 0) {
        tau[column] = 0;
        continue;
      }
      const normalizedV0 = v0 / vScale;
      let vNormSquared = normalizedV0 * normalizedV0;
      for (let row = column + 1; row < m; row++) {
        const normalized = (qr[row * n + column] as number) / vScale;
        vNormSquared += normalized * normalized;
      }
      const tauValue = (2 * normalizedV0 * normalizedV0) / vNormSquared;
      tau[column] = tauValue;
      qr[column * n + column] = alpha;
      for (let row = column + 1; row < m; row++) {
        qr[row * n + column] =
          ((qr[row * n + column] as number) / vScale) / normalizedV0;
      }
      for (let target = column + 1; target < n; target++) {
        let dotValue = qr[column * n + target] as number;
        for (let row = column + 1; row < m; row++) {
          dotValue +=
            (qr[row * n + column] as number) *
            (qr[row * n + target] as number);
        }
        const scale = tauValue * dotValue;
        qr[column * n + target] =
          (qr[column * n + target] as number) - scale;
        for (let row = column + 1; row < m; row++) {
          qr[row * n + target] =
            (qr[row * n + target] as number) -
            scale * (qr[row * n + column] as number);
        }
      }
    }
    this._qr = qr;
    this._tau = tau;
    this._perm = perm;
    this.rank = this.rankOf(undefined);
  }

  static fromMatrix(matrix: MatrixInput, options?: QROptions): QRFactorization {
    return new QRFactorization(matrix, options);
  }

  static decompose(matrix: MatrixInput, options?: QROptions): QRFactorization {
    return new QRFactorization(matrix, options);
  }

  private resolvedTolerance(tolerance: number | undefined): number {
    const explicit = resolveTolerance(tolerance);
    if (explicit !== undefined) {
      return explicit;
    }
    if (this.rankTolerance !== undefined) {
      return this.rankTolerance;
    }
    const k = Math.min(this.rows, this.columns);
    let maximum = 0;
    for (let index = 0; index < k; index++) {
      const magnitude = Math.abs(this._qr[index * this.columns + index] as number);
      if (magnitude > maximum) {
        maximum = magnitude;
      }
    }
    return defaultTolerance(this.rows, this.columns, maximum);
  }

  private diagonal(row: number): number {
    return this._qr[row * this.columns + row] as number;
  }

  private rankOf(tolerance: number | undefined): number {
    const threshold = this.resolvedTolerance(tolerance);
    const k = Math.min(this.rows, this.columns);
    let count = 0;
    for (let index = 0; index < k; index++) {
      if (Math.abs(this.diagonal(index)) > threshold) {
        count++;
      }
    }
    return count;
  }

  rankEstimate(tolerance?: number): number {
    return this.rankOf(tolerance);
  }

  permutation(): Int32Array {
    return this._perm.slice();
  }

  /** Full `m × m` orthogonal factor `Q`. */
  q(): DenseMatrix {
    const m = this.rows;
    const values = new Float64Array(m * m);
    for (let index = 0; index < m; index++) {
      values[index * m + index] = 1;
    }
    const k = Math.min(this.rows, this.columns);
    for (let column = k - 1; column >= 0; column--) {
      const tau = this._tau[column] as number;
      if (tau === 0) {
        continue;
      }
      const qrBase = column;
      for (let target = 0; target < m; target++) {
        let dotValue = values[column * m + target] as number;
        for (let row = column + 1; row < m; row++) {
          dotValue +=
            (this._qr[row * this.columns + qrBase] as number) *
            (values[row * m + target] as number);
        }
        const scale = tau * dotValue;
        values[column * m + target] =
          (values[column * m + target] as number) - scale;
        for (let row = column + 1; row < m; row++) {
          values[row * m + target] =
            (values[row * m + target] as number) -
            scale * (this._qr[row * this.columns + qrBase] as number);
        }
      }
    }
    return new DenseMatrix(m, m, values);
  }

  /** Thin `m × k` orthogonal factor. */
  thinQ(): DenseMatrix {
    const m = this.rows;
    const k = Math.min(this.rows, this.columns);
    const values = new Float64Array(m * k);
    for (let index = 0; index < k; index++) {
      values[index * k + index] = 1;
    }
    for (let column = k - 1; column >= 0; column--) {
      const tau = this._tau[column] as number;
      if (tau === 0) {
        continue;
      }
      for (let target = 0; target < k; target++) {
        let dotValue = values[column * k + target] as number;
        for (let row = column + 1; row < m; row++) {
          dotValue +=
            (this._qr[row * this.columns + column] as number) *
            (values[row * k + target] as number);
        }
        const scale = tau * dotValue;
        values[column * k + target] =
          (values[column * k + target] as number) - scale;
        for (let row = column + 1; row < m; row++) {
          values[row * k + target] =
            (values[row * k + target] as number) -
            scale * (this._qr[row * this.columns + column] as number);
        }
      }
    }
    return new DenseMatrix(m, k, values);
  }

  /** Full `m × n` upper trapezoidal factor `R`. */
  r(): DenseMatrix {
    const m = this.rows;
    const n = this.columns;
    const k = Math.min(m, n);
    const values = new Float64Array(m * n);
    for (let row = 0; row < k; row++) {
      for (let column = row; column < n; column++) {
        values[row * n + column] =
          this._qr[row * n + column] as number;
      }
    }
    return new DenseMatrix(m, n, values);
  }

  /** Thin `k × n` upper trapezoidal factor. */
  thinR(): DenseMatrix {
    const k = Math.min(this.rows, this.columns);
    const n = this.columns;
    const values = new Float64Array(k * n);
    for (let row = 0; row < k; row++) {
      for (let column = row; column < n; column++) {
        values[row * n + column] =
          this._qr[row * n + column] as number;
      }
    }
    return new DenseMatrix(k, n, values);
  }

  applyQ(x: ArrayLike<number>, out?: Float64Array): Float64Array {
    assertFiniteVector(x, this.rows, "x");
    const { result, copyTo } = prepareMatvecOutput(x, out, this.rows);
    result.set(x as ArrayLike<number>);
    const k = Math.min(this.rows, this.columns);
    for (let column = k - 1; column >= 0; column--) {
      const tau = this._tau[column] as number;
      if (tau === 0) {
        continue;
      }
      let dotValue = result[column] as number;
      for (let row = column + 1; row < this.rows; row++) {
        dotValue +=
          (this._qr[row * this.columns + column] as number) *
          (result[row] as number);
      }
      const scale = tau * dotValue;
      result[column] = (result[column] as number) - scale;
      for (let row = column + 1; row < this.rows; row++) {
        result[row] =
          (result[row] as number) -
          scale * (this._qr[row * this.columns + column] as number);
      }
    }
    return finishMatvecOutput(result, copyTo);
  }

  applyQt(x: ArrayLike<number>, out?: Float64Array): Float64Array {
    assertFiniteVector(x, this.rows, "x");
    const { result, copyTo } = prepareMatvecOutput(x, out, this.rows);
    result.set(x as ArrayLike<number>);
    const k = Math.min(this.rows, this.columns);
    for (let column = 0; column < k; column++) {
      const tau = this._tau[column] as number;
      if (tau === 0) {
        continue;
      }
      let dotValue = result[column] as number;
      for (let row = column + 1; row < this.rows; row++) {
        dotValue +=
          (this._qr[row * this.columns + column] as number) *
          (result[row] as number);
      }
      const scale = tau * dotValue;
      result[column] = (result[column] as number) - scale;
      for (let row = column + 1; row < this.rows; row++) {
        result[row] =
          (result[row] as number) -
          scale * (this._qr[row * this.columns + column] as number);
      }
    }
    return finishMatvecOutput(result, copyTo);
  }

  applyQMatrix(matrix: MatrixInput): DenseMatrix {
    const data = readMatrixInput(matrix, "matrix");
    if (data.rows !== this.rows) {
      throw new RangeError("matrix rows must match the factorization");
    }
    const values = new Float64Array(this.rows * data.columns);
    for (let column = 0; column < data.columns; column++) {
      const vector = new Float64Array(this.rows);
      for (let row = 0; row < this.rows; row++) {
        vector[row] = data.values[row * data.columns + column] as number;
      }
      const transformed = this.applyQ(vector);
      for (let row = 0; row < this.rows; row++) {
        values[row * data.columns + column] = transformed[row] as number;
      }
    }
    return new DenseMatrix(this.rows, data.columns, values);
  }

  solve(b: ArrayLike<number>, out?: Float64Array): Float64Array {
    const n = this.columns;
    if (this.rows < n) {
      throw new RangeError("QR solve requires rows >= columns");
    }
    assertFiniteVector(b, this.rows, "b");
    const threshold = this.resolvedTolerance(undefined);
    for (let index = 0; index < n; index++) {
      if (Math.abs(this.diagonal(index)) <= threshold) {
        throw new SingularMatrixError(
          `matrix is rank deficient at diagonal ${index}`,
        );
      }
    }
    const transformed = this.applyQt(b);
    const permuted = new Float64Array(n);
    for (let row = n - 1; row >= 0; row--) {
      let sum = transformed[row] as number;
      for (let column = row + 1; column < n; column++) {
        sum -=
          (this._qr[row * n + column] as number) * permuted[column];
      }
      permuted[row] = sum / this.diagonal(row);
    }
    const { result, copyTo } = prepareSolveOutput(b, out, n);
    if (this.columnPivoting) {
      for (let index = 0; index < n; index++) {
        result[this._perm[index] as number] = permuted[index] as number;
      }
    } else {
      result.set(permuted);
    }
    return finishSolveOutput(result, copyTo);
  }

  leastSquares(b: ArrayLike<number>, out?: Float64Array): Float64Array {
    return this.solve(b, out);
  }

  solveMatrix(matrix: MatrixInput): DenseMatrix {
    if (this.rows < this.columns) {
      throw new RangeError("QR solve requires rows >= columns");
    }
    const data = readMatrixInput(matrix, "matrix");
    if (data.rows !== this.rows) {
      throw new RangeError("right-hand side rows must match the factorization");
    }
    const values = new Float64Array(this.columns * data.columns);
    for (let column = 0; column < data.columns; column++) {
      const rhs = new Float64Array(this.rows);
      for (let row = 0; row < this.rows; row++) {
        rhs[row] = data.values[row * data.columns + column] as number;
      }
      const solution = this.solve(rhs);
      for (let row = 0; row < this.columns; row++) {
        values[row * data.columns + column] = solution[row] as number;
      }
    }
    return new DenseMatrix(this.columns, data.columns, values);
  }

  determinant(): number {
    if (this.rows !== this.columns) {
      throw new RangeError("determinant requires a square matrix");
    }
    let product = this.columnPivoting ? permutationSign(this._perm) : 1;
    let reflections = 0;
    for (let index = 0; index < this._tau.length; index++) {
      if ((this._tau[index] as number) !== 0) {
        reflections++;
      }
    }
    if (reflections % 2 === 1) {
      product = -product;
    }
    for (let index = 0; index < this.rows; index++) {
      product *= this.diagonal(index);
    }
    return product;
  }

  residual(
    matrix: MatrixInput,
    b: ArrayLike<number>,
    x: ArrayLike<number>,
  ): number {
    const data = readMatrixInput(matrix, "A");
    if (data.rows !== this.rows || data.columns !== this.columns) {
      throw new RangeError("matrix dimensions must match the factorization");
    }
    return residualOf(matrix, b, x);
  }

  validate(): true | string {
    if (!Number.isInteger(this.rows) || this.rows < 0) {
      return "rows must be a non-negative integer";
    }
    if (!Number.isInteger(this.columns) || this.columns < 0) {
      return "columns must be a non-negative integer";
    }
    if (this._qr.length !== this.rows * this.columns) {
      return "QR storage length mismatch";
    }
    const k = Math.min(this.rows, this.columns);
    if (this._tau.length !== k) {
      return "tau length mismatch";
    }
    if (this._perm.length !== this.columns) {
      return "permutation length mismatch";
    }
    for (let index = 0; index < this._qr.length; index++) {
      if (!Number.isFinite(this._qr[index])) {
        return `entry at flat index ${index} must be finite`;
      }
    }
    for (let index = 0; index < this._tau.length; index++) {
      if (!Number.isFinite(this._tau[index]) || (this._tau[index] as number) < 0) {
        return `tau[${index}] must be a non-negative finite number`;
      }
    }
    const seen = new Uint8Array(this.columns);
    for (let index = 0; index < this._perm.length; index++) {
      const value = this._perm[index] as number;
      if (!Number.isInteger(value) || value < 0 || value >= this.columns) {
        return `permutation[${index}] is out of range`;
      }
      if (seen[value] === 1) {
        return "permutation contains duplicates";
      }
      seen[value] = 1;
    }
    return true;
  }

  serialize(): string {
    return serializeRecord("QRFactorization", {
      rows: this.rows,
      columns: this.columns,
      columnPivoting: this.columnPivoting,
      rankTolerance: this.rankTolerance ?? null,
      qr: serializeNumbers(this._qr),
      tau: serializeNumbers(this._tau),
      permutation: Array.from(this._perm),
    });
  }

  static deserialize(json: unknown): QRFactorization {
    const record = parseSerialized(json, "QRFactorization");
    const rows = readSerializedDimension(record, "rows");
    const columns = readSerializedDimension(record, "columns");
    const columnPivoting = readBoolean(record, "columnPivoting");
    const rankTolerance = resolveTolerance(record.rankTolerance);
    const k = Math.min(rows, columns);
    const qr = readSerializedNumbers(record, "qr", rows * columns);
    const tau = readSerializedNumbers(record, "tau", k);
    const rawPermutation = record.permutation;
    if (!Array.isArray(rawPermutation)) {
      throw new TypeError("permutation must be an array");
    }
    const permutation = readSerializedIndexArray(record, "permutation", columns);
    const instance = Object.assign(
      Object.create(QRFactorization.prototype) as object,
      {
        rows,
        columns,
        rankTolerance,
        columnPivoting,
        _qr: qr,
        _tau: tau,
        _perm: permutation,
      },
    ) as unknown as QRFactorization;
    const valid = instance.validate();
    if (valid !== true) {
      throw new TypeError(`invalid serialized QRFactorization: ${valid}`);
    }
    (instance as { rank: number }).rank = instance.rankEstimate();
    return instance;
  }
}

function readBoolean(record: Record<string, unknown>, key: string): boolean {
  const value = record[key];
  if (typeof value !== "boolean") {
    throw new TypeError(`${key} must be a boolean`);
  }
  return value;
}
