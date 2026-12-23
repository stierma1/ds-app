import {
  SeededRandom,
  UnsupportedError,
  parseSerialized,
  readString,
  serializeRecord,
} from "../core/index.ts";
import { Complex } from "./complex.ts";
import { DenseMatrix } from "./dense.ts";
import { NotSymmetricMatrixError } from "./errors.ts";
import { SchurDecomposition, complexSchurData } from "./schur.ts";
import { SVDFactorization } from "./svd.ts";
import { SymmetricEigen } from "./symmetric-eigen.ts";
import {
  isSymmetricData,
  norm2,
  readMatrixInput,
} from "./linalg.ts";
import type { MatrixInput } from "./linalg.ts";
import {
  assertDimension,
  assertFiniteVector,
  isArrayLike,
  readSerializedDimension,
  readSerializedNumbers,
  serializeNumbers,
} from "./support.ts";

export type KrylovMode = "auto" | "arnoldi" | "lanczos";
export type SolveStatus =
  | "converged"
  | "maxIterations"
  | "breakdown"
  | "stagnated";

export interface KrylovOptions {
  start?: ArrayLike<number>;
  dimension?: number;
  mode?: KrylovMode;
  reorthogonalize?: boolean;
  breakdownTolerance?: number;
  symmetryTolerance?: number;
  symmetric?: boolean;
  /** Seed for the default deterministic start vector; default 0x39. */
  seed?: number;
}

export interface RealRitzPair {
  readonly value: number;
  readonly vector: Float64Array;
  readonly residual: number;
}

export interface ComplexRitzPair {
  readonly value: Complex;
  readonly vector: Complex[];
  readonly residual: number;
}

export interface GmresState {
  readonly solution: Float64Array;
  readonly coefficients: Float64Array;
  readonly residual: number;
  readonly absoluteResidual: number;
  readonly iterations: number;
  readonly status: SolveStatus;
}

function isNumericMatrix(value: unknown): value is {
  rows: number;
  columns: number;
  format?: string;
  get(row: number, column: number): number;
  matvec(x: ArrayLike<number>, out?: Float64Array): Float64Array;
  validate?: () => true | string;
} {
  return (
    value !== null &&
    typeof value === "object" &&
    typeof (value as { rows?: unknown }).rows === "number" &&
    typeof (value as { columns?: unknown }).columns === "number" &&
    typeof (value as { get?: unknown }).get === "function" &&
    typeof (value as { matvec?: unknown }).matvec === "function"
  );
}

function resolveMode(value: unknown): KrylovMode {
  if (value === undefined) {
    return "auto";
  }
  if (value !== "auto" && value !== "arnoldi" && value !== "lanczos") {
    throw new TypeError('mode must be "auto", "arnoldi", or "lanczos"');
  }
  return value;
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

function resolveBoolean(value: unknown, name: string, fallback: boolean): boolean {
  if (value === undefined) {
    return fallback;
  }
  if (typeof value !== "boolean") {
    throw new TypeError(`${name} must be a boolean`);
  }
  return value;
}

function columnDot(
  basis: Float64Array,
  rows: number,
  column: number,
  vector: ArrayLike<number>,
): number {
  let sum = 0;
  const base = column * rows;
  for (let row = 0; row < rows; row++) {
    sum += (basis[base + row] as number) * (vector[row] as number);
  }
  return sum;
}

function subtractColumn(
  basis: Float64Array,
  rows: number,
  column: number,
  factor: number,
  vector: Float64Array,
): void {
  const base = column * rows;
  for (let row = 0; row < rows; row++) {
    vector[row] = (vector[row] as number) - factor * (basis[base + row] as number);
  }
}

function projectVector(
  basis: Float64Array,
  rows: number,
  dimension: number,
  coefficients: ArrayLike<number>,
): Float64Array {
  const result = new Float64Array(rows);
  for (let column = 0; column < dimension; column++) {
    const coefficient = coefficients[column] as number;
    if (coefficient === 0) {
      continue;
    }
    const base = column * rows;
    for (let row = 0; row < rows; row++) {
      result[row] =
        (result[row] as number) + coefficient * (basis[base + row] as number);
    }
  }
  return result;
}

function projectComplexVector(
  basis: Float64Array,
  rows: number,
  dimension: number,
  coefficients: Complex[],
): Complex[] {
  const result: Complex[] = [];
  for (let row = 0; row < rows; row++) {
    result.push(new Complex(0, 0));
  }
  for (let column = 0; column < dimension; column++) {
    const coefficient = coefficients[column] as Complex;
    if (coefficient.real === 0 && coefficient.imaginary === 0) {
      continue;
    }
    const base = column * rows;
    for (let row = 0; row < rows; row++) {
      const real = (basis[base + row] as number) * coefficient.real;
      const imaginary = (basis[base + row] as number) * coefficient.imaginary;
      const previous = result[row] as Complex;
      result[row] = new Complex(previous.real + real, previous.imaginary + imaginary);
    }
  }
  return result;
}

/**
 * Stored Krylov subspace with an orthonormal Arnoldi or Lanczos basis, the
 * projected Hessenberg (or tridiagonal) matrix, Ritz pairs, and a GMRES
 * least-squares state built from the initial vector.
 */
export class KrylovSubspace {
  readonly rows: number;
  readonly requestedDimension: number;
  readonly dimension: number;
  readonly mode: "arnoldi" | "lanczos";
  readonly breakdown: boolean;
  readonly reorthogonalize: boolean;
  readonly breakdownTolerance: number;
  private readonly _basis: Float64Array;
  private readonly _h: Float64Array;
  private readonly _beta: number;

  constructor(matrix: MatrixInput, options?: KrylovOptions);
  constructor(matrix: MatrixInput, dimension: number, options?: KrylovOptions);
  constructor(
    matrix: MatrixInput,
    start: ArrayLike<number>,
    dimension?: number,
    options?: KrylovOptions,
  );
  constructor(
    matrix: MatrixInput,
    optionsOrStart: KrylovOptions | ArrayLike<number> | number = {},
    dimensionOrOptions?: number | KrylovOptions,
    maybeOptions?: KrylovOptions,
  ) {
    let options: KrylovOptions;
    if (isArrayLike(optionsOrStart)) {
      options = { ...(maybeOptions ?? {}), start: optionsOrStart };
      if (typeof dimensionOrOptions === "number") {
        options.dimension = dimensionOrOptions;
      } else if (
        dimensionOrOptions !== null &&
        typeof dimensionOrOptions === "object" &&
        !Array.isArray(dimensionOrOptions)
      ) {
        options = { ...options, ...(dimensionOrOptions as KrylovOptions) };
      }
    } else if (typeof optionsOrStart === "number") {
      options = {
        ...(dimensionOrOptions !== null && typeof dimensionOrOptions === "object"
          ? (dimensionOrOptions as KrylovOptions)
          : {}),
        ...(maybeOptions ?? {}),
        dimension: optionsOrStart,
      };
    } else {
      options = optionsOrStart ?? {};
    }
    let numeric:
      | {
          rows: number;
          columns: number;
          format?: string;
          get(row: number, column: number): number;
          matvec(x: ArrayLike<number>, out?: Float64Array): Float64Array;
          validate?: () => true | string;
        }
      | undefined;
    let denseValues: Float64Array | undefined;
    let n = 0;
    if (isNumericMatrix(matrix)) {
      numeric = matrix;
      n = assertDimension(matrix.rows, "matrix.rows");
      const columns = assertDimension(matrix.columns, "matrix.columns");
      if (n !== columns) {
        throw new RangeError("Krylov subspace requires a square matrix");
      }
      if (typeof matrix.validate === "function") {
        const valid = matrix.validate();
        if (valid !== true) {
          throw new RangeError(`matrix is invalid: ${valid}`);
        }
      }
    } else {
      const data = readMatrixInput(matrix, "matrix");
      if (data.rows !== data.columns) {
        throw new RangeError("Krylov subspace requires a square matrix");
      }
      n = data.rows;
      denseValues = data.values;
    }
    const requestedDimension = options.dimension === undefined
      ? Math.min(n, 32)
      : assertDimension(options.dimension, "dimension");
    if (requestedDimension > n) {
      throw new RangeError("dimension must not exceed the matrix size");
    }
    this.rows = n;
    this.requestedDimension = requestedDimension;
    const requestedMode = resolveMode(options.mode);
    this.reorthogonalize = resolveBoolean(
      options.reorthogonalize,
      "reorthogonalize",
      true,
    );
    this.breakdownTolerance = resolveNonNegative(
      options.breakdownTolerance,
      "breakdownTolerance",
      1e-12,
    );
    const symmetryTolerance = resolveNonNegative(
      options.symmetryTolerance,
      "symmetryTolerance",
      n === 0
        ? 0
        :             64 *
            Number.EPSILON *
            n *
            matrixMagnitude(numeric, denseValues, n),
    );
    const symmetric = options.symmetric;
    if (symmetric !== undefined && typeof symmetric !== "boolean") {
      throw new TypeError("symmetric must be a boolean");
    }
    let resolvedSymmetric: boolean;
    if (requestedMode === "lanczos") {
      resolvedSymmetric = true;
      if (
        symmetric === false ||
        (symmetric !== true &&
          !matrixIsSymmetric(numeric, denseValues, n, symmetryTolerance))
      ) {
        throw new NotSymmetricMatrixError(
          "Lanczos mode requires a symmetric matrix",
        );
      }
    } else if (requestedMode === "arnoldi") {
      resolvedSymmetric = false;
    } else if (symmetric !== undefined) {
      resolvedSymmetric = symmetric;
    } else {
      resolvedSymmetric = matrixIsSymmetric(
        numeric,
        denseValues,
        n,
        symmetryTolerance,
      );
    }
    this.mode = requestedMode === "auto"
      ? resolvedSymmetric
        ? "lanczos"
        : "arnoldi"
      : requestedMode;

    const multiply = (vector: ArrayLike<number>): Float64Array => {
      if (numeric !== undefined) {
        return numeric.matvec(vector);
      }
      const values = denseValues as Float64Array;
      const result = new Float64Array(n);
      for (let row = 0; row < n; row++) {
        let sum = 0;
        const base = row * n;
        for (let column = 0; column < n; column++) {
          sum += (values[base + column] as number) * (vector[column] as number);
        }
        result[row] = sum;
      }
      return result;
    };

    const basisAlloc = new Float64Array(n * requestedDimension);
    const stride = requestedDimension;
    const hAlloc = new Float64Array((requestedDimension + 1) * requestedDimension);
    let startNorm = 0;
    let m = 0;
    let breakdown = false;
    if (requestedDimension > 0) {
      let startVector: Float64Array;
      let defaultStart = false;
      if (options.start === undefined) {
        defaultStart = true;
        const generator = new SeededRandom(options.seed ?? 0x39);
        startVector = new Float64Array(n);
        for (let index = 0; index < n; index++) {
          startVector[index] = generator.next() - 0.5;
        }
      } else {
        assertFiniteVector(options.start, n, "start");
        startVector = new Float64Array(n);
        for (let index = 0; index < n; index++) {
          startVector[index] = options.start[index] as number;
        }
      }
      startNorm = norm2(startVector);
      if (startNorm === 0) {
        if (defaultStart) {
          startVector.fill(0);
          startVector[0] = 1;
          startNorm = 1;
        } else {
          throw new RangeError("start vector must be nonzero");
        }
      }
      for (let row = 0; row < n; row++) {
        basisAlloc[row] = (startVector[row] as number) / startNorm;
      }
      let previousBeta = 0;
      for (let column = 0; column < requestedDimension; column++) {
        const vector = new Float64Array(n);
        const columnBase = column * n;
        for (let row = 0; row < n; row++) {
          vector[row] = basisAlloc[columnBase + row] as number;
        }
        const w = multiply(vector);
        const aqNorm = norm2(w);
        if (this.mode === "arnoldi") {
          for (let pass = 0; pass < (this.reorthogonalize ? 2 : 1); pass++) {
            for (let basisIndex = 0; basisIndex <= column; basisIndex++) {
              const coefficient = columnDot(basisAlloc, n, basisIndex, w);
              const hIndex = basisIndex * stride + column;
              hAlloc[hIndex] = (hAlloc[hIndex] as number) + coefficient;
              subtractColumn(basisAlloc, n, basisIndex, coefficient, w);
            }
          }
          const beta = norm2(w);
          hAlloc[(column + 1) * stride + column] = beta;
          const threshold =
            this.breakdownTolerance * (aqNorm === 0 ? 1 : aqNorm);
          breakdown = beta <= threshold;
          m = column + 1;
          if (column === requestedDimension - 1 || breakdown) {
            break;
          }
          const nextBase = (column + 1) * n;
          for (let row = 0; row < n; row++) {
            basisAlloc[nextBase + row] = (w[row] as number) / beta;
          }
        } else {
          let alpha = columnDot(basisAlloc, n, column, w);
          subtractColumn(basisAlloc, n, column, alpha, w);
          if (column > 0) {
            subtractColumn(basisAlloc, n, column - 1, previousBeta, w);
          }
          if (this.reorthogonalize) {
            for (let pass = 0; pass < 2; pass++) {
              for (let basisIndex = 0; basisIndex <= column; basisIndex++) {
                const coefficient = columnDot(basisAlloc, n, basisIndex, w);
                if (basisIndex === column) {
                  alpha += coefficient;
                }
                subtractColumn(basisAlloc, n, basisIndex, coefficient, w);
              }
            }
          }
          hAlloc[column * stride + column] = alpha;
          const beta = norm2(w);
          hAlloc[(column + 1) * stride + column] = beta;
          const threshold =
            this.breakdownTolerance * (aqNorm === 0 ? 1 : aqNorm);
          breakdown = beta <= threshold;
          m = column + 1;
          if (!breakdown && column + 1 < requestedDimension) {
            hAlloc[column * stride + (column + 1)] = beta;
          }
          if (column === requestedDimension - 1 || breakdown) {
            break;
          }
          const nextBase = (column + 1) * n;
          for (let row = 0; row < n; row++) {
            basisAlloc[nextBase + row] = (w[row] as number) / beta;
          }
          previousBeta = beta;
        }
      }
    }
    this.dimension = m;
    this.breakdown = breakdown;
    this._beta = startNorm;
    this._basis = m === 0
      ? new Float64Array(0)
      : basisAlloc.slice(0, n * m);
    if (m === 0) {
      this._h = new Float64Array(0);
    } else if (m === requestedDimension) {
      this._h = hAlloc;
    } else {
      const compact = new Float64Array((m + 1) * m);
      for (let row = 0; row <= m; row++) {
        for (let column = 0; column < m; column++) {
          compact[row * m + column] =
            hAlloc[row * stride + column] as number;
        }
      }
      this._h = compact;
    }
  }

  static fromMatrix(
    matrix: MatrixInput,
    options?: KrylovOptions,
  ): KrylovSubspace {
    return new KrylovSubspace(matrix, options);
  }

  static build(
    matrix: MatrixInput,
    start: ArrayLike<number>,
    dimension?: number,
    options?: KrylovOptions,
  ): KrylovSubspace {
    return new KrylovSubspace(matrix, start, dimension, options);
  }

  get startNorm(): number {
    return this._beta;
  }

  private assertBound(index: number, limit: number, name: string): number {
    if (!Number.isInteger(index) || index < 0 || index >= limit) {
      throw new RangeError(`${name} out of range`);
    }
    return index;
  }

  /** Orthonormal basis matrix with basis vectors as columns (`rows × dimension`). */
  basis(): DenseMatrix {
    const values = new Float64Array(this.rows * this.dimension);
    for (let column = 0; column < this.dimension; column++) {
      for (let row = 0; row < this.rows; row++) {
        values[row * this.dimension + column] =
          this._basis[column * this.rows + row] as number;
      }
    }
    return new DenseMatrix(this.rows, this.dimension, values);
  }

  basisVector(index: number): Float64Array {
    const position = this.assertBound(index, this.dimension, "index");
    return this._basis.slice(
      position * this.rows,
      (position + 1) * this.rows,
    );
  }

  /** Leading `dimension × dimension` projected matrix `H_m`. */
  projectedMatrix(): DenseMatrix {
    const m = this.dimension;
    if (m === 0) {
      return new DenseMatrix(0, 0);
    }
    const values = new Float64Array(m * m);
    for (let row = 0; row < m; row++) {
      for (let column = 0; column < m; column++) {
        values[row * m + column] = this._h[row * m + column] as number;
      }
    }
    return new DenseMatrix(m, m, values);
  }

  arnoldiMatrix(): DenseMatrix {
    return this.projectedMatrix();
  }

  /** Extended `(dimension + 1) × dimension` projected matrix. */
  hessenberg(): DenseMatrix {
    if (this.dimension === 0) {
      return new DenseMatrix(0, 0);
    }
    return new DenseMatrix(
      this.dimension + 1,
      this.dimension,
      this._h,
    );
  }

  extendedProjectedMatrix(): DenseMatrix {
    return this.hessenberg();
  }

  lastSubdiagonal(): number {
    const m = this.dimension;
    if (m === 0) {
      return 0;
    }
    return this._h[m * m + (m - 1)] as number;
  }

  private resolveCount(count: number | undefined, limit: number): number {
    if (count === undefined) {
      return limit;
    }
    if (!Number.isInteger(count)) {
      throw new TypeError("count must be an integer");
    }
    if (count < 0 || count > limit) {
      throw new RangeError("count is out of range");
    }
    return count;
  }

  /** Real Ritz eigenpairs from a symmetric (Lanczos) projected matrix. */
  realRitzPairs(
    count?: number,
    order: "ascending" | "descending" | "magnitude" = "descending",
  ): RealRitzPair[] {
    if (this.mode !== "lanczos") {
      throw new UnsupportedError(
        "realRitzPairs requires Lanczos mode; use complexRitzPairs()",
      );
    }
    if (order !== "ascending" && order !== "descending" && order !== "magnitude") {
      throw new TypeError('order must be "ascending", "descending", or "magnitude"');
    }
    const m = this.dimension;
    const limit = this.resolveCount(count, m);
    if (m === 0) {
      return [];
    }
    const projected = this.projectedMatrix();
    const eigen = new SymmetricEigen(projected, { order: "ascending" });
    const values = eigen.eigenvalues();
    const vectors = eigen.eigenvectors();
    const extra = Math.abs(this.lastSubdiagonal());
    const pairs: RealRitzPair[] = [];
    for (let index = 0; index < m; index++) {
      const coefficients = new Float64Array(m);
      for (let row = 0; row < m; row++) {
        coefficients[row] = vectors.get(row, index);
      }
      const ritzVector = projectVector(this._basis, this.rows, m, coefficients);
      const residual = extra * Math.abs(coefficients[m - 1] as number);
      pairs.push({
        value: values[index] as number,
        vector: ritzVector,
        residual,
      });
    }
    if (order === "descending") {
      pairs.sort((left, right) => right.value - left.value);
    } else if (order === "magnitude") {
      pairs.sort(
        (left, right) =>
          Math.abs(right.value) - Math.abs(left.value) || right.value - left.value,
      );
    }
    return pairs.slice(0, limit);
  }

  /** Ritz eigenpairs of the projected matrix for either mode. */
  complexRitzPairs(count?: number): ComplexRitzPair[] {
    const m = this.dimension;
    const limit = this.resolveCount(count, m);
    if (m === 0) {
      return [];
    }
    const projected = this.projectedMatrix();
    const schur = new SchurDecomposition(projected);
    const tValues = schur.t().toArray();
    const qValues = schur.q().toArray();
    const { data, eigenvectors } = complexSchurData(tValues, qValues, m);
    const extra = Math.abs(this.lastSubdiagonal());
    const pairs: ComplexRitzPair[] = [];
    for (let index = 0; index < m; index++) {
      const coefficients = eigenvectors[index] as Complex[];
      const vector = projectComplexVector(this._basis, this.rows, m, coefficients);
      const residual =
        extra * (coefficients[m - 1] as Complex).abs();
      pairs.push({
        value: data.eigenvalues[index] as Complex,
        vector,
        residual,
      });
    }
    pairs.sort(
      (left, right) =>
        right.value.abs() - left.value.abs() ||
        right.value.real - left.value.real ||
        right.value.imaginary - left.value.imaginary,
    );
    return pairs.slice(0, limit);
  }

  ritzPairs(count?: number): ComplexRitzPair[] {
    return this.complexRitzPairs(count);
  }

  ritzValues(): Complex[] {
    return this.complexRitzPairs().map((pair) => pair.value);
  }

  /**
   * GMRES least-squares state for the right-hand side equal to the initial
   * vector, whose norm is `startNorm`. `residual` is normalized by
   * `max(startNorm, 1)` and `absoluteResidual` is the unnormalized 2-norm.
   */
  gmresState(tolerance = 1e-10): GmresState {
    if (typeof tolerance !== "number" || !Number.isFinite(tolerance) || tolerance < 0) {
      throw new RangeError("tolerance must be a non-negative finite number");
    }
    const m = this.dimension;
    if (m === 0) {
      return {
        solution: new Float64Array(this.rows),
        coefficients: new Float64Array(0),
        residual: this._beta === 0 ? 0 : this._beta / Math.max(this._beta, 1),
        absoluteResidual: this._beta,
        iterations: 0,
        status: this.requestedDimension === 0 ? "maxIterations" : "breakdown",
      };
    }
    const extended = this.hessenberg();
    const rhs = new Float64Array(m + 1);
    rhs[0] = this._beta;
    const svd = new SVDFactorization(extended);
    const coefficients = svd.solve(rhs);
    const product = extended.matvec(coefficients);
    let squared = 0;
    for (let index = 0; index < rhs.length; index++) {
      const difference = (rhs[index] as number) - (product[index] as number);
      squared += difference * difference;
    }
    const absoluteResidual = Math.sqrt(squared);
    const residual = absoluteResidual / Math.max(this._beta, 1);
    const solution = projectVector(this._basis, this.rows, m, coefficients);
    let status: SolveStatus;
    if (residual <= tolerance) {
      status = "converged";
    } else if (this.breakdown) {
      status = "breakdown";
    } else {
      status = "maxIterations";
    }
    return {
      solution,
      coefficients,
      residual,
      absoluteResidual,
      iterations: m,
      status,
    };
  }

  validate(): true | string {
    if (!Number.isInteger(this.rows) || this.rows < 0) {
      return "rows must be a non-negative integer";
    }
    if (!Number.isInteger(this.requestedDimension) || this.requestedDimension < 0) {
      return "requestedDimension must be a non-negative integer";
    }
    if (this.requestedDimension > this.rows) {
      return "requestedDimension must not exceed rows";
    }
    if (!Number.isInteger(this.dimension) || this.dimension < 0) {
      return "dimension must be a non-negative integer";
    }
    if (this.dimension > this.requestedDimension) {
      return "dimension must not exceed requestedDimension";
    }
    if (this.mode !== "arnoldi" && this.mode !== "lanczos") {
      return 'mode must be "arnoldi" or "lanczos"';
    }
    if (this._basis.length !== this.rows * this.dimension) {
      return "basis length mismatch";
    }
    if (this._h.length !== (this.dimension + 1) * this.dimension) {
      return "projected matrix length mismatch";
    }
    if (!Number.isFinite(this._beta) || this._beta < 0) {
      return "startNorm must be non-negative and finite";
    }
    for (let index = 0; index < this._basis.length; index++) {
      if (!Number.isFinite(this._basis[index])) {
        return `basis entry ${index} must be finite`;
      }
    }
    for (let index = 0; index < this._h.length; index++) {
      if (!Number.isFinite(this._h[index])) {
        return `projected entry ${index} must be finite`;
      }
    }
    const tolerance = 1e-6 * Math.max(1, this.dimension);
    for (let first = 0; first < this.dimension; first++) {
      for (let second = first; second < this.dimension; second++) {
        let product = 0;
        const firstBase = first * this.rows;
        const secondBase = second * this.rows;
        for (let row = 0; row < this.rows; row++) {
          product +=
            (this._basis[firstBase + row] as number) *
            (this._basis[secondBase + row] as number);
        }
        const expected = first === second ? 1 : 0;
        if (Math.abs(product - expected) > tolerance) {
          return `basis vectors ${first} and ${second} are not orthonormal`;
        }
      }
    }
    const m = this.dimension;
    if (m > 0) {
      const stride = m;
      const scale = Math.max(1, this.lastSubdiagonal());
      for (let row = 0; row < m; row++) {
        for (let column = 0; column < m; column++) {
          if (row > column + 1) {
            if (Math.abs(this._h[row * stride + column] as number) > 1e-8 * scale) {
              return "projected matrix is not upper Hessenberg";
            }
          }
        }
      }
      if (this.mode === "lanczos") {
        for (let row = 0; row < m; row++) {
          for (let column = 0; column < m; column++) {
            if (Math.abs(row - column) > 1) {
              if (Math.abs(this._h[row * stride + column] as number) > 1e-8 * scale) {
                return "Lanczos projected matrix is not tridiagonal";
              }
            } else if (row < column) {
              if (
                Math.abs(
                  (this._h[row * stride + column] as number) -
                    (this._h[column * stride + row] as number),
                ) > 1e-8 * scale
              ) {
                return "Lanczos projected matrix is not symmetric";
              }
            }
          }
        }
      }
      for (let column = 0; column < m - 1; column++) {
        if (Math.abs(this._h[m * stride + column] as number) > 1e-8 * scale) {
          return "extended projected row has unexpected nonzeros";
        }
      }
    }
    return true;
  }

  serialize(): string {
    return serializeRecord("KrylovSubspace", {
      rows: this.rows,
      requestedDimension: this.requestedDimension,
      dimension: this.dimension,
      mode: this.mode,
      breakdown: this.breakdown,
      reorthogonalize: this.reorthogonalize,
      breakdownTolerance: this.breakdownTolerance,
      startNorm: this._beta,
      basis: serializeNumbers(this._basis),
      hessenberg: serializeNumbers(this._h),
    });
  }

  static deserialize(json: unknown): KrylovSubspace {
    const record = parseSerialized(json, "KrylovSubspace");
    const rows = readSerializedDimension(record, "rows");
    const requestedDimension = readSerializedDimension(record, "requestedDimension");
    const dimension = readSerializedDimension(record, "dimension");
    const mode = readString(record, "mode");
    if (mode !== "arnoldi" && mode !== "lanczos") {
      throw new TypeError('mode must be "arnoldi" or "lanczos"');
    }
    const breakdown = readBooleanValue(record, "breakdown");
    const reorthogonalize = readBooleanValue(record, "reorthogonalize");
    const breakdownTolerance = resolveNonNegative(
      record.breakdownTolerance,
      "breakdownTolerance",
      1e-12,
    );
    const startNorm = record.startNorm;
    if (typeof startNorm !== "number" || !Number.isFinite(startNorm) || startNorm < 0) {
      throw new TypeError("startNorm must be a non-negative finite number");
    }
    const basis = readSerializedNumbers(record, "basis", rows * dimension);
    const hessenberg = readSerializedNumbers(
      record,
      "hessenberg",
      (dimension + 1) * dimension,
    );
    const instance = Object.assign(
      Object.create(KrylovSubspace.prototype) as object,
      {
        rows,
        requestedDimension,
        dimension,
        mode,
        breakdown,
        reorthogonalize,
        breakdownTolerance,
        _basis: basis,
        _h: hessenberg,
        _beta: startNorm,
      },
    ) as unknown as KrylovSubspace;
    const valid = instance.validate();
    if (valid !== true) {
      throw new TypeError(`invalid serialized KrylovSubspace: ${valid}`);
    }
    return instance;
  }
}

function readBooleanValue(record: Record<string, unknown>, key: string): boolean {
  const value = record[key];
  if (typeof value !== "boolean") {
    throw new TypeError(`${key} must be a boolean`);
  }
  return value;
}

function matrixMagnitude(
  numeric:
    | {
        rows: number;
        columns: number;
        get(row: number, column: number): number;
      }
    | undefined,
  denseValues: Float64Array | undefined,
  n: number,
): number {
  let maximum = 0;
  if (denseValues !== undefined) {
    for (let index = 0; index < denseValues.length; index++) {
      const magnitude = Math.abs(denseValues[index] as number);
      if (magnitude > maximum) {
        maximum = magnitude;
      }
    }
    return maximum;
  }
  const matrix = numeric;
  if (matrix === undefined) {
    return 0;
  }
  for (let row = 0; row < n; row++) {
    for (let column = 0; column < n; column++) {
      const value = matrix.get(row, column);
      if (typeof value !== "number" || !Number.isFinite(value)) {
        throw new TypeError("matrix entries must be finite numbers");
      }
      const magnitude = Math.abs(value);
      if (magnitude > maximum) {
        maximum = magnitude;
      }
    }
  }
  return maximum;
}

function matrixIsSymmetric(
  numeric:
    | {
        rows: number;
        columns: number;
        format?: string;
        get(row: number, column: number): number;
      }
    | undefined,
  denseValues: Float64Array | undefined,
  n: number,
  tolerance: number,
): boolean {
  if (denseValues !== undefined) {
    return isSymmetricData(
      { rows: n, columns: n, values: denseValues },
      tolerance,
    );
  }
  const matrix = numeric;
  if (matrix === undefined) {
    return true;
  }
  if (matrix.format === "symmetric") {
    return true;
  }
  for (let row = 0; row < n; row++) {
    for (let column = row + 1; column < n; column++) {
      if (Math.abs(matrix.get(row, column) - matrix.get(column, row)) > tolerance) {
        return false;
      }
    }
  }
  return true;
}
