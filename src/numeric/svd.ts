import { parseSerialized, serializeRecord } from "../core/index.ts";
import { DenseMatrix } from "./dense.ts";
import {
  completeOrthonormalBasis,
  defaultTolerance,
  finishSolveOutput,
  maxAbs,
  prepareSolveOutput,
  readMatrixInput,
  residualOf,
} from "./linalg.ts";
import type { DenseData, MatrixInput } from "./linalg.ts";
import {
  assertDimension,
  assertFiniteVector,
  assertIndexValue,
  readSerializedDimension,
  readSerializedNumbers,
  serializeNumbers,
} from "./support.ts";

export interface SVDOptions {
  /** Compute full `m × m` U and `n × n` V instead of thin factors; default false. */
  full?: boolean;
  /** Relative Jacobi off-diagonal threshold; default 1e-14. */
  tolerance?: number;
  /** Maximum Jacobi sweeps; default 100. */
  maxSweeps?: number;
  /** Override the singular-value threshold for rank and pseudoinverse queries. */
  rankTolerance?: number;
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

function resolveMaxSweeps(value: unknown): number {
  if (value === undefined) {
    return 100;
  }
  if (typeof value !== "number" || !Number.isInteger(value)) {
    throw new TypeError("maxSweeps must be an integer");
  }
  if (value <= 0) {
    throw new RangeError("maxSweeps must be positive");
  }
  return value;
}

function columnNorm(values: Float64Array, base: number, length: number): number {
  let scale = 0;
  let sumSquares = 1;
  for (let row = 0; row < length; row++) {
    const magnitude = Math.abs(values[base + row] as number);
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

interface TallSVD {
  singularValues: Float64Array;
  u: Float64Array;
  v: Float64Array;
}

function tallSVD(
  data: DenseData,
  tolerance: number,
  maxSweeps: number,
): TallSVD {
  const m = data.rows;
  const n = data.columns;
  const scale = maxAbs(data.values);
  const b = new Float64Array(m * n);
  if (scale > 0) {
    for (let index = 0; index < data.values.length; index++) {
      b[index] = (data.values[index] as number) / scale;
    }
  }
  // b is stored column-major: column j occupies b[j*m .. j*m+m-1].
  const columnMajor = new Float64Array(m * n);
  for (let column = 0; column < n; column++) {
    for (let row = 0; row < m; row++) {
      columnMajor[column * m + row] =
        b[row * n + column] as number;
    }
  }
  b.set(columnMajor);
  const v = new Float64Array(n * n);
  for (let index = 0; index < n; index++) {
    v[index * n + index] = 1;
  }
  for (let sweep = 0; sweep < maxSweeps; sweep++) {
    let rotated = false;
    for (let p = 0; p < n - 1; p++) {
      for (let q = p + 1; q < n; q++) {
        const pBase = p * m;
        const qBase = q * m;
        let alpha = 0;
        let beta = 0;
        let gamma = 0;
        for (let row = 0; row < m; row++) {
          const bp = b[pBase + row] as number;
          const bq = b[qBase + row] as number;
          alpha += bp * bp;
          beta += bq * bq;
          gamma += bp * bq;
        }
        if (gamma === 0) {
          continue;
        }
        const magnitude = Math.sqrt(alpha * beta);
        if (Math.abs(gamma) <= tolerance * magnitude) {
          continue;
        }
        rotated = true;
        const zeta = (beta - alpha) / (2 * gamma);
        const sign = zeta >= 0 ? 1 : -1;
        const t = sign / (Math.abs(zeta) + Math.sqrt(1 + zeta * zeta));
        const c = 1 / Math.sqrt(1 + t * t);
        const s = c * t;
        for (let row = 0; row < m; row++) {
          const oldP = b[pBase + row] as number;
          const oldQ = b[qBase + row] as number;
          b[pBase + row] = c * oldP - s * oldQ;
          b[qBase + row] = s * oldP + c * oldQ;
        }
        const vpBase = p * n;
        const vqBase = q * n;
        for (let row = 0; row < n; row++) {
          const oldP = v[vpBase + row] as number;
          const oldQ = v[vqBase + row] as number;
          v[vpBase + row] = c * oldP - s * oldQ;
          v[vqBase + row] = s * oldP + c * oldQ;
        }
      }
    }
    if (!rotated) {
      break;
    }
  }
  const rawValues = new Float64Array(n);
  for (let column = 0; column < n; column++) {
    rawValues[column] = columnNorm(b, column * m, m) * scale;
  }
  const order: number[] = [];
  for (let index = 0; index < n; index++) {
    order.push(index);
  }
  order.sort((a, bIndex) =>
    (rawValues[bIndex] as number) - (rawValues[a] as number) || a - bIndex,
  );
  const singularValues = new Float64Array(n);
  const orderedV = new Float64Array(n * n);
  const orderedB = new Float64Array(m * n);
  for (let position = 0; position < n; position++) {
    const source = order[position] as number;
    singularValues[position] = rawValues[source] as number;
    orderedV.set(
      v.subarray(source * n, (source + 1) * n),
      position * n,
    );
    orderedB.set(
      b.subarray(source * m, (source + 1) * m),
      position * m,
    );
  }
  let nonzero = 0;
  for (let position = 0; position < n; position++) {
    if ((singularValues[position] as number) > 0) {
      nonzero++;
    }
  }
  const uPrefix = new Float64Array(m * nonzero);
  for (let position = 0; position < nonzero; position++) {
    const sigma = singularValues[position] as number;
    const scaledSigma = scale > 0 ? sigma / scale : 0;
    const sourceBase = position * m;
    const targetBase = position * m;
    for (let row = 0; row < m; row++) {
      uPrefix[targetBase + row] =
        (orderedB[sourceBase + row] as number) / scaledSigma;
    }
  }
  const u = nonzero === n
    ? uPrefix
    : completeOrthonormalBasis(uPrefix, nonzero, n, m);
  return { singularValues, u, v: orderedV };
}

function transposeData(data: DenseData): DenseData {
  const values = new Float64Array(data.rows * data.columns);
  for (let row = 0; row < data.rows; row++) {
    for (let column = 0; column < data.columns; column++) {
      values[column * data.rows + row] =
        data.values[row * data.columns + column] as number;
    }
  }
  return { rows: data.columns, columns: data.rows, values };
}

function readBoolean(record: Record<string, unknown>, key: string): boolean {
  const value = record[key];
  if (typeof value !== "boolean") {
    throw new TypeError(`${key} must be a boolean`);
  }
  return value;
}

/**
 * Reusable singular value decomposition `A = U Σ Vᵀ`, computed with
 * one-sided Jacobi rotations. Singular values are nonnegative and sorted in
 * descending order. Thin factors are stored by default.
 */
export class SVDFactorization {
  readonly rows: number;
  readonly columns: number;
  readonly full: boolean;
  readonly rankTolerance: number | undefined;
  private readonly _uColumns: number;
  private readonly _vColumns: number;
  private readonly _s: Float64Array;
  private readonly _u: Float64Array;
  private readonly _v: Float64Array;

  constructor(matrix: MatrixInput, options: SVDOptions = {}) {
    const data = readMatrixInput(matrix, "matrix");
    const m = data.rows;
    const n = data.columns;
    const k = Math.min(m, n);
    this.rows = m;
    this.columns = n;
    this.full = options.full ?? false;
    if (typeof this.full !== "boolean") {
      throw new TypeError("full must be a boolean");
    }
    this.rankTolerance = options.rankTolerance === undefined
      ? undefined
      : resolveNonNegative(options.rankTolerance, "rankTolerance", 0);
    const tolerance = resolveNonNegative(options.tolerance, "tolerance", 1e-14);
    const maxSweeps = resolveMaxSweeps(options.maxSweeps);
    let singularValues: Float64Array;
    let thinU: Float64Array;
    let thinV: Float64Array;
    if (m >= n) {
      const result = tallSVD(data, tolerance, maxSweeps);
      singularValues = result.singularValues;
      thinU = result.u;
      thinV = result.v;
    } else {
      const transposed = tallSVD(transposeData(data), tolerance, maxSweeps);
      singularValues = transposed.singularValues;
      thinU = transposed.v;
      thinV = transposed.u;
    }
    this._s = singularValues;
    this._uColumns = this.full ? m : k;
    this._vColumns = this.full ? n : k;
    this._u = thinU;
    this._v = thinV;
    if (this.full && m > k) {
      this._u = completeOrthonormalBasis(thinU, k, m, m);
    }
    if (this.full && n > k) {
      this._v = completeOrthonormalBasis(thinV, k, n, n);
    }
  }

  static fromMatrix(matrix: MatrixInput, options?: SVDOptions): SVDFactorization {
    return new SVDFactorization(matrix, options);
  }

  static decompose(matrix: MatrixInput, options?: SVDOptions): SVDFactorization {
    return new SVDFactorization(matrix, options);
  }

  static fromFactors(
    rows: number,
    columns: number,
    singularValues: ArrayLike<number>,
    u: ArrayLike<number>,
    v: ArrayLike<number>,
    options: { full?: boolean; rankTolerance?: number } = {},
  ): SVDFactorization {
    const m = assertDimension(rows, "rows");
    const n = assertDimension(columns, "columns");
    const k = Math.min(m, n);
    const full = options.full ?? false;
    if (typeof full !== "boolean") {
      throw new TypeError("full must be a boolean");
    }
    const uColumns = full ? m : k;
    const vColumns = full ? n : k;
    const s = readSerializedNumbers(
      { values: Array.from(singularValues) },
      "values",
      k,
    );
    const uRowMajor = readSerializedNumbers(
      { values: Array.from(u) },
      "values",
      m * uColumns,
    );
    const vRowMajor = readSerializedNumbers(
      { values: Array.from(v) },
      "values",
      n * vColumns,
    );
    const uValues = new Float64Array(m * uColumns);
    for (let row = 0; row < m; row++) {
      for (let column = 0; column < uColumns; column++) {
        uValues[column * m + row] =
          uRowMajor[row * uColumns + column] as number;
      }
    }
    const vValues = new Float64Array(n * vColumns);
    for (let row = 0; row < n; row++) {
      for (let column = 0; column < vColumns; column++) {
        vValues[column * n + row] =
          vRowMajor[row * vColumns + column] as number;
      }
    }
    const rankTolerance = options.rankTolerance === undefined
      ? undefined
      : resolveNonNegative(options.rankTolerance, "rankTolerance", 0);
    const instance = Object.assign(
      Object.create(SVDFactorization.prototype) as object,
      {
        rows: m,
        columns: n,
        full,
        rankTolerance,
        _uColumns: uColumns,
        _vColumns: vColumns,
        _s: s,
        _u: uValues,
        _v: vValues,
      },
    ) as unknown as SVDFactorization;
    const valid = instance.validate();
    if (valid !== true) {
      throw new TypeError(`invalid SVD factors: ${valid}`);
    }
    return instance;
  }

  get uColumns(): number {
    return this._uColumns;
  }

  get vColumns(): number {
    return this._vColumns;
  }

  singularValues(): Float64Array {
    return this._s.slice();
  }

  singularValue(index: number): number {
    return this._s[assertIndexValue(index, this._s.length, "index")] as number;
  }

  /** Left singular vectors, with one vector per column. */
  u(): DenseMatrix {
    const values = new Float64Array(this.rows * this._uColumns);
    for (let column = 0; column < this._uColumns; column++) {
      for (let row = 0; row < this.rows; row++) {
        values[row * this._uColumns + column] =
          this._u[column * this.rows + row] as number;
      }
    }
    return new DenseMatrix(this.rows, this._uColumns, values);
  }

  /** Right singular vectors, with one vector per column. */
  v(): DenseMatrix {
    const values = new Float64Array(this.columns * this._vColumns);
    for (let column = 0; column < this._vColumns; column++) {
      for (let row = 0; row < this.columns; row++) {
        values[row * this._vColumns + column] =
          this._v[column * this.columns + row] as number;
      }
    }
    return new DenseMatrix(this.columns, this._vColumns, values);
  }

  private resolvedTolerance(tolerance: number | undefined): number {
    if (tolerance !== undefined) {
      return resolveNonNegative(tolerance, "tolerance", 0);
    }
    if (this.rankTolerance !== undefined) {
      return this.rankTolerance;
    }
    const maximum = this._s.length > 0 ? (this._s[0] as number) : 0;
    return defaultTolerance(this.rows, this.columns, maximum);
  }

  rank(tolerance?: number): number {
    const threshold = this.resolvedTolerance(tolerance);
    let count = 0;
    for (let index = 0; index < this._s.length; index++) {
      if ((this._s[index] as number) > threshold) {
        count++;
      }
    }
    return count;
  }

  conditionNumber(): number {
    if (this._s.length === 0) {
      return 1;
    }
    const smallest = this._s[this._s.length - 1] as number;
    if (smallest === 0) {
      return Number.POSITIVE_INFINITY;
    }
    return (this._s[0] as number) / smallest;
  }

  reconstruct(rank?: number): DenseMatrix {
    const k = this._s.length;
    const resolved = rank === undefined
      ? k
      : assertIndexValue(rank, k + 1, "rank");
    const values = new Float64Array(this.rows * this.columns);
    for (let component = 0; component < resolved; component++) {
      const sigma = this._s[component] as number;
      if (sigma === 0) {
        continue;
      }
      const uBase = component * this.rows;
      const vBase = component * this.columns;
      for (let row = 0; row < this.rows; row++) {
        const left = (this._u[uBase + row] as number) * sigma;
        if (left === 0) {
          continue;
        }
        const rowBase = row * this.columns;
        for (let column = 0; column < this.columns; column++) {
          values[rowBase + column] =
            (values[rowBase + column] as number) +
            left * (this._v[vBase + column] as number);
        }
      }
    }
    return new DenseMatrix(this.rows, this.columns, values);
  }

  pseudoinverse(tolerance?: number): DenseMatrix {
    const threshold = this.resolvedTolerance(tolerance);
    const k = this._s.length;
    const values = new Float64Array(this.columns * this.rows);
    for (let component = 0; component < k; component++) {
      const sigma = this._s[component] as number;
      if (sigma <= threshold) {
        continue;
      }
      const reciprocal = 1 / sigma;
      const uBase = component * this.rows;
      const vBase = component * this.columns;
      for (let column = 0; column < this.columns; column++) {
        const right = (this._v[vBase + column] as number) * reciprocal;
        if (right === 0) {
          continue;
        }
        const rowBase = column * this.rows;
        for (let row = 0; row < this.rows; row++) {
          values[rowBase + row] =
            (values[rowBase + row] as number) +
            right * (this._u[uBase + row] as number);
        }
      }
    }
    return new DenseMatrix(this.columns, this.rows, values);
  }

  solve(b: ArrayLike<number>, out?: Float64Array): Float64Array {
    assertFiniteVector(b, this.rows, "b");
    const threshold = this.resolvedTolerance(undefined);
    const { result, copyTo } = prepareSolveOutput(b, out, this.columns);
    result.fill(0);
    const k = this._s.length;
    for (let component = 0; component < k; component++) {
      const sigma = this._s[component] as number;
      if (sigma <= threshold) {
        continue;
      }
      const uBase = component * this.rows;
      let projection = 0;
      for (let row = 0; row < this.rows; row++) {
        projection += (this._u[uBase + row] as number) * (b[row] as number);
      }
      const coefficient = projection / sigma;
      const vBase = component * this.columns;
      for (let column = 0; column < this.columns; column++) {
        result[column] =
          (result[column] as number) +
          coefficient * (this._v[vBase + column] as number);
      }
    }
    return finishSolveOutput(result, copyTo);
  }

  leastSquares(b: ArrayLike<number>, out?: Float64Array): Float64Array {
    return this.solve(b, out);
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

  private orthogonalityError(
    values: Float64Array,
    rows: number,
    columns: number,
  ): string | undefined {
    const tolerance = 1e-6 * Math.max(1, columns);
    for (let first = 0; first < columns; first++) {
      for (let second = first; second < columns; second++) {
        let product = 0;
        const firstBase = first * rows;
        const secondBase = second * rows;
        for (let row = 0; row < rows; row++) {
          product +=
            (values[firstBase + row] as number) *
            (values[secondBase + row] as number);
        }
        const expected = first === second ? 1 : 0;
        if (Math.abs(product - expected) > tolerance) {
          return `singular vectors ${first} and ${second} are not orthonormal (${product})`;
        }
      }
    }
    return undefined;
  }

  validate(): true | string {
    if (!Number.isInteger(this.rows) || this.rows < 0) {
      return "rows must be a non-negative integer";
    }
    if (!Number.isInteger(this.columns) || this.columns < 0) {
      return "columns must be a non-negative integer";
    }
    const k = Math.min(this.rows, this.columns);
    const expectedUColumns = this.full ? this.rows : k;
    const expectedVColumns = this.full ? this.columns : k;
    if (this._uColumns !== expectedUColumns) {
      return "uColumns mismatch";
    }
    if (this._vColumns !== expectedVColumns) {
      return "vColumns mismatch";
    }
    if (this._s.length !== k) {
      return "singular value length mismatch";
    }
    if (this._u.length !== this.rows * this._uColumns) {
      return "U storage length mismatch";
    }
    if (this._v.length !== this.columns * this._vColumns) {
      return "V storage length mismatch";
    }
    for (let index = 0; index < this._s.length; index++) {
      const value = this._s[index] as number;
      if (!Number.isFinite(value) || value < 0) {
        return `singular value ${index} must be non-negative and finite`;
      }
      if (index > 0 && value > (this._s[index - 1] as number)) {
        return "singular values must be sorted in descending order";
      }
    }
    for (let index = 0; index < this._u.length; index++) {
      if (!Number.isFinite(this._u[index])) {
        return `U entry ${index} must be finite`;
      }
    }
    for (let index = 0; index < this._v.length; index++) {
      if (!Number.isFinite(this._v[index])) {
        return `V entry ${index} must be finite`;
      }
    }
    const uError = this.orthogonalityError(this._u, this.rows, this._uColumns);
    if (uError !== undefined) {
      return uError;
    }
    const vError = this.orthogonalityError(this._v, this.columns, this._vColumns);
    if (vError !== undefined) {
      return vError;
    }
    return true;
  }

  serialize(): string {
    return serializeRecord("SVDFactorization", {
      rows: this.rows,
      columns: this.columns,
      full: this.full,
      rankTolerance: this.rankTolerance ?? null,
      singularValues: serializeNumbers(this._s),
      u: serializeNumbers(this._u),
      v: serializeNumbers(this._v),
    });
  }

  static deserialize(json: unknown): SVDFactorization {
    const record = parseSerialized(json, "SVDFactorization");
    const rows = readSerializedDimension(record, "rows");
    const columns = readSerializedDimension(record, "columns");
    const full = readBoolean(record, "full");
    const rankTolerance = record.rankTolerance === null ||
        record.rankTolerance === undefined
      ? undefined
      : resolveNonNegative(record.rankTolerance, "rankTolerance", 0);
    const k = Math.min(rows, columns);
    const uColumns = full ? rows : k;
    const vColumns = full ? columns : k;
    const singularValues = readSerializedNumbers(record, "singularValues", k);
    const u = readSerializedNumbers(record, "u", rows * uColumns);
    const v = readSerializedNumbers(record, "v", columns * vColumns);
    const instance = Object.assign(
      Object.create(SVDFactorization.prototype) as object,
      {
        rows,
        columns,
        full,
        rankTolerance,
        _uColumns: uColumns,
        _vColumns: vColumns,
        _s: singularValues,
        _u: u,
        _v: v,
      },
    ) as unknown as SVDFactorization;
    const valid = instance.validate();
    if (valid !== true) {
      throw new TypeError(`invalid serialized SVDFactorization: ${valid}`);
    }
    return instance;
  }
}
