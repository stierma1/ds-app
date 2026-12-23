import {
  UnsupportedError,
  parseSerialized,
  readString,
  serializeRecord,
} from "../core/index.ts";
import { CholeskyFactorization } from "./cholesky.ts";
import { Complex } from "./complex.ts";
import { DenseMatrix } from "./dense.ts";
import { SchurDecomposition, complexSchurData } from "./schur.ts";
import { SymmetricEigen } from "./symmetric-eigen.ts";
import type { EigenvalueOrder } from "./symmetric-eigen.ts";
import {
  defaultTolerance,
  isSymmetricData,
  matrixValuesToDense,
  readMatrixInput,
  requireSquare,
  symmetryToleranceFor,
} from "./linalg.ts";
import type { DenseData, MatrixInput } from "./linalg.ts";
import {
  assertIndexValue,
  readSerializedDimension,
  readSerializedNumbers,
  serializeNumbers,
} from "./support.ts";

export interface GeneralizedEigenOptions {
  /** Eigenvalue ordering for symmetric pairs; default ascending. */
  order?: EigenvalueOrder;
  /** Jacobi convergence tolerance for symmetric reduction; default 1e-14. */
  tolerance?: number;
  /** Maximum Schur/QR iterations for a general pair; default 100. */
  maxIterations?: number;
  /** Absolute symmetry tolerance for A and B; defaults to scaled epsilon. */
  symmetryTolerance?: number;
}

function resolveOrder(value: unknown): EigenvalueOrder {
  if (value === undefined) {
    return "ascending";
  }
  if (value !== "ascending" && value !== "descending") {
    throw new TypeError('order must be "ascending" or "descending"');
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

function packedIndex(row: number, column: number): number {
  return (row * (row + 1)) / 2 + column;
}

function packedLength(n: number): number {
  return (n * (n + 1)) / 2;
}

function solveLowerReal(
  lower: Float64Array,
  n: number,
  rhs: ArrayLike<number>,
): Float64Array {
  const result = new Float64Array(n);
  for (let row = 0; row < n; row++) {
    let sum = rhs[row] as number;
    const base = (row * (row + 1)) / 2;
    for (let column = 0; column < row; column++) {
      sum -= (lower[base + column] as number) * result[column];
    }
    result[row] = sum / (lower[base + row] as number);
  }
  return result;
}

function solveUpperTransposeReal(
  lower: Float64Array,
  n: number,
  rhs: ArrayLike<number>,
): Float64Array {
  const result = new Float64Array(n);
  for (let row = n - 1; row >= 0; row--) {
    let sum = rhs[row] as number;
    for (let column = row + 1; column < n; column++) {
      sum -= (lower[packedIndex(column, row)] as number) * result[column];
    }
    result[row] = sum / (lower[packedIndex(row, row)] as number);
  }
  return result;
}

function solveUpperTransposeComplex(
  lower: Float64Array,
  n: number,
  rhs: Complex[],
): Complex[] {
  const result: Complex[] = new Array(n);
  for (let row = n - 1; row >= 0; row--) {
    let sum = rhs[row] as Complex;
    for (let column = row + 1; column < n; column++) {
      const factor = lower[packedIndex(column, row)] as number;
      sum = sum.sub((result[column] as Complex).scale(factor));
    }
    const diagonal = lower[packedIndex(row, row)] as number;
    result[row] = sum.scale(1 / diagonal);
  }
  return result;
}

function symmetricForm(
  lower: Float64Array,
  n: number,
  a: DenseData,
): DenseData {
  const y = new Float64Array(n * n);
  for (let column = 0; column < n; column++) {
    const rhs = new Float64Array(n);
    for (let row = 0; row < n; row++) {
      rhs[row] = a.values[row * n + column] as number;
    }
    const solved = solveLowerReal(lower, n, rhs);
    for (let row = 0; row < n; row++) {
      y[row * n + column] = solved[row] as number;
    }
  }
  const c = new Float64Array(n * n);
  for (let row = 0; row < n; row++) {
    const rhs = new Float64Array(n);
    for (let column = 0; column < n; column++) {
      rhs[column] = y[row * n + column] as number;
    }
    const solved = solveLowerReal(lower, n, rhs);
    for (let column = 0; column < n; column++) {
      c[row * n + column] = solved[column] as number;
    }
  }
  return { rows: n, columns: n, values: c };
}

/**
 * Reusable generalized eigenvalue decomposition for `A x = λ B x`, where `B`
 * is symmetric positive definite. The pair is reduced through the Cholesky
 * factor `B = L Lᵀ` to the ordinary problem for `L⁻¹ A L⁻ᵀ`; symmetric `A`
 * yields real eigenvalues and B-orthonormal real eigenvectors, while general
 * `A` produces complex eigenvalues and eigenvectors.
 */
export class GeneralizedEigen {
  readonly rows: number;
  readonly columns: number;
  readonly size: number;
  readonly kind: "symmetric" | "general";
  readonly order: EigenvalueOrder;
  readonly symmetryTolerance: number;
  private readonly _lower: Float64Array;
  private readonly _realValues: Float64Array | undefined;
  private readonly _realVectors: Float64Array | undefined;
  private readonly _complexValues: Complex[] | undefined;
  private readonly _complexVectors: Complex[][] | undefined;

  constructor(
    aMatrix: MatrixInput,
    bMatrix: MatrixInput,
    options: GeneralizedEigenOptions = {},
  ) {
    const a = readMatrixInput(aMatrix, "A");
    const b = readMatrixInput(bMatrix, "B");
    const n = requireSquare(a, "A");
    const bSquare = requireSquare(b, "B");
    if (n !== bSquare) {
      throw new RangeError("A and B must have the same dimensions");
    }
    this.rows = n;
    this.columns = n;
    this.size = n;
    this.order = resolveOrder(options.order);
    const tolerance = resolveNonNegative(options.tolerance, "tolerance", 1e-14);
    const maxIterations = options.maxIterations ?? 100;
    if (typeof maxIterations !== "number" || !Number.isInteger(maxIterations)) {
      throw new TypeError("maxIterations must be an integer");
    }
    if (maxIterations <= 0) {
      throw new RangeError("maxIterations must be positive");
    }
    this.symmetryTolerance = resolveNonNegative(
      options.symmetryTolerance,
      "symmetryTolerance",
      Math.max(
        symmetryToleranceFor(a),
        symmetryToleranceFor(b),
      ),
    );
    const cholesky = new CholeskyFactorization(
      matrixValuesToDense(b),
      { symmetryTolerance: this.symmetryTolerance },
    );
    const lower = cholesky.packedLower();
    this._lower = lower;
    const c = symmetricForm(lower, n, a);
    if (isSymmetricData(a, this.symmetryTolerance)) {
      this.kind = "symmetric";
      const eigen = new SymmetricEigen(matrixValuesToDense(c), {
        order: this.order,
        tolerance,
      });
      const values = eigen.eigenvalues();
      const eigenvectors = eigen.eigenvectors();
      const vectors = new Float64Array(n * n);
      for (let column = 0; column < n; column++) {
        const rhs = new Float64Array(n);
        for (let row = 0; row < n; row++) {
          rhs[row] = eigenvectors.get(row, column);
        }
        const solved = solveUpperTransposeReal(lower, n, rhs);
        for (let row = 0; row < n; row++) {
          vectors[column * n + row] = solved[row] as number;
        }
      }
      this._realValues = values;
      this._realVectors = vectors;
      this._complexValues = undefined;
      this._complexVectors = undefined;
    } else {
      this.kind = "general";
      const schur = new SchurDecomposition(matrixValuesToDense(c), { maxIterations });
      const tValues = schur.t().toArray();
      const qValues = schur.q().toArray();
      const { data, eigenvectors } = complexSchurData(tValues, qValues, n);
      const order: number[] = [];
      for (let index = 0; index < n; index++) {
        order.push(index);
      }
      order.sort((first, second) => {
        const left = data.eigenvalues[first] as Complex;
        const right = data.eigenvalues[second] as Complex;
        return (
          left.real - right.real ||
          left.imaginary - right.imaginary ||
          first - second
        );
      });
      const values: Complex[] = [];
      const vectors: Complex[][] = [];
      for (const source of order) {
        const value = data.eigenvalues[source] as Complex;
        const generalized = solveUpperTransposeComplex(
          lower,
          n,
          eigenvectors[source] as Complex[],
        );
        let norm = 0;
        for (const entry of generalized) {
          norm += entry.abs() ** 2;
        }
        norm = Math.sqrt(norm);
        values.push(value);
        vectors.push(
          norm === 0
            ? generalized
            : generalized.map((entry) => entry.scale(1 / norm)),
        );
      }
      this._realValues = undefined;
      this._realVectors = undefined;
      this._complexValues = values;
      this._complexVectors = vectors;
    }
  }

  static fromMatrices(
    a: MatrixInput,
    b: MatrixInput,
    options?: GeneralizedEigenOptions,
  ): GeneralizedEigen {
    return new GeneralizedEigen(a, b, options);
  }

  static decompose(
    a: MatrixInput,
    b: MatrixInput,
    options?: GeneralizedEigenOptions,
  ): GeneralizedEigen {
    return new GeneralizedEigen(a, b, options);
  }

  eigenvalues(): Complex[] {
    if (this.kind === "symmetric") {
      const values = this._realValues as Float64Array;
      const result: Complex[] = [];
      for (let index = 0; index < values.length; index++) {
        result.push(new Complex(values[index] as number, 0));
      }
      return result;
    }
    return (this._complexValues as Complex[]).slice();
  }

  eigenvalue(index: number): Complex {
    const values = this.eigenvalues();
    return values[
      assertIndexValue(index, values.length, "index")
    ] as Complex;
  }

  private allReal(): boolean {
    if (this.kind === "symmetric") {
      return true;
    }
    const values = this._complexValues as Complex[];
    let scale = 0;
    for (const value of values) {
      scale = Math.max(scale, value.abs());
    }
    const threshold = defaultTolerance(this.size, this.size, scale);
    return values.every((value) => Math.abs(value.imaginary) <= threshold);
  }

  realEigenvalues(): Float64Array {
    if (this.kind === "symmetric") {
      return (this._realValues as Float64Array).slice();
    }
    if (!this.allReal()) {
      throw new UnsupportedError(
        "generalized eigenvalues are not all real",
      );
    }
    const values = this._complexValues as Complex[];
    return Float64Array.from(values, (value) => value.real);
  }

  complexEigenvectors(): Complex[][] {
    if (this.kind === "symmetric") {
      const vectors = this._realVectors as Float64Array;
      const result: Complex[][] = [];
      for (let column = 0; column < this.size; column++) {
        const vector: Complex[] = [];
        for (let row = 0; row < this.size; row++) {
          vector.push(new Complex(vectors[column * this.size + row] as number, 0));
        }
        result.push(vector);
      }
      return result;
    }
    return (this._complexVectors as Complex[][]).map((vector) => vector.slice());
  }

  complexEigenvector(index: number): Complex[] {
    const vectors = this.complexEigenvectors();
    return (vectors[
      assertIndexValue(index, vectors.length, "index")
    ] as Complex[]).slice();
  }

  /** Real eigenvectors as columns; available when the eigenvalues are real. */
  eigenvectors(): DenseMatrix {
    if (this.kind === "symmetric") {
      const vectors = this._realVectors as Float64Array;
      const values = new Float64Array(this.size * this.size);
      for (let column = 0; column < this.size; column++) {
        for (let row = 0; row < this.size; row++) {
          values[row * this.size + column] =
            vectors[column * this.size + row] as number;
        }
      }
      return new DenseMatrix(this.size, this.size, values);
    }
    if (!this.allReal()) {
      throw new UnsupportedError(
        "generalized eigenvectors are complex; use complexEigenvectors()",
      );
    }
    const vectors = this.complexEigenvectors();
    const values = new Float64Array(this.size * this.size);
    for (let column = 0; column < this.size; column++) {
      const vector = vectors[column] as Complex[];
      for (let row = 0; row < this.size; row++) {
        values[row * this.size + column] =
          (vector[row] as Complex).real;
      }
    }
    return new DenseMatrix(this.size, this.size, values);
  }

  realEigenvector(index: number): Float64Array {
    if (this.kind === "symmetric") {
      const position = assertIndexValue(index, this.size, "index");
      const vectors = this._realVectors as Float64Array;
      return vectors.slice(
        position * this.size,
        (position + 1) * this.size,
      );
    }
    if (!this.allReal()) {
      throw new UnsupportedError(
        "generalized eigenvectors are complex; use complexEigenvector()",
      );
    }
    const vector = this.complexEigenvector(index);
    return Float64Array.from(vector, (entry) => entry.real);
  }

  validate(): true | string {
    if (!Number.isInteger(this.size) || this.size < 0) {
      return "size must be a non-negative integer";
    }
    if (this.rows !== this.size || this.columns !== this.size) {
      return "rows and columns must equal size";
    }
    if (this.kind !== "symmetric" && this.kind !== "general") {
      return 'kind must be "symmetric" or "general"';
    }
    if (this.order !== "ascending" && this.order !== "descending") {
      return 'order must be "ascending" or "descending"';
    }
    if (this._lower.length !== packedLength(this.size)) {
      return "Cholesky factor length mismatch";
    }
    for (let index = 0; index < this._lower.length; index++) {
      if (!Number.isFinite(this._lower[index])) {
        return `Cholesky factor entry ${index} must be finite`;
      }
    }
    for (let index = 0; index < this.size; index++) {
      if (!((this._lower[packedIndex(index, index)] as number) > 0)) {
        return `Cholesky diagonal ${index} must be positive`;
      }
    }
    if (this.kind === "symmetric") {
      const values = this._realValues;
      const vectors = this._realVectors;
      if (values === undefined || vectors === undefined) {
        return "symmetric eigen data is missing";
      }
      if (values.length !== this.size) {
        return "eigenvalue length mismatch";
      }
      if (vectors.length !== this.size * this.size) {
        return "eigenvector length mismatch";
      }
      for (let index = 0; index < values.length; index++) {
        if (!Number.isFinite(values[index])) {
          return `eigenvalue ${index} must be finite`;
        }
        if (index > 0) {
          const previous = values[index - 1] as number;
          if (this.order === "ascending" && (values[index] as number) < previous) {
            return "eigenvalues are not sorted ascending";
          }
          if (this.order === "descending" && (values[index] as number) > previous) {
            return "eigenvalues are not sorted descending";
          }
        }
      }
      for (let index = 0; index < vectors.length; index++) {
        if (!Number.isFinite(vectors[index])) {
          return `eigenvector entry ${index} must be finite`;
        }
      }
      const tolerance = 1e-6 * Math.max(1, this.size);
      const transformed: Float64Array[] = [];
      for (let column = 0; column < this.size; column++) {
        const vector = new Float64Array(this.size);
        for (let row = 0; row < this.size; row++) {
          let sum = 0;
          for (let k = row; k < this.size; k++) {
            sum +=
              (this._lower[packedIndex(k, row)] as number) *
              (vectors[column * this.size + k] as number);
          }
          vector[row] = sum;
        }
        transformed.push(vector);
      }
      for (let first = 0; first < this.size; first++) {
        for (let second = first; second < this.size; second++) {
          let product = 0;
          const left = transformed[first] as Float64Array;
          const right = transformed[second] as Float64Array;
          for (let row = 0; row < this.size; row++) {
            product += (left[row] as number) * (right[row] as number);
          }
          const expected = first === second ? 1 : 0;
          if (Math.abs(product - expected) > tolerance) {
            return `eigenvectors ${first} and ${second} are not B-orthonormal`;
          }
        }
      }
      return true;
    }
    const values = this._complexValues;
    const vectors = this._complexVectors;
    if (values === undefined || vectors === undefined) {
      return "general eigen data is missing";
    }
    if (values.length !== this.size || vectors.length !== this.size) {
      return "eigenvalue or eigenvector count mismatch";
    }
    for (let index = 0; index < this.size; index++) {
      const value = values[index] as Complex;
      if (!Number.isFinite(value.real) || !Number.isFinite(value.imaginary)) {
        return `eigenvalue ${index} must be finite`;
      }
      const vector = vectors[index] as Complex[];
      if (vector.length !== this.size) {
        return `eigenvector ${index} has the wrong length`;
      }
      for (let row = 0; row < this.size; row++) {
        const entry = vector[row] as Complex;
        if (!Number.isFinite(entry.real) || !Number.isFinite(entry.imaginary)) {
          return `eigenvector ${index}[${row}] must be finite`;
        }
      }
      if (index > 0) {
        const previous = values[index - 1] as Complex;
        if (
          value.real < previous.real ||
          (value.real === previous.real && value.imaginary < previous.imaginary)
        ) {
          return "generalized eigenvalues are not sorted";
        }
      }
    }
    return true;
  }

  serialize(): string {
    const valueReal: number[] = [];
    const valueImag: number[] = [];
    const vectorReal: number[] = [];
    const vectorImag: number[] = [];
    if (this.kind === "symmetric") {
      const values = this._realValues as Float64Array;
      const vectors = this._realVectors as Float64Array;
      for (let index = 0; index < this.size; index++) {
        valueReal.push(values[index] as number);
        valueImag.push(0);
      }
      for (let index = 0; index < this.size * this.size; index++) {
        vectorReal.push(vectors[index] as number);
        vectorImag.push(0);
      }
    } else {
      const values = this._complexValues as Complex[];
      const vectors = this._complexVectors as Complex[][];
      for (const value of values) {
        valueReal.push(value.real);
        valueImag.push(value.imaginary);
      }
      for (let column = 0; column < this.size; column++) {
        const vector = vectors[column] as Complex[];
        for (let row = 0; row < this.size; row++) {
          const entry = vector[row] as Complex;
          vectorReal.push(entry.real);
          vectorImag.push(entry.imaginary);
        }
      }
    }
    return serializeRecord("GeneralizedEigen", {
      size: this.size,
      kind: this.kind,
      order: this.order,
      symmetryTolerance: this.symmetryTolerance,
      lower: serializeNumbers(this._lower),
      valueReal,
      valueImag,
      vectorReal,
      vectorImag,
    });
  }

  static deserialize(json: unknown): GeneralizedEigen {
    const record = parseSerialized(json, "GeneralizedEigen");
    const size = readSerializedDimension(record, "size");
    const kind = readString(record, "kind");
    if (kind !== "symmetric" && kind !== "general") {
      throw new TypeError('kind must be "symmetric" or "general"');
    }
    const order = resolveOrder(readString(record, "order"));
    const symmetryTolerance = resolveNonNegative(
      record.symmetryTolerance,
      "symmetryTolerance",
      0,
    );
    const lower = readSerializedNumbers(record, "lower", packedLength(size));
    const valueReal = readSerializedNumbers(record, "valueReal", size);
    const valueImag = readSerializedNumbers(record, "valueImag", size);
    const vectorReal = readSerializedNumbers(
      record,
      "vectorReal",
      size * size,
    );
    const vectorImag = readSerializedNumbers(
      record,
      "vectorImag",
      size * size,
    );
    let realValues: Float64Array | undefined;
    let realVectors: Float64Array | undefined;
    let complexValues: Complex[] | undefined;
    let complexVectors: Complex[][] | undefined;
    if (kind === "symmetric") {
      realValues = valueReal;
      realVectors = vectorReal;
    } else {
      complexValues = [];
      for (let index = 0; index < size; index++) {
        complexValues.push(
          new Complex(valueReal[index] as number, valueImag[index] as number),
        );
      }
      complexVectors = [];
      for (let column = 0; column < size; column++) {
        const vector: Complex[] = [];
        for (let row = 0; row < size; row++) {
          const position = column * size + row;
          vector.push(
            new Complex(
              vectorReal[position] as number,
              vectorImag[position] as number,
            ),
          );
        }
        complexVectors.push(vector);
      }
    }
    const instance = Object.assign(
      Object.create(GeneralizedEigen.prototype) as object,
      {
        rows: size,
        columns: size,
        size,
        kind,
        order,
        symmetryTolerance,
        _lower: lower,
        _realValues: realValues,
        _realVectors: realVectors,
        _complexValues: complexValues,
        _complexVectors: complexVectors,
      },
    ) as unknown as GeneralizedEigen;
    const valid = instance.validate();
    if (valid !== true) {
      throw new TypeError(`invalid serialized GeneralizedEigen: ${valid}`);
    }
    return instance;
  }
}
