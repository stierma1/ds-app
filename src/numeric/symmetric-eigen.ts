import { parseSerialized, readString, serializeRecord } from "../core/index.ts";
import { DenseMatrix } from "./dense.ts";
import { SingularMatrixError } from "./errors.ts";
import {
  assertSymmetricData,
  defaultTolerance,
  finishSolveOutput,
  maxAbs,
  prepareSolveOutput,
  readMatrixInput,
  requireSquare,
  residualOf,
  symmetryToleranceFor,
} from "./linalg.ts";
import type { MatrixInput } from "./linalg.ts";
import {
  assertFiniteVector,
  assertIndexValue,
  readSerializedDimension,
  readSerializedNumbers,
  serializeNumbers,
} from "./support.ts";

export type EigenvalueOrder = "ascending" | "descending";

export interface SymmetricEigenOptions {
  /** Eigenvalue ordering; default ascending. */
  order?: EigenvalueOrder;
  /** Relative off-diagonal convergence tolerance; default 1e-14. */
  tolerance?: number;
  /** Maximum Jacobi sweeps; default 100. */
  maxSweeps?: number;
  /** Absolute symmetry tolerance; defaults to a size- and scale-scaled epsilon. */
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

function resolveSweeps(value: unknown): number {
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

/**
 * Reusable symmetric eigendecomposition `A = Q Λ Qᵀ`, computed with cyclic
 * Jacobi rotations. Eigenvalues are sorted in the configured order and the
 * corresponding eigenvectors are orthonormal columns of `Q`.
 */
export class SymmetricEigen {
  readonly rows: number;
  readonly columns: number;
  readonly size: number;
  readonly order: EigenvalueOrder;
  readonly symmetryTolerance: number;
  private readonly _values: Float64Array;
  private readonly _vectors: Float64Array;

  constructor(matrix: MatrixInput, options: SymmetricEigenOptions = {}) {
    const data = readMatrixInput(matrix, "matrix");
    const n = requireSquare(data, "matrix");
    this.rows = n;
    this.columns = n;
    this.size = n;
    this.order = resolveOrder(options.order);
    this.symmetryTolerance = resolveNonNegative(
      options.symmetryTolerance,
      "symmetryTolerance",
      symmetryToleranceFor(data),
    );
    const tolerance = resolveNonNegative(options.tolerance, "tolerance", 1e-14);
    const maxSweeps = resolveSweeps(options.maxSweeps);
    assertSymmetricData(data, this.symmetryTolerance, "matrix");
    const a = new Float64Array(data.values);
    const v = new Float64Array(n * n);
    for (let index = 0; index < n; index++) {
      v[index * n + index] = 1;
    }
    const scale = maxAbs(data.values);
    const threshold = tolerance * scale;
    if (n > 0 && scale > 0) {
      for (let sweep = 0; sweep < maxSweeps; sweep++) {
        let rotated = false;
        for (let p = 0; p < n - 1; p++) {
          for (let q = p + 1; q < n; q++) {
            const apq = a[p * n + q] as number;
            if (Math.abs(apq) <= threshold) {
              continue;
            }
            rotated = true;
            const app = a[p * n + p] as number;
            const aqq = a[q * n + q] as number;
            const tau = (aqq - app) / (2 * apq);
            const sign = tau >= 0 ? 1 : -1;
            const t = sign / (Math.abs(tau) + Math.sqrt(1 + tau * tau));
            const c = 1 / Math.sqrt(1 + t * t);
            const s = c * t;
            a[p * n + p] = app - t * apq;
            a[q * n + q] = aqq + t * apq;
            a[p * n + q] = 0;
            a[q * n + p] = 0;
            for (let k = 0; k < n; k++) {
              if (k === p || k === q) {
                continue;
              }
              const akp = a[k * n + p] as number;
              const akq = a[k * n + q] as number;
              const newP = c * akp - s * akq;
              const newQ = s * akp + c * akq;
              a[k * n + p] = newP;
              a[p * n + k] = newP;
              a[k * n + q] = newQ;
              a[q * n + k] = newQ;
            }
            const pBase = p * n;
            const qBase = q * n;
            for (let k = 0; k < n; k++) {
              const vkp = v[pBase + k] as number;
              const vkq = v[qBase + k] as number;
              v[pBase + k] = c * vkp - s * vkq;
              v[qBase + k] = s * vkp + c * vkq;
            }
          }
        }
        if (!rotated) {
          break;
        }
      }
    }
    const order: number[] = [];
    for (let index = 0; index < n; index++) {
      order.push(index);
    }
    order.sort((first, second) =>
      this.order === "ascending"
        ? (a[first * n + first] as number) - (a[second * n + second] as number) ||
          first - second
        : (a[second * n + second] as number) - (a[first * n + first] as number) ||
          first - second,
    );
    const values = new Float64Array(n);
    const vectors = new Float64Array(n * n);
    for (let position = 0; position < n; position++) {
      const source = order[position] as number;
      values[position] = a[source * n + source] as number;
      vectors.set(
        v.subarray(source * n, (source + 1) * n),
        position * n,
      );
    }
    this._values = values;
    this._vectors = vectors;
  }

  static fromMatrix(
    matrix: MatrixInput,
    options?: SymmetricEigenOptions,
  ): SymmetricEigen {
    return new SymmetricEigen(matrix, options);
  }

  static decompose(
    matrix: MatrixInput,
    options?: SymmetricEigenOptions,
  ): SymmetricEigen {
    return new SymmetricEigen(matrix, options);
  }

  eigenvalues(): Float64Array {
    return this._values.slice();
  }

  eigenvalue(index: number): number {
    return this._values[
      assertIndexValue(index, this._values.length, "index")
    ] as number;
  }

  eigenvector(index: number): Float64Array {
    const position = assertIndexValue(index, this.size, "index");
    return this._vectors.slice(
      position * this.size,
      (position + 1) * this.size,
    );
  }

  /** Orthogonal eigenvector matrix with eigenvectors as columns. */
  eigenvectors(): DenseMatrix {
    const values = new Float64Array(this.size * this.size);
    for (let column = 0; column < this.size; column++) {
      for (let row = 0; row < this.size; row++) {
        values[row * this.size + column] =
          this._vectors[column * this.size + row] as number;
      }
    }
    return new DenseMatrix(this.size, this.size, values);
  }

  reconstruct(): DenseMatrix {
    const n = this.size;
    const values = new Float64Array(n * n);
    for (let component = 0; component < n; component++) {
      const value = this._values[component] as number;
      const base = component * n;
      for (let row = 0; row < n; row++) {
        const left = (this._vectors[base + row] as number) * value;
        if (left === 0) {
          continue;
        }
        const rowBase = row * n;
        for (let column = 0; column < n; column++) {
          values[rowBase + column] =
            (values[rowBase + column] as number) +
            left * (this._vectors[base + column] as number);
        }
      }
    }
    return new DenseMatrix(n, n, values);
  }

  spectralProjector(index: number): DenseMatrix {
    const position = assertIndexValue(index, this.size, "index");
    const vector = this.eigenvector(position);
    return this.projectorFromVectors([vector]);
  }

  spectralProjectorForValue(value: number, tolerance?: number): DenseMatrix {
    if (typeof value !== "number" || !Number.isFinite(value)) {
      throw new TypeError("value must be a finite number");
    }
    const scale = maxAbs(this._values);
    const threshold = tolerance === undefined
      ? defaultTolerance(this.size, this.size, scale)
      : resolveNonNegative(tolerance, "tolerance", 0);
    const vectors: Float64Array[] = [];
    for (let index = 0; index < this.size; index++) {
      if (Math.abs((this._values[index] as number) - value) <= threshold) {
        vectors.push(this.eigenvector(index));
      }
    }
    return this.projectorFromVectors(vectors);
  }

  private projectorFromVectors(vectors: Float64Array[]): DenseMatrix {
    const n = this.size;
    const values = new Float64Array(n * n);
    for (const vector of vectors) {
      for (let row = 0; row < n; row++) {
        const left = vector[row] as number;
        if (left === 0) {
          continue;
        }
        const rowBase = row * n;
        for (let column = 0; column < n; column++) {
          values[rowBase + column] =
            (values[rowBase + column] as number) +
            left * (vector[column] as number);
        }
      }
    }
    return new DenseMatrix(n, n, values);
  }

  isPositiveDefinite(tolerance = 0): boolean {
    const checked = resolveNonNegative(tolerance, "tolerance", 0);
    for (let index = 0; index < this.size; index++) {
      if (!((this._values[index] as number) > checked)) {
        return false;
      }
    }
    return true;
  }

  isPositiveSemidefinite(tolerance = 0): boolean {
    const checked = resolveNonNegative(tolerance, "tolerance", 0);
    for (let index = 0; index < this.size; index++) {
      if ((this._values[index] as number) < -checked) {
        return false;
      }
    }
    return true;
  }

  determinant(): number {
    let product = 1;
    for (let index = 0; index < this.size; index++) {
      product *= this._values[index] as number;
    }
    return product;
  }

  solve(b: ArrayLike<number>, out?: Float64Array): Float64Array {
    assertFiniteVector(b, this.size, "b");
    const n = this.size;
    const scale = maxAbs(this._values);
    const threshold = defaultTolerance(n, n, scale);
    for (let index = 0; index < n; index++) {
      if (Math.abs(this._values[index] as number) <= threshold) {
        throw new SingularMatrixError(`eigenvalue ${index} is zero`);
      }
    }
    const projected = new Float64Array(n);
    for (let component = 0; component < n; component++) {
      const base = component * n;
      let sum = 0;
      for (let row = 0; row < n; row++) {
        sum += (this._vectors[base + row] as number) * (b[row] as number);
      }
      projected[component] = sum / (this._values[component] as number);
    }
    const { result, copyTo } = prepareSolveOutput(b, out, n);
    result.fill(0);
    for (let component = 0; component < n; component++) {
      const coefficient = projected[component] as number;
      if (coefficient === 0) {
        continue;
      }
      const base = component * n;
      for (let row = 0; row < n; row++) {
        result[row] =
          (result[row] as number) +
          coefficient * (this._vectors[base + row] as number);
      }
    }
    return finishSolveOutput(result, copyTo);
  }

  residual(
    matrix: MatrixInput,
    b: ArrayLike<number>,
    x: ArrayLike<number>,
  ): number {
    const data = readMatrixInput(matrix, "A");
    if (data.rows !== this.size || data.columns !== this.size) {
      throw new RangeError("matrix dimensions must match the decomposition");
    }
    return residualOf(matrix, b, x);
  }

  validate(): true | string {
    if (!Number.isInteger(this.size) || this.size < 0) {
      return "size must be a non-negative integer";
    }
    if (this.rows !== this.size || this.columns !== this.size) {
      return "rows and columns must equal size";
    }
    if (this.order !== "ascending" && this.order !== "descending") {
      return 'order must be "ascending" or "descending"';
    }
    if (this._values.length !== this.size) {
      return "eigenvalue length mismatch";
    }
    if (this._vectors.length !== this.size * this.size) {
      return "eigenvector storage length mismatch";
    }
    for (let index = 0; index < this.size; index++) {
      const value = this._values[index] as number;
      if (!Number.isFinite(value)) {
        return `eigenvalue ${index} must be finite`;
      }
      if (index > 0) {
        const previous = this._values[index - 1] as number;
        if (this.order === "ascending" && value < previous) {
          return "eigenvalues are not sorted ascending";
        }
        if (this.order === "descending" && value > previous) {
          return "eigenvalues are not sorted descending";
        }
      }
    }
    for (let index = 0; index < this._vectors.length; index++) {
      if (!Number.isFinite(this._vectors[index])) {
        return `eigenvector entry ${index} must be finite`;
      }
    }
    const tolerance = 1e-6 * Math.max(1, this.size);
    for (let first = 0; first < this.size; first++) {
      for (let second = first; second < this.size; second++) {
        let product = 0;
        const firstBase = first * this.size;
        const secondBase = second * this.size;
        for (let row = 0; row < this.size; row++) {
          product +=
            (this._vectors[firstBase + row] as number) *
            (this._vectors[secondBase + row] as number);
        }
        const expected = first === second ? 1 : 0;
        if (Math.abs(product - expected) > tolerance) {
          return `eigenvectors ${first} and ${second} are not orthonormal`;
        }
      }
    }
    return true;
  }

  serialize(): string {
    return serializeRecord("SymmetricEigen", {
      size: this.size,
      order: this.order,
      symmetryTolerance: this.symmetryTolerance,
      eigenvalues: serializeNumbers(this._values),
      eigenvectors: serializeNumbers(this._vectors),
    });
  }

  static deserialize(json: unknown): SymmetricEigen {
    const record = parseSerialized(json, "SymmetricEigen");
    const size = readSerializedDimension(record, "size");
    const order = resolveOrder(readString(record, "order"));
    const symmetryTolerance = resolveNonNegative(
      record.symmetryTolerance,
      "symmetryTolerance",
      0,
    );
    const values = readSerializedNumbers(record, "eigenvalues", size);
    const vectors = readSerializedNumbers(
      record,
      "eigenvectors",
      size * size,
    );
    const instance = Object.assign(
      Object.create(SymmetricEigen.prototype) as object,
      {
        rows: size,
        columns: size,
        size,
        order,
        symmetryTolerance,
        _values: values,
        _vectors: vectors,
      },
    ) as unknown as SymmetricEigen;
    const valid = instance.validate();
    if (valid !== true) {
      throw new TypeError(`invalid serialized SymmetricEigen: ${valid}`);
    }
    return instance;
  }
}
