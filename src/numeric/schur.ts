import { parseSerialized, serializeRecord } from "../core/index.ts";
import { Complex } from "./complex.ts";
import { DenseMatrix } from "./dense.ts";
import { ConvergenceError } from "./errors.ts";
import {
  maxAbs,
  readMatrixInput,
  requireSquare,
} from "./linalg.ts";
import type { MatrixInput } from "./linalg.ts";
import {
  assertIndexValue,
  readSerializedDimension,
  readSerializedNumbers,
  serializeNumbers,
} from "./support.ts";

export interface SchurOptions {
  /** Maximum shifted QR iterations between two deflations; default 100. */
  maxIterations?: number;
}

function resolveIterations(value: unknown): number {
  if (value === undefined) {
    return 100;
  }
  if (typeof value !== "number" || !Number.isInteger(value)) {
    throw new TypeError("maxIterations must be an integer");
  }
  if (value <= 0) {
    throw new RangeError("maxIterations must be positive");
  }
  return value;
}

function hessenbergReduce(a: Float64Array, vectors: Float64Array, n: number): void {
  for (let k = 0; k < n - 2; k++) {
    const start = k + 1;
    const length = n - start;
    let scale = 0;
    let sumSquares = 1;
    for (let index = 0; index < length; index++) {
      const magnitude = Math.abs(a[(start + index) * n + k] as number);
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
    const norm = scale * Math.sqrt(sumSquares);
    if (norm === 0) {
      continue;
    }
    const x0 = a[start * n + k] as number;
    const alpha = x0 >= 0 ? -norm : norm;
    const v = new Float64Array(length);
    v[0] = x0 - alpha;
    let vScale = Math.abs(v[0] as number);
    for (let index = 1; index < length; index++) {
      const value = a[(start + index) * n + k] as number;
      v[index] = value;
      const magnitude = Math.abs(value);
      if (magnitude > vScale) {
        vScale = magnitude;
      }
    }
    if (vScale === 0) {
      continue;
    }
    let vNormSquared = 0;
    for (let index = 0; index < length; index++) {
      v[index] = (v[index] as number) / vScale;
      vNormSquared += (v[index] as number) * (v[index] as number);
    }
    const beta = 2 / vNormSquared;
    for (let column = k; column < n; column++) {
      let dotValue = 0;
      for (let index = 0; index < length; index++) {
        dotValue +=
          (v[index] as number) * (a[(start + index) * n + column] as number);
      }
      const factor = beta * dotValue;
      for (let index = 0; index < length; index++) {
        const row = start + index;
        a[row * n + column] =
          (a[row * n + column] as number) -
          factor * (v[index] as number);
      }
    }
    for (let row = 0; row < n; row++) {
      let dotValue = 0;
      for (let index = 0; index < length; index++) {
        dotValue +=
          (a[row * n + start + index] as number) * (v[index] as number);
      }
      const factor = beta * dotValue;
      for (let index = 0; index < length; index++) {
        const column = start + index;
        a[row * n + column] =
          (a[row * n + column] as number) -
          factor * (v[index] as number);
      }
    }
    a[start * n + k] = alpha;
    for (let row = k + 2; row < n; row++) {
      a[row * n + k] = 0;
    }
    for (let row = 0; row < n; row++) {
      let dotValue = 0;
      for (let index = 0; index < length; index++) {
        dotValue +=
          (vectors[row * n + start + index] as number) * (v[index] as number);
      }
      const factor = beta * dotValue;
      for (let index = 0; index < length; index++) {
        const column = start + index;
        vectors[row * n + column] =
          (vectors[row * n + column] as number) -
          factor * (v[index] as number);
      }
    }
  }
}

function schurIteration(
  a: Float64Array,
  vectors: Float64Array,
  n: number,
  maxIterations: number,
): void {
  if (n === 0) {
    return;
  }
  let norm = 0;
  for (let row = 0; row < n; row++) {
    for (let column = Math.max(row - 1, 0); column < n; column++) {
      norm += Math.abs(a[row * n + column] as number);
    }
  }
  if (norm === 0) {
    return;
  }
  const eps = Number.EPSILON;
  const low = 0;
  let bottom = n - 1;
  let exshift = 0;
  let iterations = 0;
  while (bottom >= low) {
    let split = bottom;
    while (split > low) {
      let scale =
        Math.abs(a[(split - 1) * n + (split - 1)] as number) +
        Math.abs(a[split * n + split] as number);
      if (scale === 0) {
        scale = norm;
      }
      const subdiagonal = Math.abs(a[split * n + (split - 1)] as number);
      if (subdiagonal === 0 || subdiagonal < eps * scale) {
        break;
      }
      split--;
    }
    if (split === bottom) {
      a[bottom * n + bottom] =
        (a[bottom * n + bottom] as number) + exshift;
      if (bottom > low) {
        a[bottom * n + (bottom - 1)] = 0;
      }
      bottom--;
      iterations = 0;
    } else if (split === bottom - 1) {
      const h10 = a[bottom * n + (bottom - 1)] as number;
      const h01 = a[(bottom - 1) * n + bottom] as number;
      const w = h10 * h01;
      const p =
        ((a[(bottom - 1) * n + (bottom - 1)] as number) -
          (a[bottom * n + bottom] as number)) /
        2;
      const q = p * p + w;
      const z = Math.sqrt(Math.abs(q));
      a[bottom * n + bottom] = (a[bottom * n + bottom] as number) + exshift;
      a[(bottom - 1) * n + (bottom - 1)] =
        (a[(bottom - 1) * n + (bottom - 1)] as number) + exshift;
      if (q >= 0) {
        const zz = p >= 0 ? p + z : p - z;
        const x = a[bottom * n + (bottom - 1)] as number;
        const scale = Math.abs(x) + Math.abs(zz);
        if (scale !== 0) {
          let pRot = x / scale;
          let qRot = zz / scale;
          const length = Math.sqrt(pRot * pRot + qRot * qRot);
          pRot /= length;
          qRot /= length;
          for (let column = bottom - 1; column < n; column++) {
            const previous = a[(bottom - 1) * n + column] as number;
            a[(bottom - 1) * n + column] =
              qRot * previous + pRot * (a[bottom * n + column] as number);
            a[bottom * n + column] =
              qRot * (a[bottom * n + column] as number) - pRot * previous;
          }
          for (let row = 0; row <= bottom; row++) {
            const previous = a[row * n + (bottom - 1)] as number;
            a[row * n + (bottom - 1)] =
              qRot * previous + pRot * (a[row * n + bottom] as number);
            a[row * n + bottom] =
              qRot * (a[row * n + bottom] as number) - pRot * previous;
          }
          for (let row = 0; row < n; row++) {
            const previous = vectors[row * n + (bottom - 1)] as number;
            vectors[row * n + (bottom - 1)] =
              qRot * previous + pRot * (vectors[row * n + bottom] as number);
            vectors[row * n + bottom] =
              qRot * (vectors[row * n + bottom] as number) - pRot * previous;
          }
        }
        a[bottom * n + (bottom - 1)] = 0;
      }
      if (bottom - 1 > low) {
        a[(bottom - 1) * n + (bottom - 2)] = 0;
      }
      bottom -= 2;
      iterations = 0;
    } else {
      let x = a[bottom * n + bottom] as number;
      let y = a[(bottom - 1) * n + (bottom - 1)] as number;
      let w =
        (a[bottom * n + (bottom - 1)] as number) *
        (a[(bottom - 1) * n + bottom] as number);
      if (iterations === 10 || iterations === 20) {
        exshift += x;
        for (let row = low; row <= bottom; row++) {
          a[row * n + row] = (a[row * n + row] as number) - x;
        }
        const scale =
          Math.abs(a[bottom * n + (bottom - 1)] as number) +
          Math.abs(a[(bottom - 1) * n + (bottom - 2)] as number);
        x = 0.75 * scale;
        y = x;
        w = -0.4375 * scale * scale;
      }
      let m = bottom - 2;
      let p = 0;
      let q = 0;
      let r = 0;
      let s = 0;
      let z = 0;
      while (m >= split) {
        z = a[m * n + m] as number;
        const rShift = x - z;
        const sShift = y - z;
        p =
          (rShift * sShift - w) / (a[(m + 1) * n + m] as number) +
          (a[m * n + (m + 1)] as number);
        q =
          (a[(m + 1) * n + (m + 1)] as number) -
          z -
          rShift -
          sShift;
        r = a[(m + 2) * n + (m + 1)] as number;
        const total = Math.abs(p) + Math.abs(q) + Math.abs(r);
        p /= total;
        q /= total;
        r /= total;
        if (m === split) {
          break;
        }
        const lhs =
          Math.abs(a[m * n + (m - 1)] as number) *
          (Math.abs(q) + Math.abs(r));
        const rhs =
          eps *
          Math.abs(p) *
          (Math.abs(a[(m - 1) * n + (m - 1)] as number) +
            Math.abs(z) +
            Math.abs(a[(m + 1) * n + (m + 1)] as number));
        if (lhs < rhs) {
          break;
        }
        m--;
      }
      for (let row = m + 2; row <= bottom; row++) {
        a[row * n + (row - 2)] = 0;
        if (row > m + 2) {
          a[row * n + (row - 3)] = 0;
        }
      }
      for (let k = m; k <= bottom - 1; k++) {
        const notlast = k !== bottom - 1;
        let scaleValue = 1;
        if (k !== m) {
          p = a[k * n + (k - 1)] as number;
          q = a[(k + 1) * n + (k - 1)] as number;
          r = notlast ? (a[(k + 2) * n + (k - 1)] as number) : 0;
          const total = Math.abs(p) + Math.abs(q) + Math.abs(r);
          if (total === 0) {
            continue;
          }
          scaleValue = total;
          p /= total;
          q /= total;
          r /= total;
        }
        s = Math.sqrt(p * p + q * q + r * r);
        if (p < 0) {
          s = -s;
        }
        if (s !== 0) {
          if (k !== m) {
            a[k * n + (k - 1)] = -s * scaleValue;
          } else if (split !== m) {
            a[k * n + (k - 1)] = -(a[k * n + (k - 1)] as number);
          }
          p += s;
          x = p / s;
          y = q / s;
          z = r / s;
          q = q / p;
          r = r / p;
          for (let column = k; column < n; column++) {
            let value =
              (a[k * n + column] as number) +
              q * (a[(k + 1) * n + column] as number);
            if (notlast) {
              value += r * (a[(k + 2) * n + column] as number);
              a[(k + 2) * n + column] =
                (a[(k + 2) * n + column] as number) - value * z;
            }
            a[k * n + column] =
              (a[k * n + column] as number) - value * x;
            a[(k + 1) * n + column] =
              (a[(k + 1) * n + column] as number) - value * y;
          }
          const rowLimit = Math.min(bottom, k + 3);
          for (let row = 0; row <= rowLimit; row++) {
            let value =
              x * (a[row * n + k] as number) +
              y * (a[row * n + (k + 1)] as number);
            if (notlast) {
              value += z * (a[row * n + (k + 2)] as number);
              a[row * n + (k + 2)] =
                (a[row * n + (k + 2)] as number) - value * r;
            }
            a[row * n + k] = (a[row * n + k] as number) - value;
            a[row * n + (k + 1)] =
              (a[row * n + (k + 1)] as number) - value * q;
          }
          for (let row = 0; row < n; row++) {
            let value =
              x * (vectors[row * n + k] as number) +
              y * (vectors[row * n + (k + 1)] as number);
            if (notlast) {
              value += z * (vectors[row * n + (k + 2)] as number);
              vectors[row * n + (k + 2)] =
                (vectors[row * n + (k + 2)] as number) - value * r;
            }
            vectors[row * n + k] =
              (vectors[row * n + k] as number) - value;
            vectors[row * n + (k + 1)] =
              (vectors[row * n + (k + 1)] as number) - value * q;
          }
        }
      }
      iterations++;
      if (iterations > maxIterations) {
        throw new ConvergenceError(
          `real Schur iteration did not converge after ${maxIterations} steps`,
        );
      }
    }
  }
  for (let row = 2; row < n; row++) {
    for (let column = 0; column < row - 1; column++) {
      a[row * n + column] = 0;
    }
  }
}

function eigenvaluesFromSchur(t: Float64Array, n: number): Complex[] {
  const result: Complex[] = [];
  let index = 0;
  while (index < n) {
    if (index + 1 < n && (t[(index + 1) * n + index] as number) !== 0) {
      const a = t[index * n + index] as number;
      const b = t[index * n + (index + 1)] as number;
      const c = t[(index + 1) * n + index] as number;
      const d = t[(index + 1) * n + (index + 1)] as number;
      const half = (a + d) / 2;
      const discriminant = ((a - d) * (a - d)) / 4 + b * c;
      if (discriminant >= 0) {
        const root = Math.sqrt(discriminant);
        result.push(new Complex(half + root, 0));
        result.push(new Complex(half - root, 0));
      } else {
        const imaginary = Math.sqrt(-discriminant);
        result.push(new Complex(half, imaginary));
        result.push(new Complex(half, -imaginary));
      }
      index += 2;
    } else {
      result.push(new Complex(t[index * n + index] as number, 0));
      index += 1;
    }
  }
  return result;
}

/**
 * Reusable real Schur decomposition `A = Q T Qᵀ`: `Q` is orthogonal and `T`
 * is quasi-upper-triangular with 1×1 real diagonal blocks and 2×2 blocks for
 * complex conjugate eigenvalue pairs.
 */
export class SchurDecomposition {
  readonly rows: number;
  readonly columns: number;
  readonly size: number;
  readonly maxIterations: number;
  private readonly _t: Float64Array;
  private readonly _q: Float64Array;

  constructor(matrix: MatrixInput, options: SchurOptions = {}) {
    const data = readMatrixInput(matrix, "matrix");
    const n = requireSquare(data, "matrix");
    this.rows = n;
    this.columns = n;
    this.size = n;
    this.maxIterations = resolveIterations(options.maxIterations);
    const scale = maxAbs(data.values);
    const t = new Float64Array(data.values);
    if (scale > 0) {
      for (let index = 0; index < t.length; index++) {
        t[index] = (t[index] as number) / scale;
      }
    }
    const q = new Float64Array(n * n);
    for (let index = 0; index < n; index++) {
      q[index * n + index] = 1;
    }
    hessenbergReduce(t, q, n);
    schurIteration(t, q, n, this.maxIterations);
    if (scale > 0) {
      for (let index = 0; index < t.length; index++) {
        t[index] = (t[index] as number) * scale;
      }
    }
    this._t = t;
    this._q = q;
  }

  static fromMatrix(matrix: MatrixInput, options?: SchurOptions): SchurDecomposition {
    return new SchurDecomposition(matrix, options);
  }

  static decompose(matrix: MatrixInput, options?: SchurOptions): SchurDecomposition {
    return new SchurDecomposition(matrix, options);
  }

  /** Real Schur form `T`. */
  t(): DenseMatrix {
    return new DenseMatrix(this.size, this.size, this._t);
  }

  /** Orthogonal Schur vector matrix `Q`. */
  q(): DenseMatrix {
    return new DenseMatrix(this.size, this.size, this._q);
  }

  schurForm(): DenseMatrix {
    return this.t();
  }

  eigenvalues(): Complex[] {
    return eigenvaluesFromSchur(this._t, this.size);
  }

  eigenvalue(index: number): Complex {
    const eigenvalues = this.eigenvalues();
    return eigenvalues[
      assertIndexValue(index, eigenvalues.length, "index")
    ] as Complex;
  }

  /** Leading `dimension` columns of `Q`, spanning an invariant subspace. */
  invariantSubspace(dimension: number): DenseMatrix {
    if (
      typeof dimension !== "number" ||
      !Number.isInteger(dimension) ||
      dimension < 0 ||
      dimension > this.size
    ) {
      throw new RangeError("dimension must be an integer in [0, size]");
    }
    if (
      dimension > 0 &&
      dimension < this.size &&
      (this._t[dimension * this.size + (dimension - 1)] as number) !== 0
    ) {
      throw new RangeError(
        "dimension splits a 2x2 real Schur block and is not invariant",
      );
    }
    const values = new Float64Array(this.size * dimension);
    for (let row = 0; row < this.size; row++) {
      for (let column = 0; column < dimension; column++) {
        values[row * dimension + column] =
          this._q[row * this.size + column] as number;
      }
    }
    return new DenseMatrix(this.size, dimension, values);
  }

  leadingInvariantSubspace(dimension: number): DenseMatrix {
    return this.invariantSubspace(dimension);
  }

  reconstruct(): DenseMatrix {
    const n = this.size;
    const values = new Float64Array(n * n);
    for (let row = 0; row < n; row++) {
      for (let column = 0; column < n; column++) {
        let sum = 0;
        for (let middle = 0; middle < n; middle++) {
          let inner = 0;
          for (let k = 0; k < n; k++) {
            inner +=
              (this._t[middle * n + k] as number) *
              (this._q[column * n + k] as number);
          }
          sum += (this._q[row * n + middle] as number) * inner;
        }
        values[row * n + column] = sum;
      }
    }
    return new DenseMatrix(n, n, values);
  }

  spectralAbscissa(): number {
    let maximum = Number.NEGATIVE_INFINITY;
    for (const value of this.eigenvalues()) {
      if (value.real > maximum) {
        maximum = value.real;
      }
    }
    return this.size === 0 ? 0 : maximum;
  }

  isStable(tolerance = 0): boolean {
    if (typeof tolerance !== "number" || !Number.isFinite(tolerance) || tolerance < 0) {
      throw new RangeError("tolerance must be a non-negative finite number");
    }
    return this.spectralAbscissa() < tolerance;
  }

  validate(): true | string {
    if (!Number.isInteger(this.size) || this.size < 0) {
      return "size must be a non-negative integer";
    }
    if (this.rows !== this.size || this.columns !== this.size) {
      return "rows and columns must equal size";
    }
    if (this._t.length !== this.size * this.size) {
      return "T storage length mismatch";
    }
    if (this._q.length !== this.size * this.size) {
      return "Q storage length mismatch";
    }
    for (let index = 0; index < this._t.length; index++) {
      if (!Number.isFinite(this._t[index])) {
        return `T entry ${index} must be finite`;
      }
    }
    for (let index = 0; index < this._q.length; index++) {
      if (!Number.isFinite(this._q[index])) {
        return `Q entry ${index} must be finite`;
      }
    }
    const n = this.size;
    const threshold = 1e-7 * Math.max(1, maxAbs(this._t));
    for (let row = 2; row < n; row++) {
      for (let column = 0; column < row - 1; column++) {
        if (Math.abs(this._t[row * n + column] as number) > threshold) {
          return `T is not quasi-upper-triangular at (${row}, ${column})`;
        }
      }
    }
    for (let row = 1; row < n; row++) {
      if (
        row + 1 < n &&
        Math.abs(this._t[row * n + (row - 1)] as number) > threshold &&
        Math.abs(this._t[(row + 1) * n + row] as number) > threshold
      ) {
        return "T contains overlapping 2x2 blocks";
      }
    }
    const orthogonalityTolerance = 1e-6 * Math.max(1, n);
    for (let first = 0; first < n; first++) {
      for (let second = first; second < n; second++) {
        let product = 0;
        for (let row = 0; row < n; row++) {
          product +=
            (this._q[row * n + first] as number) *
            (this._q[row * n + second] as number);
        }
        const expected = first === second ? 1 : 0;
        if (Math.abs(product - expected) > orthogonalityTolerance) {
          return `Q columns ${first} and ${second} are not orthonormal`;
        }
      }
    }
    return true;
  }

  serialize(): string {
    return serializeRecord("SchurDecomposition", {
      size: this.size,
      maxIterations: this.maxIterations,
      t: serializeNumbers(this._t),
      q: serializeNumbers(this._q),
    });
  }

  static deserialize(json: unknown): SchurDecomposition {
    const record = parseSerialized(json, "SchurDecomposition");
    const size = readSerializedDimension(record, "size");
    const maxIterations = resolveIterations(record.maxIterations);
    const t = readSerializedNumbers(record, "t", size * size);
    const q = readSerializedNumbers(record, "q", size * size);
    const instance = Object.assign(
      Object.create(SchurDecomposition.prototype) as object,
      {
        rows: size,
        columns: size,
        size,
        maxIterations,
        _t: t,
        _q: q,
      },
    ) as unknown as SchurDecomposition;
    const valid = instance.validate();
    if (valid !== true) {
      throw new TypeError(`invalid serialized SchurDecomposition: ${valid}`);
    }
    return instance;
  }
}

export interface ComplexSchurData {
  t: Complex[][];
  q: Complex[][];
  eigenvalues: Complex[];
}

/** Converts a real Schur form to complex upper-triangular form and builds its eigenvectors. */
export function complexSchurData(
  tValues: Float64Array,
  qValues: Float64Array,
  n: number,
): { data: ComplexSchurData; eigenvectors: Complex[][] } {
  const t: Complex[][] = [];
  for (let row = 0; row < n; row++) {
    const entries: Complex[] = [];
    for (let column = 0; column < n; column++) {
      entries.push(new Complex(tValues[row * n + column] as number, 0));
    }
    t.push(entries);
  }
  const q: Complex[][] = [];
  for (let row = 0; row < n; row++) {
    const entries: Complex[] = [];
    for (let column = 0; column < n; column++) {
      entries.push(new Complex(qValues[row * n + column] as number, 0));
    }
    q.push(entries);
  }
  for (let index = 0; index + 1 < n; ) {
    const lower = tValues[(index + 1) * n + index] as number;
    if (lower === 0) {
      index++;
      continue;
    }
    const a = tValues[index * n + index] as number;
    const b = tValues[index * n + (index + 1)] as number;
    const c = lower;
    const d = tValues[(index + 1) * n + (index + 1)] as number;
    const half = (a + d) / 2;
    const discriminant = ((a - d) * (a - d)) / 4 + b * c;
    const lambda = discriminant < 0
      ? new Complex(half, Math.sqrt(-discriminant))
      : new Complex(half + Math.sqrt(discriminant), 0);
    let u0: Complex;
    let u1: Complex;
    if (b !== 0) {
      u0 = new Complex(b, 0);
      u1 = lambda.sub(new Complex(a, 0));
    } else if (c !== 0) {
      u0 = lambda.sub(new Complex(d, 0));
      u1 = new Complex(c, 0);
    } else {
      u0 = new Complex(1, 0);
      u1 = new Complex(0, 0);
    }
    const length = Math.sqrt(
      u0.real * u0.real +
        u0.imaginary * u0.imaginary +
        u1.real * u1.real +
        u1.imaginary * u1.imaginary,
    );
    u0 = u0.scale(1 / length);
    u1 = u1.scale(1 / length);
    const u00 = u0;
    const u10 = u1;
    const u01 = u1.conjugate().neg();
    const u11 = u0.conjugate();
    const nextT: Complex[][] = t.map((row) => row.slice());
    for (let row = 0; row < n; row++) {
      const left = t[row]?.[index] ?? new Complex();
      const right = t[row]?.[index + 1] ?? new Complex();
      nextT[row]![index] = left.mul(u00).add(right.mul(u10));
      nextT[row]![index + 1] = left.mul(u01).add(right.mul(u11));
    }
    const resultT: Complex[][] = nextT.map((row) => row.slice());
    for (let column = 0; column < n; column++) {
      const top = nextT[index]![column] as Complex;
      const bottom = nextT[index + 1]![column] as Complex;
      resultT[index]![column] = u00
        .conjugate()
        .mul(top)
        .add(u10.conjugate().mul(bottom));
      resultT[index + 1]![column] = u10.mul(top).neg().add(u00.mul(bottom));
    }
    for (let row = 0; row < n; row++) {
      t[row] = resultT[row]!.slice();
    }
    for (let row = 0; row < n; row++) {
      const left = q[row]?.[index] as Complex;
      const right = q[row]?.[index + 1] as Complex;
      q[row]![index] = left.mul(u00).add(right.mul(u10));
      q[row]![index + 1] = left.mul(u01).add(right.mul(u11));
    }
    index += 2;
  }
  for (let row = 1; row < n; row++) {
    for (let column = 0; column < row; column++) {
      t[row]![column] = new Complex(0, 0);
    }
  }
  const eigenvalues: Complex[] = [];
  for (let index = 0; index < n; index++) {
    eigenvalues.push(t[index]![index] as Complex);
  }
  const closeThreshold = (first: number, second: number): number =>
    Number.EPSILON * Math.max(1, first, second) * n * 16;
  const eigenvectorForTarget = (
    target: number,
    lambda: Complex,
  ): Complex[] | undefined => {
    const z: Complex[] = [];
    for (let index = 0; index < n; index++) {
      z.push(new Complex(0, 0));
    }
    z[target] = new Complex(1, 0);
    for (let row = target - 1; row >= 0; row--) {
      let sum = new Complex(0, 0);
      for (let column = row + 1; column <= target; column++) {
        sum = sum.add(
          (t[row]![column] as Complex).mul(z[column] as Complex),
        );
      }
      const denominator = (t[row]![row] as Complex).sub(lambda);
      const threshold = closeThreshold(
        (t[row]![row] as Complex).abs(),
        lambda.abs(),
      );
      if (denominator.abs() > threshold) {
        z[row] = sum.neg().div(denominator);
      } else if (sum.abs() <= threshold) {
        z[row] = new Complex(0, 0);
      } else {
        return undefined;
      }
    }
    const vector: Complex[] = [];
    let norm = 0;
    for (let row = 0; row < n; row++) {
      let value = new Complex(0, 0);
      for (let column = 0; column <= target; column++) {
        value = value.add(
          (q[row]![column] as Complex).mul(z[column] as Complex),
        );
      }
      vector.push(value);
      norm += value.abs() ** 2;
    }
    norm = Math.sqrt(norm);
    return norm === 0
      ? vector
      : vector.map((entry) => entry.scale(1 / norm));
  };
  const eigenvectors: Complex[][] = [];
  for (let target = 0; target < n; target++) {
    const lambda = eigenvalues[target] as Complex;
    let vector = eigenvectorForTarget(target, lambda);
    if (vector === undefined) {
      for (let candidate = 0; candidate < target; candidate++) {
        const diagonal = t[candidate]![candidate] as Complex;
        if (
          diagonal.sub(lambda).abs() <=
          closeThreshold(diagonal.abs(), lambda.abs())
        ) {
          vector = eigenvectorForTarget(candidate, lambda);
          if (vector !== undefined) {
            break;
          }
        }
      }
    }
    if (vector === undefined) {
      vector = [];
      for (let row = 0; row < n; row++) {
        vector.push(new Complex(row === target ? 1 : 0, 0));
      }
    }
    eigenvectors.push(vector);
  }
  return { data: { t, q, eigenvalues }, eigenvectors };
}
