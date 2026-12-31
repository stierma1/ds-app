import { DenseMatrix } from "../numeric/dense.ts";
import { Polynomial } from "../numeric/polynomial.ts";
import { quadraticRoots } from "../numeric/polynomial-roots.ts";
import { SchurDecomposition } from "../numeric/schur.ts";
import { SturmSequence } from "../numeric/sturm.ts";
import { SVDFactorization } from "../numeric/svd.ts";
import { SE3 } from "../vision/se3.ts";
import { SO3 } from "../vision/so3.ts";
import type { SolverStatus } from "./mesh.ts";

export interface Correspondences2D {
  readonly a: Float64Array;
  readonly b: Float64Array;
}

export interface MinimalSolver<M> {
  readonly sampleSize: number;
  readonly maxSolutions: number;
  solve(
    points: Correspondences2D,
    sample?: ArrayLike<number>,
  ): { models: M[]; status: SolverStatus };
}

export interface FivePointEssentialOptions {
  method?: "sturm" | "action-matrix";
  polish?: boolean;
}

export interface FivePointEssentialSolver extends MinimalSolver<Float64Array> {
  solve(
    points: Correspondences2D,
    sample?: ArrayLike<number>,
    options?: FivePointEssentialOptions,
  ): { models: Float64Array[]; status: SolverStatus };
}

export interface SelectPoseResult {
  pose: SE3;
  inFront: number;
  status: SolverStatus;
}

export interface TriangulateOptions {
  method?: "dlt" | "midpoint";
}

export interface TriangulateResult {
  points: Float64Array;
  depths1: Float64Array;
  depths2: Float64Array;
}

const CONSTRAINT_TOLERANCE = 1e-9;
const PIVOT_TOLERANCE = 1e-12;
const POLISH_ITERATIONS = 10;

const MONOMIAL_EXPONENTS: readonly (readonly [number, number, number])[] = [
  [3, 0, 0],
  [2, 1, 0],
  [2, 0, 1],
  [1, 2, 0],
  [1, 1, 1],
  [1, 0, 2],
  [0, 3, 0],
  [0, 2, 1],
  [0, 1, 2],
  [0, 0, 3],
  [2, 0, 0],
  [1, 1, 0],
  [1, 0, 1],
  [0, 2, 0],
  [0, 1, 1],
  [0, 0, 2],
  [1, 0, 0],
  [0, 1, 0],
  [0, 0, 1],
  [0, 0, 0],
];

const MONOMIAL_INDEX = (() => {
  const table = new Int8Array(64).fill(-1);
  for (let index = 0; index < MONOMIAL_EXPONENTS.length; index++) {
    const [x, y, z] = MONOMIAL_EXPONENTS[index] as readonly [
      number,
      number,
      number,
    ];
    table[(x << 4) | (y << 2) | z] = index;
  }
  return table;
})();

const LINEAR_EXPONENTS: readonly (readonly [number, number, number])[] = [
  [0, 0, 0],
  [1, 0, 0],
  [0, 1, 0],
  [0, 0, 1],
];

function monomialIndex(x: number, y: number, z: number): number {
  return MONOMIAL_INDEX[(x << 4) | (y << 2) | z] as number;
}

const LIN_PAIR_INDEX = (() => {
  const table = new Int8Array(16);
  for (let first = 0; first < 4; first++) {
    for (let second = 0; second < 4; second++) {
      const a = LINEAR_EXPONENTS[first] as readonly [number, number, number];
      const b = LINEAR_EXPONENTS[second] as readonly [number, number, number];
      table[first * 4 + second] = monomialIndex(
        a[0] + b[0],
        a[1] + b[1],
        a[2] + b[2],
      );
    }
  }
  return table;
})();

const QUAD_LIN_INDEX = (() => {
  const table = new Int8Array(40);
  for (let term = 0; term < 10; term++) {
    const base = MONOMIAL_EXPONENTS[10 + term] as readonly [
      number,
      number,
      number,
    ];
    for (let variable = 0; variable < 4; variable++) {
      const variableExponent = LINEAR_EXPONENTS[variable] as readonly [
        number,
        number,
        number,
      ];
      table[term * 4 + variable] = monomialIndex(
        base[0] + variableExponent[0],
        base[1] + variableExponent[1],
        base[2] + variableExponent[2],
      );
    }
  }
  return table;
})();

function assertFiniteNumber(value: unknown, name: string): number {
  if (typeof value !== "number" || !Number.isFinite(value)) {
    throw new TypeError(`${name} must be a finite number`);
  }
  return value;
}

function readArrayLikeNumbers(
  value: unknown,
  name: string,
): ArrayLike<number> {
  if (
    value === null ||
    typeof value !== "object" ||
    typeof (value as { length?: unknown }).length !== "number"
  ) {
    throw new TypeError(`${name} must be an array-like of numbers`);
  }
  const array = value as ArrayLike<number>;
  if (!Number.isInteger(array.length) || array.length < 0) {
    throw new TypeError(`${name} length must be a non-negative integer`);
  }
  for (let index = 0; index < array.length; index++) {
    assertFiniteNumber(array[index], `${name}[${index}]`);
  }
  return array;
}

interface ReadCorrespondences {
  a: Float64Array;
  b: Float64Array;
  count: number;
}

function readCorrespondences(points: unknown): ReadCorrespondences {
  if (points === null || typeof points !== "object") {
    throw new TypeError("points must be an object with a and b arrays");
  }
  const record = points as { a?: unknown; b?: unknown };
  const aInput = readArrayLikeNumbers(record.a, "points.a");
  const bInput = readArrayLikeNumbers(record.b, "points.b");
  if (aInput.length !== bInput.length) {
    throw new RangeError("points.a and points.b must have the same length");
  }
  if (aInput.length % 2 !== 0) {
    throw new RangeError("points.a and points.b must contain x, y pairs");
  }
  const count = aInput.length / 2;
  const a = new Float64Array(aInput.length);
  const b = new Float64Array(bInput.length);
  for (let index = 0; index < aInput.length; index++) {
    a[index] = aInput[index] as number;
    b[index] = bInput[index] as number;
  }
  return { a, b, count };
}

interface ResolvedSample {
  a: Float64Array;
  b: Float64Array;
}

function resolveSample(
  points: Correspondences2D,
  sample: ArrayLike<number> | undefined,
  sampleSize: number,
): ResolvedSample {
  const { a, b, count } = readCorrespondences(points);
  if (count < sampleSize) {
    throw new RangeError(
      `at least ${sampleSize} correspondences are required`,
    );
  }
  const indices: number[] = [];
  if (sample === undefined) {
    for (let index = 0; index < sampleSize; index++) {
      indices.push(index);
    }
  } else {
    if (
      sample === null ||
      typeof sample !== "object" ||
      typeof (sample as { length?: unknown }).length !== "number"
    ) {
      throw new TypeError("sample must be an array-like of indices");
    }
    const raw = sample as ArrayLike<number>;
    if (!Number.isInteger(raw.length) || raw.length < 0) {
      throw new TypeError("sample length must be a non-negative integer");
    }
    if (raw.length !== sampleSize) {
      throw new RangeError(`sample must have length ${sampleSize}`);
    }
    const seen = new Set<number>();
    for (let position = 0; position < sampleSize; position++) {
      const value = raw[position];
      if (typeof value !== "number" || !Number.isInteger(value)) {
        throw new TypeError(`sample[${position}] must be an integer`);
      }
      if (value < 0 || value >= count) {
        throw new RangeError(`sample[${position}] is out of range`);
      }
      if (seen.has(value)) {
        throw new RangeError("sample indices must be distinct");
      }
      seen.add(value);
      indices.push(value);
    }
  }
  const sampledA = new Float64Array(sampleSize * 2);
  const sampledB = new Float64Array(sampleSize * 2);
  for (let position = 0; position < sampleSize; position++) {
    const source = (indices[position] as number) * 2;
    sampledA[position * 2] = a[source] as number;
    sampledA[position * 2 + 1] = a[source + 1] as number;
    sampledB[position * 2] = b[source] as number;
    sampledB[position * 2 + 1] = b[source + 1] as number;
  }
  return { a: sampledA, b: sampledB };
}

function linMul(
  first: ArrayLike<number>,
  second: ArrayLike<number>,
  out: Float64Array,
): void {
  for (let p = 0; p < 4; p++) {
    const left = first[p] as number;
    if (left === 0) {
      continue;
    }
    for (let q = 0; q < 4; q++) {
      const right = second[q] as number;
      if (right === 0) {
        continue;
      }
      const index = LIN_PAIR_INDEX[p * 4 + q] as number;
      out[index] = (out[index] as number) + left * right;
    }
  }
}

function quadTimesLin(
  quadratic: Float64Array,
  linear: ArrayLike<number>,
  out: Float64Array,
): void {
  for (let term = 0; term < 10; term++) {
    const coefficient = quadratic[10 + term] as number;
    if (coefficient === 0) {
      continue;
    }
    for (let variable = 0; variable < 4; variable++) {
      const factor = linear[variable] as number;
      if (factor === 0) {
        continue;
      }
      const index = QUAD_LIN_INDEX[term * 4 + variable] as number;
      out[index] = (out[index] as number) + coefficient * factor;
    }
  }
}

function addScaled(
  target: Float64Array,
  source: Float64Array,
  scale: number,
): void {
  for (let index = 0; index < target.length; index++) {
    target[index] =
      (target[index] as number) + scale * (source[index] as number);
  }
}

function normalizeRow(row: Float64Array): void {
  let maximum = 0;
  for (let index = 0; index < row.length; index++) {
    const magnitude = Math.abs(row[index] as number);
    if (magnitude > maximum) {
      maximum = magnitude;
    }
  }
  if (maximum > 0) {
    const scale = 1 / maximum;
    for (let index = 0; index < row.length; index++) {
      row[index] = (row[index] as number) * scale;
    }
  }
}

function buildConstraintRows(
  basis: readonly Float64Array[],
): Float64Array[] {
  // E = x*basis[0] + y*basis[1] + z*basis[2] + basis[3].
  const linear: Float64Array[] = [];
  for (let entry = 0; entry < 9; entry++) {
    linear.push(
      new Float64Array([
        basis[3]?.[entry] as number,
        basis[0]?.[entry] as number,
        basis[1]?.[entry] as number,
        basis[2]?.[entry] as number,
      ]),
    );
  }
  const entry = (row: number, column: number): Float64Array =>
    linear[row * 3 + column] as Float64Array;

  const products: Float64Array[][] = [];
  for (let row = 0; row < 3; row++) {
    const productRow: Float64Array[] = [];
    for (let column = 0; column < 3; column++) {
      const accumulator = new Float64Array(20);
      const temporary = new Float64Array(20);
      for (let k = 0; k < 3; k++) {
        temporary.fill(0);
        linMul(entry(row, k), entry(column, k), temporary);
        addScaled(accumulator, temporary, 1);
        // E E^T uses E[row, k] * E[column, k].
      }
      productRow.push(accumulator);
    }
    products.push(productRow);
  }

  const rows: Float64Array[] = [];
  const temporary = new Float64Array(20);

  // det(E) = E00(E11 E22 - E12 E21) - E01(E10 E22 - E12 E20)
  //          + E02(E10 E21 - E11 E20).
  const determinant = new Float64Array(20);
  const pair = new Float64Array(20);
  const term = new Float64Array(20);
  const addDetTerm = (
    sign: number,
    firstEntry: Float64Array,
    secondA: Float64Array,
    thirdA: Float64Array,
    secondB: Float64Array,
    thirdB: Float64Array,
  ): void => {
    pair.fill(0);
    temporary.fill(0);
    linMul(secondA, thirdA, temporary);
    addScaled(pair, temporary, 1);
    temporary.fill(0);
    linMul(secondB, thirdB, temporary);
    addScaled(pair, temporary, -1);
    term.fill(0);
    quadTimesLin(pair, firstEntry, term);
    addScaled(determinant, term, sign);
  };
  addDetTerm(1, entry(0, 0), entry(1, 1), entry(2, 2), entry(1, 2), entry(2, 1));
  addDetTerm(-1, entry(0, 1), entry(1, 0), entry(2, 2), entry(1, 2), entry(2, 0));
  addDetTerm(1, entry(0, 2), entry(1, 0), entry(2, 1), entry(1, 1), entry(2, 0));
  normalizeRow(determinant);
  rows.push(determinant);

  const trace = new Float64Array(20);
  for (let index = 0; index < 3; index++) {
    addScaled(trace, products[index]?.[index] as Float64Array, 1);
  }
  for (let row = 0; row < 3; row++) {
    for (let column = 0; column < 3; column++) {
      const equation = new Float64Array(20);
      const traceProduct = new Float64Array(20);
      quadTimesLin(
        trace,
        entry(row, column),
        traceProduct,
      );
      addScaled(equation, traceProduct, -1);
      const matrixProduct = new Float64Array(20);
      for (let k = 0; k < 3; k++) {
        temporary.fill(0);
        quadTimesLin(
          products[row]?.[k] as Float64Array,
          entry(k, column),
          temporary,
        );
        addScaled(matrixProduct, temporary, 1);
      }
      addScaled(equation, matrixProduct, 2);
      normalizeRow(equation);
      rows.push(equation);
    }
  }
  return rows;
}

function gaussJordanReduced(
  rows: readonly Float64Array[],
): Float64Array[] | undefined {
  const matrix = rows.map((row) => row.slice() as Float64Array);
  let maximum = 0;
  for (const row of matrix) {
    for (let index = 0; index < row.length; index++) {
      const magnitude = Math.abs(row[index] as number);
      if (magnitude > maximum) {
        maximum = magnitude;
      }
    }
  }
  if (maximum === 0) {
    return undefined;
  }
  const threshold = PIVOT_TOLERANCE * maximum;
  for (let column = 0; column < 10; column++) {
    let pivotRow = column;
    let pivotMagnitude = 0;
    for (let row = column; row < 10; row++) {
      const magnitude = Math.abs(
        (matrix[row] as Float64Array)[column] as number,
      );
      if (magnitude > pivotMagnitude) {
        pivotMagnitude = magnitude;
        pivotRow = row;
      }
    }
    if (pivotMagnitude <= threshold) {
      return undefined;
    }
    if (pivotRow !== column) {
      const temporary = matrix[column] as Float64Array;
      matrix[column] = matrix[pivotRow] as Float64Array;
      matrix[pivotRow] = temporary;
    }
    const pivot = matrix[column] as Float64Array;
    const inverse = 1 / (pivot[column] as number);
    for (let index = column; index < 20; index++) {
      pivot[index] = (pivot[index] as number) * inverse;
    }
    for (let row = 0; row < 10; row++) {
      if (row === column) {
        continue;
      }
      const current = matrix[row] as Float64Array;
      const factor = current[column] as number;
      if (factor === 0) {
        continue;
      }
      for (let index = column; index < 20; index++) {
        current[index] =
          (current[index] as number) -
          factor * (pivot[index] as number);
      }
    }
  }
  return matrix;
}

function buildActionMatrix(reduced: readonly Float64Array[]): Float64Array {
  const action = new Float64Array(100);
  const columns: readonly number[] = [2, 4, 5, 7, 8, 9];
  for (let column = 0; column < 6; column++) {
    const cubic = columns[column] as number;
    const source = reduced[cubic] as Float64Array;
    for (let row = 0; row < 10; row++) {
      action[row * 10 + column] = -(source[10 + row] as number);
    }
  }
  const lower: readonly number[] = [2, 4, 5, 8];
  for (let index = 0; index < 4; index++) {
    const column = 6 + index;
    action[(lower[index] as number) * 10 + column] = 1;
  }
  return action;
}

function characteristicPolynomial(
  matrix: Float64Array,
  size: number,
): Float64Array {
  const schur = new SchurDecomposition(new DenseMatrix(size, size, matrix));
  const t = schur.t().toArray();
  let scale = 0;
  for (const value of t) {
    const magnitude = Math.abs(value);
    if (magnitude > scale) {
      scale = magnitude;
    }
  }
  const blockThreshold = 1e-10 * Math.max(1, scale);
  let polynomial = new Polynomial([1]);
  for (let index = 0; index < size; ) {
    if (index + 1 < size) {
      const lower = t[(index + 1) * size + index] as number;
      if (Math.abs(lower) > blockThreshold) {
        const a = t[index * size + index] as number;
        const b = t[index * size + index + 1] as number;
        const c = lower;
        const d = t[(index + 1) * size + index + 1] as number;
        polynomial = polynomial.multiply(
          new Polynomial([a * d - b * c, -(a + d), 1]),
        );
        index += 2;
        continue;
      }
    }
    polynomial = polynomial.multiply(
      new Polynomial([-(t[index * size + index] as number), 1]),
    );
    index += 1;
  }
  const coefficients = polynomial.toArray();
  let maximum = 0;
  for (const value of coefficients) {
    const magnitude = Math.abs(value);
    if (magnitude > maximum) {
      maximum = magnitude;
    }
  }
  if (maximum > 0) {
    for (let index = 0; index < coefficients.length; index++) {
      coefficients[index] = (coefficients[index] as number) / maximum;
    }
  }
  return coefficients;
}

function solveActionMatrixRoot(
  action: Float64Array,
  z: number,
): { x: number; y: number } | undefined {
  // l = [x^2, xy, xz, y^2, yz, z^2, x, y, z, 1] = L(z) u,
  // u = [x^2, xy, y^2, x, y, 1].
  const L = new Float64Array(10 * 6);
  const set = (row: number, column: number, value: number): void => {
    L[row * 6 + column] = value;
  };
  set(0, 0, 1);
  set(1, 1, 1);
  set(2, 3, z);
  set(3, 2, 1);
  set(4, 4, z);
  set(5, 5, z * z);
  set(6, 3, 1);
  set(7, 4, 1);
  set(8, 5, z);
  set(9, 5, 1);

  const K = new Float64Array(10 * 6);
  for (let row = 0; row < 10; row++) {
    for (let column = 0; column < 6; column++) {
      let value = -(z * (L[row * 6 + column] as number));
      for (let inner = 0; inner < 10; inner++) {
        value +=
          (action[inner * 10 + row] as number) *
          (L[inner * 6 + column] as number);
      }
      K[row * 6 + column] = value;
    }
  }
  let svd: SVDFactorization;
  try {
    svd = new SVDFactorization(new DenseMatrix(10, 6, K));
  } catch {
    return undefined;
  }
  const v = svd.v().toArray();
  const vector = (row: number): number => v[row * 6 + 5] as number;
  const scale = vector(5);
  if (!Number.isFinite(scale) || Math.abs(scale) <= 1e-14) {
    return undefined;
  }
  const x = vector(3) / scale;
  const y = vector(4) / scale;
  if (!Number.isFinite(x) || !Number.isFinite(y)) {
    return undefined;
  }
  return { x, y };
}

function evaluateConstraints(
  rows: readonly Float64Array[],
  x: number,
  y: number,
  z: number,
): { values: Float64Array; jacobian: Float64Array } {
  const xPowers = [1, x, x * x, x * x * x];
  const yPowers = [1, y, y * y, y * y * y];
  const zPowers = [1, z, z * z, z * z * z];
  const values = new Float64Array(10);
  const jacobian = new Float64Array(30);
  for (let row = 0; row < rows.length; row++) {
    const coefficients = rows[row] as Float64Array;
    let value = 0;
    let dx = 0;
    let dy = 0;
    let dz = 0;
    for (let term = 0; term < 20; term++) {
      const coefficient = coefficients[term] as number;
      if (coefficient === 0) {
        continue;
      }
      const [ex, ey, ez] = MONOMIAL_EXPONENTS[term] as readonly [
        number,
        number,
        number,
      ];
      const px = xPowers[ex] as number;
      const py = yPowers[ey] as number;
      const pz = zPowers[ez] as number;
      const monomial = px * py * pz;
      value += coefficient * monomial;
      if (ex > 0) {
        dx +=
          coefficient *
          ex *
          (xPowers[ex - 1] as number) *
          py *
          pz;
      }
      if (ey > 0) {
        dy +=
          coefficient *
          ey *
          px *
          (yPowers[ey - 1] as number) *
          pz;
      }
      if (ez > 0) {
        dz +=
          coefficient *
          ez *
          px *
          py *
          (zPowers[ez - 1] as number);
      }
    }
    values[row] = value;
    jacobian[row * 3] = dx;
    jacobian[row * 3 + 1] = dy;
    jacobian[row * 3 + 2] = dz;
  }
  return { values, jacobian };
}

function residualNorm(values: Float64Array): number {
  let sum = 0;
  for (let index = 0; index < values.length; index++) {
    const value = values[index] as number;
    sum += value * value;
  }
  return Math.sqrt(sum);
}

function polishSolution(
  rows: readonly Float64Array[],
  initial: { x: number; y: number; z: number },
): { x: number; y: number; z: number } | undefined {
  let x = initial.x;
  let y = initial.y;
  let z = initial.z;
  for (let iteration = 0; iteration < POLISH_ITERATIONS; iteration++) {
    const { values, jacobian } = evaluateConstraints(rows, x, y, z);
    const currentNorm = residualNorm(values);
    if (currentNorm <= 1e-14) {
      return { x, y, z };
    }
    const rhs = new Float64Array(10);
    for (let equation = 0; equation < 10; equation++) {
      rhs[equation] = -(values[equation] as number);
    }
    let step: Float64Array | undefined;
    try {
      step = new SVDFactorization(new DenseMatrix(10, 3, jacobian)).solve(rhs);
    } catch {
      step = undefined;
    }
    if (step === undefined) {
      return currentNorm <= CONSTRAINT_TOLERANCE
        ? { x, y, z }
        : undefined;
    }
    let accepted = false;
    let scale = 1;
    for (let attempt = 0; attempt < 3; attempt++) {
      const candidateX = x + scale * (step[0] as number);
      const candidateY = y + scale * (step[1] as number);
      const candidateZ = z + scale * (step[2] as number);
      const candidate = evaluateConstraints(
        rows,
        candidateX,
        candidateY,
        candidateZ,
      );
      if (residualNorm(candidate.values) < currentNorm) {
        x = candidateX;
        y = candidateY;
        z = candidateZ;
        accepted = true;
        break;
      }
      scale *= 0.5;
    }
    if (!accepted) {
      return currentNorm <= CONSTRAINT_TOLERANCE
        ? { x, y, z }
        : undefined;
    }
  }
  const final = evaluateConstraints(rows, x, y, z);
  return residualNorm(final.values) <= CONSTRAINT_TOLERANCE
    ? { x, y, z }
    : undefined;
}

function buildEssentialMatrix(
  basis: readonly Float64Array[],
  solution: { x: number; y: number; z: number },
): Float64Array {
  const raw = new Float64Array(9);
  for (let index = 0; index < 9; index++) {
    raw[index] =
      solution.x * (basis[0]?.[index] as number) +
      solution.y * (basis[1]?.[index] as number) +
      solution.z * (basis[2]?.[index] as number) +
      (basis[3]?.[index] as number);
  }
  let norm = 0;
  for (const value of raw) {
    norm += value * value;
  }
  norm = Math.sqrt(norm);
  if (!(norm > 0)) {
    return new Float64Array(9);
  }
  const scaled = new Float64Array(9);
  const target = Math.SQRT2 / norm;
  for (let index = 0; index < 9; index++) {
    scaled[index] = (raw[index] as number) * target;
  }
  const svd = new SVDFactorization(new DenseMatrix(3, 3, scaled));
  const u = svd.u().toArray();
  const v = svd.v().toArray();
  const projected = new Float64Array(9);
  for (let row = 0; row < 3; row++) {
    for (let column = 0; column < 3; column++) {
      let sum = 0;
      for (let k = 0; k < 2; k++) {
        sum +=
          (u[row * 3 + k] as number) * (v[column * 3 + k] as number);
      }
      projected[row * 3 + column] = sum;
    }
  }
  let dot = 0;
  for (let index = 0; index < 9; index++) {
    dot += (projected[index] as number) * (raw[index] as number);
  }
  if (dot < 0) {
    for (let index = 0; index < 9; index++) {
      projected[index] = -(projected[index] as number);
    }
  }
  return projected;
}

function epipolarResidual(
  matrix: Float64Array,
  a: Float64Array,
  b: Float64Array,
): number {
  let maximum = 0;
  for (let index = 0; index < a.length / 2; index++) {
    const ax = a[index * 2] as number;
    const ay = a[index * 2 + 1] as number;
    const bx = b[index * 2] as number;
    const by = b[index * 2 + 1] as number;
    const row0 =
      (matrix[0] as number) * ax +
      (matrix[1] as number) * ay +
      (matrix[2] as number);
    const row1 =
      (matrix[3] as number) * ax +
      (matrix[4] as number) * ay +
      (matrix[5] as number);
    const row2 =
      (matrix[6] as number) * ax +
      (matrix[7] as number) * ay +
      (matrix[8] as number);
    const value = bx * row0 + by * row1 + row2;
    const magnitude = Math.abs(value);
    if (magnitude > maximum) {
      maximum = magnitude;
    }
  }
  return maximum;
}

function solveFivePointEssential(
  points: Correspondences2D,
  sample?: ArrayLike<number>,
  options: FivePointEssentialOptions = {},
): { models: Float64Array[]; status: SolverStatus } {
  if (options === null || typeof options !== "object" || Array.isArray(options)) {
    throw new TypeError("options must be an object");
  }
  const method = options.method === undefined ? "sturm" : options.method;
  if (method !== "sturm" && method !== "action-matrix") {
    throw new TypeError("method must be 'sturm' or 'action-matrix'");
  }
  const polish = options.polish === undefined ? true : options.polish;
  if (typeof polish !== "boolean") {
    throw new TypeError("polish must be a boolean");
  }
  const { a, b } = resolveSample(points, sample, 5);

  const constraint = new Float64Array(5 * 9);
  for (let point = 0; point < 5; point++) {
    const ax = a[point * 2] as number;
    const ay = a[point * 2 + 1] as number;
    const bx = b[point * 2] as number;
    const by = b[point * 2 + 1] as number;
    const base = point * 9;
    constraint[base] = bx * ax;
    constraint[base + 1] = bx * ay;
    constraint[base + 2] = bx;
    constraint[base + 3] = by * ax;
    constraint[base + 4] = by * ay;
    constraint[base + 5] = by;
    constraint[base + 6] = ax;
    constraint[base + 7] = ay;
    constraint[base + 8] = 1;
  }
  const normal = new Float64Array(81);
  for (let row = 0; row < 5; row++) {
    for (let first = 0; first < 9; first++) {
      const left = constraint[row * 9 + first] as number;
      for (let second = 0; second < 9; second++) {
        normal[first * 9 + second] =
          (normal[first * 9 + second] as number) +
          left * (constraint[row * 9 + second] as number);
      }
    }
  }
  let normalSvd: SVDFactorization;
  try {
    normalSvd = new SVDFactorization(new DenseMatrix(9, 9, normal));
  } catch {
    return { models: [], status: "breakdown" };
  }
  const normalRankTolerance = (normalSvd.singularValue(0) as number) * 1e-11;
  if (normalSvd.rank(normalRankTolerance) < 5) {
    return { models: [], status: "degenerate" };
  }
  const v = normalSvd.v().toArray();
  const basis: Float64Array[] = [];
  for (let index = 5; index < 9; index++) {
    const vector = new Float64Array(9);
    for (let row = 0; row < 9; row++) {
      vector[row] = v[row * 9 + index] as number;
    }
    basis.push(vector);
  }

  const chartRotations: readonly Float64Array[] = [
    new Float64Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]),
    new Float64Array([
      0.5, 0.5, 0.5, 0.5,
      0.5, -0.5, 0.5, -0.5,
      0.5, 0.5, -0.5, -0.5,
      0.5, -0.5, -0.5, 0.5,
    ]),
  ];
  const models: Float64Array[] = [];
  let sawDegenerate = false;
  let sawFailure = false;
  for (const rotation of chartRotations) {
    const chartBasis: Float64Array[] = [];
    for (let column = 0; column < 4; column++) {
      const vector = new Float64Array(9);
      for (let row = 0; row < 4; row++) {
        const factor = rotation[row * 4 + column] as number;
        if (factor === 0) {
          continue;
        }
        const source = basis[row] as Float64Array;
        for (let entry = 0; entry < 9; entry++) {
          vector[entry] =
            (vector[entry] as number) +
            factor * (source[entry] as number);
        }
      }
      chartBasis.push(vector);
    }
    const rows = buildConstraintRows(chartBasis);
    const reduced = gaussJordanReduced(rows);
    if (reduced === undefined) {
      sawDegenerate = true;
      continue;
    }
    const action = buildActionMatrix(reduced);

    let zRoots: number[];
    if (method === "sturm") {
      let coefficients: Float64Array;
      try {
        coefficients = characteristicPolynomial(action, 10);
      } catch {
        sawFailure = true;
        continue;
      }
      let roots: Float64Array;
      try {
        const sturm = new SturmSequence(coefficients);
        roots = sturm.realRoots();
      } catch {
        sawFailure = true;
        continue;
      }
      zRoots = Array.from(roots).filter((root) => Number.isFinite(root));
    } else {
      let schur: SchurDecomposition;
      try {
        schur = new SchurDecomposition(new DenseMatrix(10, 10, action));
      } catch {
        sawFailure = true;
        continue;
      }
      let eigenvalues: ReturnType<SchurDecomposition["eigenvalues"]>;
      try {
        eigenvalues = schur.eigenvalues();
      } catch {
        sawFailure = true;
        continue;
      }
      zRoots = [];
      for (const eigenvalue of eigenvalues) {
        const magnitude = Math.hypot(eigenvalue.real, eigenvalue.imaginary);
        if (
          eigenvalue.imaginary === 0 ||
          Math.abs(eigenvalue.imaginary) < 1e-10 * magnitude
        ) {
          zRoots.push(eigenvalue.real);
        }
      }
    }
    zRoots.sort((left, right) => left - right);

    for (const z of zRoots) {
      const xy = solveActionMatrixRoot(action, z);
      if (xy === undefined) {
        continue;
      }
      let solution: { x: number; y: number; z: number } | undefined = {
        x: xy.x,
        y: xy.y,
        z,
      };
      if (polish) {
        solution = polishSolution(rows, solution);
      } else {
        const { values } = evaluateConstraints(
          rows,
          solution.x,
          solution.y,
          solution.z,
        );
        if (residualNorm(values) > CONSTRAINT_TOLERANCE) {
          continue;
        }
      }
      if (solution === undefined) {
        continue;
      }
      const model = buildEssentialMatrix(chartBasis, solution);
      let finite = true;
      for (const value of model) {
        if (!Number.isFinite(value)) {
          finite = false;
          break;
        }
      }
      if (!finite || epipolarResidual(model, a, b) > 1e-9) {
        continue;
      }
      let duplicate = false;
      for (const existing of models) {
        let same = 0;
        let opposite = 0;
        for (let index = 0; index < 9; index++) {
          same +=
            ((existing[index] as number) - (model[index] as number)) ** 2;
          opposite +=
            ((existing[index] as number) + (model[index] as number)) ** 2;
        }
        if (Math.min(same, opposite) < 1e-14) {
          duplicate = true;
          break;
        }
      }
      if (!duplicate) {
        models.push(model);
      }
    }
  }
  if (models.length > 0) {
    return { models: models.slice(0, 10), status: "converged" };
  }
  if (sawDegenerate) {
    return { models: [], status: "degenerate" };
  }
  if (sawFailure) {
    return { models: [], status: "breakdown" };
  }
  return { models: [], status: "breakdown" };
}

export const fivePointEssential: FivePointEssentialSolver = {
  sampleSize: 5,
  maxSolutions: 10,
  solve: solveFivePointEssential,
};

function cubicRealRoots(
  c0: number,
  c1: number,
  c2: number,
  c3: number,
): number[] {
  if (!Number.isFinite(c3) || !Number.isFinite(c2) || !Number.isFinite(c1) ||
    !Number.isFinite(c0)) {
    return [];
  }
  const scale = Math.max(
    Math.abs(c0),
    Math.abs(c1),
    Math.abs(c2),
    Math.abs(c3),
  );
  if (!(scale > 0)) {
    return [];
  }
  if (Math.abs(c3) <= 1e-14 * scale) {
    if (Math.abs(c2) <= 1e-14 * scale) {
      if (Math.abs(c1) <= 1e-14 * scale) {
        return [];
      }
      const root = -c0 / c1;
      return Number.isFinite(root) ? [root] : [];
    }
    return quadraticRoots(c2, c1, c0)
      .filter((root) => root.value.imaginary === 0)
      .map((root) => root.value.real)
      .filter((root) => Number.isFinite(root));
  }
  const a = c3;
  const b = c2 / a;
  const c = c1 / a;
  const d = c0 / a;
  const shift = b / 3;
  const p = c - (b * b) / 3;
  const q = (2 * b * b * b) / 27 - (b * c) / 3 + d;
  const discriminant = (q * q) / 4 + (p * p * p) / 27;
  const tolerance =
    1e-14 * Math.max(1, Math.abs(q * q), Math.abs(p * p * p));
  let roots: number[];
  if (discriminant > tolerance) {
    const sqrt = Math.sqrt(discriminant);
    const u = Math.cbrt(-q / 2 + sqrt);
    const v = Math.cbrt(-q / 2 - sqrt);
    roots = [u + v - shift];
  } else if (discriminant < -tolerance && p < 0) {
    const radius = 2 * Math.sqrt(-p / 3);
    const argument = Math.max(
      -1,
      Math.min(
        1,
        (3 * q) / (2 * p) * Math.sqrt(-3 / p),
      ),
    );
    const angle = Math.acos(argument) / 3;
    roots = [
      radius * Math.cos(angle) - shift,
      radius * Math.cos(angle - (2 * Math.PI) / 3) - shift,
      radius * Math.cos(angle - (4 * Math.PI) / 3) - shift,
    ];
  } else {
    const base = Math.cbrt(-q / 2);
    roots = [2 * base - shift, -base - shift, -base - shift];
  }
  const unique: number[] = [];
  for (const root of roots.sort((left, right) => left - right)) {
    if (!Number.isFinite(root)) {
      continue;
    }
    if (
      unique.length === 0 ||
      Math.abs(root - (unique[unique.length - 1] as number)) >
        1e-9 * Math.max(1, Math.abs(root))
    ) {
      unique.push(root);
    }
  }
  return unique;
}

function hartleyTransform(
  xValues: Float64Array,
  yValues: Float64Array,
): { transform: Float64Array; normalizedX: Float64Array; normalizedY: Float64Array } | undefined {
  const count = xValues.length;
  let sumX = 0;
  let sumY = 0;
  for (let index = 0; index < count; index++) {
    sumX += xValues[index] as number;
    sumY += yValues[index] as number;
  }
  const centerX = sumX / count;
  const centerY = sumY / count;
  let meanDistance = 0;
  for (let index = 0; index < count; index++) {
    meanDistance += Math.hypot(
      (xValues[index] as number) - centerX,
      (yValues[index] as number) - centerY,
    );
  }
  meanDistance /= count;
  if (!(meanDistance > 0) || !Number.isFinite(meanDistance)) {
    return undefined;
  }
  const scale = Math.SQRT2 / meanDistance;
  const transform = new Float64Array([
    scale,
    0,
    -scale * centerX,
    0,
    scale,
    -scale * centerY,
    0,
    0,
    1,
  ]);
  const normalizedX = new Float64Array(count);
  const normalizedY = new Float64Array(count);
  for (let index = 0; index < count; index++) {
    normalizedX[index] = scale * ((xValues[index] as number) - centerX);
    normalizedY[index] = scale * ((yValues[index] as number) - centerY);
  }
  return { transform, normalizedX, normalizedY };
}

function multiply3x3(left: Float64Array, right: Float64Array): Float64Array {
  const result = new Float64Array(9);
  for (let row = 0; row < 3; row++) {
    for (let column = 0; column < 3; column++) {
      let sum = 0;
      for (let k = 0; k < 3; k++) {
        sum +=
          (left[row * 3 + k] as number) * (right[k * 3 + column] as number);
      }
      result[row * 3 + column] = sum;
    }
  }
  return result;
}

function transpose3x3(matrix: Float64Array): Float64Array {
  return new Float64Array([
    matrix[0] as number,
    matrix[3] as number,
    matrix[6] as number,
    matrix[1] as number,
    matrix[4] as number,
    matrix[7] as number,
    matrix[2] as number,
    matrix[5] as number,
    matrix[8] as number,
  ]);
}

function solveSevenPointFundamental(
  points: Correspondences2D,
  sample?: ArrayLike<number>,
): { models: Float64Array[]; status: SolverStatus } {
  const { a, b } = resolveSample(points, sample, 7);
  const ax = new Float64Array(7);
  const ay = new Float64Array(7);
  const bx = new Float64Array(7);
  const by = new Float64Array(7);
  for (let index = 0; index < 7; index++) {
    ax[index] = a[index * 2] as number;
    ay[index] = a[index * 2 + 1] as number;
    bx[index] = b[index * 2] as number;
    by[index] = b[index * 2 + 1] as number;
  }
  const leftNormalization = hartleyTransform(ax, ay);
  const rightNormalization = hartleyTransform(bx, by);
  if (leftNormalization === undefined || rightNormalization === undefined) {
    return { models: [], status: "degenerate" };
  }
  const constraint = new Float64Array(7 * 9);
  for (let point = 0; point < 7; point++) {
    const px = leftNormalization.normalizedX[point] as number;
    const py = leftNormalization.normalizedY[point] as number;
    const qx = rightNormalization.normalizedX[point] as number;
    const qy = rightNormalization.normalizedY[point] as number;
    const base = point * 9;
    constraint[base] = qx * px;
    constraint[base + 1] = qx * py;
    constraint[base + 2] = qx;
    constraint[base + 3] = qy * px;
    constraint[base + 4] = qy * py;
    constraint[base + 5] = qy;
    constraint[base + 6] = px;
    constraint[base + 7] = py;
    constraint[base + 8] = 1;
  }
  let svd: SVDFactorization;
  try {
    svd = new SVDFactorization(new DenseMatrix(7, 9, constraint), {
      full: true,
    });
  } catch {
    return { models: [], status: "breakdown" };
  }
  const rankTolerance = (svd.singularValue(0) as number) * 1e-11;
  if (svd.rank(rankTolerance) < 7) {
    return { models: [], status: "degenerate" };
  }
  const v = svd.v().toArray();
  const first = new Float64Array(9);
  const second = new Float64Array(9);
  for (let row = 0; row < 9; row++) {
    first[row] = v[row * 9 + 7] as number;
    second[row] = v[row * 9 + 8] as number;
  }

  const rises = (entry: number): Polynomial =>
    new Polynomial([
      second[entry] as number,
      (first[entry] as number) - (second[entry] as number),
    ]);
  const p00 = rises(0);
  const p01 = rises(1);
  const p02 = rises(2);
  const p10 = rises(3);
  const p11 = rises(4);
  const p12 = rises(5);
  const p20 = rises(6);
  const p21 = rises(7);
  const p22 = rises(8);
  const determinant = p00
    .multiply(p11.multiply(p22).subtract(p12.multiply(p21)))
    .subtract(
      p01.multiply(p10.multiply(p22).subtract(p12.multiply(p20))),
    )
    .add(
      p02.multiply(p10.multiply(p21).subtract(p11.multiply(p20))),
    );
  if (determinant.isZero) {
    return { models: [], status: "degenerate" };
  }
  const coefficients = determinant.toArray();
  if (coefficients.length > 4) {
    return { models: [], status: "breakdown" };
  }
  const alphaRoots = cubicRealRoots(
    coefficients[0] ?? 0,
    coefficients[1] ?? 0,
    coefficients[2] ?? 0,
    coefficients[3] ?? 0,
  );
  if (alphaRoots.length === 0) {
    return { models: [], status: "breakdown" };
  }
  const leftMatrix = leftNormalization.transform;
  const rightMatrix = rightNormalization.transform;
  const leftTranspose = transpose3x3(leftMatrix);
  const rightTranspose = transpose3x3(rightMatrix);
  const models: Float64Array[] = [];
  for (const alpha of alphaRoots) {
    const normalizedF = new Float64Array(9);
    for (let index = 0; index < 9; index++) {
      normalizedF[index] =
        alpha * (first[index] as number) +
        (1 - alpha) * (second[index] as number);
    }
    const denormalized = multiply3x3(
      multiply3x3(rightTranspose, normalizedF),
      leftMatrix,
    );
    let norm = 0;
    for (const value of denormalized) {
      norm += value * value;
    }
    norm = Math.sqrt(norm);
    if (!(norm > 0) || !Number.isFinite(norm)) {
      continue;
    }
    for (let index = 0; index < 9; index++) {
      denormalized[index] = (denormalized[index] as number) / norm;
    }
    models.push(denormalized);
  }
  return {
    models,
    status: models.length > 0 ? "converged" : "breakdown",
  };
}

export const sevenPointFundamental: MinimalSolver<Float64Array> = {
  sampleSize: 7,
  maxSolutions: 3,
  solve: solveSevenPointFundamental,
};

function readEssentialMatrix(input: ArrayLike<number>): Float64Array {
  const array = readArrayLikeNumbers(input, "E");
  if (array.length !== 9) {
    throw new RangeError("E must have length 9");
  }
  return new Float64Array(Array.from(array));
}

function det3(m: ArrayLike<number>): number {
  const a = m[0] as number;
  const b = m[1] as number;
  const c = m[2] as number;
  const d = m[3] as number;
  const e = m[4] as number;
  const f = m[5] as number;
  const g = m[6] as number;
  const h = m[7] as number;
  const i = m[8] as number;
  return a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g);
}

export function decomposeEssential(E: ArrayLike<number>): SE3[] {
  const matrix = readEssentialMatrix(E);
  const svd = new SVDFactorization(new DenseMatrix(3, 3, matrix));
  const u = svd.u().toArray();
  const v = svd.v().toArray();
  if (det3(u) < 0) {
    for (let row = 0; row < 3; row++) {
      u[row * 3 + 2] = -(u[row * 3 + 2] as number);
    }
  }
  if (det3(v) < 0) {
    for (let row = 0; row < 3; row++) {
      v[row * 3 + 2] = -(v[row * 3 + 2] as number);
    }
  }
  const w = new Float64Array([0, -1, 0, 1, 0, 0, 0, 0, 1]);
  const wTranspose = transpose3x3(w);
  const vTranspose = transpose3x3(v);
  const rotationA = multiply3x3(multiply3x3(u, w), vTranspose);
  const rotationB = multiply3x3(multiply3x3(u, wTranspose), vTranspose);
  let tx = u[2] as number;
  let ty = u[5] as number;
  let tz = u[8] as number;
  const length = Math.hypot(tx, ty, tz);
  if (!(length > 0)) {
    return [];
  }
  tx /= length;
  ty /= length;
  tz /= length;
  const candidates: Array<{ rotation: Float64Array; translation: [number, number, number] }> = [];
  for (const rotation of [rotationA, rotationB]) {
    const rotationTranspose = transpose3x3(rotation);
    for (const sign of [1, -1]) {
      const translation: [number, number, number] = [
        sign * tx,
        sign * ty,
        sign * tz,
      ];
      const poseRotation = SO3.fromMatrix(rotationTranspose, { project: true });
      const rotatedTranslation = poseRotation.apply(translation);
      candidates.push({
        rotation: rotationTranspose,
        translation: [
          -rotatedTranslation[0],
          -rotatedTranslation[1],
          -rotatedTranslation[2],
        ],
      });
    }
  }
  return candidates.map(({ rotation, translation }) => {
    const rotationValue = SO3.fromMatrix(rotation, { project: true });
    return new SE3(rotationValue, translation);
  });
}

interface ResolvedPairIndices {
  a: Float64Array;
  b: Float64Array;
  count: number;
}

function resolveCorrespondenceSelection(
  points: Correspondences2D,
  indices: ArrayLike<number> | undefined,
  name = "indices",
): ResolvedPairIndices {
  const { a, b, count } = readCorrespondences(points);
  const selected: number[] = [];
  if (indices === undefined) {
    for (let index = 0; index < count; index++) {
      selected.push(index);
    }
  } else {
    if (
      indices === null ||
      typeof indices !== "object" ||
      typeof (indices as { length?: unknown }).length !== "number"
    ) {
      throw new TypeError(`${name} must be an array-like of indices`);
    }
    const raw = indices as ArrayLike<number>;
    if (!Number.isInteger(raw.length) || raw.length < 0) {
      throw new TypeError(`${name} length must be a non-negative integer`);
    }
    for (let position = 0; position < raw.length; position++) {
      const value = raw[position];
      if (typeof value !== "number" || !Number.isInteger(value)) {
        throw new TypeError(`${name}[${position}] must be an integer`);
      }
      if (value < 0 || value >= count) {
        throw new RangeError(`${name}[${position}] is out of range`);
      }
      selected.push(value);
    }
  }
  const pairA = new Float64Array(selected.length * 2);
  const pairB = new Float64Array(selected.length * 2);
  for (let position = 0; position < selected.length; position++) {
    const source = (selected[position] as number) * 2;
    pairA[position * 2] = a[source] as number;
    pairA[position * 2 + 1] = a[source + 1] as number;
    pairB[position * 2] = b[source] as number;
    pairB[position * 2 + 1] = b[source + 1] as number;
  }
  return { a: pairA, b: pairB, count: selected.length };
}

function triangulateDlt(
  pose: SE3,
  a: Float64Array,
  b: Float64Array,
  count: number,
): TriangulateResult {
  const inverse = pose.inverse();
  const rotation = inverse.rotation.matrix();
  const translation = inverse.translation;
  const p2Row0 = [
    rotation[0] as number,
    rotation[1] as number,
    rotation[2] as number,
    translation[0],
  ];
  const p2Row1 = [
    rotation[3] as number,
    rotation[4] as number,
    rotation[5] as number,
    translation[1],
  ];
  const p2Row2 = [
    rotation[6] as number,
    rotation[7] as number,
    rotation[8] as number,
    translation[2],
  ];
  const points = new Float64Array(count * 3);
  const depths1 = new Float64Array(count);
  const depths2 = new Float64Array(count);
  for (let index = 0; index < count; index++) {
    const ax = a[index * 2] as number;
    const ay = a[index * 2 + 1] as number;
    const bx = b[index * 2] as number;
    const by = b[index * 2 + 1] as number;
    const system = new Float64Array(16);
    system[0] = -1;
    system[1] = 0;
    system[2] = ax;
    system[3] = 0;
    system[4] = 0;
    system[5] = -1;
    system[6] = ay;
    system[7] = 0;
    for (let column = 0; column < 4; column++) {
      system[8 + column] =
        bx * (p2Row2[column] as number) - (p2Row0[column] as number);
      system[12 + column] =
        by * (p2Row2[column] as number) - (p2Row1[column] as number);
    }
    const svd = new SVDFactorization(new DenseMatrix(4, 4, system));
    const v = svd.v().toArray();
    const hx = v[3] as number;
    const hy = v[7] as number;
    const hz = v[11] as number;
    const hw = v[15] as number;
    if (Math.abs(hw) <= 1e-12) {
      points[index * 3] = Number.POSITIVE_INFINITY;
      points[index * 3 + 1] = Number.POSITIVE_INFINITY;
      points[index * 3 + 2] = Number.POSITIVE_INFINITY;
      depths1[index] = Number.POSITIVE_INFINITY;
      depths2[index] = Number.POSITIVE_INFINITY;
      continue;
    }
    const x = hx / hw;
    const y = hy / hw;
    const z = hz / hw;
    points[index * 3] = x;
    points[index * 3 + 1] = y;
    points[index * 3 + 2] = z;
    depths1[index] = z;
    const second = inverse.apply([x, y, z]);
    depths2[index] = second[2];
  }
  return { points, depths1, depths2 };
}

function triangulateMidpoint(
  pose: SE3,
  a: Float64Array,
  b: Float64Array,
  count: number,
): TriangulateResult {
  const rotation = pose.rotation.matrix();
  const origin = pose.translation;
  const points = new Float64Array(count * 3);
  const depths1 = new Float64Array(count);
  const depths2 = new Float64Array(count);
  for (let index = 0; index < count; index++) {
    const ax = a[index * 2] as number;
    const ay = a[index * 2 + 1] as number;
    const bx = b[index * 2] as number;
    const by = b[index * 2 + 1] as number;
    const direction1: [number, number, number] = [ax, ay, 1];
    const direction2: [number, number, number] = [
      (rotation[0] as number) * bx +
        (rotation[1] as number) * by +
        (rotation[2] as number),
      (rotation[3] as number) * bx +
        (rotation[4] as number) * by +
        (rotation[5] as number),
      (rotation[6] as number) * bx +
        (rotation[7] as number) * by +
        (rotation[8] as number),
    ];
    const rx = -origin[0];
    const ry = -origin[1];
    const rz = -origin[2];
    const aa =
      direction1[0] * direction1[0] +
      direction1[1] * direction1[1] +
      direction1[2] * direction1[2];
    const bb =
      direction1[0] * direction2[0] +
      direction1[1] * direction2[1] +
      direction1[2] * direction2[2];
    const cc =
      direction2[0] * direction2[0] +
      direction2[1] * direction2[1] +
      direction2[2] * direction2[2];
    const dd =
      direction1[0] * rx + direction1[1] * ry + direction1[2] * rz;
    const ee =
      direction2[0] * rx + direction2[1] * ry + direction2[2] * rz;
    const denominator = aa * cc - bb * bb;
    if (Math.abs(denominator) <= 1e-12 * aa * cc) {
      points[index * 3] = Number.POSITIVE_INFINITY;
      points[index * 3 + 1] = Number.POSITIVE_INFINITY;
      points[index * 3 + 2] = Number.POSITIVE_INFINITY;
      depths1[index] = Number.POSITIVE_INFINITY;
      depths2[index] = Number.POSITIVE_INFINITY;
      continue;
    }
    const s = (bb * ee - cc * dd) / denominator;
    const u = (aa * ee - bb * dd) / denominator;
    const point1 = [
      s * direction1[0],
      s * direction1[1],
      s * direction1[2],
    ];
    const point2 = [
      origin[0] + u * direction2[0],
      origin[1] + u * direction2[1],
      origin[2] + u * direction2[2],
    ];
    const x = (point1[0] + point2[0]) / 2;
    const y = (point1[1] + point2[1]) / 2;
    const z = (point1[2] + point2[2]) / 2;
    points[index * 3] = x;
    points[index * 3 + 1] = y;
    points[index * 3 + 2] = z;
    depths1[index] = z;
    const second = pose.inverse().apply([x, y, z]);
    depths2[index] = second[2];
  }
  return { points, depths1, depths2 };
}

export function selectPoseByCheirality(
  E: ArrayLike<number>,
  points: Correspondences2D,
  indices?: ArrayLike<number>,
): SelectPoseResult {
  const candidates = decomposeEssential(E);
  const selection = resolveCorrespondenceSelection(points, indices);
  if (candidates.length === 0) {
    return {
      pose: SE3.identity(),
      inFront: 0,
      status: "degenerate",
    };
  }
  let bestPose = candidates[0] as SE3;
  let bestCount = -1;
  for (const pose of candidates) {
    const { depths1, depths2 } = triangulateDlt(
      pose,
      selection.a,
      selection.b,
      selection.count,
    );
    let count = 0;
    for (let index = 0; index < selection.count; index++) {
      if (
        (depths1[index] as number) > 0 &&
        (depths2[index] as number) > 0
      ) {
        count++;
      }
    }
    if (count > bestCount) {
      bestCount = count;
      bestPose = pose;
    }
  }
  const inFront = Math.max(0, bestCount);
  const status: SolverStatus =
    selection.count > 0 && inFront * 2 >= selection.count
      ? "converged"
      : "degenerate";
  return { pose: bestPose, inFront, status };
}

export function triangulate(
  pose: SE3,
  points: Correspondences2D,
  indices?: ArrayLike<number> | TriangulateOptions,
  options?: TriangulateOptions,
): TriangulateResult {
  if (!(pose instanceof SE3)) {
    throw new TypeError("pose must be an SE3");
  }
  let resolvedIndices: ArrayLike<number> | undefined;
  let resolvedOptions = options;
  if (
    indices !== undefined &&
    (indices === null ||
      typeof indices !== "object" ||
      typeof (indices as { length?: unknown }).length !== "number")
  ) {
    resolvedOptions = indices as TriangulateOptions;
    resolvedIndices = undefined;
  } else {
    resolvedIndices = indices as ArrayLike<number> | undefined;
  }
  if (
    resolvedOptions !== undefined &&
    (resolvedOptions === null ||
      typeof resolvedOptions !== "object" ||
      Array.isArray(resolvedOptions))
  ) {
    throw new TypeError("options must be an object");
  }
  const method = resolvedOptions?.method === undefined
    ? "dlt"
    : resolvedOptions.method;
  if (method !== "dlt" && method !== "midpoint") {
    throw new TypeError("method must be 'dlt' or 'midpoint'");
  }
  const selection = resolveCorrespondenceSelection(points, resolvedIndices);
  return method === "dlt"
    ? triangulateDlt(pose, selection.a, selection.b, selection.count)
    : triangulateMidpoint(pose, selection.a, selection.b, selection.count);
}
