import { SeededRandom } from "../core/index.ts";
import { Complex } from "./complex.ts";
import { DenseMatrix } from "./dense.ts";
import { SchurDecomposition } from "./schur.ts";
import {
  Polynomial,
  evaluatePolynomialComplexParts,
  readPolynomialInput,
} from "./polynomial.ts";
import type { PolynomialInput } from "./polynomial.ts";
import { SturmSequence } from "./sturm.ts";
import type {
  SturmIsolationOptions,
  SturmOptions,
} from "./sturm.ts";
import type { SolveStatus } from "./krylov.ts";

export interface PolynomialRoot {
  readonly value: Complex;
  readonly multiplicity: number | null;
  readonly residual: number;
}

export interface PolynomialRootReport {
  readonly status: SolveStatus;
  readonly iterations: number;
  readonly residual: number;
  readonly roots: PolynomialRoot[];
}

export type PolynomialRootList = PolynomialRoot[] & PolynomialRootReport;

export type PolynomialRootMethod =
  | "auto"
  | "closed-form"
  | "aberth"
  | "durand-kerner"
  | "companion"
  | "bairstow"
  | "sturm";

export interface PolynomialRootsOptions {
  /** Root solver menu; default `auto` (closed forms up to degree two, then Aberth). */
  method?: PolynomialRootMethod;
  /** Root-update convergence tolerance; default 1e-12. */
  tolerance?: number;
  /** Iteration budget for simultaneous methods; default 500. */
  maxIterations?: number;
  /** PRNG seed for initial guesses; default 0x39. */
  seed?: number;
  /** Return one entry per distinct root with its multiplicity; default true. */
  distinct?: boolean;
  /** Polish roots with complex Newton's method; default true. */
  polish?: boolean;
  /** Coefficient cleanup tolerance for square-free decomposition. */
  coefficientTolerance?: number;
  /** Maximum isolating interval width for `method: "sturm"`. */
  precision?: number;
}

export interface PolynomialRealRootOptions {
  /** Absolute coefficient cleanup threshold for the Sturm chain. */
  coefficientTolerance?: number;
  /** Absolute threshold below which an evaluated term is treated as zero. */
  evaluationTolerance?: number;
  /** Maximum isolating interval width. */
  precision?: number;
  /** Alias for `precision`. */
  tolerance?: number;
  /** Maximum bisection steps while refining one isolating interval. */
  maxIterations?: number;
}

function resolveNonNegative(
  value: unknown,
  name: string,
  fallback: number,
): number {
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

function resolvePositiveInteger(
  value: unknown,
  name: string,
  fallback: number,
): number {
  if (value === undefined) {
    return fallback;
  }
  if (typeof value !== "number" || !Number.isInteger(value)) {
    throw new TypeError(`${name} must be an integer`);
  }
  if (value <= 0) {
    throw new RangeError(`${name} must be positive`);
  }
  return value;
}

function resolveSeed(value: unknown): number {
  if (value === undefined) {
    return 0x39;
  }
  if (typeof value !== "number" || !Number.isInteger(value)) {
    throw new TypeError("seed must be an integer");
  }
  return value >>> 0;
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

function assertOptionsObject(value: unknown, name = "options"): Record<string, unknown> {
  if (value === undefined) {
    return {};
  }
  if (value === null || typeof value !== "object" || Array.isArray(value)) {
    throw new TypeError(`${name} must be an object`);
  }
  return value as Record<string, unknown>;
}

function readPolynomial(input: PolynomialInput, name = "polynomial"): Polynomial {
  return input instanceof Polynomial
    ? input
    : new Polynomial(readPolynomialInput(input, name));
}

function complexAbs(real: number, imaginary: number): number {
  return Math.hypot(real, imaginary);
}

function complexDivide(
  aReal: number,
  aImaginary: number,
  bReal: number,
  bImaginary: number,
): { real: number; imaginary: number } | null {
  if (Math.abs(bReal) >= Math.abs(bImaginary)) {
    if (bReal === 0) {
      return null;
    }
    const ratio = bImaginary / bReal;
    const denominator = bReal + bImaginary * ratio;
    if (denominator === 0 || !Number.isFinite(denominator)) {
      return null;
    }
    return {
      real: (aReal + aImaginary * ratio) / denominator,
      imaginary: (aImaginary - aReal * ratio) / denominator,
    };
  }
  if (bImaginary === 0) {
    return null;
  }
  const ratio = bReal / bImaginary;
  const denominator = bImaginary + bReal * ratio;
  if (denominator === 0 || !Number.isFinite(denominator)) {
    return null;
  }
  return {
    real: (aReal * ratio + aImaginary) / denominator,
    imaginary: (aImaginary * ratio - aReal) / denominator,
  };
}

function residualOnCoefficients(
  coefficients: ArrayLike<number>,
  real: number,
  imaginary: number,
): number {
  const value = evaluatePolynomialComplexParts(coefficients, real, imaginary);
  return complexAbs(value.real, value.imaginary);
}

function createRootList(
  roots: PolynomialRoot[],
  status: SolveStatus,
  iterations: number,
  residual: number,
): PolynomialRootList {
  const list = roots.slice() as PolynomialRootList;
  Object.defineProperties(list, {
    roots: { value: list, enumerable: false },
    status: { value: status, enumerable: false },
    iterations: { value: iterations, enumerable: false },
    residual: { value: residual, enumerable: false },
  });
  return list;
}

function sortRoots(roots: PolynomialRoot[]): PolynomialRoot[] {
  return roots.sort(
    (left, right) =>
      left.value.real - right.value.real ||
      left.value.imaginary - right.value.imaginary,
  );
}

function cleanComplex(
  real: number,
  imaginary: number,
  tolerance: number,
): Complex {
  if (!Number.isFinite(real) || !Number.isFinite(imaginary)) {
    throw new TypeError("root solver produced a non-finite root");
  }
  const cleanedImaginary =
    Math.abs(imaginary) <= tolerance * Math.max(1, Math.abs(real))
      ? 0
      : imaginary;
  return new Complex(real === 0 ? 0 : real, cleanedImaginary);
}

function monicCoefficients(polynomial: Polynomial): Float64Array | null {
  if (polynomial.isZero) {
    return null;
  }
  const coefficients = polynomial.toArray();
  const leading = coefficients[coefficients.length - 1] as number;
  if (leading === 0) {
    return null;
  }
  let scale = 0;
  for (const value of coefficients) {
    scale = Math.max(scale, Math.abs(value));
  }
  if (scale === 0) {
    return null;
  }
  const scaledLeading = leading / scale;
  if (!Number.isFinite(scaledLeading) || scaledLeading === 0) {
    return null;
  }
  const monic = new Float64Array(coefficients.length);
  for (let index = 0; index < coefficients.length; index++) {
    const value = ((coefficients[index] as number) / scale) / scaledLeading;
    if (!Number.isFinite(value)) {
      return null;
    }
    monic[index] = value;
  }
  monic[monic.length - 1] = 1;
  return monic;
}

function derivativeCoefficients(coefficients: Float64Array): Float64Array {
  const n = coefficients.length - 1;
  const derivative = new Float64Array(Math.max(0, n));
  for (let index = 1; index <= n; index++) {
    derivative[index - 1] = (coefficients[index] as number) * index;
  }
  return derivative;
}

function polishComplexRoot(
  coefficients: Float64Array,
  derivative: Float64Array,
  initialReal: number,
  initialImaginary: number,
  tolerance: number,
  maxSteps: number,
): { real: number; imaginary: number } {
  let real = initialReal;
  let imaginary = initialImaginary;
  let bestReal = real;
  let bestImaginary = imaginary;
  let bestResidual = residualOnCoefficients(coefficients, real, imaginary);
  for (let step = 0; step < maxSteps; step++) {
    const value = evaluatePolynomialComplexParts(coefficients, real, imaginary);
    if (!Number.isFinite(value.real) || !Number.isFinite(value.imaginary)) {
      break;
    }
    const derivativeValue = evaluatePolynomialComplexParts(
      derivative,
      real,
      imaginary,
    );
    const derivativeAbs = complexAbs(
      derivativeValue.real,
      derivativeValue.imaginary,
    );
    if (derivativeAbs === 0 || !Number.isFinite(derivativeAbs)) {
      break;
    }
    const correction = complexDivide(
      value.real,
      value.imaginary,
      derivativeValue.real,
      derivativeValue.imaginary,
    );
    if (correction === null) {
      break;
    }
    const nextReal = real - correction.real;
    const nextImaginary = imaginary - correction.imaginary;
    if (!Number.isFinite(nextReal) || !Number.isFinite(nextImaginary)) {
      break;
    }
    const candidateResidual = residualOnCoefficients(
      coefficients,
      nextReal,
      nextImaginary,
    );
    if (!Number.isFinite(candidateResidual) || candidateResidual > bestResidual) {
      break;
    }
    real = nextReal;
    imaginary = nextImaginary;
    bestReal = real;
    bestImaginary = imaginary;
    bestResidual = candidateResidual;
    if (
      complexAbs(correction.real, correction.imaginary) <=
      tolerance * Math.max(1, complexAbs(real, imaginary))
    ) {
      break;
    }
  }
  return { real: bestReal, imaginary: bestImaginary };
}

function finalizeRoots(
  values: Array<{ real: number; imaginary: number }>,
  polynomial: Polynomial,
  multiplicity: number | null,
  status: SolveStatus,
  iterations: number,
  options: PolynomialRootsOptions,
  polish: boolean,
): PolynomialRootList {
  const tolerance = resolveNonNegative(options.tolerance, "tolerance", 1e-12);
  const cleanTolerance = tolerance * 4;
  const coefficients = polynomial.toArray();
  const monic = polish ? monicCoefficients(polynomial) : null;
  const derivative = monic === null ? null : derivativeCoefficients(monic);
  const roots: PolynomialRoot[] = [];
  let maximumResidual = 0;
  for (const value of values) {
    let real = value.real;
    let imaginary = value.imaginary;
    if (!Number.isFinite(real) || !Number.isFinite(imaginary)) {
      continue;
    }
    if (monic !== null && derivative !== null) {
      const polished = polishComplexRoot(
        monic,
        derivative,
        real,
        imaginary,
        tolerance,
        8,
      );
      real = polished.real;
      imaginary = polished.imaginary;
    }
    let cleaned: Complex;
    try {
      cleaned = cleanComplex(real, imaginary, cleanTolerance);
    } catch {
      continue;
    }
    const residual = residualOnCoefficients(
      coefficients,
      cleaned.real,
      cleaned.imaginary,
    );
    if (!Number.isFinite(residual)) {
      continue;
    }
    if (residual > maximumResidual) {
      maximumResidual = residual;
    }
    roots.push({ value: cleaned, multiplicity, residual });
  }
  sortRoots(roots);
  return createRootList(roots, status, iterations, maximumResidual);
}

function fujiwaraRadius(monic: Float64Array): number {
  const n = monic.length - 1;
  if (n <= 0) {
    return 1;
  }
  let maximum = 0;
  for (let k = 1; k <= n; k++) {
    const coefficient = Math.abs(monic[n - k] as number);
    if (coefficient === 0) {
      continue;
    }
    const root = Math.exp(Math.log(coefficient) / k);
    if (root > maximum) {
      maximum = root;
    }
  }
  if (!Number.isFinite(maximum) || maximum === 0) {
    return 1;
  }
  return Math.max(1, 2 * maximum);
}

function initialGuesses(
  monic: Float64Array,
  seed: number,
): Array<{ real: number; imaginary: number }> {
  const n = monic.length - 1;
  const radius = fujiwaraRadius(monic);
  const random = new SeededRandom(seed);
  const baseAngle = 0.123456789 + random.next() * 0.5;
  const guesses: Array<{ real: number; imaginary: number }> = [];
  for (let index = 0; index < n; index++) {
    const angle =
      baseAngle +
      (2 * Math.PI * index) / n +
      ((random.next() - 0.5) * 0.4) / n;
    const radial = radius * (0.85 + 0.3 * random.next());
    guesses.push({
      real: radial * Math.cos(angle),
      imaginary: radial * Math.sin(angle),
    });
  }
  return guesses;
}

interface ClosedFormRoot {
  real: number;
  imaginary: number;
  multiplicity: number;
}

function quadraticClosedForm(
  a: number,
  b: number,
  c: number,
): ClosedFormRoot[] {
  const scale = Math.max(Math.abs(a), Math.abs(b), Math.abs(c));
  if (scale === 0) {
    throw new RangeError("zero polynomial has no finite root list");
  }
  const A = a / scale;
  const B = b / scale;
  const C = c / scale;
  if (A === 0) {
    if (B === 0) {
      return [];
    }
    return [{ real: -C / B, imaginary: 0, multiplicity: 1 }];
  }
  const discriminant = B * B - 4 * A * C;
  if (discriminant === 0) {
    return [{ real: -B / (2 * A), imaginary: 0, multiplicity: 2 }];
  }
  if (discriminant < 0) {
    const real = -B / (2 * A);
    const imaginary = Math.sqrt(-discriminant) / (2 * Math.abs(A));
    return [
      { real, imaginary, multiplicity: 1 },
      { real, imaginary: -imaginary, multiplicity: 1 },
    ];
  }
  const squareRoot = Math.sqrt(discriminant);
  const q = -0.5 * (B + (B >= 0 ? 1 : -1) * squareRoot);
  if (q === 0) {
    return [{ real: -B / (2 * A), imaginary: 0, multiplicity: 1 }];
  }
  return [
    { real: q / A, imaginary: 0, multiplicity: 1 },
    { real: C / q, imaginary: 0, multiplicity: 1 },
  ];
}

/** Closed-form roots of `a x² + b x + c = 0` (zero polynomial throws). */
export function quadraticRoots(
  a: number,
  b: number,
  c: number,
): PolynomialRootList {
  for (const [value, name] of [
    [a, "a"],
    [b, "b"],
    [c, "c"],
  ] as const) {
    if (typeof value !== "number" || !Number.isFinite(value)) {
      throw new TypeError(`${name} must be a finite number`);
    }
  }
  const closed = quadraticClosedForm(a, b, c);
  const coefficients = [c, b, a];
  const outputs = closed.map((root) => ({
    value: cleanComplex(root.real, root.imaginary, 4e-12),
    multiplicity: root.multiplicity,
    residual: residualOnCoefficients(coefficients, root.real, root.imaginary),
  }));
  sortRoots(outputs);
  return createRootList(
    outputs,
    "converged",
    0,
    outputs.reduce((maximum, root) => Math.max(maximum, root.residual), 0),
  );
}

/** Closed-form roots of a linear or quadratic polynomial. */
export function closedFormRoots(input: PolynomialInput): PolynomialRootList {
  const polynomial = readPolynomial(input);
  if (polynomial.isZero) {
    throw new RangeError("zero polynomial has no finite root list");
  }
  if (polynomial.degree <= 0) {
    return createRootList([], "converged", 0, 0);
  }
  if (polynomial.degree > 2) {
    throw new RangeError("closed-form roots support degree at most 2");
  }
  if (polynomial.degree === 2) {
    return quadraticRoots(
      polynomial.coefficient(2),
      polynomial.coefficient(1),
      polynomial.coefficient(0),
    );
  }
  const root = -polynomial.coefficient(0) / polynomial.coefficient(1);
  return createRootList(
    [
      {
        value: cleanComplex(root, 0, 4e-12),
        multiplicity: 1,
        residual: residualOnCoefficients(polynomial.toArray(), root, 0),
      },
    ],
    "converged",
    0,
    Math.abs(polynomial.evaluate(root)),
  );
}

/** Aberth–Ehrlich simultaneous complex root iteration. */
export function aberth(
  input: PolynomialInput,
  options: PolynomialRootsOptions = {},
): PolynomialRootList {
  const rawOptions = assertOptionsObject(options);
  const polynomial = readPolynomial(input);
  if (polynomial.isZero) {
    throw new RangeError("zero polynomial has no finite root list");
  }
  if (polynomial.degree <= 0) {
    return createRootList([], "converged", 0, 0);
  }
  if (polynomial.degree <= 2) {
    return closedFormRoots(polynomial);
  }
  const tolerance = resolveNonNegative(rawOptions.tolerance, "tolerance", 1e-12);
  const maxIterations = resolvePositiveInteger(
    rawOptions.maxIterations,
    "maxIterations",
    500,
  );
  const seed = resolveSeed(rawOptions.seed);
  const polish = resolveBoolean(rawOptions.polish, "polish", true);
  const monic = monicCoefficients(polynomial);
  if (monic === null) {
    throw new RangeError("polynomial cannot be normalized");
  }
  const derivative = derivativeCoefficients(monic);
  const n = monic.length - 1;
  const guesses = initialGuesses(monic, seed);
  let status: SolveStatus = "maxIterations";
  let iterations = 0;
  let breakdown = false;
  for (let iteration = 1; iteration <= maxIterations; iteration++) {
    iterations = iteration;
    const next = new Array<{ real: number; imaginary: number }>(n);
    let maximumRelativeCorrection = 0;
    let derivativeZero = false;
    for (let index = 0; index < n; index++) {
      const current = guesses[index] as { real: number; imaginary: number };
      const value = evaluatePolynomialComplexParts(
        monic,
        current.real,
        current.imaginary,
      );
      if (!Number.isFinite(value.real) || !Number.isFinite(value.imaginary)) {
        breakdown = true;
        break;
      }
      const derivativeValue = evaluatePolynomialComplexParts(
        derivative,
        current.real,
        current.imaginary,
      );
      const derivativeAbs = complexAbs(
        derivativeValue.real,
        derivativeValue.imaginary,
      );
      if (derivativeAbs === 0 || !Number.isFinite(derivativeAbs)) {
        derivativeZero = true;
        next[index] = {
          real: current.real + 1e-9 * (index + 1),
          imaginary: current.imaginary,
        };
        continue;
      }
      const newtonCorrection = complexDivide(
        value.real,
        value.imaginary,
        derivativeValue.real,
        derivativeValue.imaginary,
      );
      if (newtonCorrection === null) {
        derivativeZero = true;
        next[index] = current;
        continue;
      }
      let sumReal = 0;
      let sumImaginary = 0;
      for (let other = 0; other < n; other++) {
        if (other === index) {
          continue;
        }
        const otherPoint = guesses[other] as {
          real: number;
          imaginary: number;
        };
        const differenceReal = current.real - otherPoint.real;
        const differenceImaginary =
          current.imaginary - otherPoint.imaginary;
        if (complexAbs(differenceReal, differenceImaginary) === 0) {
          continue;
        }
        const reciprocal = complexDivide(
          1,
          0,
          differenceReal,
          differenceImaginary,
        );
        if (reciprocal !== null) {
          sumReal += reciprocal.real;
          sumImaginary += reciprocal.imaginary;
        }
      }
      const productReal =
        newtonCorrection.real * sumReal -
        newtonCorrection.imaginary * sumImaginary;
      const productImaginary =
        newtonCorrection.real * sumImaginary +
        newtonCorrection.imaginary * sumReal;
      const denominatorReal = 1 - productReal;
      const denominatorImaginary = -productImaginary;
      let correction = newtonCorrection;
      if (complexAbs(denominatorReal, denominatorImaginary) > 1e-300) {
        const divided = complexDivide(
          newtonCorrection.real,
          newtonCorrection.imaginary,
          denominatorReal,
          denominatorImaginary,
        );
        if (divided !== null) {
          correction = divided;
        }
      }
      const nextReal = current.real - correction.real;
      const nextImaginary = current.imaginary - correction.imaginary;
      if (!Number.isFinite(nextReal) || !Number.isFinite(nextImaginary)) {
        breakdown = true;
        break;
      }
      next[index] = { real: nextReal, imaginary: nextImaginary };
      const relative =
        complexAbs(correction.real, correction.imaginary) /
        Math.max(1, complexAbs(current.real, current.imaginary));
      if (relative > maximumRelativeCorrection) {
        maximumRelativeCorrection = relative;
      }
    }
    if (breakdown) {
      status = "breakdown";
      break;
    }
    for (let index = 0; index < n; index++) {
      guesses[index] = next[index] as { real: number; imaginary: number };
    }
    if (maximumRelativeCorrection <= tolerance && !derivativeZero) {
      status = "converged";
      break;
    }
  }
  return finalizeRoots(
    guesses,
    polynomial,
    null,
    status,
    iterations,
    rawOptions,
    polish,
  );
}

/** Durand–Kerner simultaneous complex root iteration (simple reference method). */
export function durandKerner(
  input: PolynomialInput,
  options: PolynomialRootsOptions = {},
): PolynomialRootList {
  const rawOptions = assertOptionsObject(options);
  const polynomial = readPolynomial(input);
  if (polynomial.isZero) {
    throw new RangeError("zero polynomial has no finite root list");
  }
  if (polynomial.degree <= 0) {
    return createRootList([], "converged", 0, 0);
  }
  if (polynomial.degree <= 2) {
    return closedFormRoots(polynomial);
  }
  const tolerance = resolveNonNegative(rawOptions.tolerance, "tolerance", 1e-12);
  const maxIterations = resolvePositiveInteger(
    rawOptions.maxIterations,
    "maxIterations",
    500,
  );
  const seed = resolveSeed(rawOptions.seed);
  const polish = resolveBoolean(rawOptions.polish, "polish", true);
  const monic = monicCoefficients(polynomial);
  if (monic === null) {
    throw new RangeError("polynomial cannot be normalized");
  }
  const n = monic.length - 1;
  const guesses = initialGuesses(monic, seed);
  let status: SolveStatus = "maxIterations";
  let iterations = 0;
  let breakdown = false;
  for (let iteration = 1; iteration <= maxIterations; iteration++) {
    iterations = iteration;
    const next = new Array<{ real: number; imaginary: number }>(n);
    let maximumRelativeCorrection = 0;
    for (let index = 0; index < n; index++) {
      const current = guesses[index] as { real: number; imaginary: number };
      const value = evaluatePolynomialComplexParts(
        monic,
        current.real,
        current.imaginary,
      );
      if (!Number.isFinite(value.real) || !Number.isFinite(value.imaginary)) {
        breakdown = true;
        break;
      }
      if (complexAbs(value.real, value.imaginary) === 0) {
        next[index] = current;
        continue;
      }
      let denominatorReal = 1;
      let denominatorImaginary = 0;
      let zeroDifference = false;
      for (let other = 0; other < n; other++) {
        if (other === index) {
          continue;
        }
        const otherPoint = guesses[other] as {
          real: number;
          imaginary: number;
        };
        const differenceReal = current.real - otherPoint.real;
        const differenceImaginary =
          current.imaginary - otherPoint.imaginary;
        if (complexAbs(differenceReal, differenceImaginary) < 1e-300) {
          zeroDifference = true;
          break;
        }
        const productReal =
          denominatorReal * differenceReal -
          denominatorImaginary * differenceImaginary;
        const productImaginary =
          denominatorReal * differenceImaginary +
          denominatorImaginary * differenceReal;
        denominatorReal = productReal;
        denominatorImaginary = productImaginary;
      }
      if (zeroDifference) {
        next[index] = {
          real: current.real + 1e-8 * (index + 1),
          imaginary: current.imaginary + 1e-8,
        };
        continue;
      }
      const correction = complexDivide(
        value.real,
        value.imaginary,
        denominatorReal,
        denominatorImaginary,
      );
      if (correction === null) {
        breakdown = true;
        break;
      }
      const nextReal = current.real - correction.real;
      const nextImaginary = current.imaginary - correction.imaginary;
      if (!Number.isFinite(nextReal) || !Number.isFinite(nextImaginary)) {
        breakdown = true;
        break;
      }
      next[index] = { real: nextReal, imaginary: nextImaginary };
      const relative =
        complexAbs(correction.real, correction.imaginary) /
        Math.max(1, complexAbs(current.real, current.imaginary));
      if (relative > maximumRelativeCorrection) {
        maximumRelativeCorrection = relative;
      }
    }
    if (breakdown) {
      status = "breakdown";
      break;
    }
    for (let index = 0; index < n; index++) {
      guesses[index] = next[index] as { real: number; imaginary: number };
    }
    if (maximumRelativeCorrection <= tolerance) {
      status = "converged";
      break;
    }
  }
  return finalizeRoots(
    guesses,
    polynomial,
    null,
    status,
    iterations,
    rawOptions,
    polish,
  );
}

function balanceDiagonal(matrix: DenseMatrix): DenseMatrix {
  const n = matrix.rows;
  if (n === 0) {
    return matrix.toDense();
  }
  const values = matrix.toArray();
  for (let sweep = 0; sweep < 32; sweep++) {
    let changed = false;
    for (let index = 0; index < n; index++) {
      let rowNorm = 0;
      let columnNorm = 0;
      for (let other = 0; other < n; other++) {
        if (other === index) {
          continue;
        }
        rowNorm += Math.abs(values[index * n + other] as number);
        columnNorm += Math.abs(values[other * n + index] as number);
      }
      if (rowNorm === 0 || columnNorm === 0) {
        continue;
      }
      const ratio = rowNorm / columnNorm;
      if (ratio > 4 || ratio < 0.25) {
        const rawScale = Math.sqrt(columnNorm / rowNorm);
        const exponent = Math.max(
          -60,
          Math.min(60, Math.round(Math.log2(rawScale))),
        );
        if (exponent === 0) {
          continue;
        }
        const scale = 2 ** exponent;
        if (!Number.isFinite(scale) || scale === 0) {
          continue;
        }
        let valid = true;
        for (let other = 0; other < n; other++) {
          if (
            !Number.isFinite((values[index * n + other] as number) * scale) ||
            !Number.isFinite((values[other * n + index] as number) / scale)
          ) {
            valid = false;
            break;
          }
        }
        if (!valid) {
          continue;
        }
        for (let other = 0; other < n; other++) {
          values[index * n + other] =
            (values[index * n + other] as number) * scale;
        }
        for (let other = 0; other < n; other++) {
          values[other * n + index] =
            (values[other * n + index] as number) / scale;
        }
        changed = true;
      }
    }
    if (!changed) {
      break;
    }
  }
  return new DenseMatrix(n, n, values);
}

/** Companion matrix after Osborne diagonal balancing. */
export function balancedCompanionMatrix(input: PolynomialInput): DenseMatrix {
  const polynomial = readPolynomial(input);
  if (polynomial.isZero) {
    throw new RangeError("zero polynomial has no companion matrix");
  }
  return balanceDiagonal(polynomial.companionMatrix());
}

/** Roots as eigenvalues of the balanced companion matrix via Schur decomposition. */
export function companionMatrixRoots(
  input: PolynomialInput,
  options: PolynomialRootsOptions = {},
): PolynomialRootList {
  const rawOptions = assertOptionsObject(options);
  const polynomial = readPolynomial(input);
  if (polynomial.isZero) {
    throw new RangeError("zero polynomial has no finite root list");
  }
  if (polynomial.degree <= 0) {
    return createRootList([], "converged", 0, 0);
  }
  if (polynomial.degree <= 2) {
    return closedFormRoots(polynomial);
  }
  const polish = resolveBoolean(rawOptions.polish, "polish", true);
  const matrix = balancedCompanionMatrix(polynomial);
  const schur = new SchurDecomposition(matrix);
  const guesses = schur.eigenvalues().map((value) => ({
    real: value.real,
    imaginary: value.imaginary,
  }));
  return finalizeRoots(
    guesses,
    polynomial,
    null,
    "converged",
    0,
    rawOptions,
    polish,
  );
}

/** Companion-matrix root solver alias. */
export function companionRoots(
  input: PolynomialInput,
  options: PolynomialRootsOptions = {},
): PolynomialRootList {
  return companionMatrixRoots(input, options);
}

function divideByQuadratic(
  coefficients: Float64Array,
  r: number,
  s: number,
): {
  b: Float64Array;
  dr: Float64Array;
  ds: Float64Array;
} {
  const n = coefficients.length - 1;
  const b = new Float64Array(n + 1);
  const dr = new Float64Array(n + 1);
  const ds = new Float64Array(n + 1);
  b[0] = coefficients[n] as number;
  if (n >= 1) {
    b[1] = (coefficients[n - 1] as number) + r * (b[0] as number);
    dr[1] = b[0] as number;
    ds[1] = 0;
  }
  for (let index = 2; index <= n; index++) {
    const a = coefficients[n - index] as number;
    b[index] =
      a +
      r * (b[index - 1] as number) +
      s * (b[index - 2] as number);
    dr[index] =
      (b[index - 1] as number) +
      r * (dr[index - 1] as number) +
      s * (dr[index - 2] as number);
    ds[index] =
      r * (ds[index - 1] as number) +
      (b[index - 2] as number) +
      s * (ds[index - 2] as number);
  }
  return { b, dr, ds };
}

/** Bairstow's real quadratic-factor extraction (teaching/reference method). */
export function bairstow(
  input: PolynomialInput,
  options: PolynomialRootsOptions = {},
): PolynomialRootList {
  const rawOptions = assertOptionsObject(options);
  const polynomial = readPolynomial(input);
  if (polynomial.isZero) {
    throw new RangeError("zero polynomial has no finite root list");
  }
  if (polynomial.degree <= 0) {
    return createRootList([], "converged", 0, 0);
  }
  if (polynomial.degree <= 2) {
    return closedFormRoots(polynomial);
  }
  const tolerance = resolveNonNegative(rawOptions.tolerance, "tolerance", 1e-12);
  const maxIterations = resolvePositiveInteger(
    rawOptions.maxIterations,
    "maxIterations",
    500,
  );
  const polish = resolveBoolean(rawOptions.polish, "polish", true);
  const seed = resolveSeed(rawOptions.seed);
  const random = new SeededRandom(seed);
  const monic = polynomial.monic().toArray();
  let work: Float64Array = new Float64Array(monic);
  const roots: Array<{ real: number; imaginary: number }> = [];
  let status: SolveStatus = "converged";
  let iterations = 0;
  let guard = monic.length + 4;
  while (work.length - 1 > 2 && guard-- > 0) {
    const degree = work.length - 1;
    let found = false;
    let bestR = 0;
    let bestS = 0;
    let bestB: Float64Array | null = null;
    const attempts = 12;
    for (let attempt = 0; attempt < attempts && !found; attempt++) {
      let r =
        attempt === 0
          ? 0.1
          : (random.next() * 2 - 1) *
            Math.max(1, Math.sqrt(Math.abs(work[0] as number)));
      let s =
        attempt === 0
          ? 0.1
          : (random.next() * 2 - 1) *
            Math.max(1, Math.sqrt(Math.abs(work[0] as number)));
      if (attempt === 1) {
        r = 1;
        s = 1;
      } else if (attempt === 2) {
        r = -1;
        s = 1;
      } else if (attempt === 3) {
        r = 0;
        s = -1;
      }
      let previousResidual = Number.POSITIVE_INFINITY;
      for (let iteration = 1; iteration <= maxIterations; iteration++) {
        const { b, dr, ds } = divideByQuadratic(work, r, s);
        const remainder1 = b[degree - 1] as number;
        const remainder2 = b[degree] as number;
        const residual = Math.abs(remainder1) + Math.abs(remainder2);
        if (!Number.isFinite(residual)) {
          break;
        }
        if (residual === 0) {
          bestR = r;
          bestS = s;
          bestB = b;
          found = true;
          iterations += iteration;
          break;
        }
        const j11 = dr[degree - 1] as number;
        const j12 = ds[degree - 1] as number;
        const j21 = dr[degree] as number;
        const j22 = ds[degree] as number;
        const determinant = j11 * j22 - j12 * j21;
        if (Math.abs(determinant) < 1e-300) {
          break;
        }
        const deltaR = (-remainder1 * j22 + remainder2 * j12) / determinant;
        const deltaS = (-remainder2 * j11 + remainder1 * j21) / determinant;
        if (!Number.isFinite(deltaR) || !Number.isFinite(deltaS)) {
          break;
        }
        r += deltaR;
        s += deltaS;
        const stepSize =
          Math.max(Math.abs(deltaR), Math.abs(deltaS)) /
          Math.max(1, Math.abs(r), Math.abs(s));
        if (stepSize <= tolerance) {
          const check = divideByQuadratic(work, r, s);
          bestR = r;
          bestS = s;
          bestB = check.b;
          found = true;
          iterations += iteration;
          break;
        }
        if (residual >= previousResidual && iteration > maxIterations / 2) {
          break;
        }
        previousResidual = residual;
      }
    }
    if (!found || bestB === null) {
      status = "maxIterations";
      break;
    }
    const discriminant = bestR * bestR + 4 * bestS;
    if (discriminant >= 0) {
      const squareRoot = Math.sqrt(discriminant);
      roots.push({ real: (bestR + squareRoot) / 2, imaginary: 0 });
      roots.push({ real: (bestR - squareRoot) / 2, imaginary: 0 });
    } else {
      const imaginary = Math.sqrt(-discriminant) / 2;
      roots.push({ real: bestR / 2, imaginary });
      roots.push({ real: bestR / 2, imaginary: -imaginary });
    }
    const quotient = new Float64Array(degree - 1);
    for (let index = 0; index < degree - 1; index++) {
      quotient[index] = bestB[degree - 2 - index] as number;
    }
    work = quotient;
  }
  if (status === "converged") {
    const remaining = work.length - 1;
    if (remaining === 2) {
      const roots2 = quadraticRoots(
        work[2] as number,
        work[1] as number,
        work[0] as number,
      );
      for (const root of roots2) {
        roots.push({
          real: root.value.real,
          imaginary: root.value.imaginary,
        });
      }
    } else if (remaining === 1) {
      roots.push({
        real: -(work[0] as number) / (work[1] as number),
        imaginary: 0,
      });
    }
  }
  return finalizeRoots(
    roots,
    polynomial,
    null,
    status,
    iterations,
    rawOptions,
    polish,
  );
}

function sturmRawRoots(
  polynomial: Polynomial,
  options: PolynomialRootsOptions,
  sturmOptions: SturmOptions = {},
): PolynomialRootList {
  const tolerance = resolveNonNegative(options.tolerance, "tolerance", 1e-12);
  const sturm = new SturmSequence(polynomial, sturmOptions);
  const isolation: SturmIsolationOptions = {};
  if (options.precision !== undefined) {
    if (
      typeof options.precision !== "number" ||
      !Number.isFinite(options.precision) ||
      options.precision <= 0
    ) {
      throw new RangeError("precision must be a positive finite number");
    }
    isolation.precision = options.precision;
  }
  const realRoots = sturm.realRoots(isolation);
  const guesses = Array.from(realRoots, (value) => ({
    real: value,
    imaginary: 0,
  }));
  return finalizeRoots(
    guesses,
    polynomial,
    null,
    "converged",
    0,
    { ...options, tolerance },
    options.polish !== false,
  );
}

/** Distinct real roots of a polynomial, certified by a Sturm sequence. */
export function sturmRoots(
  input: PolynomialInput,
  options: PolynomialRootsOptions = {},
): PolynomialRootList {
  return polynomialRoots(input, { ...options, method: "sturm" });
}

/** Distinct real roots of a polynomial as an ascending `Float64Array`. */
export function sturmRealRoots(
  input: PolynomialInput,
  options: PolynomialRealRootOptions = {},
): Float64Array {
  const rawOptions = assertOptionsObject(options);
  const polynomial = readPolynomial(input);
  if (polynomial.isZero) {
    throw new RangeError("zero polynomial has no real roots");
  }
  const sturmOptions: SturmOptions = {};
  const coefficientTolerance = rawOptions.coefficientTolerance;
  if (coefficientTolerance !== undefined) {
    if (
      typeof coefficientTolerance !== "number" ||
      !Number.isFinite(coefficientTolerance) ||
      coefficientTolerance < 0
    ) {
      throw new RangeError(
        "coefficientTolerance must be a non-negative finite number",
      );
    }
    sturmOptions.tolerance = coefficientTolerance;
  }
  const evaluationTolerance = rawOptions.evaluationTolerance;
  if (evaluationTolerance !== undefined) {
    if (
      typeof evaluationTolerance !== "number" ||
      !Number.isFinite(evaluationTolerance) ||
      evaluationTolerance < 0
    ) {
      throw new RangeError(
        "evaluationTolerance must be a non-negative finite number",
      );
    }
    sturmOptions.evaluationTolerance = evaluationTolerance;
  }
  const isolation: SturmIsolationOptions = {};
  const precision = rawOptions.precision ?? rawOptions.tolerance;
  if (precision !== undefined) {
    if (
      typeof precision !== "number" ||
      !Number.isFinite(precision) ||
      precision <= 0
    ) {
      throw new RangeError("precision must be a positive finite number");
    }
    isolation.precision = precision;
  }
  const maxIterations = rawOptions.maxIterations;
  if (maxIterations !== undefined) {
    if (
      typeof maxIterations !== "number" ||
      !Number.isInteger(maxIterations) ||
      maxIterations <= 0
    ) {
      throw new TypeError("maxIterations must be a positive integer");
    }
    isolation.maxIterations = maxIterations;
  }
  return new SturmSequence(polynomial, sturmOptions).realRoots(isolation);
}

function resolvePolynomialMethod(value: unknown): PolynomialRootMethod {
  if (value === undefined) {
    return "auto";
  }
  const methods: readonly PolynomialRootMethod[] = [
    "auto",
    "closed-form",
    "aberth",
    "durand-kerner",
    "companion",
    "bairstow",
    "sturm",
  ];
  if (typeof value !== "string" || !(methods as readonly string[]).includes(value)) {
    throw new TypeError(
      `method must be one of ${methods.map((method) => `"${method}"`).join(", ")}`,
    );
  }
  return value as PolynomialRootMethod;
}

function solveRaw(
  polynomial: Polynomial,
  method: Exclude<PolynomialRootMethod, "auto" | "sturm">,
  options: PolynomialRootsOptions,
  allowFallback: boolean,
): PolynomialRootList {
  if (method === "closed-form") {
    return closedFormRoots(polynomial);
  }
  if (method === "durand-kerner") {
    return durandKerner(polynomial, options);
  }
  if (method === "companion") {
    return companionMatrixRoots(polynomial, options);
  }
  if (method === "bairstow") {
    return bairstow(polynomial, options);
  }
  const aberthResult = aberth(polynomial, options);
  if (
    allowFallback &&
    aberthResult.status !== "converged" &&
    polynomial.degree >= 3
  ) {
    try {
      return companionMatrixRoots(polynomial, options);
    } catch {
      return aberthResult;
    }
  }
  return aberthResult;
}

function remeta(
  roots: PolynomialRoot[],
  status: SolveStatus,
  iterations: number,
): PolynomialRootList {
  sortRoots(roots);
  const residual = roots.reduce(
    (maximum, root) => Math.max(maximum, root.residual),
    0,
  );
  return createRootList(roots, status, iterations, residual);
}

function solveWithDistinct(
  polynomial: Polynomial,
  method: Exclude<PolynomialRootMethod, "auto">,
  options: PolynomialRootsOptions,
  allowFallback: boolean,
): PolynomialRootList {
  if (method === "closed-form") {
    return closedFormRoots(polynomial);
  }
  const decompositionOptions =
    options.coefficientTolerance === undefined
      ? {}
      : { tolerance: options.coefficientTolerance };
  if (method === "sturm") {
    const factors = polynomial.squareFreeDecomposition(decompositionOptions);
    if (factors.length === 0) {
      return sturmRawRoots(polynomial, options, decompositionOptions);
    }
    if (factors.length === 1 && factors[0].multiplicity === 1) {
      const raw = sturmRawRoots(polynomial, options, decompositionOptions);
      return remeta(
        raw.map((root) => ({
          value: root.value,
          multiplicity: 1,
          residual: root.residual,
        })),
        raw.status,
        raw.iterations,
      );
    }
    const roots: PolynomialRoot[] = [];
    let iterations = 0;
    let status: SolveStatus = "converged";
    const coefficients = polynomial.toArray();
    for (const factor of factors) {
      const raw = sturmRawRoots(factor.polynomial, options, decompositionOptions);
      for (const root of raw) {
        roots.push({
          value: root.value,
          multiplicity: factor.multiplicity,
          residual: residualOnCoefficients(
            coefficients,
            root.value.real,
            root.value.imaginary,
          ),
        });
      }
      iterations = Math.max(iterations, raw.iterations);
      if (status === "converged" && raw.status !== "converged") {
        status = raw.status;
      }
    }
    return remeta(roots, status, iterations);
  }
  const distinct = resolveBoolean(options.distinct, "distinct", true);
  if (!distinct) {
    return solveRaw(polynomial, method, options, allowFallback);
  }
  const factors = polynomial.squareFreeDecomposition(decompositionOptions);
  if (factors.length === 0) {
    return solveRaw(polynomial, method, options, allowFallback);
  }
  if (factors.length === 1 && factors[0].multiplicity === 1) {
    const raw = solveRaw(polynomial, method, options, allowFallback);
    return remeta(
      raw.map((root) => ({
        value: root.value,
        multiplicity: 1,
        residual: root.residual,
      })),
      raw.status,
      raw.iterations,
    );
  }
  const roots: PolynomialRoot[] = [];
  let iterations = 0;
  let status: SolveStatus = "converged";
  const coefficients = polynomial.toArray();
  for (const factor of factors) {
    const raw = solveRaw(factor.polynomial, method, options, allowFallback);
    for (const root of raw) {
      roots.push({
        value: root.value,
        multiplicity: factor.multiplicity,
        residual: residualOnCoefficients(
          coefficients,
          root.value.real,
          root.value.imaginary,
        ),
      });
    }
    iterations = Math.max(iterations, raw.iterations);
    if (status === "converged" && raw.status !== "converged") {
      status = raw.status;
    }
  }
  return remeta(roots, status, iterations);
}

/**
 * All polynomial roots with a selectable method. By default repeated roots are
 * returned once with their multiplicity (from a square-free decomposition) and
 * distinct roots carry multiplicity `1`. Set `distinct: false` to obtain one
 * entry per degree from a single raw solver call.
 */
export function polynomialRoots(
  input: PolynomialInput,
  options: PolynomialRootsOptions = {},
): PolynomialRootList {
  const rawOptions = assertOptionsObject(options);
  const polynomial = readPolynomial(input);
  if (polynomial.isZero) {
    throw new RangeError("zero polynomial has no finite root list");
  }
  if (polynomial.degree <= 0) {
    return createRootList([], "converged", 0, 0);
  }
  const requested = resolvePolynomialMethod(rawOptions.method);
  let method: Exclude<PolynomialRootMethod, "auto">;
  let allowFallback = false;
  if (requested === "auto") {
    if (polynomial.degree <= 2) {
      method = "closed-form";
    } else {
      method = "aberth";
      allowFallback = true;
    }
  } else {
    method = requested;
  }
  return solveWithDistinct(polynomial, method, rawOptions, allowFallback);
}

/** Alias for `polynomialRoots`. */
export function findPolynomialRoots(
  input: PolynomialInput,
  options: PolynomialRootsOptions = {},
): PolynomialRootList {
  return polynomialRoots(input, options);
}

/** Alias for `aberth`. */
export const aberthEhrlich = aberth;
