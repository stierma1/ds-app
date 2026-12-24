import { parseSerialized, serializeRecord } from "../core/index.ts";
import { Complex } from "./complex.ts";
import { DenseMatrix } from "./dense.ts";
import { convolve } from "./convolution.ts";
import { polynomialRoots } from "./polynomial-roots.ts";
import {
  assertFiniteNumber,
  isArrayLike,
  readFiniteArray,
  serializeNumbers,
} from "./support.ts";

const NAIVE_MULTIPLY_THRESHOLD = 64;
const FAST_DIVIDE_THRESHOLD = 128;
const DEFAULT_GCD_TOLERANCE_FACTOR = 128 * Number.EPSILON;

export type PolynomialInput = Polynomial | ArrayLike<number>;

export interface DivisionResult extends Iterable<Polynomial> {
  readonly quotient: Polynomial;
  readonly remainder: Polynomial;
}

function makeDivisionResult(
  quotient: Polynomial,
  remainder: Polynomial,
): DivisionResult {
  const result = { quotient, remainder } as DivisionResult;
  Object.defineProperty(result, Symbol.iterator, {
    enumerable: false,
    value: function* (): Generator<Polynomial> {
      yield quotient;
      yield remainder;
    },
  });
  return result;
}

export interface PolynomialGcdOptions {
  /** Absolute threshold below which a remainder coefficient is treated as zero. */
  tolerance?: number;
}

export interface SquareFreeFactor {
  readonly polynomial: Polynomial;
  readonly multiplicity: number;
}

export interface ComplexLike {
  readonly real?: number;
  readonly re?: number;
  readonly imaginary?: number;
  readonly im?: number;
  readonly imag?: number;
}

function isComplexLike(value: unknown): value is ComplexLike {
  return (
    value !== null &&
    typeof value === "object" &&
    ("real" in value || "re" in value) &&
    ("imaginary" in value || "im" in value || "imag" in value)
  );
}

function readComplexLike(value: Complex | ComplexLike | number): Complex {
  if (value instanceof Complex) {
    return value;
  }
  if (typeof value === "number") {
    return new Complex(assertFiniteNumber(value, "z"), 0);
  }
  if (!isComplexLike(value)) {
    throw new TypeError("z must be a number, Complex, or complex-like object");
  }
  const real = value.real ?? value.re;
  const imaginary = value.imaginary ?? value.im ?? value.imag;
  return new Complex(
    assertFiniteNumber(real, "z.real"),
    assertFiniteNumber(imaginary ?? 0, "z.imaginary"),
  );
}

function trimExact(values: readonly number[]): number[] {
  let degree = values.length - 1;
  while (degree >= 0 && values[degree] === 0) {
    degree--;
  }
  return values.slice(0, degree + 1);
}

function maxAbsCoefficient(values: ArrayLike<number>): number {
  let maximum = 0;
  for (let index = 0; index < values.length; index++) {
    const magnitude = Math.abs(values[index] as number);
    if (magnitude > maximum) {
      maximum = magnitude;
    }
  }
  return maximum;
}

function zeroSmallCoefficients(
  values: ArrayLike<number>,
  tolerance: number,
): number[] {
  const cleaned = Array.from(values);
  if (tolerance <= 0) {
    return trimExact(cleaned);
  }
  for (let index = 0; index < cleaned.length; index++) {
    if (Math.abs(cleaned[index] as number) <= tolerance) {
      cleaned[index] = 0;
    }
  }
  return trimExact(cleaned);
}

/** Reads either a `Polynomial` or an array-like of real coefficients. */
export function readPolynomialInput(
  input: unknown,
  name = "polynomial",
): Float64Array {
  if (input instanceof Polynomial) {
    return input.toArray();
  }
  if (!isArrayLike(input)) {
    throw new TypeError(`${name} must be a Polynomial or an array of coefficients`);
  }
  const length = input.length;
  if (!Number.isInteger(length) || length < 0) {
    throw new TypeError(`${name} length must be a non-negative integer`);
  }
  const result = new Float64Array(length);
  for (let index = 0; index < length; index++) {
    const value = input[index];
    if (typeof value !== "number" || !Number.isFinite(value)) {
      throw new TypeError(`${name}[${index}] must be a finite number`);
    }
    result[index] = value;
  }
  return result;
}

/** Horner evaluation of real coefficients at a real point. */
export function evaluatePolynomialCoefficients(
  coefficients: ArrayLike<number>,
  x: number,
): number {
  let value = 0;
  for (let index = coefficients.length - 1; index >= 0; index--) {
    value = value * x + (coefficients[index] as number);
  }
  return value;
}

/** Horner evaluation of real coefficients at a complex point, in split form. */
export function evaluatePolynomialComplexParts(
  coefficients: ArrayLike<number>,
  real: number,
  imaginary: number,
): { real: number; imaginary: number } {
  let valueReal = 0;
  let valueImaginary = 0;
  for (let index = coefficients.length - 1; index >= 0; index--) {
    const productReal = valueReal * real - valueImaginary * imaginary;
    const productImaginary = valueReal * imaginary + valueImaginary * real;
    valueReal = productReal + (coefficients[index] as number);
    valueImaginary = productImaginary;
  }
  return { real: valueReal, imaginary: valueImaginary };
}

/**
 * Polynomial with real IEEE-754 coefficients in ascending degree order:
 * `[c0, c1, c2, ...]` represents `c0 + c1 x + c2 x^2 + ...`.
 *
 * Trailing zero coefficients are trimmed, and the zero polynomial is the empty
 * coefficient list (degree `-1`). Instances are immutable.
 */
export class Polynomial {
  private readonly _coefficients: Float64Array;

  constructor(coefficients?: ArrayLike<number>) {
    if (coefficients === undefined) {
      this._coefficients = new Float64Array(0);
      return;
    }
    const values = readFiniteArray(coefficients, "coefficients");
    for (let index = 0; index < values.length; index++) {
      if (values[index] === 0) {
        values[index] = 0;
      }
    }
    let degree = values.length - 1;
    while (degree >= 0 && values[degree] === 0) {
      degree--;
    }
    this._coefficients = values.slice(0, degree + 1);
  }

  static zero(): Polynomial {
    return new Polynomial();
  }

  static one(): Polynomial {
    return new Polynomial([1]);
  }

  static constant(value: number): Polynomial {
    return new Polynomial([assertFiniteNumber(value, "value")]);
  }

  static monomial(degree: number, coefficient = 1): Polynomial {
    if (typeof degree !== "number" || !Number.isInteger(degree)) {
      throw new TypeError("degree must be an integer");
    }
    if (degree < 0) {
      throw new RangeError("degree must be non-negative");
    }
    const checked = assertFiniteNumber(coefficient, "coefficient");
    if (checked === 0) {
      return Polynomial.zero();
    }
    const values = new Float64Array(degree + 1);
    values[degree] = checked;
    return new Polynomial(values);
  }

  /** Builds `leading · Π (x - root)` from real roots. */
  static fromRoots(roots: ArrayLike<number>, leading = 1): Polynomial {
    const values = readFiniteArray(roots, "roots");
    const scale = assertFiniteNumber(leading, "leading");
    if (scale === 0) {
      if (values.length === 0) {
        return Polynomial.zero();
      }
      throw new RangeError("leading coefficient must be non-zero");
    }
    let result = new Polynomial([scale]);
    for (let index = 0; index < values.length; index++) {
      const root = values[index] as number;
      result = result.multiply(new Polynomial([-root, 1]));
    }
    return result;
  }

  static fromCoefficients(coefficients: ArrayLike<number>): Polynomial {
    return new Polynomial(coefficients);
  }

  get coefficients(): Float64Array {
    return this._coefficients.slice();
  }

  get degree(): number {
    return this._coefficients.length - 1;
  }

  get length(): number {
    return this._coefficients.length;
  }

  get isZero(): boolean {
    return this._coefficients.length === 0;
  }

  get isConstant(): boolean {
    return this._coefficients.length <= 1;
  }

  get leadingCoefficient(): number {
    return this._coefficients.length === 0
      ? 0
      : (this._coefficients[this._coefficients.length - 1] as number);
  }

  get constantTerm(): number {
    return this._coefficients.length === 0
      ? 0
      : (this._coefficients[0] as number);
  }

  coefficient(degree: number): number {
    if (typeof degree !== "number" || !Number.isInteger(degree)) {
      throw new TypeError("degree must be an integer");
    }
    if (degree < 0) {
      throw new RangeError("degree must be non-negative");
    }
    return degree < this._coefficients.length
      ? (this._coefficients[degree] as number)
      : 0;
  }

  toArray(): Float64Array {
    return this._coefficients.slice();
  }

  evaluate(x: number): number {
    const checked = assertFiniteNumber(x, "x");
    return evaluatePolynomialCoefficients(this._coefficients, checked);
  }

  evaluateComplex(z: Complex | ComplexLike | number): Complex {
    const point = readComplexLike(z);
    const value = evaluatePolynomialComplexParts(
      this._coefficients,
      point.real,
      point.imaginary,
    );
    return new Complex(value.real, value.imaginary);
  }

  evaluateWithDerivative(x: number): { value: number; derivative: number } {
    const checked = assertFiniteNumber(x, "x");
    let value = 0;
    let derivative = 0;
    for (let index = this._coefficients.length - 1; index >= 0; index--) {
      derivative = derivative * checked + value;
      value = value * checked + (this._coefficients[index] as number);
    }
    return { value, derivative };
  }

  evaluateWithDerivativeComplex(
    z: Complex | ComplexLike | number,
  ): { value: Complex; derivative: Complex } {
    const point = readComplexLike(z);
    const real = point.real;
    const imaginary = point.imaginary;
    let valueReal = 0;
    let valueImaginary = 0;
    let derivativeReal = 0;
    let derivativeImaginary = 0;
    for (let index = this._coefficients.length - 1; index >= 0; index--) {
      const derivativeTimesZReal =
        derivativeReal * real - derivativeImaginary * imaginary;
      const derivativeTimesZImaginary =
        derivativeReal * imaginary + derivativeImaginary * real;
      derivativeReal = derivativeTimesZReal + valueReal;
      derivativeImaginary = derivativeTimesZImaginary + valueImaginary;
      const valueTimesZReal = valueReal * real - valueImaginary * imaginary;
      const valueTimesZImaginary = valueReal * imaginary + valueImaginary * real;
      valueReal = valueTimesZReal + (this._coefficients[index] as number);
      valueImaginary = valueTimesZImaginary;
    }
    return {
      value: new Complex(valueReal, valueImaginary),
      derivative: new Complex(derivativeReal, derivativeImaginary),
    };
  }

  derivative(order = 1): Polynomial {
    if (typeof order !== "number" || !Number.isInteger(order)) {
      throw new TypeError("order must be an integer");
    }
    if (order < 0) {
      throw new RangeError("order must be non-negative");
    }
    if (order === 0) {
      return this.clone();
    }
    if (order > this.degree) {
      return Polynomial.zero();
    }
    let values: Float64Array = this._coefficients;
    for (let step = 0; step < order; step++) {
      if (values.length <= 1) {
        return Polynomial.zero();
      }
      const next = new Float64Array(values.length - 1);
      for (let index = 1; index < values.length; index++) {
        next[index - 1] = (values[index] as number) * index;
      }
      values = next;
    }
    return new Polynomial(values);
  }

  integral(constant = 0): Polynomial {
    const checked = assertFiniteNumber(constant, "constant");
    if (this.isZero) {
      return new Polynomial([checked]);
    }
    const values = new Float64Array(this._coefficients.length + 1);
    values[0] = checked;
    for (let index = 0; index < this._coefficients.length; index++) {
      values[index + 1] = (this._coefficients[index] as number) / (index + 1);
    }
    return new Polynomial(values);
  }

  clone(): Polynomial {
    return new Polynomial(this._coefficients);
  }

  monic(): Polynomial {
    if (this.isZero) {
      throw new RangeError("zero polynomial has no monic normalization");
    }
    const leading = this.leadingCoefficient;
    if (leading === 1) {
      return this.clone();
    }
    return this.scale(1 / leading);
  }

  scale(factor: number): Polynomial {
    const checked = assertFiniteNumber(factor, "factor");
    if (checked === 0 || this.isZero) {
      return Polynomial.zero();
    }
    if (checked === 1) {
      return this.clone();
    }
    const values = new Float64Array(this._coefficients.length);
    for (let index = 0; index < values.length; index++) {
      values[index] = (this._coefficients[index] as number) * checked;
    }
    return new Polynomial(values);
  }

  neg(): Polynomial {
    return this.scale(-1);
  }

  negate(): Polynomial {
    return this.neg();
  }

  add(other: PolynomialInput): Polynomial {
    const right = readPolynomialInput(other, "other");
    const length = Math.max(this._coefficients.length, right.length);
    const values = new Float64Array(length);
    for (let index = 0; index < length; index++) {
      values[index] =
        (index < this._coefficients.length ? (this._coefficients[index] as number) : 0) +
        (index < right.length ? (right[index] as number) : 0);
    }
    return new Polynomial(values);
  }

  plus(other: PolynomialInput): Polynomial {
    return this.add(other);
  }

  sub(other: PolynomialInput): Polynomial {
    const right = readPolynomialInput(other, "other");
    const length = Math.max(this._coefficients.length, right.length);
    const values = new Float64Array(length);
    for (let index = 0; index < length; index++) {
      values[index] =
        (index < this._coefficients.length ? (this._coefficients[index] as number) : 0) -
        (index < right.length ? (right[index] as number) : 0);
    }
    return new Polynomial(values);
  }

  subtract(other: PolynomialInput): Polynomial {
    return this.sub(other);
  }

  minus(other: PolynomialInput): Polynomial {
    return this.sub(other);
  }

  multiply(other: PolynomialInput): Polynomial {
    const right = readPolynomialInput(other, "other");
    if (this.isZero || right.length === 0) {
      return Polynomial.zero();
    }
    const leftLength = this._coefficients.length;
    const rightLength = right.length;
    if (
      leftLength + rightLength - 1 > NAIVE_MULTIPLY_THRESHOLD &&
      Math.min(leftLength, rightLength) > 8
    ) {
      const product = tryFftProduct(this._coefficients, right);
      if (product !== null) {
        const leading =
          (this._coefficients[leftLength - 1] as number) *
          (right[rightLength - 1] as number);
        const constant =
          (this._coefficients[0] as number) * (right[0] as number);
        const edgeTolerance =
          1e-9 * Math.max(1, Math.abs(leading) + Math.abs(constant));
        if (
          Math.abs((product[product.length - 1] as number) - leading) <=
            edgeTolerance &&
          Math.abs((product[0] as number) - constant) <= edgeTolerance
        ) {
          return new Polynomial(product);
        }
      }
    }
    const values = new Float64Array(leftLength + rightLength - 1);
    for (let i = 0; i < leftLength; i++) {
      const left = this._coefficients[i] as number;
      if (left === 0) {
        continue;
      }
      for (let j = 0; j < rightLength; j++) {
        values[i + j] =
          (values[i + j] as number) + left * (right[j] as number);
      }
    }
    return new Polynomial(values);
  }

  mul(other: PolynomialInput): Polynomial {
    return this.multiply(other);
  }

  times(other: PolynomialInput): Polynomial {
    return this.multiply(other);
  }

  /**
   * Long division for small/medium operands and a reversal/Newton-series fast
   * path for large operands. Throws `RangeError` when dividing by zero.
   */
  divideAndRemainder(divisor: PolynomialInput): DivisionResult {
    const divisorPolynomial =
      divisor instanceof Polynomial
        ? divisor
        : new Polynomial(readPolynomialInput(divisor, "divisor"));
    if (divisorPolynomial.isZero) {
      throw new RangeError("polynomial division by zero");
    }
    const dividendDegree = this.degree;
    const divisorDegree = divisorPolynomial.degree;
    if (dividendDegree < divisorDegree) {
      return makeDivisionResult(Polynomial.zero(), this.clone());
    }
    if (divisorDegree === 0) {
      return makeDivisionResult(
        this.scale(1 / (divisorPolynomial.coefficient(0) as number)),
        Polynomial.zero(),
      );
    }
    if (
      dividendDegree >= FAST_DIVIDE_THRESHOLD &&
      divisorDegree >= 8 &&
      dividendDegree - divisorDegree >= 8
    ) {
      return divideWithReversal(this, divisorPolynomial);
    }
    return divideLong(this, divisorPolynomial);
  }

  divmod(divisor: PolynomialInput): DivisionResult {
    return this.divideAndRemainder(divisor);
  }

  divide(divisor: PolynomialInput): Polynomial {
    return this.divideAndRemainder(divisor).quotient;
  }

  div(divisor: PolynomialInput): Polynomial {
    return this.divide(divisor);
  }

  remainder(divisor: PolynomialInput): Polynomial {
    return this.divideAndRemainder(divisor).remainder;
  }

  mod(divisor: PolynomialInput): Polynomial {
    return this.remainder(divisor);
  }

  /**
   * Monic greatest common divisor via Euclid's algorithm. Remainders are cleaned
   * against a size- and scale-scaled tolerance by default.
   */
  gcd(
    other: PolynomialInput,
    options: PolynomialGcdOptions = {},
  ): Polynomial {
    const otherPolynomial =
      other instanceof Polynomial
        ? other
        : new Polynomial(readPolynomialInput(other, "other"));
    const statedTolerance = options.tolerance;
    let tolerance: number;
    if (statedTolerance !== undefined) {
      if (
        typeof statedTolerance !== "number" ||
        !Number.isFinite(statedTolerance) ||
        statedTolerance < 0
      ) {
        throw new RangeError("tolerance must be a non-negative finite number");
      }
      tolerance = statedTolerance;
    } else {
      const scale = Math.max(
        maxAbsCoefficient(this._coefficients),
        maxAbsCoefficient(otherPolynomial._coefficients),
      );
      const degree = Math.max(this.degree, otherPolynomial.degree);
      tolerance =
        scale *
        Math.max(1, degree + 1) *
        DEFAULT_GCD_TOLERANCE_FACTOR;
    }
    let left = this.clone();
    let right = otherPolynomial.clone();
    if (left.isZero) {
      return right.isZero
        ? Polynomial.zero()
        : new Polynomial(zeroSmallCoefficients(right._coefficients, tolerance)).monic();
    }
    if (right.isZero) {
      return new Polynomial(zeroSmallCoefficients(left._coefficients, tolerance)).monic();
    }
    let guard = left.degree + right.degree + 2;
    while (!right.isZero && guard-- > 0) {
      const remainder = divideLong(left, right).remainder;
      const scale = Math.max(
        maxAbsCoefficient(left._coefficients),
        maxAbsCoefficient(right._coefficients),
      );
      const cleanupTolerance =
        statedTolerance === undefined
          ? Math.max(
              tolerance,
              scale * (Math.max(left.degree, right.degree) + 1) * 1e-10,
            )
          : tolerance;
      const cleaned = zeroSmallCoefficients(
        remainder._coefficients,
        cleanupTolerance,
      );
      left = right;
      right =
        cleaned.length === 0
          ? Polynomial.zero()
          : new Polynomial(cleaned).monic();
    }
    if (left.isZero) {
      return Polynomial.zero();
    }
    const cleanedLeft = zeroSmallCoefficients(left._coefficients, tolerance);
    if (cleanedLeft.length === 0) {
      return Polynomial.zero();
    }
    return new Polynomial(cleanedLeft).monic();
  }

  lcm(other: PolynomialInput): Polynomial {
    const right =
      other instanceof Polynomial
        ? other
        : new Polynomial(readPolynomialInput(other, "other"));
    if (this.isZero || right.isZero) {
      return Polynomial.zero();
    }
    const divisor = this.gcd(right);
    return this.multiply(right).divide(divisor).monic();
  }

  /** Square-free part `f / gcd(f, f')`, monic. */
  squareFreePart(options: PolynomialGcdOptions = {}): Polynomial {
    if (this.isZero) {
      throw new RangeError("zero polynomial has no square-free part");
    }
    if (this.degree <= 0) {
      return Polynomial.one();
    }
    const divisor = this.gcd(this.derivative(), options);
    return this.divide(divisor).monic();
  }

  /**
   * Yun square-free decomposition: returns monic pairwise-coprime factors and
   * their multiplicities. Constant and zero inputs return no factors.
   */
  squareFreeDecomposition(
    options: PolynomialGcdOptions = {},
  ): SquareFreeFactor[] {
    if (this.isZero) {
      return [];
    }
    if (this.degree <= 0) {
      return [];
    }
    let tolerance: number;
    if (options.tolerance !== undefined) {
      if (
        typeof options.tolerance !== "number" ||
        !Number.isFinite(options.tolerance) ||
        options.tolerance < 0
      ) {
        throw new RangeError("tolerance must be a non-negative finite number");
      }
      tolerance = options.tolerance;
    } else {
      tolerance =
        Math.max(1, this.degree + 1) *
        maxAbsCoefficient(this._coefficients) *
        DEFAULT_GCD_TOLERANCE_FACTOR;
    }
    const gcdOptions = { tolerance };
    const cleaned = new Polynomial(
      zeroSmallCoefficients(this._coefficients, tolerance),
    );
    if (cleaned.degree <= 0) {
      return [];
    }
    let remaining = cleaned.monic();
    let common = cleaned.gcd(cleaned.derivative(), gcdOptions);
    let w = remaining.divide(common);
    const factors: SquareFreeFactor[] = [];
    let multiplicity = 1;
    let guard = cleaned.degree + 2;
    while (w.degree > 0 && guard-- > 0) {
      const y = w.gcd(common, gcdOptions);
      const z = w.divide(y);
      if (z.degree > 0) {
        factors.push({ polynomial: z.monic(), multiplicity });
      }
      w = y;
      common = common.divide(y);
      multiplicity++;
    }
    if (common.degree > 0) {
      factors.push({ polynomial: common.monic(), multiplicity });
    }
    return factors;
  }

  /** Alias for `squareFreeDecomposition()`. */
  squareFree(options: PolynomialGcdOptions = {}): SquareFreeFactor[] {
    return this.squareFreeDecomposition(options);
  }

  /** Polynomial composition `this(other(x))` via Horner's rule. */
  compose(other: PolynomialInput): Polynomial {
    const inner =
      other instanceof Polynomial
        ? other
        : new Polynomial(readPolynomialInput(other, "other"));
    let result = Polynomial.zero();
    for (let index = this._coefficients.length - 1; index >= 0; index--) {
      result = result.multiply(inner).add(
        new Polynomial([this._coefficients[index] as number]),
      );
    }
    return result;
  }

  power(exponent: number): Polynomial {
    if (typeof exponent !== "number" || !Number.isInteger(exponent)) {
      throw new TypeError("exponent must be an integer");
    }
    if (exponent < 0) {
      throw new RangeError("exponent must be non-negative");
    }
    if (exponent === 0) {
      return Polynomial.one();
    }
    if (this.isZero) {
      return Polynomial.zero();
    }
    let result = Polynomial.one();
    let base = this.clone();
    let power = exponent;
    while (power > 0) {
      if (power % 2 === 1) {
        result = result.multiply(base);
      }
      power = Math.floor(power / 2);
      if (power > 0) {
        base = base.multiply(base);
      }
    }
    return result;
  }

  pow(exponent: number): Polynomial {
    return this.power(exponent);
  }

  /**
   * Companion matrix whose eigenvalues are the roots of this polynomial.
   * Subdiagonal entries are 1 and the last column contains `-c_i / c_n`.
   */
  companionMatrix(): DenseMatrix {
    if (this.isZero) {
      throw new RangeError("zero polynomial has no companion matrix");
    }
    const n = this.degree;
    if (n <= 0) {
      return new DenseMatrix(0, 0);
    }
    const values = new Float64Array(n * n);
    const leading = this.leadingCoefficient;
    for (let row = 1; row < n; row++) {
      values[row * n + (row - 1)] = 1;
    }
    for (let row = 0; row < n; row++) {
      values[row * n + (n - 1)] =
        -(this._coefficients[row] as number) / leading;
    }
    return new DenseMatrix(n, n, values);
  }

  /** All roots, delegating to the root-finding layer. */
  roots(
    options: import("./polynomial-roots.ts").PolynomialRootsOptions = {},
  ): import("./polynomial-roots.ts").PolynomialRootList {
    return polynomialRoots(this, options);
  }

  equals(other: PolynomialInput | unknown, tolerance = 0): boolean {
    if (
      typeof tolerance !== "number" ||
      !Number.isFinite(tolerance) ||
      tolerance < 0
    ) {
      throw new RangeError("tolerance must be a non-negative finite number");
    }
    let right: Float64Array;
    try {
      right = readPolynomialInput(other, "other");
    } catch {
      return false;
    }
    let rightDegree = right.length - 1;
    while (rightDegree >= 0 && right[rightDegree] === 0) {
      rightDegree--;
    }
    const rightLength = rightDegree + 1;
    const length = Math.max(this._coefficients.length, rightLength);
    for (let index = 0; index < length; index++) {
      const left =
        index < this._coefficients.length
          ? (this._coefficients[index] as number)
          : 0;
      const value = index < rightLength ? (right[index] as number) : 0;
      if (Math.abs(left - value) > tolerance * Math.max(1, Math.abs(left), Math.abs(value))) {
        return false;
      }
    }
    return true;
  }

  toString(): string {
    if (this.isZero) {
      return "0";
    }
    const parts: string[] = [];
    for (let degree = this.degree; degree >= 0; degree--) {
      const coefficient = this._coefficients[degree] as number;
      if (coefficient === 0) {
        continue;
      }
      const magnitude = Math.abs(coefficient);
      const sign = coefficient < 0 ? "-" : parts.length === 0 ? "" : "+";
      let term: string;
      if (degree === 0) {
        term = String(magnitude);
      } else if (degree === 1) {
        term = magnitude === 1 ? "x" : `${magnitude}x`;
      } else {
        term = magnitude === 1 ? `x^${degree}` : `${magnitude}x^${degree}`;
      }
      parts.push(`${sign}${term}`);
    }
    return parts.join(" ");
  }

  validate(): true | string {
    if (!(this._coefficients instanceof Float64Array)) {
      return "coefficients must be stored in a Float64Array";
    }
    for (let index = 0; index < this._coefficients.length; index++) {
      if (!Number.isFinite(this._coefficients[index])) {
        return `coefficient ${index} must be finite`;
      }
    }
    if (
      this._coefficients.length > 0 &&
      this._coefficients[this._coefficients.length - 1] === 0
    ) {
      return "trailing zero coefficients must be trimmed";
    }
    return true;
  }

  serialize(): string {
    return serializeRecord("Polynomial", {
      coefficients: serializeNumbers(this._coefficients),
    });
  }

  static deserialize(json: unknown): Polynomial {
    const record = parseSerialized(json, "Polynomial");
    if (!Array.isArray(record.coefficients)) {
      throw new TypeError("coefficients must be an array");
    }
    const values = serializeNumbers(
      readFiniteArray(record.coefficients, "coefficients"),
    );
    if (
      values.length > 0 &&
      values[values.length - 1] === 0
    ) {
      throw new TypeError("coefficients must not contain trailing zeros");
    }
    return new Polynomial(values);
  }
}

function divideLong(
  dividend: Polynomial,
  divisor: Polynomial,
): DivisionResult {
  const a = dividend.toArray();
  const b = divisor.toArray();
  const dividendDegree = a.length - 1;
  const divisorDegree = b.length - 1;
  if (dividendDegree < divisorDegree) {
    return makeDivisionResult(Polynomial.zero(), dividend.clone());
  }
  const quotient = new Float64Array(
    Math.max(0, dividendDegree - divisorDegree + 1),
  );
  const divisorLeading = b[divisorDegree] as number;
  for (let degree = dividendDegree; degree >= divisorDegree; degree--) {
    const factor = (a[degree] as number) / divisorLeading;
    const quotientIndex = degree - divisorDegree;
    quotient[quotientIndex] = factor;
    if (factor === 0) {
      continue;
    }
    const base = degree - divisorDegree;
    for (let index = 0; index <= divisorDegree; index++) {
      a[base + index] =
        (a[base + index] as number) - factor * (b[index] as number);
    }
    a[degree] = 0;
  }
  const remainderLength = Math.min(divisorDegree, dividendDegree + 1);
  const remainder = new Float64Array(Math.max(0, remainderLength));
  for (let index = 0; index < remainder.length; index++) {
    remainder[index] = index < a.length ? (a[index] as number) : 0;
  }
  return makeDivisionResult(
    new Polynomial(quotient),
    new Polynomial(remainder),
  );
}

function fftProductIsSafe(
  left: ArrayLike<number>,
  right: ArrayLike<number>,
): boolean {
  let sumLeft = 0;
  let sumRight = 0;
  let maxLeft = 0;
  let maxRight = 0;
  for (let index = 0; index < left.length; index++) {
    const magnitude = Math.abs(left[index] as number);
    sumLeft += magnitude;
    if (magnitude > maxLeft) {
      maxLeft = magnitude;
    }
  }
  for (let index = 0; index < right.length; index++) {
    const magnitude = Math.abs(right[index] as number);
    sumRight += magnitude;
    if (magnitude > maxRight) {
      maxRight = magnitude;
    }
  }
  if (
    !Number.isFinite(sumLeft) ||
    !Number.isFinite(sumRight) ||
    !Number.isFinite(maxLeft) ||
    !Number.isFinite(maxRight)
  ) {
    return false;
  }
  const scale = maxLeft * maxRight;
  if (!Number.isFinite(scale)) {
    return false;
  }
  const errorBound =
    Number.EPSILON *
    sumLeft *
    sumRight *
    Math.max(1, Math.log2(Math.max(left.length, right.length)));
  return errorBound <= 1e-7 * Math.max(1, scale);
}

function tryFftProduct(
  left: ArrayLike<number>,
  right: ArrayLike<number>,
): Float64Array | null {
  if (!fftProductIsSafe(left, right)) {
    return null;
  }
  try {
    const product = convolve(left, right, { method: "fft", mode: "full" });
    for (let index = 0; index < product.length; index++) {
      if (!Number.isFinite(product[index])) {
        return null;
      }
    }
    return product;
  } catch {
    return null;
  }
}

function multiplyTruncated(
  left: ArrayLike<number>,
  right: ArrayLike<number>,
  terms: number,
): Float64Array {
  if (
    Math.min(left.length, right.length) <= 8 ||
    terms <= NAIVE_MULTIPLY_THRESHOLD
  ) {
    return multiplyTruncatedNaive(left, right, terms);
  }
  const product = tryFftProduct(left, right);
  if (product === null) {
    return multiplyTruncatedNaive(left, right, terms);
  }
  const expectedConstant = (left[0] as number) * (right[0] as number);
  if (
    Math.abs((product[0] as number) - expectedConstant) >
    1e-8 * Math.max(1, Math.abs(expectedConstant))
  ) {
    return multiplyTruncatedNaive(left, right, terms);
  }
  const result = new Float64Array(terms);
  const limit = Math.min(terms, product.length);
  for (let index = 0; index < limit; index++) {
    result[index] = product[index] as number;
  }
  return result;
}

function invertSeries(
  series: Float64Array,
  terms: number,
): Float64Array {
  if (terms <= 0) {
    return new Float64Array(0);
  }
  let result: Float64Array = new Float64Array([1 / (series[0] as number)]);
  let currentTerms = 1;
  while (currentTerms < terms) {
    const nextTerms = Math.min(terms, currentTerms * 2);
    const product = multiplyTruncated(series, result, nextTerms);
    const corrected = new Float64Array(nextTerms);
    corrected[0] = 2;
    for (let index = 0; index < nextTerms; index++) {
      corrected[index] =
        (corrected[index] as number) - (product[index] as number);
    }
    result = multiplyTruncated(result, corrected, nextTerms);
    currentTerms = nextTerms;
  }
  return result;
}

function multiplyTruncatedNaive(
  left: ArrayLike<number>,
  right: ArrayLike<number>,
  terms: number,
): Float64Array {
  const result = new Float64Array(terms);
  for (let i = 0; i < left.length && i < terms; i++) {
    const value = left[i] as number;
    if (value === 0) {
      continue;
    }
    const limit = Math.min(right.length, terms - i);
    for (let j = 0; j < limit; j++) {
      result[i + j] = (result[i + j] as number) + value * (right[j] as number);
    }
  }
  return result;
}

function divideWithReversal(
  dividend: Polynomial,
  divisor: Polynomial,
): DivisionResult {
  const n = dividend.degree;
  const m = divisor.degree;
  const quotientDegree = n - m;
  const terms = quotientDegree + 1;
  const a = dividend.toArray();
  const b = divisor.toArray();
  const reversedDividend = new Float64Array(terms);
  for (let index = 0; index < terms; index++) {
    reversedDividend[index] = a[n - index] as number;
  }
  const reversedDivisorLength = Math.min(terms, m + 1);
  const reversedDivisor = new Float64Array(reversedDivisorLength);
  for (let index = 0; index < reversedDivisorLength; index++) {
    reversedDivisor[index] = b[m - index] as number;
  }
  const inverse = invertSeries(reversedDivisor, terms);
  const quotientReversed = multiplyTruncated(
    reversedDividend,
    inverse,
    terms,
  );
  const quotient = new Float64Array(terms);
  for (let index = 0; index < terms; index++) {
    quotient[quotientDegree - index] = quotientReversed[index] as number;
  }
  const quotientPolynomial = new Polynomial(quotient);
  const product = divisor.multiply(quotientPolynomial).toArray();
  const remainder = new Float64Array(Math.max(0, m));
  for (let index = 0; index < m; index++) {
    const productValue = index < product.length ? (product[index] as number) : 0;
    remainder[index] = (index < a.length ? (a[index] as number) : 0) - productValue;
  }
  return makeDivisionResult(quotientPolynomial, new Polynomial(remainder));
}

export function trimPolynomialCoefficients(
  coefficients: ArrayLike<number>,
  tolerance = 0,
): Float64Array {
  if (tolerance < 0 || !Number.isFinite(tolerance)) {
    throw new RangeError("tolerance must be a non-negative finite number");
  }
  const values = readFiniteArray(coefficients, "coefficients");
  return tolerance === 0
    ? new Float64Array(trimExact(Array.from(values)))
    : new Float64Array(zeroSmallCoefficients(Array.from(values), tolerance));
}

export function polynomialDegree(coefficients: ArrayLike<number>): number {
  return trimPolynomialCoefficients(coefficients).length - 1;
}

export function evaluatePolynomial(
  coefficients: ArrayLike<number>,
  x: number,
): number {
  return evaluatePolynomialCoefficients(
    trimPolynomialCoefficients(coefficients),
    assertFiniteNumber(x, "x"),
  );
}

export function derivativePolynomial(
  coefficients: ArrayLike<number>,
): Float64Array {
  return new Polynomial(trimPolynomialCoefficients(coefficients))
    .derivative()
    .toArray();
}

export function addPolynomials(
  left: ArrayLike<number>,
  right: ArrayLike<number>,
): Float64Array {
  return new Polynomial(left).add(right).toArray();
}

export function subtractPolynomials(
  left: ArrayLike<number>,
  right: ArrayLike<number>,
): Float64Array {
  return new Polynomial(left).sub(right).toArray();
}

export function multiplyPolynomials(
  left: ArrayLike<number>,
  right: ArrayLike<number>,
): Float64Array {
  return new Polynomial(left).multiply(right).toArray();
}

/** Reads a polynomial coefficient list and returns its companion matrix. */
export function companionMatrix(input: PolynomialInput): DenseMatrix {
  return (input instanceof Polynomial ? input : new Polynomial(input)).companionMatrix();
}
