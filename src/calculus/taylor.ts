import {
  parseSerialized,
  readNumber,
  serializeRecord,
} from "../core/index.ts";
import {
  assertFiniteNumber,
  assertNonNegativeFinite,
  assertNonNegativeInteger,
  isArrayLike,
  readFiniteArray,
  serializeNumbers,
  type DerivativeReport,
} from "./support.ts";

export type TaylorSeriesInput = TaylorSeries | ArrayLike<number>;
export type TaylorSeriesOperand = number | TaylorSeries | ArrayLike<number>;

interface TaylorSeriesOptions {
  center?: number;
}

function readCenter(value: unknown): number {
  if (value === undefined) {
    return 0;
  }
  if (typeof value === "number") {
    return assertFiniteNumber(value, "center");
  }
  if (value === null || typeof value !== "object" || Array.isArray(value)) {
    throw new TypeError("center must be a finite number or options object");
  }
  const options = value as TaylorSeriesOptions;
  return options.center === undefined
    ? 0
    : assertFiniteNumber(options.center, "center");
}

function coerceSeries(value: TaylorSeriesOperand, name = "other"): TaylorSeries {
  if (value instanceof TaylorSeries) {
    return value;
  }
  if (isArrayLike(value)) {
    return new TaylorSeries(value);
  }
  return new TaylorSeries([assertFiniteNumber(value, name)]);
}

function centersCompatible(left: TaylorSeries, right: TaylorSeries): boolean {
  if (left.length <= 1 || right.length <= 1) {
    return true;
  }
  const scale = Math.max(1, Math.abs(left.center), Math.abs(right.center));
  return Math.abs(left.center - right.center) <= 16 * Number.EPSILON * scale;
}

function chooseCenter(left: TaylorSeries, right: TaylorSeries): number {
  if (left.length > 1) {
    return left.center;
  }
  if (right.length > 1) {
    return right.center;
  }
  return left.center;
}

function binomial(n: number, k: number): number {
  if (k < 0 || k > n) {
    return 0;
  }
  const m = Math.min(k, n - k);
  let result = 1;
  for (let index = 1; index <= m; index++) {
    result = (result * (n - m + index)) / index;
  }
  return result;
}

/**
 * Truncated Taylor series (jet) around a center. Coefficients are stored in
 * ascending order and represent `Σ c_k (x - center)^k`; for a function `f`,
 * `c_k = f^(k)(center) / k!`.
 */
export class TaylorSeries {
  private readonly _coefficients: Float64Array;
  private readonly _center: number;

  constructor(coefficients?: TaylorSeriesInput, centerOrOptions?: number | TaylorSeriesOptions) {
    if (coefficients instanceof TaylorSeries) {
      this._coefficients = coefficients._coefficients.slice();
      this._center =
        centerOrOptions === undefined
          ? coefficients._center
          : readCenter(centerOrOptions);
      return;
    }
    this._coefficients =
      coefficients === undefined
        ? new Float64Array(0)
        : readFiniteArray(coefficients, "coefficients");
    for (let index = 0; index < this._coefficients.length; index++) {
      if (this._coefficients[index] === 0) {
        this._coefficients[index] = 0;
      }
    }
    this._center = readCenter(centerOrOptions);
  }

  static zero(degree?: number): TaylorSeries {
    if (degree === undefined) {
      return new TaylorSeries();
    }
    const checked = assertNonNegativeInteger(degree, "degree");
    return new TaylorSeries(new Float64Array(checked + 1));
  }

  static constant(value: number, degree = 0): TaylorSeries {
    const checked = assertFiniteNumber(value, "value");
    const order = assertNonNegativeInteger(degree, "degree");
    const coefficients = new Float64Array(order + 1);
    coefficients[0] = checked;
    return new TaylorSeries(coefficients);
  }

  static variable(center = 0, degree = 1): TaylorSeries {
    const checkedCenter = assertFiniteNumber(center, "center");
    const order = assertNonNegativeInteger(degree, "degree");
    const coefficients = new Float64Array(order + 1);
    coefficients[0] = checkedCenter;
    if (order >= 1) {
      coefficients[1] = 1;
    }
    return new TaylorSeries(coefficients, checkedCenter);
  }

  static monomial(
    degree: number,
    coefficient = 1,
    center = 0,
  ): TaylorSeries {
    const order = assertNonNegativeInteger(degree, "degree");
    const scale = assertFiniteNumber(coefficient, "coefficient");
    const checkedCenter = assertFiniteNumber(center, "center");
    const coefficients = new Float64Array(order + 1);
    coefficients[order] = scale;
    return new TaylorSeries(coefficients, checkedCenter);
  }

  /** Builds coefficients from actual derivatives at `center`. */
  static fromDerivatives(
    derivatives: ArrayLike<number>,
    center = 0,
  ): TaylorSeries {
    const values = readFiniteArray(derivatives, "derivatives");
    const checkedCenter = assertFiniteNumber(center, "center");
    const coefficients = new Float64Array(values.length);
    let inverseFactorial = 1;
    for (let index = 0; index < values.length; index++) {
      if (index > 0) {
        inverseFactorial /= index;
      }
      coefficients[index] =
        (values[index] as number) * inverseFactorial;
    }
    return new TaylorSeries(coefficients, checkedCenter);
  }

  /** Evaluates a callback written against the `TaylorSeries` API. */
  static fromFunction(
    f: (x: TaylorSeries) => TaylorSeriesOperand,
    center = 0,
    degree = 5,
  ): TaylorSeries {
    if (typeof f !== "function") {
      throw new TypeError("f must be a function");
    }
    const checkedCenter = assertFiniteNumber(center, "center");
    const order = assertNonNegativeInteger(degree, "degree");
    const input = TaylorSeries.variable(checkedCenter, order);
    const result = f(input);
    let series =
      result instanceof TaylorSeries
        ? result
        : TaylorSeries.constant(
            assertFiniteNumber(result, "f(x)"),
            order,
          );
    if (series.length > order + 1) {
      series = series.truncate(order);
    } else if (series.length < order + 1) {
      const coefficients = new Float64Array(order + 1);
      coefficients.set(series._coefficients);
      series = new TaylorSeries(coefficients, series.center);
    }
    return series;
  }

  static deserialize(json: unknown): TaylorSeries {
    const record = parseSerialized(json, "TaylorSeries");
    if (!Array.isArray(record.coefficients)) {
      throw new TypeError("coefficients must be an array");
    }
    const coefficients = readFiniteArray(record.coefficients, "coefficients");
    const center = readNumber(record, "center");
    return new TaylorSeries(coefficients, center);
  }

  get coefficients(): Float64Array {
    return this._coefficients.slice();
  }

  get center(): number {
    return this._center;
  }

  get length(): number {
    return this._coefficients.length;
  }

  get degree(): number {
    return this._coefficients.length - 1;
  }

  get order(): number {
    return this.degree;
  }

  get isZero(): boolean {
    for (let index = 0; index < this._coefficients.length; index++) {
      if (this._coefficients[index] !== 0) {
        return false;
      }
    }
    return true;
  }

  /** Value of the series at its expansion center. */
  get value(): number {
    return this._coefficients[0] ?? 0;
  }

  /** First derivative at the expansion center. */
  get firstDerivative(): number {
    return this._coefficients[1] ?? 0;
  }

  toArray(): Float64Array {
    return this._coefficients.slice();
  }

  clone(): TaylorSeries {
    return new TaylorSeries(this._coefficients, this._center);
  }

  coefficient(index: number): number {
    const checked = assertNonNegativeInteger(index, "index");
    return this._coefficients[checked] ?? 0;
  }

  evaluate(x: number): number {
    const point = assertFiniteNumber(x, "x");
    const delta = point - this._center;
    let value = 0;
    for (let index = this._coefficients.length - 1; index >= 0; index--) {
      value = value * delta + (this._coefficients[index] as number);
    }
    return value;
  }

  at(x: number): number {
    return this.evaluate(x);
  }

  evaluateAt(x: number): number {
    return this.evaluate(x);
  }

  valueAt(x: number): number {
    return this.evaluate(x);
  }

  derivative(count = 1): TaylorSeries {
    const order = assertNonNegativeInteger(count, "count");
    if (order === 0) {
      return this.clone();
    }
    if (this._coefficients.length === 0) {
      return new TaylorSeries(new Float64Array(0), this._center);
    }
    if (order >= this._coefficients.length) {
      return new TaylorSeries(new Float64Array(0), this._center);
    }
    const length = this._coefficients.length - order;
    const result = new Float64Array(length);
    for (let index = 0; index < length; index++) {
      let value = this._coefficients[index + order] as number;
      for (let factor = 0; factor < order; factor++) {
        value *= index + order - factor;
      }
      result[index] = value;
    }
    return new TaylorSeries(result, this._center);
  }

  derivativeSeries(count = 1): TaylorSeries {
    return this.derivative(count);
  }

  nthDerivative(count = 1): TaylorSeries {
    return this.derivative(count);
  }

  derivativeAt(x: number, order = 1): number {
    const checkedOrder = assertNonNegativeInteger(order, "order");
    const point = assertFiniteNumber(x, "x");
    if (checkedOrder === 0) {
      return this.evaluate(point);
    }
    return this.derivative(checkedOrder).evaluate(point);
  }

  /** Actual `order`-th derivative value at `center` (or at `x` when given). */
  derivativeValue(order = 1, x?: number): number {
    const checkedOrder = assertNonNegativeInteger(order, "order");
    const point =
      x === undefined ? this._center : assertFiniteNumber(x, "x");
    if (checkedOrder === 0) {
      return this.evaluate(point);
    }
    if (checkedOrder >= this._coefficients.length) {
      return 0;
    }
    const derivativeSeries = this.derivative(checkedOrder);
    return derivativeSeries.evaluate(point);
  }

  /** Actual derivatives `[f(center), f'(center), f''(center), ...]`. */
  derivativeValues(): Float64Array {
    const result = new Float64Array(this._coefficients.length);
    let scale = 1;
    for (let index = 0; index < result.length; index++) {
      if (index > 0) {
        scale *= index;
      }
      result[index] = (this._coefficients[index] as number) * scale;
    }
    return result;
  }

  toDerivatives(): Float64Array {
    return this.derivativeValues();
  }

  derivatives(): Float64Array {
    return this.derivativeValues();
  }

  integral(constant = 0): TaylorSeries {
    const value = assertFiniteNumber(constant, "constant");
    const result = new Float64Array(this._coefficients.length + 1);
    result[0] = value;
    for (let index = 0; index < this._coefficients.length; index++) {
      result[index + 1] =
        (this._coefficients[index] as number) / (index + 1);
    }
    return new TaylorSeries(result, this._center);
  }

  antiderivative(constant = 0): TaylorSeries {
    return this.integral(constant);
  }

  private assertSameCenter(other: TaylorSeries): void {
    if (!centersCompatible(this, other)) {
      throw new RangeError("TaylorSeries centers must match");
    }
  }

  add(other: TaylorSeriesOperand): TaylorSeries {
    const right = coerceSeries(other);
    this.assertSameCenter(right);
    const length = Math.max(this.length, right.length);
    if (length === 0) {
      return new TaylorSeries(
        new Float64Array(0),
        chooseCenter(this, right),
      );
    }
    const result = new Float64Array(length);
    for (let index = 0; index < length; index++) {
      result[index] =
        (this._coefficients[index] ?? 0) +
        (right._coefficients[index] ?? 0);
    }
    return new TaylorSeries(result, chooseCenter(this, right));
  }

  plus(other: TaylorSeriesOperand): TaylorSeries {
    return this.add(other);
  }

  sub(other: TaylorSeriesOperand): TaylorSeries {
    const right = coerceSeries(other);
    this.assertSameCenter(right);
    const length = Math.max(this.length, right.length);
    if (length === 0) {
      return new TaylorSeries(
        new Float64Array(0),
        chooseCenter(this, right),
      );
    }
    const result = new Float64Array(length);
    for (let index = 0; index < length; index++) {
      result[index] =
        (this._coefficients[index] ?? 0) -
        (right._coefficients[index] ?? 0);
    }
    return new TaylorSeries(result, chooseCenter(this, right));
  }

  minus(other: TaylorSeriesOperand): TaylorSeries {
    return this.sub(other);
  }

  mul(other: TaylorSeriesOperand): TaylorSeries {
    const right = coerceSeries(other);
    this.assertSameCenter(right);
    if (this.length === 0 || right.length === 0) {
      return new TaylorSeries(
        new Float64Array(0),
        chooseCenter(this, right),
      );
    }
    const length = Math.max(this.length, right.length);
    const result = new Float64Array(length);
    for (let degree = 0; degree < length; degree++) {
      let sum = 0;
      const low = Math.max(0, degree - (right.length - 1));
      const high = Math.min(degree, this.length - 1);
      for (let index = low; index <= high; index++) {
        sum +=
          (this._coefficients[index] as number) *
          (right._coefficients[degree - index] as number);
      }
      result[degree] = sum;
    }
    return new TaylorSeries(result, chooseCenter(this, right));
  }

  times(other: TaylorSeriesOperand): TaylorSeries {
    return this.mul(other);
  }

  multiply(other: TaylorSeriesOperand): TaylorSeries {
    return this.mul(other);
  }

  div(other: TaylorSeriesOperand): TaylorSeries {
    const right = coerceSeries(other);
    this.assertSameCenter(right);
    if (right.length === 0 || right._coefficients[0] === 0) {
      throw new RangeError("TaylorSeries division by zero");
    }
    const length = Math.max(this.length, right.length);
    if (length === 0) {
      return new TaylorSeries(
        new Float64Array(0),
        chooseCenter(this, right),
      );
    }
    const result = new Float64Array(length);
    const denominator = right._coefficients[0] as number;
    for (let degree = 0; degree < length; degree++) {
      let sum = this._coefficients[degree] ?? 0;
      for (let index = 1; index <= degree; index++) {
        const divisorCoefficient = right._coefficients[index] ?? 0;
        if (divisorCoefficient === 0) {
          continue;
        }
        sum -= divisorCoefficient * (result[degree - index] as number);
      }
      result[degree] = sum / denominator;
    }
    return new TaylorSeries(result, chooseCenter(this, right));
  }

  divide(other: TaylorSeriesOperand): TaylorSeries {
    return this.div(other);
  }

  neg(): TaylorSeries {
    const result = new Float64Array(this._coefficients.length);
    for (let index = 0; index < result.length; index++) {
      result[index] = -(this._coefficients[index] as number);
    }
    return new TaylorSeries(result, this._center);
  }

  negate(): TaylorSeries {
    return this.neg();
  }

  scale(factor: number): TaylorSeries {
    const checked = assertFiniteNumber(factor, "factor");
    const result = new Float64Array(this._coefficients.length);
    for (let index = 0; index < result.length; index++) {
      result[index] = (this._coefficients[index] as number) * checked;
    }
    return new TaylorSeries(result, this._center);
  }

  reciprocal(): TaylorSeries {
    if (this.length === 0 || this._coefficients[0] === 0) {
      throw new RangeError("TaylorSeries reciprocal is undefined at zero");
    }
    return new TaylorSeries([1], this._center).div(this);
  }

  inverse(): TaylorSeries {
    return this.reciprocal();
  }

  pow(exponent: TaylorSeriesOperand): TaylorSeries {
    if (exponent instanceof TaylorSeries) {
      return exponent.mul(this.log()).exp();
    }
    const power = assertFiniteNumber(exponent, "exponent");
    if (power === 0) {
      const result = new Float64Array(this.length || 1);
      result[0] = 1;
      return new TaylorSeries(result, this._center);
    }
    if (Number.isInteger(power)) {
      if (power < 0) {
        if (this.length === 0 || this._coefficients[0] === 0) {
          throw new RangeError(
            "TaylorSeries negative power is undefined at zero",
          );
        }
        return this.reciprocal().pow(-power);
      }
      if (this.length === 0) {
        return new TaylorSeries(new Float64Array(0), this._center);
      }
      let result: TaylorSeries = new TaylorSeries([1], this._center).add(
        new TaylorSeries(new Float64Array(this.length), this._center),
      );
      let base: TaylorSeries = this;
      let remaining = power;
      while (remaining > 0) {
        if (remaining % 2 === 1) {
          result = result.mul(base);
        }
        remaining = Math.floor(remaining / 2);
        if (remaining > 0) {
          base = base.mul(base);
        }
      }
      return result;
    }
    if (this.length === 0 || this._coefficients[0] === 0) {
      throw new RangeError(
        "TaylorSeries non-integer power requires a non-zero constant term",
      );
    }
    if (this._coefficients[0]! < 0) {
      throw new RangeError(
        "TaylorSeries non-integer power requires a positive constant term",
      );
    }
    return this.log().scale(power).exp();
  }

  power(exponent: TaylorSeriesOperand): TaylorSeries {
    return this.pow(exponent);
  }

  sqrt(): TaylorSeries {
    if (this.length === 0) {
      return new TaylorSeries(new Float64Array(0), this._center);
    }
    const constant = this._coefficients[0] as number;
    if (constant < 0) {
      throw new RangeError("TaylorSeries sqrt requires a non-negative value");
    }
    if (constant === 0) {
      if (this.isZero) {
        return new TaylorSeries(
          new Float64Array(this.length),
          this._center,
        );
      }
      throw new RangeError(
        "TaylorSeries sqrt is not analytic at a zero constant term",
      );
    }
    const result = new Float64Array(this.length);
    const root = Math.sqrt(constant);
    result[0] = root;
    for (let degree = 1; degree < this.length; degree++) {
      let sum = this._coefficients[degree] as number;
      for (let index = 1; index < degree; index++) {
        sum -=
          (result[index] as number) * (result[degree - index] as number);
      }
      result[degree] = sum / (2 * root);
    }
    return new TaylorSeries(result, this._center);
  }

  cbrt(): TaylorSeries {
    if (this.length === 0) {
      return new TaylorSeries(new Float64Array(0), this._center);
    }
    const constant = this._coefficients[0] as number;
    if (constant === 0) {
      if (this.isZero) {
        return new TaylorSeries(new Float64Array(this.length), this._center);
      }
      throw new RangeError(
        "TaylorSeries cbrt is not analytic at a zero constant term",
      );
    }
    const result = new Float64Array(this.length);
    const root = Math.cbrt(constant);
    result[0] = root;
    // Solve r^3 = this by recurrence.
    for (let degree = 1; degree < this.length; degree++) {
      let known = 0;
      for (let i = 0; i <= degree; i++) {
        for (let j = 0; j <= degree - i; j++) {
          const k = degree - i - j;
          if (i === degree && j === 0 && k === 0) continue;
          if (i === 0 && j === degree && k === 0) continue;
          if (i === 0 && j === 0 && k === degree) continue;
          known +=
            (result[i] as number) *
            (result[j] as number) *
            (result[k] as number);
        }
      }
      const r0 = result[0] as number;
      result[degree] =
        ((this._coefficients[degree] as number) - known) /
        (3 * r0 * r0);
    }
    return new TaylorSeries(result, this._center);
  }

  exp(): TaylorSeries {
    if (this.length === 0) {
      return new TaylorSeries([1], this._center);
    }
    const result = new Float64Array(this.length);
    result[0] = Math.exp(this._coefficients[0] as number);
    for (let degree = 1; degree < this.length; degree++) {
      let sum = 0;
      for (let index = 1; index <= degree; index++) {
        sum +=
          index *
          (this._coefficients[index] as number) *
          (result[degree - index] as number);
      }
      result[degree] = sum / degree;
    }
    return new TaylorSeries(result, this._center);
  }

  log(): TaylorSeries {
    if (this.length === 0) {
      throw new RangeError("TaylorSeries log requires a positive constant term");
    }
    const constant = this._coefficients[0] as number;
    if (constant <= 0) {
      throw new RangeError("TaylorSeries log requires a positive constant term");
    }
    const result = new Float64Array(this.length);
    result[0] = Math.log(constant);
    if (this.length === 1) {
      return new TaylorSeries(result, this._center);
    }
    const quotient = this.derivative().div(this);
    for (let degree = 1; degree < this.length; degree++) {
      const coefficient =
        degree - 1 < quotient.length
          ? (quotient.coefficient(degree - 1) as number)
          : 0;
      result[degree] = coefficient / degree;
    }
    return new TaylorSeries(result, this._center);
  }

  ln(): TaylorSeries {
    return this.log();
  }

  log2(): TaylorSeries {
    return this.log().scale(1 / Math.LN2);
  }

  log10(): TaylorSeries {
    return this.log().scale(1 / Math.LN10);
  }

  private sinCosPair(): { sine: TaylorSeries; cosine: TaylorSeries } {
    if (this.length === 0) {
      return {
        sine: new TaylorSeries([0], this._center),
        cosine: new TaylorSeries([1], this._center),
      };
    }
    const length = this.length;
    const sine = new Float64Array(length);
    const cosine = new Float64Array(length);
    sine[0] = Math.sin(this._coefficients[0] as number);
    cosine[0] = Math.cos(this._coefficients[0] as number);
    for (let degree = 1; degree < length; degree++) {
      let sineSum = 0;
      let cosineSum = 0;
      for (let index = 0; index < degree; index++) {
        const coefficientIndex = index + 1;
        if (coefficientIndex >= length) {
          continue;
        }
        const factor =
          coefficientIndex * (this._coefficients[coefficientIndex] as number);
        sineSum += factor * (cosine[degree - 1 - index] as number);
        cosineSum += factor * (sine[degree - 1 - index] as number);
      }
      sine[degree] = sineSum / degree;
      cosine[degree] = -cosineSum / degree;
    }
    return {
      sine: new TaylorSeries(sine, this._center),
      cosine: new TaylorSeries(cosine, this._center),
    };
  }

  sin(): TaylorSeries {
    return this.sinCosPair().sine;
  }

  cos(): TaylorSeries {
    return this.sinCosPair().cosine;
  }

  tan(): TaylorSeries {
    const { sine, cosine } = this.sinCosPair();
    return sine.div(cosine);
  }

  sinhCoshPair(): { hyperbolicSine: TaylorSeries; hyperbolicCosine: TaylorSeries } {
    if (this.length === 0) {
      return {
        hyperbolicSine: new TaylorSeries([0], this._center),
        hyperbolicCosine: new TaylorSeries([1], this._center),
      };
    }
    const length = this.length;
    const sine = new Float64Array(length);
    const cosine = new Float64Array(length);
    sine[0] = Math.sinh(this._coefficients[0] as number);
    cosine[0] = Math.cosh(this._coefficients[0] as number);
    for (let degree = 1; degree < length; degree++) {
      let sineSum = 0;
      let cosineSum = 0;
      for (let index = 0; index < degree; index++) {
        const coefficientIndex = index + 1;
        if (coefficientIndex >= length) {
          continue;
        }
        const factor =
          coefficientIndex * (this._coefficients[coefficientIndex] as number);
        sineSum += factor * (cosine[degree - 1 - index] as number);
        cosineSum += factor * (sine[degree - 1 - index] as number);
      }
      sine[degree] = sineSum / degree;
      cosine[degree] = cosineSum / degree;
    }
    return {
      hyperbolicSine: new TaylorSeries(sine, this._center),
      hyperbolicCosine: new TaylorSeries(cosine, this._center),
    };
  }

  sinh(): TaylorSeries {
    return this.sinhCoshPair().hyperbolicSine;
  }

  cosh(): TaylorSeries {
    return this.sinhCoshPair().hyperbolicCosine;
  }

  tanh(): TaylorSeries {
    const { hyperbolicSine, hyperbolicCosine } = this.sinhCoshPair();
    return hyperbolicSine.div(hyperbolicCosine);
  }

  private fromDerivativeOf(
    derivativeSeries: TaylorSeries,
    constant: number,
  ): TaylorSeries {
    const result = new Float64Array(this.length || 1);
    result[0] = constant;
    for (let degree = 1; degree < result.length; degree++) {
      result[degree] =
        (derivativeSeries.coefficient(degree - 1) as number) / degree;
    }
    return new TaylorSeries(result, this._center);
  }

  private unitMinusSquare(): TaylorSeries {
    return new TaylorSeries([1], this._center).sub(this.mul(this));
  }

  private unitPlusSquare(): TaylorSeries {
    return new TaylorSeries([1], this._center).add(this.mul(this));
  }

  asin(): TaylorSeries {
    if (this.length === 0) {
      return new TaylorSeries(new Float64Array(0), this._center);
    }
    const constant = this._coefficients[0] as number;
    if (constant < -1 || constant > 1) {
      throw new RangeError("TaylorSeries asin requires a value in [-1, 1]");
    }
    const root = this.unitMinusSquare().sqrt();
    const derivativeSeries = this.derivative().div(root);
    return this.fromDerivativeOf(derivativeSeries, Math.asin(constant));
  }

  acos(): TaylorSeries {
    if (this.length === 0) {
      return new TaylorSeries(new Float64Array(0), this._center);
    }
    const constant = this._coefficients[0] as number;
    if (constant < -1 || constant > 1) {
      throw new RangeError("TaylorSeries acos requires a value in [-1, 1]");
    }
    const root = this.unitMinusSquare().sqrt();
    const derivativeSeries = this.derivative().div(root).neg();
    return this.fromDerivativeOf(derivativeSeries, Math.acos(constant));
  }

  atan(): TaylorSeries {
    if (this.length === 0) {
      return new TaylorSeries(new Float64Array(0), this._center);
    }
    const constant = this._coefficients[0] as number;
    const derivativeSeries = this.derivative().div(this.unitPlusSquare());
    return this.fromDerivativeOf(derivativeSeries, Math.atan(constant));
  }

  asinh(): TaylorSeries {
    if (this.length === 0) {
      return new TaylorSeries(new Float64Array(0), this._center);
    }
    const constant = this._coefficients[0] as number;
    const derivativeSeries = this.derivative().div(this.unitPlusSquare().sqrt());
    return this.fromDerivativeOf(derivativeSeries, Math.asinh(constant));
  }

  acosh(): TaylorSeries {
    if (this.length === 0) {
      return new TaylorSeries(new Float64Array(0), this._center);
    }
    const constant = this._coefficients[0] as number;
    if (constant < 1) {
      throw new RangeError("TaylorSeries acosh requires a value >= 1");
    }
    const denominator = this.mul(this)
      .sub(new TaylorSeries([1], this._center))
      .sqrt();
    const derivativeSeries = this.derivative().div(denominator);
    return this.fromDerivativeOf(derivativeSeries, Math.acosh(constant));
  }

  atanh(): TaylorSeries {
    if (this.length === 0) {
      return new TaylorSeries(new Float64Array(0), this._center);
    }
    const constant = this._coefficients[0] as number;
    if (constant <= -1 || constant >= 1) {
      throw new RangeError("TaylorSeries atanh requires a value in (-1, 1)");
    }
    const derivativeSeries = this.derivative().div(
      new TaylorSeries([1], this._center).sub(this.mul(this)),
    );
    return this.fromDerivativeOf(derivativeSeries, Math.atanh(constant));
  }

  abs(): TaylorSeries {
    if (this.length === 0) {
      return new TaylorSeries(new Float64Array(0), this._center);
    }
    const constant = this._coefficients[0] as number;
    if (constant > 0) {
      return this.clone();
    }
    if (constant < 0) {
      return this.neg();
    }
    if (this.isZero) {
      return new TaylorSeries(new Float64Array(this.length), this._center);
    }
    throw new RangeError("TaylorSeries abs is not differentiable at zero");
  }

  compose(other: TaylorSeries): TaylorSeries {
    if (!(other instanceof TaylorSeries)) {
      throw new TypeError("other must be a TaylorSeries");
    }
    const order = Math.max(other.length, 1);
    const deltaCoefficients = new Float64Array(order);
    deltaCoefficients[0] = other.value - this._center;
    for (let index = 1; index < order; index++) {
      deltaCoefficients[index] = other.coefficient(index);
    }
    const delta = new TaylorSeries(deltaCoefficients, other.center);
    let result = new TaylorSeries(new Float64Array(order), other.center);
    for (let index = this.length - 1; index >= 0; index--) {
      result = result.mul(delta).add(
        new TaylorSeries(
          [this._coefficients[index] as number],
          other.center,
        ),
      );
    }
    return result.truncate(order - 1);
  }

  shift(newCenter: number): TaylorSeries {
    const checkedCenter = assertFiniteNumber(newCenter, "newCenter");
    const delta = checkedCenter - this._center;
    const length = this.length;
    if (length === 0) {
      return new TaylorSeries(new Float64Array(0), checkedCenter);
    }
    const result = new Float64Array(length);
    const powers = new Float64Array(length);
    powers[0] = 1;
    for (let index = 1; index < length; index++) {
      powers[index] = (powers[index - 1] as number) * delta;
    }
    for (let degree = 0; degree < length; degree++) {
      let sum = 0;
      for (let index = degree; index < length; index++) {
        sum +=
          (this._coefficients[index] as number) *
          binomial(index, degree) *
          (powers[index - degree] as number);
      }
      result[degree] = sum;
    }
    return new TaylorSeries(result, checkedCenter);
  }

  truncate(degree: number): TaylorSeries {
    const order = assertNonNegativeInteger(degree, "degree");
    const length = Math.min(this.length, order + 1);
    const result = new Float64Array(length);
    for (let index = 0; index < length; index++) {
      result[index] = this._coefficients[index] as number;
    }
    return new TaylorSeries(result, this._center);
  }

  equals(other: TaylorSeriesOperand, tolerance = 0): boolean {
    const checkedTolerance = assertNonNegativeFinite(tolerance, "tolerance");
    const right = coerceSeries(other);
    if (!centersCompatible(this, right)) {
      const scale = Math.max(1, Math.abs(this.center), Math.abs(right.center));
      if (Math.abs(this.center - right.center) > checkedTolerance * scale) {
        return false;
      }
    }
    const length = Math.max(this.length, right.length);
    for (let index = 0; index < length; index++) {
      const left = this._coefficients[index] ?? 0;
      const value = right._coefficients[index] ?? 0;
      if (
        Math.abs(left - value) >
        checkedTolerance * Math.max(1, Math.abs(left), Math.abs(value))
      ) {
        return false;
      }
    }
    return true;
  }

  validate(): true | string {
    if (!Number.isFinite(this._center)) {
      return "center must be finite";
    }
    for (let index = 0; index < this._coefficients.length; index++) {
      if (!Number.isFinite(this._coefficients[index])) {
        return `coefficient ${index} must be finite`;
      }
    }
    return true;
  }

  serialize(): string {
    return serializeRecord("TaylorSeries", {
      coefficients: serializeNumbers(this._coefficients),
      center: this._center,
    });
  }

  static add(left: TaylorSeriesOperand, right: TaylorSeriesOperand): TaylorSeries {
    return coerceSeries(left, "left").add(coerceSeries(right, "right"));
  }

  static sub(left: TaylorSeriesOperand, right: TaylorSeriesOperand): TaylorSeries {
    return coerceSeries(left, "left").sub(coerceSeries(right, "right"));
  }

  static mul(left: TaylorSeriesOperand, right: TaylorSeriesOperand): TaylorSeries {
    return coerceSeries(left, "left").mul(coerceSeries(right, "right"));
  }

  static div(left: TaylorSeriesOperand, right: TaylorSeriesOperand): TaylorSeries {
    return coerceSeries(left, "left").div(coerceSeries(right, "right"));
  }

  static scale(value: TaylorSeriesOperand, factor: number): TaylorSeries {
    return coerceSeries(value).scale(factor);
  }

  static pow(base: TaylorSeriesOperand, exponent: TaylorSeriesOperand): TaylorSeries {
    return coerceSeries(base, "base").pow(
      exponent instanceof TaylorSeries
        ? exponent
        : assertFiniteNumber(exponent, "exponent"),
    );
  }

  static sqrt(value: TaylorSeriesOperand): TaylorSeries {
    return coerceSeries(value).sqrt();
  }

  static exp(value: TaylorSeriesOperand): TaylorSeries {
    return coerceSeries(value).exp();
  }

  static log(value: TaylorSeriesOperand): TaylorSeries {
    return coerceSeries(value).log();
  }

  static sin(value: TaylorSeriesOperand): TaylorSeries {
    return coerceSeries(value).sin();
  }

  static cos(value: TaylorSeriesOperand): TaylorSeries {
    return coerceSeries(value).cos();
  }

  static tan(value: TaylorSeriesOperand): TaylorSeries {
    return coerceSeries(value).tan();
  }

  static sinh(value: TaylorSeriesOperand): TaylorSeries {
    return coerceSeries(value).sinh();
  }

  static cosh(value: TaylorSeriesOperand): TaylorSeries {
    return coerceSeries(value).cosh();
  }

  static tanh(value: TaylorSeriesOperand): TaylorSeries {
    return coerceSeries(value).tanh();
  }

  static abs(value: TaylorSeriesOperand): TaylorSeries {
    return coerceSeries(value).abs();
  }
}

/** Builds a Taylor jet from coefficients around `center`. */
export function taylorSeries(
  coefficients: TaylorSeriesInput,
  center?: number,
): TaylorSeries {
  return new TaylorSeries(coefficients, center);
}

/** Higher-order derivative report for a callback written against jets. */
export function differentiateTaylor(
  f: (x: TaylorSeries) => TaylorSeriesOperand,
  x: number,
  degree = 5,
): DerivativeReport {
  const series = TaylorSeries.fromFunction(f, x, degree);
  const values = series.derivativeValues();
  const derivative = values.length > 1 ? (values[1] as number) : 0;
  return {
    value: derivative,
    derivative,
    step: 0,
    errorEstimate: Number.EPSILON * Math.max(1, Math.abs(derivative)),
    evaluations: 1,
    status: "converged",
  };
}
