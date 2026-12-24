import { parseSerialized, serializeRecord } from "../core/index.ts";
import { Polynomial } from "./polynomial.ts";
import type { PolynomialInput } from "./polynomial.ts";
import {
  assertFiniteNumber,
  isArrayLike,
  readFiniteArray,
  serializeNumbers,
} from "./support.ts";

function trimCoefficients(values: ArrayLike<number>): Float64Array {
  const data = readFiniteArray(values, "coefficients");
  let degree = data.length - 1;
  while (degree >= 0 && data[degree] === 0) {
    degree--;
  }
  return data.slice(0, degree + 1);
}

function chebyshevNodesInternal(size: number): Float64Array {
  if (typeof size !== "number" || !Number.isInteger(size)) {
    throw new TypeError("size must be an integer");
  }
  if (size < 0) {
    throw new RangeError("size must be non-negative");
  }
  const nodes = new Float64Array(size);
  for (let index = 0; index < size; index++) {
    nodes[index] = Math.cos(((2 * index + 1) * Math.PI) / (2 * size));
  }
  return nodes;
}

/** First-kind Chebyshev nodes `cos((2k + 1) π / (2n))` in decreasing order. */
export function chebyshevNodes(size: number): Float64Array {
  return chebyshevNodesInternal(size);
}

/** Power-basis coefficient tables for `T_0, T_1, ..., T_n`. */
function chebyshevPowerTables(degree: number): Float64Array[] {
  const tables: Float64Array[] = [new Float64Array([1])];
  if (degree === 0) {
    return tables;
  }
  tables.push(new Float64Array([0, 1]));
  for (let index = 2; index <= degree; index++) {
    const previous = tables[index - 1] as Float64Array;
    const beforePrevious = tables[index - 2] as Float64Array;
    const current = new Float64Array(index + 1);
    for (let position = 0; position < previous.length; position++) {
      current[position + 1] =
        (current[position + 1] as number) + 2 * (previous[position] as number);
    }
    for (let position = 0; position < beforePrevious.length; position++) {
      current[position] =
        (current[position] as number) - (beforePrevious[position] as number);
    }
    tables.push(current);
  }
  return tables;
}

/**
 * Chebyshev series `Σ c_k T_k(x)` with coefficients stored in low-degree
 * order. Clenshaw evaluation is stable on and near `[-1, 1]`; conversion to and
 * from the power basis is O(n²) and can be ill-conditioned at high degree.
 */
export class ChebyshevSeries {
  private readonly _coefficients: Float64Array;

  constructor(coefficients?: ArrayLike<number>) {
    this._coefficients =
      coefficients === undefined
        ? new Float64Array(0)
        : trimCoefficients(coefficients);
  }

  static zero(): ChebyshevSeries {
    return new ChebyshevSeries();
  }

  static constant(value: number): ChebyshevSeries {
    return new ChebyshevSeries([assertFiniteNumber(value, "value")]);
  }

  static nodes(size: number): Float64Array {
    return chebyshevNodesInternal(size);
  }

  static fromPowerBasis(polynomial: PolynomialInput): ChebyshevSeries {
    const power =
      polynomial instanceof Polynomial
        ? polynomial
        : new Polynomial(polynomial);
    if (power.isZero) {
      return ChebyshevSeries.zero();
    }
    const coefficients = power.toArray();
    const degree = coefficients.length - 1;
    if (degree === 0) {
      return new ChebyshevSeries([coefficients[0] as number]);
    }
    const tables = chebyshevPowerTables(degree);
    const work = new Float64Array(coefficients);
    const series = new Float64Array(degree + 1);
    for (let index = degree; index >= 1; index--) {
      const basis = tables[index] as Float64Array;
      const leading = basis[index] as number;
      const value = (work[index] as number) / leading;
      series[index] = value;
      if (value === 0) {
        continue;
      }
      for (let position = 0; position <= index; position++) {
        work[position] =
          (work[position] as number) - value * (basis[position] as number);
      }
    }
    series[0] = work[0] as number;
    return new ChebyshevSeries(series);
  }

  static fromPolynomial(polynomial: PolynomialInput): ChebyshevSeries {
    return ChebyshevSeries.fromPowerBasis(polynomial);
  }

  /**
   * Interpolates a function at first-kind Chebyshev nodes. With one argument,
   * the values are sampled at `ChebyshevSeries.nodes(values.length)`; with two
   * arguments, the first array holds distinct real nodes and the second values.
   */
  static interpolate(values: ArrayLike<number>): ChebyshevSeries;
  static interpolate(
    nodes: ArrayLike<number>,
    values: ArrayLike<number>,
  ): ChebyshevSeries;
  static interpolate(
    nodesOrValues: ArrayLike<number>,
    maybeValues?: ArrayLike<number>,
  ): ChebyshevSeries {
    if (maybeValues === undefined) {
      const values = readFiniteArray(nodesOrValues, "values");
      const n = values.length;
      if (n === 0) {
        return ChebyshevSeries.zero();
      }
      const coefficients = new Float64Array(n);
      for (let degree = 0; degree < n; degree++) {
        let sum = 0;
        for (let index = 0; index < n; index++) {
          sum +=
            (values[index] as number) *
            Math.cos(((2 * index + 1) * degree * Math.PI) / (2 * n));
        }
        coefficients[degree] =
          ((degree === 0 ? 1 : 2) * sum) / n;
      }
      return new ChebyshevSeries(coefficients);
    }
    const nodes = readFiniteArray(nodesOrValues, "nodes");
    const values = readFiniteArray(maybeValues, "values");
    if (nodes.length !== values.length) {
      throw new RangeError("nodes and values must have the same length");
    }
    const n = nodes.length;
    if (n === 0) {
      return ChebyshevSeries.zero();
    }
    const divided = new Float64Array(values);
    for (let order = 1; order < n; order++) {
      for (let index = n - 1; index >= order; index--) {
        const denominator =
          (nodes[index] as number) - (nodes[index - order] as number);
        if (denominator === 0) {
          throw new RangeError("interpolation nodes must be distinct");
        }
        divided[index] =
          ((divided[index] as number) - (divided[index - 1] as number)) /
          denominator;
      }
    }
    let result = Polynomial.zero();
    for (let index = n - 1; index >= 0; index--) {
      result = result
        .multiply(new Polynomial([-(nodes[index] as number), 1]))
        .add(new Polynomial([divided[index] as number]));
    }
    return ChebyshevSeries.fromPowerBasis(result);
  }

  static fromValuesAtChebyshevNodes(values: ArrayLike<number>): ChebyshevSeries {
    return ChebyshevSeries.interpolate(values);
  }

  static fromValues(values: ArrayLike<number>): ChebyshevSeries {
    return ChebyshevSeries.interpolate(values);
  }

  static deserialize(json: unknown): ChebyshevSeries {
    const record = parseSerialized(json, "ChebyshevSeries");
    if (!Array.isArray(record.coefficients)) {
      throw new TypeError("coefficients must be an array");
    }
    const raw = readFiniteArray(record.coefficients, "coefficients");
    if (raw.length > 0 && (raw[raw.length - 1] as number) === 0) {
      throw new TypeError("coefficients must not contain trailing zeros");
    }
    return new ChebyshevSeries(raw);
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

  toArray(): Float64Array {
    return this._coefficients.slice();
  }

  evaluate(x: number): number {
    const checked = assertFiniteNumber(x, "x");
    const n = this._coefficients.length;
    if (n === 0) {
      return 0;
    }
    let b1 = 0;
    let b2 = 0;
    for (let index = n - 1; index >= 1; index--) {
      const b0 =
        2 * checked * b1 -
        b2 +
        (this._coefficients[index] as number);
      b2 = b1;
      b1 = b0;
    }
    return checked * b1 - b2 + (this._coefficients[0] as number);
  }

  derivative(): ChebyshevSeries {
    const n = this._coefficients.length - 1;
    if (n <= 0) {
      return ChebyshevSeries.zero();
    }
    const beta = new Float64Array(n + 2);
    for (let index = n; index >= 1; index--) {
      beta[index - 1] =
        (beta[index + 1] as number) +
        2 * index * (this._coefficients[index] as number);
    }
    const result = new Float64Array(n);
    result[0] = (beta[0] as number) / 2;
    for (let index = 1; index < n; index++) {
      result[index] = beta[index] as number;
    }
    return new ChebyshevSeries(result);
  }

  integral(constant = 0): ChebyshevSeries {
    const checked = assertFiniteNumber(constant, "constant");
    const n = this._coefficients.length - 1;
    if (n < 0) {
      return new ChebyshevSeries([checked]);
    }
    const result = new Float64Array(n + 2);
    const coefficient = (index: number): number =>
      index >= 0 && index <= n
        ? (this._coefficients[index] as number)
        : 0;
    result[1] = coefficient(0) - coefficient(2) / 2;
    for (let index = 1; index <= n; index++) {
      result[index + 1] =
        (coefficient(index) - coefficient(index + 2)) / (2 * (index + 1));
    }
    // `constant` is the antiderivative's value at x = 0; T_{2m}(0) = (-1)^m.
    let valueAtZero = 0;
    for (let index = 2; index <= n + 1; index += 2) {
      valueAtZero +=
        (result[index] as number) * (index / 2 % 2 === 0 ? 1 : -1);
    }
    result[0] = checked - valueAtZero;
    return new ChebyshevSeries(result);
  }

  /** Converts to the power basis `Σ a_k x^k` (O(n²), potentially lossy). */
  toPowerBasis(): Polynomial {
    const degree = this.degree;
    if (degree < 0) {
      return Polynomial.zero();
    }
    const tables = chebyshevPowerTables(degree);
    const result = new Float64Array(degree + 1);
    for (let index = 0; index <= degree; index++) {
      const value = this._coefficients[index] as number;
      if (value === 0) {
        continue;
      }
      const basis = tables[index] as Float64Array;
      for (let position = 0; position < basis.length; position++) {
        result[position] =
          (result[position] as number) + value * (basis[position] as number);
      }
    }
    return new Polynomial(result);
  }

  equals(other: ChebyshevSeries | ArrayLike<number>, tolerance = 0): boolean {
    if (typeof tolerance !== "number" || !Number.isFinite(tolerance) || tolerance < 0) {
      throw new RangeError("tolerance must be a non-negative finite number");
    }
    let right: ArrayLike<number>;
    if (other instanceof ChebyshevSeries) {
      right = other._coefficients;
    } else if (isArrayLike(other)) {
      try {
        right = trimCoefficients(other);
      } catch {
        return false;
      }
    } else {
      return false;
    }
    const length = Math.max(this._coefficients.length, right.length);
    for (let index = 0; index < length; index++) {
      const left =
        index < this._coefficients.length
          ? (this._coefficients[index] as number)
          : 0;
      const value = index < right.length ? (right[index] as number) : 0;
      if (
        Math.abs(left - value) >
        tolerance * Math.max(1, Math.abs(left), Math.abs(value))
      ) {
        return false;
      }
    }
    return true;
  }

  validate(): true | string {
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
    return serializeRecord("ChebyshevSeries", {
      coefficients: serializeNumbers(this._coefficients),
    });
  }
}
