import { parseSerialized, serializeRecord } from "../core/index.ts";
import { Polynomial } from "./polynomial.ts";
import type { PolynomialInput } from "./polynomial.ts";
import {
  readFiniteArray,
  serializeNumbers,
} from "./support.ts";

export interface SturmOptions {
  /** Absolute coefficient cleanup threshold; defaults to scaled epsilon. */
  tolerance?: number;
  /** Absolute threshold below which an evaluated term is treated as zero. */
  evaluationTolerance?: number;
}

export interface SturmIsolationOptions {
  /** Maximum width of each isolating interval; defaults to `1e-10 · max(1, bound)`. */
  precision?: number;
  /** Alias for `precision`. */
  tolerance?: number;
  /** Maximum bisection steps while refining one isolating interval; default 200. */
  maxIterations?: number;
}

export interface SturmInterval {
  readonly low: number;
  readonly high: number;
}

function midpoint(low: number, high: number): number {
  const direct = low + (high - low) / 2;
  if (Number.isFinite(direct)) {
    return direct;
  }
  return low / 2 + high / 2;
}

function leadingScaled(polynomial: Polynomial): Polynomial {
  if (polynomial.isZero) {
    return polynomial;
  }
  const scale = Math.abs(polynomial.leadingCoefficient);
  return scale === 1 ? polynomial : polynomial.scale(1 / scale);
}

function cauchyBound(polynomial: Polynomial): number {
  if (polynomial.degree <= 0) {
    return 1;
  }
  const leading = Math.abs(polynomial.leadingCoefficient);
  if (leading === 0) {
    return 1;
  }
  let maximum = 0;
  for (let degree = 0; degree < polynomial.degree; degree++) {
    const ratio = Math.abs(polynomial.coefficient(degree)) / leading;
    if (ratio > maximum) {
      maximum = ratio;
    }
  }
  const bound = 1 + maximum;
  if (!Number.isFinite(bound)) {
    return Number.MAX_VALUE / 4;
  }
  if (bound < 1) {
    return 1;
  }
  return bound;
}

/**
 * Sturm chain for a real polynomial. Repeated roots are removed through the
 * square-free part, so counts and isolating intervals enumerate distinct real
 * roots. `countRoots(a, b)` follows the standard Sturm convention and counts
 * roots in `(a, b]`.
 */
export class SturmSequence {
  private readonly _polynomial: Polynomial;
  private readonly _terms: Polynomial[];
  private readonly _tolerance: number;
  private readonly _evaluationTolerance: number | undefined;
  private readonly _zeroFactor: number;

  constructor(polynomial: PolynomialInput, options: SturmOptions = {}) {
    const input =
      polynomial instanceof Polynomial
        ? polynomial
        : new Polynomial(polynomial);
    if (input.isZero) {
      throw new RangeError("zero polynomial has no Sturm sequence");
    }
    const tolerance = options.tolerance;
    if (
      tolerance !== undefined &&
      (typeof tolerance !== "number" ||
        !Number.isFinite(tolerance) ||
        tolerance < 0)
    ) {
      throw new RangeError("tolerance must be a non-negative finite number");
    }
    const evaluationTolerance = options.evaluationTolerance;
    if (
      evaluationTolerance !== undefined &&
      (typeof evaluationTolerance !== "number" ||
        !Number.isFinite(evaluationTolerance) ||
        evaluationTolerance < 0)
    ) {
      throw new RangeError(
        "evaluationTolerance must be a non-negative finite number",
      );
    }
    this._polynomial =
      input.degree <= 0
        ? Polynomial.one()
        : input.squareFreePart(
            tolerance === undefined ? {} : { tolerance },
          );
    this._evaluationTolerance = evaluationTolerance;
    this._zeroFactor = 64 * Number.EPSILON * Math.max(1, input.degree + 1);
    let scale = 0;
    for (const coefficient of this._polynomial.coefficients) {
      scale = Math.max(scale, Math.abs(coefficient));
    }
    this._tolerance =
      tolerance === undefined
        ? Math.max(1, this._polynomial.degree + 1) *
          scale *
          128 *
          Number.EPSILON
        : tolerance;
    this._terms = this.buildTerms();
  }

  static from(
    polynomial: PolynomialInput,
    options: SturmOptions = {},
  ): SturmSequence {
    return new SturmSequence(polynomial, options);
  }

  static deserialize(json: unknown): SturmSequence {
    const record = parseSerialized(json, "SturmSequence");
    if (!Array.isArray(record.polynomial)) {
      throw new TypeError("polynomial must be an array");
    }
    const coefficients = readFiniteArray(record.polynomial, "polynomial");
    if (
      coefficients.length > 0 &&
      (coefficients[coefficients.length - 1] as number) === 0
    ) {
      throw new TypeError("polynomial must not contain trailing zeros");
    }
    const tolerance =
      record.tolerance === undefined
        ? undefined
        : (() => {
            if (
              typeof record.tolerance !== "number" ||
              !Number.isFinite(record.tolerance) ||
              record.tolerance < 0
            ) {
              throw new TypeError("tolerance must be a non-negative finite number");
            }
            return record.tolerance;
          })();
    const evaluationTolerance =
      record.evaluationTolerance === undefined
        ? undefined
        : (() => {
            if (
              typeof record.evaluationTolerance !== "number" ||
              !Number.isFinite(record.evaluationTolerance) ||
              record.evaluationTolerance < 0
            ) {
              throw new TypeError(
                "evaluationTolerance must be a non-negative finite number",
              );
            }
            return record.evaluationTolerance;
          })();
    return new SturmSequence(coefficients, {
      tolerance,
      evaluationTolerance,
    });
  }

  /** Effective monic square-free polynomial used by the chain. */
  get polynomial(): Polynomial {
    return this._polynomial;
  }

  get degree(): number {
    return this._polynomial.degree;
  }

  get length(): number {
    return this._terms.length;
  }

  get tolerance(): number {
    return this._tolerance;
  }

  sequence(): Polynomial[] {
    return this._terms.slice();
  }

  terms(): Polynomial[] {
    return this.sequence();
  }

  private clean(polynomial: Polynomial): Polynomial {
    if (this._tolerance <= 0) {
      return polynomial;
    }
    const coefficients = polynomial.toArray();
    for (let index = 0; index < coefficients.length; index++) {
      if (Math.abs(coefficients[index] as number) <= this._tolerance) {
        coefficients[index] = 0;
      }
    }
    return new Polynomial(coefficients);
  }

  private buildTerms(): Polynomial[] {
    if (this._polynomial.degree <= 0) {
      return [Polynomial.one()];
    }
    const first = leadingScaled(this._polynomial);
    const second = leadingScaled(first.derivative());
    const terms: Polynomial[] = [first, second];
    let guard = first.degree + 2;
    while (guard-- > 0) {
      const previous = terms[terms.length - 2] as Polynomial;
      const current = terms[terms.length - 1] as Polynomial;
      if (current.degree <= 0) {
        break;
      }
      const remainder = this.clean(previous.remainder(current));
      if (remainder.isZero) {
        break;
      }
      const next = leadingScaled(remainder.neg());
      terms.push(next);
      if (next.degree === 0) {
        break;
      }
    }
    return terms;
  }

  private signAt(term: Polynomial, x: number): number {
    let value = 0;
    let magnitudeBound = 1;
    const absoluteX = Math.abs(x);
    for (let index = term.degree; index >= 0; index--) {
      const coefficient = term.coefficient(index);
      value = value * x + coefficient;
      magnitudeBound = magnitudeBound * absoluteX + Math.abs(coefficient);
    }
    const threshold =
      this._evaluationTolerance !== undefined
        ? this._evaluationTolerance
        : this._zeroFactor * Math.max(1, magnitudeBound);
    if (Math.abs(value) <= threshold) {
      return 0;
    }
    return value > 0 ? 1 : -1;
  }

  /** Number of sign changes in the Sturm chain at `x`. */
  signVariations(x: number): number {
    if (typeof x !== "number" || !Number.isFinite(x)) {
      throw new TypeError("x must be a finite number");
    }
    let variations = 0;
    let previous = 0;
    for (const term of this._terms) {
      const sign = this.signAt(term, x);
      if (sign === 0) {
        continue;
      }
      if (previous !== 0 && sign !== previous) {
        variations++;
      }
      previous = sign;
    }
    return variations;
  }

  variationsAt(x: number): number {
    return this.signVariations(x);
  }

  signChanges(x: number): number {
    return this.signVariations(x);
  }

  /** Distinct real roots in `(low, high]`. */
  countRoots(low: number, high: number): number {
    if (typeof low !== "number" || !Number.isFinite(low)) {
      throw new TypeError("low must be a finite number");
    }
    if (typeof high !== "number" || !Number.isFinite(high)) {
      throw new TypeError("high must be a finite number");
    }
    if (low > high) {
      throw new RangeError("low must not exceed high");
    }
    if (low === high) {
      return 0;
    }
    return this.signVariations(low) - this.signVariations(high);
  }

  countRootsInInterval(low: number, high: number): number {
    return this.countRoots(low, high);
  }

  /** All real roots of the square-free polynomial lie in `(-bound, bound)`. */
  rootBound(): number {
    return cauchyBound(this._polynomial);
  }

  /**
   * Isolates every distinct real root into a disjoint interval containing one
   * root, refined to the requested maximum width.
   */
  isolate(options: SturmIsolationOptions = {}): SturmInterval[] {
    if (this._polynomial.degree <= 0) {
      return [];
    }
    const statedPrecision = options.precision ?? options.tolerance;
    if (
      statedPrecision !== undefined &&
      (typeof statedPrecision !== "number" ||
        !Number.isFinite(statedPrecision) ||
        statedPrecision <= 0)
    ) {
      throw new RangeError("precision must be a positive finite number");
    }
    const maxIterations = options.maxIterations ?? 200;
    if (
      typeof maxIterations !== "number" ||
      !Number.isInteger(maxIterations) ||
      maxIterations <= 0
    ) {
      throw new TypeError("maxIterations must be a positive integer");
    }
    const bound = this.rootBound();
    const target =
      statedPrecision === undefined
        ? 1e-10 * Math.max(1, bound)
        : statedPrecision;
    const intervals: SturmInterval[] = [];
    let total = this.countRoots(-bound, bound);
    if (total <= 0) {
      return intervals;
    }
    const stack: Array<{ low: number; high: number; count: number }> = [
      { low: -bound, high: bound, count: total },
    ];
    let guard = 100000;
    while (stack.length > 0 && guard-- > 0) {
      const current = stack.pop() as {
        low: number;
        high: number;
        count: number;
      };
      if (current.count <= 0) {
        continue;
      }
      if (current.count === 1) {
        let { low, high } = current;
        let iterations = 0;
        while (high - low > target && iterations < maxIterations) {
          const middle = midpoint(low, high);
          if (middle <= low || middle >= high) {
            break;
          }
          const leftCount =
            this.signVariations(low) - this.signVariations(middle);
          if (leftCount >= 1) {
            high = middle;
          } else {
            low = middle;
          }
          iterations++;
        }
        intervals.push({ low, high });
        continue;
      }
      const middle = midpoint(current.low, current.high);
      if (middle <= current.low || middle >= current.high) {
        intervals.push({ low: current.low, high: current.high });
        continue;
      }
      const leftCount =
        this.signVariations(current.low) - this.signVariations(middle);
      const rightCount = current.count - leftCount;
      if (rightCount > 0) {
        stack.push({ low: middle, high: current.high, count: rightCount });
      }
      if (leftCount > 0) {
        stack.push({ low: current.low, high: middle, count: leftCount });
      }
    }
    return intervals;
  }

  isolatingIntervals(options: SturmIsolationOptions = {}): SturmInterval[] {
    return this.isolate(options);
  }

  isolateRoots(options: SturmIsolationOptions = {}): SturmInterval[] {
    return this.isolate(options);
  }

  /**
   * Distinct real roots in ascending order. Each isolating interval is
   * bisected with polynomial sign tests to full floating-point precision.
   */
  realRoots(options: SturmIsolationOptions = {}): Float64Array {
    const intervals = this.isolate(options);
    const roots = new Float64Array(intervals.length);
    const polynomial = this._polynomial;
    const maxIterations = options.maxIterations ?? 200;
    for (let index = 0; index < intervals.length; index++) {
      const interval = intervals[index] as SturmInterval;
      let low = interval.low;
      let high = interval.high;
      let fLow = polynomial.evaluate(low);
      let fHigh = polynomial.evaluate(high);
      if (Math.abs(fLow) <= this._zeroFactor * Math.max(1, Math.abs(fLow))) {
        roots[index] = low;
        continue;
      }
      if (Math.abs(fHigh) <= this._zeroFactor * Math.max(1, Math.abs(fHigh))) {
        roots[index] = high;
        continue;
      }
      if (fLow * fHigh > 0) {
        roots[index] = midpoint(low, high);
        continue;
      }
      for (let iteration = 0; iteration < maxIterations; iteration++) {
        const middle = midpoint(low, high);
        if (middle <= low || middle >= high) {
          break;
        }
        const fMiddle = polynomial.evaluate(middle);
        if (fMiddle === 0) {
          low = middle;
          high = middle;
          break;
        }
        if ((fLow < 0 && fMiddle < 0) || (fLow > 0 && fMiddle > 0)) {
          low = middle;
          fLow = fMiddle;
        } else {
          high = middle;
          fHigh = fMiddle;
        }
        if (
          Math.abs(high - low) <=
          4 * Number.EPSILON * Math.max(1, Math.abs(low), Math.abs(high))
        ) {
          break;
        }
      }
      roots[index] = midpoint(low, high);
    }
    return roots;
  }

  roots(options: SturmIsolationOptions = {}): Float64Array {
    return this.realRoots(options);
  }

  validate(): true | string {
    if (this._terms.length === 0) {
      return "Sturm sequence must contain at least one term";
    }
    for (let index = 0; index < this._terms.length; index++) {
      const term = this._terms[index] as Polynomial;
      const valid = term.validate();
      if (valid !== true) {
        return `term ${index}: ${valid}`;
      }
      if (term.isZero) {
        return `term ${index} must not be zero`;
      }
    }
    for (let index = 1; index < this._terms.length; index++) {
      if (
        (this._terms[index] as Polynomial).degree >=
        (this._terms[index - 1] as Polynomial).degree
      ) {
        return "term degrees must strictly decrease";
      }
    }
    const tolerance = 1e-6;
    for (let index = 2; index < this._terms.length; index++) {
      const previous = this._terms[index - 2] as Polynomial;
      const divisor = this._terms[index - 1] as Polynomial;
      const current = this._terms[index] as Polynomial;
      const remainder = previous.remainder(divisor);
      if (remainder.isZero) {
        return `term ${index} should not be zero`;
      }
      const ratio =
        remainder.leadingCoefficient / current.leadingCoefficient;
      if (ratio >= 0) {
        return `term ${index} does not have the opposite remainder sign`;
      }
      if (!remainder.equals(current.scale(ratio), tolerance)) {
        return `term ${index} is not the negative remainder of the previous pair`;
      }
    }
    if (this._terms.length === 1 && this._polynomial.degree > 0) {
      return "nonzero-degree polynomial needs at least two terms";
    }
    return true;
  }

  serialize(): string {
    const payload: Record<string, unknown> = {
      polynomial: serializeNumbers(this._polynomial.toArray()),
    };
    if (this._evaluationTolerance !== undefined) {
      payload.evaluationTolerance = this._evaluationTolerance;
    }
    return serializeRecord("SturmSequence", payload);
  }
}
