/**
 * Polynomial helpers for kinetic certificates. Coefficients are stored low
 * degree first, matching {@link Trajectory}.
 *
 * Certificates are decided exactly. A {@link CertificatePolynomial} carries a
 * floating-point approximation of its coefficients, a per-coefficient error
 * bound, and a lazily built exact form (integer coefficients times a power of
 * two, using `BigInt`). Every sign test first evaluates in floating point and
 * compares the result with a rigorous error bound; only when the value is too
 * close to zero to decide does it fall back to exact evaluation. Event times are
 * therefore the first double at which a certificate's exact right-limit sign
 * changes, so a structure queried at any time agrees with a from-scratch
 * computation that uses the same exact signs, and re-checking a certificate at
 * its own failure time always sees it failed.
 */

/** Removes trailing zero coefficients. The zero polynomial trims to `[]`. */
export function trimPolynomial(coefficients: readonly number[]): number[] {
  let degree = coefficients.length - 1;
  while (degree >= 0 && coefficients[degree] === 0) {
    degree--;
  }
  return coefficients.slice(0, degree + 1);
}

/** Degree of the trimmed polynomial; `-1` for the zero polynomial. */
export function polynomialDegree(coefficients: readonly number[]): number {
  return trimPolynomial(coefficients).length - 1;
}

/** Horner evaluation at `t` in floating point. */
export function evaluatePolynomial(
  coefficients: readonly number[],
  t: number,
): number {
  let value = 0;
  for (let index = coefficients.length - 1; index >= 0; index--) {
    value = value * t + (coefficients[index] as number);
  }
  return value;
}

/** Coefficient-wise derivative. */
export function derivativePolynomial(
  coefficients: readonly number[],
): number[] {
  const result = new Array<number>(Math.max(0, coefficients.length - 1));
  for (let index = 1; index < coefficients.length; index++) {
    result[index - 1] = (coefficients[index] as number) * index;
  }
  return result;
}

/** Coefficient-wise difference `left - right`. */
export function subtractPolynomials(
  left: readonly number[],
  right: readonly number[],
): number[] {
  const length = Math.max(left.length, right.length);
  const result = new Array<number>(length).fill(0);
  for (let index = 0; index < length; index++) {
    result[index] = (left[index] ?? 0) - (right[index] ?? 0);
  }
  return result;
}

/** Convolution product of two polynomials. */
export function multiplyPolynomials(
  left: readonly number[],
  right: readonly number[],
): number[] {
  if (left.length === 0 || right.length === 0) {
    return [];
  }
  const result = new Array<number>(left.length + right.length - 1).fill(0);
  for (let i = 0; i < left.length; i++) {
    for (let j = 0; j < right.length; j++) {
      result[i + j] += (left[i] as number) * (right[j] as number);
    }
  }
  return result;
}

function signOf(value: number): number {
  return value > 0 ? 1 : value < 0 ? -1 : 0;
}

// ---------------------------------------------------------------------------
// Floating-point root approximation (used only as a search hint).

/**
 * Approximate real roots in ascending order. Degree 1 and 2 use closed forms
 * (the quadratic in its cancellation-free form); higher degrees are isolated
 * between the roots of the derivative and bisected to full precision. The
 * result is a hint: kinetic structures locate the exact event time with exact
 * sign tests around these values.
 */
export function realRoots(coefficients: readonly number[]): number[] {
  const trimmed = trimPolynomial(coefficients);
  const degree = trimmed.length - 1;
  if (degree < 1) {
    return [];
  }
  if (degree === 1) {
    const root = -(trimmed[0] as number) / (trimmed[1] as number);
    return Number.isFinite(root) ? [root] : [];
  }
  if (degree === 2) {
    const a = trimmed[2] as number;
    const b = trimmed[1] as number;
    const c = trimmed[0] as number;
    const discriminant = b * b - 4 * a * c;
    if (!Number.isFinite(discriminant)) {
      return realRootsBySearch(trimmed);
    }
    if (discriminant < 0) {
      return [];
    }
    // q = -(b + sign(b)·√Δ)/2 avoids subtracting nearly equal values.
    const q = -0.5 * (b + (b >= 0 ? 1 : -1) * Math.sqrt(discriminant));
    const roots: number[] = [];
    if (q !== 0) {
      roots.push(q / a, c / q);
    } else {
      roots.push(-b / (2 * a));
    }
    return roots.filter((root) => Number.isFinite(root)).sort((x, y) => x - y);
  }
  return realRootsBySearch(trimmed);
}

function realRootsBySearch(trimmed: readonly number[]): number[] {
  const degree = trimmed.length - 1;
  const leading = trimmed[degree] as number;
  let maximum = 0;
  for (let index = 0; index < degree; index++) {
    maximum = Math.max(maximum, Math.abs((trimmed[index] as number) / leading));
  }
  const bound = Math.min(Number.MAX_VALUE, 1 + maximum);
  const critical = realRoots(derivativePolynomial(trimmed))
    .filter((root) => root > -bound && root < bound);
  const points = [-bound, ...critical, bound];
  const roots: number[] = [];
  for (let index = 0; index + 1 < points.length; index++) {
    const low = points[index] as number;
    const high = points[index + 1] as number;
    const lowValue = evaluatePolynomial(trimmed, low);
    const highValue = evaluatePolynomial(trimmed, high);
    if (lowValue === 0) {
      roots.push(low);
    } else if (signOf(lowValue) * signOf(highValue) < 0) {
      roots.push(bisectFloat(trimmed, low, high));
    }
  }
  if (evaluatePolynomial(trimmed, bound) === 0) {
    roots.push(bound);
  }
  return roots.sort((x, y) => x - y);
}

function bisectFloat(
  coefficients: readonly number[],
  low: number,
  high: number,
): number {
  let left = low;
  let right = high;
  const leftSign = signOf(evaluatePolynomial(coefficients, left));
  // Halving the midpoint reaches adjacent doubles in at most ~2100 steps even
  // when the bracket spans the whole exponent range.
  for (let iteration = 0; iteration < 2200; iteration++) {
    const middle = left / 2 + right / 2;
    if (middle <= left || middle >= right) {
      break;
    }
    const middleSign = signOf(evaluatePolynomial(coefficients, middle));
    if (middleSign === 0) {
      return middle;
    }
    if (middleSign === leftSign) {
      left = middle;
    } else {
      right = middle;
    }
  }
  return left / 2 + right / 2;
}

// ---------------------------------------------------------------------------
// Exact arithmetic on dyadic rationals.

const UNIT = 2 ** -53;
const FLOAT_VIEW = new Float64Array(1);
const BITS_VIEW = new BigUint64Array(FLOAT_VIEW.buffer);

/** `x = mantissa · 2^exponent` exactly, for a finite double. */
function decompose(x: number): [bigint, number] {
  if (x === 0) {
    return [0n, 0];
  }
  FLOAT_VIEW[0] = x;
  const bits = BITS_VIEW[0] as bigint;
  const biased = Number((bits >> 52n) & 0x7ffn);
  let mantissa = bits & 0xf_ffff_ffff_ffffn;
  let exponent: number;
  if (biased === 0) {
    exponent = -1074;
  } else {
    mantissa |= 0x10_0000_0000_0000n;
    exponent = biased - 1075;
  }
  return [x < 0 ? -mantissa : mantissa, exponent];
}

/** Exact polynomial `Σ coefficients[i] · 2^exponent · tⁱ`. */
interface ExactPolynomial {
  readonly coefficients: readonly bigint[];
  readonly exponent: number;
}

function exactFromNumbers(values: readonly number[]): ExactPolynomial {
  const parts = values.map(decompose);
  let exponent = Number.POSITIVE_INFINITY;
  for (const [mantissa, power] of parts) {
    if (mantissa !== 0n && power < exponent) {
      exponent = power;
    }
  }
  if (!Number.isFinite(exponent)) {
    return { coefficients: values.map(() => 0n), exponent: 0 };
  }
  return {
    coefficients: parts.map(([mantissa, power]) =>
      mantissa === 0n ? 0n : mantissa << BigInt(power - exponent)),
    exponent,
  };
}

function exactSubtract(
  left: ExactPolynomial,
  right: ExactPolynomial,
): ExactPolynomial {
  const exponent = Math.min(left.exponent, right.exponent);
  const leftShift = BigInt(left.exponent - exponent);
  const rightShift = BigInt(right.exponent - exponent);
  const length = Math.max(left.coefficients.length, right.coefficients.length);
  const coefficients = new Array<bigint>(length);
  for (let index = 0; index < length; index++) {
    coefficients[index] =
      ((left.coefficients[index] ?? 0n) << leftShift) -
      ((right.coefficients[index] ?? 0n) << rightShift);
  }
  return { coefficients, exponent };
}

function exactMultiply(
  left: ExactPolynomial,
  right: ExactPolynomial,
): ExactPolynomial {
  const a = left.coefficients;
  const b = right.coefficients;
  if (a.length === 0 || b.length === 0) {
    return { coefficients: [], exponent: 0 };
  }
  const coefficients = new Array<bigint>(a.length + b.length - 1).fill(0n);
  for (let i = 0; i < a.length; i++) {
    for (let j = 0; j < b.length; j++) {
      coefficients[i + j] =
        (coefficients[i + j] as bigint) + (a[i] as bigint) * (b[j] as bigint);
    }
  }
  return { coefficients, exponent: left.exponent + right.exponent };
}

/** `i! / (i - k)!` as a double and as a bigint. */
function falling(i: number, k: number): number {
  let result = 1;
  for (let step = 0; step < k; step++) {
    result *= i - step;
  }
  return result;
}

/**
 * Exact sign of the `order`-th derivative at the double `t`. The common factor
 * `2^exponent` and the positive falling factorials do not affect the sign.
 */
function exactDerivativeSign(
  polynomial: ExactPolynomial,
  order: number,
  t: number,
): number {
  const coefficients = polynomial.coefficients;
  const top = coefficients.length - 1 - order;
  if (top < 0) {
    return 0;
  }
  const [mantissa, exponent] = decompose(t);
  let sum = 0n;
  if (mantissa === 0n) {
    sum = coefficients[order] as bigint;
  } else if (exponent >= 0) {
    const step = mantissa << BigInt(exponent);
    for (let j = top; j >= 0; j--) {
      sum = sum * step +
        (coefficients[j + order] as bigint) * BigInt(falling(j + order, order));
    }
  } else {
    // Multiply through by 2^(-exponent·top): Σ c_j·mᶨ·2^(-exponent·(top-j)).
    const shift = BigInt(-exponent);
    for (let j = top; j >= 0; j--) {
      sum = sum * mantissa +
        ((coefficients[j + order] as bigint) *
          BigInt(falling(j + order, order)) << (shift * BigInt(top - j)));
    }
  }
  return sum > 0n ? 1 : sum < 0n ? -1 : 0;
}

/**
 * A certificate polynomial built exactly from trajectory coefficients.
 * `values[i]` approximates the exact coefficient within `error · bounds[i]`.
 */
export class CertificatePolynomial {
  readonly values: readonly number[];
  readonly bounds: readonly number[];
  readonly error: number;
  private _exact: ExactPolynomial | undefined;
  private readonly _build: (() => ExactPolynomial) | undefined;

  private constructor(
    values: readonly number[],
    bounds: readonly number[],
    error: number,
    exact: ExactPolynomial | undefined,
    build: (() => ExactPolynomial) | undefined,
  ) {
    this.values = values;
    this.bounds = bounds;
    this.error = error;
    this._exact = exact;
    this._build = build;
  }

  /** Wraps finite trajectory coefficients; they are exact. */
  static of(coefficients: readonly number[]): CertificatePolynomial {
    const values = [...coefficients];
    return new CertificatePolynomial(
      values,
      values.map(Math.abs),
      0,
      undefined,
      () => exactFromNumbers(values),
    );
  }

  /** Exact difference `this - other`. */
  minus(other: CertificatePolynomial): CertificatePolynomial {
    const length = Math.max(this.values.length, other.values.length);
    const values = new Array<number>(length);
    const bounds = new Array<number>(length);
    for (let index = 0; index < length; index++) {
      values[index] = (this.values[index] ?? 0) - (other.values[index] ?? 0);
      bounds[index] = (this.bounds[index] ?? 0) + (other.bounds[index] ?? 0);
    }
    const error = (Math.max(this.error, other.error) + UNIT) * (1 + 4 * UNIT);
    return new CertificatePolynomial(values, bounds, error, undefined, () =>
      exactSubtract(this.exact(), other.exact()));
  }

  /** Exact product `this · other`. */
  times(other: CertificatePolynomial): CertificatePolynomial {
    const values = multiplyPolynomials(this.values, other.values);
    const bounds = multiplyPolynomials(this.bounds, other.bounds);
    const terms = Math.min(this.values.length, other.values.length);
    const error =
      (this.error + other.error + this.error * other.error + (terms + 2) * UNIT) *
      (1 + 4 * (terms + 2) * UNIT);
    return new CertificatePolynomial(values, bounds, error, undefined, () =>
      exactMultiply(this.exact(), other.exact()));
  }

  /** Exact form, built on first use. */
  exact(): ExactPolynomial {
    if (this._exact === undefined) {
      this._exact = (this._build as () => ExactPolynomial)();
    }
    return this._exact;
  }

  /** Number of stored coefficients (degree + 1, possibly with zero leaders). */
  get length(): number {
    return this.values.length;
  }

  /** Exact sign of the `order`-th derivative at `t`, filtered in floating point. */
  derivativeSign(order: number, t: number): number {
    const top = this.values.length - 1 - order;
    if (top < 0) {
      return 0;
    }
    let value = 0;
    let magnitude = 0;
    const absolute = Math.abs(t);
    for (let j = top; j >= 0; j--) {
      const factor = falling(j + order, order);
      value = value * t + (this.values[j + order] as number) * factor;
      magnitude = magnitude * absolute + (this.bounds[j + order] as number) * factor;
    }
    const bound =
      (this.error + (2 * top + 4) * UNIT) * (1 + this.error) * magnitude *
      (1 + (2 * top + 8) * UNIT);
    if (
      Number.isFinite(value) &&
      Number.isFinite(bound) &&
      magnitude > 1e-290 &&
      Math.abs(value) > bound
    ) {
      return signOf(value);
    }
    if (magnitude === 0 && this.error === 0) {
      return 0;
    }
    return exactDerivativeSign(this.exact(), order, t);
  }

  /** Exact sign of the value at `t`. */
  signAt(t: number): number {
    return this.derivativeSign(0, t);
  }

  /**
   * Exact sign in the open interval immediately to the right of `t`: the sign
   * of the lowest-order non-zero derivative. `0` only for the zero polynomial.
   */
  rightSign(t: number): number {
    for (let order = 0; order < this.values.length; order++) {
      const sign = this.derivativeSign(order, t);
      if (sign !== 0) {
        return sign;
      }
    }
    return 0;
  }

  /** Exact derivative. */
  derivative(): CertificatePolynomial {
    const length = Math.max(0, this.values.length - 1);
    const values = new Array<number>(length);
    const bounds = new Array<number>(length);
    for (let index = 0; index < length; index++) {
      values[index] = (this.values[index + 1] as number) * (index + 1);
      bounds[index] = (this.bounds[index + 1] as number) * (index + 1);
    }
    const error = (this.error + UNIT) * (1 + 4 * UNIT);
    return new CertificatePolynomial(values, bounds, error, undefined, () => {
      const exact = this.exact();
      return {
        coefficients: exact.coefficients
          .slice(1)
          .map((coefficient, index) => coefficient * BigInt(index + 1)),
        exponent: exact.exponent,
      };
    });
  }
}

// ---------------------------------------------------------------------------
// Event times on the grid of non-negative doubles.

function bitsOf(x: number): bigint {
  FLOAT_VIEW[0] = x;
  return BITS_VIEW[0] as bigint;
}

function fromBits(bits: bigint): number {
  BITS_VIEW[0] = bits;
  return FLOAT_VIEW[0] as number;
}

function previousDouble(x: number): number {
  return x <= 0 ? 0 : fromBits(bitsOf(x) - 1n);
}

/**
 * Smallest double `t` in `(low, high]` with `rightSign(t) === target`, given
 * that the right sign is monotone on the range, differs from `target` at `low`
 * and equals it at `high`. `guess` seeds a galloping search before bisection
 * over the bit patterns of the non-negative doubles.
 */
function locate(
  polynomial: CertificatePolynomial,
  low: number,
  high: number,
  target: number,
  guess: number | undefined,
): number {
  let lo = bitsOf(low);
  let hi = bitsOf(high);
  const hits = (bits: bigint): boolean =>
    polynomial.rightSign(fromBits(bits)) === target;
  if (guess !== undefined && guess > low && guess < high) {
    const center = bitsOf(guess);
    if (hits(center)) {
      hi = center;
      for (let step = 1n; hi - step > lo; step *= 2n) {
        if (hits(hi - step)) {
          hi -= step;
        } else {
          lo = hi - step;
          break;
        }
      }
    } else {
      lo = center;
      for (let step = 1n; lo + step < hi; step *= 2n) {
        if (hits(lo + step)) {
          hi = lo + step;
          break;
        }
        lo += step;
      }
    }
  }
  while (hi - lo > 1n) {
    const middle = (lo + hi) >> 1n;
    if (hits(middle)) {
      hi = middle;
    } else {
      lo = middle;
    }
  }
  return fromBits(hi);
}

/**
 * Doubles `c` in `(low, Number.MAX_VALUE]` at which the exact right sign
 * changes, i.e. `rightSign(c) !== rightSign(previousDouble(c))`, in ascending
 * order. The polynomial is monotone between consecutive sign changes of its
 * derivative, so each such run holds at most one change; `stopAt` ends the
 * scan at the first change whose new sign equals it.
 */
function signChanges(
  polynomial: CertificatePolynomial,
  low: number,
  stopAt: number,
): number[] {
  const changes: number[] = [];
  if (polynomial.length <= 1) {
    return changes;
  }
  const boundaries = signChanges(polynomial.derivative(), low, 0);
  const hints = realRoots(polynomial.values);
  let start = low;
  let startSign = polynomial.rightSign(start);
  for (let run = 0; run <= boundaries.length; run++) {
    const next = boundaries[run];
    const last = next === undefined ? Number.MAX_VALUE : previousDouble(next);
    if (last > start) {
      const lastSign = polynomial.rightSign(last);
      if (lastSign !== startSign) {
        const guess = hints.find((root) => root > start && root <= last);
        const change = locate(polynomial, start, last, lastSign, guess);
        changes.push(change);
        if (lastSign === stopAt) {
          return changes;
        }
      }
      startSign = lastSign;
    }
    if (next === undefined) {
      break;
    }
    const nextSign = polynomial.rightSign(next);
    if (nextSign !== startSign) {
      changes.push(next);
      if (nextSign === stopAt) {
        return changes;
      }
    }
    start = next;
    startSign = nextSign;
  }
  return changes;
}

/**
 * Earliest double `t > now` at which the polynomial's exact right-limit sign
 * becomes `direction` (`1` or `-1`). Returns `now` when it already is, and
 * `Infinity` when it never becomes so at a representable time. Times are
 * non-negative, as kinetic time starts at `0` and never moves backwards.
 */
export function nextSignTime(
  polynomial: CertificatePolynomial,
  now: number,
  direction: number,
): number {
  if (direction !== 1 && direction !== -1) {
    throw new RangeError("direction must be 1 or -1");
  }
  if (polynomial.rightSign(now) === direction) {
    return now;
  }
  for (const change of signChanges(polynomial, now, direction)) {
    if (polynomial.rightSign(change) === direction) {
      return change;
    }
  }
  return Number.POSITIVE_INFINITY;
}
