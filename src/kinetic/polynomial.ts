/**
 * Polynomial helpers for kinetic certificates. Coefficients are stored low
 * degree first, matching {@link Trajectory}. All routines are pure and allocate
 * a fresh array; trajectories are never mutated.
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

/** Horner evaluation at `t`. */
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

/** Coefficient-wise sum of two polynomials. */
export function addPolynomials(
  left: readonly number[],
  right: readonly number[],
): number[] {
  const length = Math.max(left.length, right.length);
  const result = new Array<number>(length).fill(0);
  for (let index = 0; index < length; index++) {
    result[index] = (left[index] ?? 0) + (right[index] ?? 0);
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

const SIGN_TOLERANCE = 1e-12;

/**
 * Magnitude of the polynomial's terms at `t`, used to scale the tolerance that
 * decides whether a value is numerically zero. Without it a certificate root
 * computed to within rounding error would look like a tiny non-zero sign and
 * the structure would keep a stale combinatorial state.
 */
function magnitudeAt(coefficients: readonly number[], t: number): number {
  const scale = Math.max(1, Math.abs(t));
  let total = 0;
  let power = 1;
  for (const coefficient of coefficients) {
    total += Math.abs(coefficient) * power;
    power *= scale;
  }
  return total;
}

/**
 * Sign of the polynomial in the open interval immediately to the right of
 * `t`: the sign of the lowest-order non-zero derivative at `t`. Values within
 * a relative tolerance of zero are treated as zero. Returns `0` when the
 * polynomial is identically zero.
 */
export function rightSign(coefficients: readonly number[], t: number): number {
  let current = coefficients;
  for (let order = 0; order <= coefficients.length; order++) {
    const value = evaluatePolynomial(current, t);
    if (Math.abs(value) > SIGN_TOLERANCE * magnitudeAt(current, t)) {
      return signOf(value);
    }
    current = derivativePolynomial(current);
  }
  return 0;
}

/**
 * Right sign of a real root. A root of odd multiplicity changes sign, so the
 * sign to its right is the sign of the first non-zero derivative; an even
 * multiplicity is a tangency and returns `0`.
 */
function rootRightSign(
  coefficients: readonly number[],
  root: number,
): number {
  let current = derivativePolynomial(coefficients);
  for (let order = 1; order <= coefficients.length; order++) {
    const value = evaluatePolynomial(current, root);
    if (Math.abs(value) > SIGN_TOLERANCE * magnitudeAt(current, root)) {
      return order % 2 === 1 ? signOf(value) : 0;
    }
    current = derivativePolynomial(current);
  }
  return 0;
}

/** Cauchy bound: every real root lies in `[-bound, bound]`. */
function cauchyBound(coefficients: readonly number[]): number {
  const degree = coefficients.length - 1;
  const leading = coefficients[degree] as number;
  let maximum = 0;
  for (let index = 0; index < degree; index++) {
    maximum = Math.max(maximum, Math.abs((coefficients[index] as number) / leading));
  }
  return 1 + maximum;
}

function bisect(
  coefficients: readonly number[],
  low: number,
  high: number,
): number {
  let left = low;
  let right = high;
  let leftSign = signOf(evaluatePolynomial(coefficients, left));
  for (let iteration = 0; iteration < 90; iteration++) {
    const middle = (left + right) / 2;
    if (middle === left || middle === right) {
      break;
    }
    const middleValue = evaluatePolynomial(coefficients, middle);
    if (middleValue === 0) {
      return middle;
    }
    const middleSign = signOf(middleValue);
    if (middleSign === leftSign) {
      left = middle;
    } else {
      right = middle;
    }
  }
  return (left + right) / 2;
}

function pushUnique(roots: number[], value: number): void {
  const scale = Math.max(1, Math.abs(value));
  for (const existing of roots) {
    if (Math.abs(existing - value) <= 1e-9 * scale) {
      return;
    }
  }
  roots.push(value);
}

/**
 * All real roots of the polynomial, approximated by recursive derivative
 * isolation and bisection. Roots are returned in ascending order. Used by the
 * kinetic certificates to find the next failure time; trajectories are low
 * degree in practice, so the recursion stays shallow.
 */
export function realRoots(coefficients: readonly number[]): number[] {
  const trimmed = trimPolynomial(coefficients);
  const degree = trimmed.length - 1;
  if (degree < 1) {
    return [];
  }
  if (degree === 1) {
    return [-(trimmed[0] as number) / (trimmed[1] as number)];
  }
  if (degree === 2) {
    const a = trimmed[2] as number;
    const b = trimmed[1] as number;
    const c = trimmed[0] as number;
    const discriminant = b * b - 4 * a * c;
    if (discriminant < 0) {
      return [];
    }
    if (discriminant === 0) {
      return [-b / (2 * a)];
    }
    const root = Math.sqrt(discriminant);
    const first = (-b - root) / (2 * a);
    const second = (-b + root) / (2 * a);
    return first <= second ? [first, second] : [second, first];
  }

  const bound = cauchyBound(trimmed);
  const critical = realRoots(derivativePolynomial(trimmed))
    .filter((root) => root > -bound && root < bound)
    .sort((left, right) => left - right);
  const points: number[] = [-bound];
  for (const root of critical) {
    if (Math.abs(root - (points[points.length - 1] as number)) > 1e-12) {
      points.push(root);
    }
  }
  points.push(bound);

  const roots: number[] = [];
  for (const point of points) {
    if (evaluatePolynomial(trimmed, point) === 0) {
      pushUnique(roots, point);
    }
  }
  for (let index = 0; index + 1 < points.length; index++) {
    const low = points[index] as number;
    const high = points[index + 1] as number;
    const lowSign = signOf(evaluatePolynomial(trimmed, low));
    const highSign = signOf(evaluatePolynomial(trimmed, high));
    if (lowSign !== 0 && highSign !== 0 && lowSign !== highSign) {
      pushUnique(roots, bisect(trimmed, low, high));
    }
  }
  return roots.sort((left, right) => left - right);
}

/**
 * Earliest `t > now` at which the polynomial's right-hand sign becomes
 * `direction` (`1` or `-1`) after a genuine sign change. Returns `Infinity`
 * when no such crossing exists. `timeEpsilon` keeps certificates from
 * rescheduling at the instant they were last processed.
 */
export function firstRootWithRightSign(
  coefficients: readonly number[],
  now: number,
  timeEpsilon: number,
  direction: number,
): number {
  if (direction !== 1 && direction !== -1) {
    throw new RangeError("direction must be 1 or -1");
  }
  const trimmed = trimPolynomial(coefficients);
  if (trimmed.length === 0) {
    return Number.POSITIVE_INFINITY;
  }
  const threshold = now + timeEpsilon;
  for (const root of realRoots(trimmed)) {
    if (root <= threshold) {
      continue;
    }
    if (rootRightSign(trimmed, root) === direction) {
      return root;
    }
  }
  return Number.POSITIVE_INFINITY;
}
