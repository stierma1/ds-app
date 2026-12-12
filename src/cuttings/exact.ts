/**
 * Exact geometric sign predicates for finite doubles.
 *
 * Each predicate first evaluates in floating point and accepts the sign when it exceeds a
 * forward error bound proportional to the magnitudes of the terms (so the filter is scale
 * invariant). Otherwise, and whenever a term underflows or overflows, it falls back to exact
 * BigInt arithmetic: every double is exactly `mantissa * 2^exponent`, so sums and products of
 * doubles have exact BigInt representations.
 */

/** An exact dyadic rational `m * 2^e`. */
interface Dyadic {
  m: bigint;
  e: number;
}

const view = new DataView(new ArrayBuffer(8));

function toDyadic(value: number): Dyadic {
  if (value === 0) {
    return { m: 0n, e: 0 };
  }
  view.setFloat64(0, value);
  const high = view.getUint32(0);
  const low = view.getUint32(4);
  const exponentBits = (high >>> 20) & 0x7ff;
  let mantissa = (BigInt(high & 0xfffff) << 32n) | BigInt(low);
  let exponent = -1074;
  if (exponentBits !== 0) {
    mantissa |= 1n << 52n;
    exponent = exponentBits - 1075;
  }
  return { m: high >>> 31 ? -mantissa : mantissa, e: exponent };
}

function add(a: Dyadic, b: Dyadic): Dyadic {
  if (a.m === 0n) {
    return b;
  }
  if (b.m === 0n) {
    return a;
  }
  if (a.e <= b.e) {
    return { m: a.m + (b.m << BigInt(b.e - a.e)), e: a.e };
  }
  return { m: b.m + (a.m << BigInt(a.e - b.e)), e: b.e };
}

function negate(a: Dyadic): Dyadic {
  return { m: -a.m, e: a.e };
}

function sub(a: Dyadic, b: Dyadic): Dyadic {
  return add(a, negate(b));
}

function mul(a: Dyadic, b: Dyadic): Dyadic {
  return { m: a.m * b.m, e: a.e + b.e };
}

function sign(a: Dyadic): number {
  return a.m > 0n ? 1 : a.m < 0n ? -1 : 0;
}

/** Below this magnitude products may be subnormal, so the relative filter is not trusted. */
const TINY = 2 ** -900;

function trusted(value: number, bound: number, magnitude: number): boolean {
  return (
    Number.isFinite(value) &&
    Number.isFinite(magnitude) &&
    magnitude > TINY &&
    Math.abs(value) > bound
  );
}

/** Exact sign of `normal · point - offset`. */
export function planeSign(
  normal: readonly number[],
  offset: number,
  point: readonly number[],
): number {
  let value = -offset;
  let magnitude = Math.abs(offset);
  for (let axis = 0; axis < normal.length; axis++) {
    const term = normal[axis] * point[axis];
    value += term;
    magnitude += Math.abs(term);
  }
  if (trusted(value, Number.EPSILON * 4 * magnitude, magnitude)) {
    return value > 0 ? 1 : -1;
  }
  if (magnitude === 0) {
    return 0;
  }
  let exact = negate(toDyadic(offset));
  for (let axis = 0; axis < normal.length; axis++) {
    exact = add(exact, mul(toDyadic(normal[axis]), toDyadic(point[axis])));
  }
  return sign(exact);
}

/** Exact sign of the orientation of `c` relative to the directed line `a`→`b` (+1 = left turn). */
export function orient2d(
  a: readonly number[],
  b: readonly number[],
  c: readonly number[],
): number {
  const left = (a[0] - c[0]) * (b[1] - c[1]);
  const right = (a[1] - c[1]) * (b[0] - c[0]);
  const determinant = left - right;
  const magnitude = Math.abs(left) + Math.abs(right);
  if (trusted(determinant, Number.EPSILON * 4 * magnitude, magnitude)) {
    return determinant > 0 ? 1 : -1;
  }
  const ax = toDyadic(a[0]);
  const ay = toDyadic(a[1]);
  const cx = toDyadic(c[0]);
  const cy = toDyadic(c[1]);
  const exact = sub(
    mul(sub(ax, cx), sub(toDyadic(b[1]), cy)),
    mul(sub(ay, cy), sub(toDyadic(b[0]), cx)),
  );
  return sign(exact);
}

/**
 * Exact sign of `det[b - a, c - a, d - a]`: positive when `d` lies on the side of the plane
 * through `a`, `b`, `c` toward which `(b - a) × (c - a)` points.
 */
export function orient3d(
  a: readonly number[],
  b: readonly number[],
  c: readonly number[],
  d: readonly number[],
): number {
  const ux = b[0] - a[0];
  const uy = b[1] - a[1];
  const uz = b[2] - a[2];
  const vx = c[0] - a[0];
  const vy = c[1] - a[1];
  const vz = c[2] - a[2];
  const wx = d[0] - a[0];
  const wy = d[1] - a[1];
  const wz = d[2] - a[2];
  const determinant =
    wx * (uy * vz - uz * vy) + wy * (uz * vx - ux * vz) + wz * (ux * vy - uy * vx);
  const magnitude =
    Math.abs(wx) * (Math.abs(uy * vz) + Math.abs(uz * vy)) +
    Math.abs(wy) * (Math.abs(uz * vx) + Math.abs(ux * vz)) +
    Math.abs(wz) * (Math.abs(ux * vy) + Math.abs(uy * vx));
  if (trusted(determinant, Number.EPSILON * 8 * magnitude, magnitude)) {
    return determinant > 0 ? 1 : -1;
  }
  const A = a.map(toDyadic);
  const U = [0, 1, 2].map((axis) => sub(toDyadic(b[axis]), A[axis]));
  const V = [0, 1, 2].map((axis) => sub(toDyadic(c[axis]), A[axis]));
  const W = [0, 1, 2].map((axis) => sub(toDyadic(d[axis]), A[axis]));
  const exact = add(
    add(
      mul(W[0], sub(mul(U[1], V[2]), mul(U[2], V[1]))),
      mul(W[1], sub(mul(U[2], V[0]), mul(U[0], V[2]))),
    ),
    mul(W[2], sub(mul(U[0], V[1]), mul(U[1], V[0]))),
  );
  return sign(exact);
}

/** Exact test that `point` lies on the closed segment `a`–`b` (2D or 3D). */
export function onSegment(
  point: readonly number[],
  a: readonly number[],
  b: readonly number[],
): boolean {
  for (let axis = 0; axis < point.length; axis++) {
    const low = Math.min(a[axis], b[axis]);
    const high = Math.max(a[axis], b[axis]);
    if (point[axis] < low || point[axis] > high) {
      return false;
    }
  }
  if (point.length === 2) {
    return orient2d(a, b, point) === 0;
  }
  // In 3D the point is on the line through a and b iff every coordinate projection is collinear.
  for (const [first, second] of [[0, 1], [0, 2], [1, 2]]) {
    if (
      orient2d([a[first], a[second]], [b[first], b[second]], [point[first], point[second]]) !== 0
    ) {
      return false;
    }
  }
  return true;
}

/**
 * Exact sign of `sum_t prod(terms[t])` for a few short products of doubles. The float filter
 * accepts the computed sign when it clears a bound proportional to the sum of absolute products.
 */
export function signOfProducts(terms: readonly (readonly number[])[]): number {
  let value = 0;
  let magnitude = 0;
  for (const term of terms) {
    let product = 1;
    for (const factor of term) {
      product *= factor;
    }
    value += product;
    magnitude += Math.abs(product);
  }
  if (trusted(value, Number.EPSILON * (terms.length + 8) * 2 * magnitude, magnitude)) {
    return value > 0 ? 1 : -1;
  }
  let exact: Dyadic = { m: 0n, e: 0 };
  for (const term of terms) {
    let product: Dyadic = { m: 1n, e: 0 };
    for (const factor of term) {
      product = mul(product, toDyadic(factor));
    }
    exact = add(exact, product);
  }
  return sign(exact);
}

/** `sum_t prod(terms[t])` evaluated exactly, then rounded to a double (relative error < 2^-50). */
export function approximateProducts(terms: readonly (readonly number[])[]): number {
  let exact: Dyadic = { m: 0n, e: 0 };
  for (const term of terms) {
    let product: Dyadic = { m: 1n, e: 0 };
    for (const factor of term) {
      product = mul(product, toDyadic(factor));
    }
    exact = add(exact, product);
  }
  if (exact.m === 0n) {
    return 0;
  }
  // Keep 64 significant bits, then scale; the result has relative error below 2^-52.
  let mantissa = exact.m;
  let exponent = exact.e;
  const negative = mantissa < 0n;
  if (negative) {
    mantissa = -mantissa;
  }
  const bits = mantissa.toString(2).length;
  if (bits > 64) {
    mantissa >>= BigInt(bits - 64);
    exponent += bits - 64;
  }
  const half = Math.trunc(exponent / 2);
  const result = Number(mantissa) * 2 ** half * 2 ** (exponent - half);
  return negative ? -result : result;
}
