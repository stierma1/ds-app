import type { Point2D, Point3D } from "./types.ts";

/**
 * Robust geometric predicates.
 *
 * Every predicate first evaluates the determinant in ordinary double precision with a
 * scale-aware error bound (the floating-point filter). Only when the filter cannot certify the
 * sign does it fall back to exact integer arithmetic over the binary representation of the input
 * doubles: each finite double is `mantissa * 2^exponent`, so scaling all coordinates of a
 * predicate to their common minimum exponent turns the determinant into an exact `BigInt`
 * expression. This matches the role of Shewchuk's adaptive predicates — exact orientation and
 * in-circle signs on degenerate (collinear, cocircular, duplicate) inputs — while keeping the
 * common non-degenerate case to a handful of floating-point operations.
 *
 * Cost: O(1) per predicate. The common path is a few multiplications; the exact fallback
 * allocates a small number of `BigInt`s.
 */

const buffer = new ArrayBuffer(8);
const view = new DataView(buffer);

interface ExactDouble {
  readonly mantissa: bigint;
  readonly exponent: number;
}

/** O(1): exact value `mantissa * 2^exponent` of a finite double. */
function decomposeDouble(value: number): ExactDouble {
  if (value === 0) {
    return { mantissa: 0n, exponent: 0 };
  }
  view.setFloat64(0, value, false);
  const high = view.getUint32(0, false);
  const low = view.getUint32(4, false);
  const negative = (high >>> 31) !== 0;
  const exponentBits = (high >>> 20) & 0x7ff;
  let mantissa =
    (BigInt(high & 0xfffff) << 32n) | BigInt(low);
  let exponent: number;
  if (exponentBits === 0) {
    exponent = -1074;
  } else {
    mantissa |= 1n << 52n;
    exponent = exponentBits - 1023 - 52;
  }
  return { mantissa: negative ? -mantissa : mantissa, exponent };
}

function exactCoordinates(
  values: readonly number[],
): { ints: bigint[]; minExponent: number } {
  const decomposed = values.map(decomposeDouble);
  let minExponent = Number.POSITIVE_INFINITY;
  for (const item of decomposed) {
    if (item.mantissa !== 0n && item.exponent < minExponent) {
      minExponent = item.exponent;
    }
  }
  if (!Number.isFinite(minExponent)) {
    return { ints: values.map(() => 0n), minExponent: 0 };
  }
  const ints = decomposed.map((item) =>
    item.mantissa === 0n
      ? 0n
      : item.mantissa << BigInt(item.exponent - minExponent)
  );
  return { ints, minExponent };
}

function signOfBigInt(value: bigint): -1 | 0 | 1 {
  return value > 0n ? 1 : value < 0n ? -1 : 0;
}

const ORIENT2D_ERROR_BOUND = 3.3306690738754716e-16;
const INCIRCLE_ERROR_BOUND = Number.EPSILON * 64;
const ORIENT3D_ERROR_BOUND = Number.EPSILON * 32;

/** O(1): exact sign of the 2D orientation determinant of `a`, `b`, `c`. */
export function orient2dSign(
  a: Point2D,
  b: Point2D,
  c: Point2D,
): -1 | 0 | 1 {
  const left = (b[0] - a[0]) * (c[1] - a[1]);
  const right = (b[1] - a[1]) * (c[0] - a[0]);
  const determinant = left - right;
  const bound = ORIENT2D_ERROR_BOUND * (Math.abs(left) + Math.abs(right));
  if (Math.abs(determinant) > bound) {
    return determinant > 0 ? 1 : -1;
  }
  const { ints } = exactCoordinates([
    a[0],
    a[1],
    b[0],
    b[1],
    c[0],
    c[1],
  ]);
  const ax = ints[0] as bigint;
  const ay = ints[1] as bigint;
  const bx = ints[2] as bigint;
  const by = ints[3] as bigint;
  const cx = ints[4] as bigint;
  const cy = ints[5] as bigint;
  const exact = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax);
  return signOfBigInt(exact);
}

/**
 * O(1): robust orientation determinant. Returns the ordinary double-precision determinant when the
 * floating-point filter certifies its sign, and otherwise the exact sign (`-1`, `0`, or `1`).
 * Positive means `c` is left of the directed line `a -> b`.
 */
export function orient2d(
  a: Point2D,
  b: Point2D,
  c: Point2D,
): number {
  const left = (b[0] - a[0]) * (c[1] - a[1]);
  const right = (b[1] - a[1]) * (c[0] - a[0]);
  const determinant = left - right;
  const bound = ORIENT2D_ERROR_BOUND * (Math.abs(left) + Math.abs(right));
  if (Math.abs(determinant) > bound) {
    return determinant;
  }
  const sign = orient2dSign(a, b, c);
  return sign === 0 ? 0 : determinant !== 0 ? determinant : sign;
}

/**
 * O(1): robust in-circle test. Returns `+1` when `d` lies strictly inside the circumcircle of
 * `a`, `b`, `c`, `-1` when outside, and `0` when cocircular, independent of the triangle's
 * orientation.
 */
export function incircleSign(
  a: Point2D,
  b: Point2D,
  c: Point2D,
  d: Point2D,
): -1 | 0 | 1 {
  const orientation = orient2dSign(a, b, c);
  if (orientation === 0) {
    return 0;
  }
  const ax = a[0] - d[0];
  const ay = a[1] - d[1];
  const bx = b[0] - d[0];
  const by = b[1] - d[1];
  const cx = c[0] - d[0];
  const cy = c[1] - d[1];
  const a2 = ax * ax + ay * ay;
  const b2 = bx * bx + by * by;
  const c2 = cx * cx + cy * cy;
  const bcdet = bx * cy - by * cx;
  const cadet = cx * ay - cy * ax;
  const abdet = ax * by - ay * bx;
  const determinant = a2 * bcdet + b2 * cadet + c2 * abdet;
  const magnitude =
    Math.abs(a2 * bcdet) +
    Math.abs(b2 * cadet) +
    Math.abs(c2 * abdet);
  const bound = INCIRCLE_ERROR_BOUND * magnitude;
  if (Math.abs(determinant) > bound) {
    return (determinant > 0 ? 1 : -1) * orientation as -1 | 1;
  }
  const { ints } = exactCoordinates([
    a[0],
    a[1],
    b[0],
    b[1],
    c[0],
    c[1],
    d[0],
    d[1],
  ]);
  const axE = (ints[0] as bigint) - (ints[6] as bigint);
  const ayE = (ints[1] as bigint) - (ints[7] as bigint);
  const bxE = (ints[2] as bigint) - (ints[6] as bigint);
  const byE = (ints[3] as bigint) - (ints[7] as bigint);
  const cxE = (ints[4] as bigint) - (ints[6] as bigint);
  const cyE = (ints[5] as bigint) - (ints[7] as bigint);
  const a2E = axE * axE + ayE * ayE;
  const b2E = bxE * bxE + byE * byE;
  const c2E = cxE * cxE + cyE * cyE;
  const detE =
    a2E * (bxE * cyE - byE * cxE) +
    b2E * (cxE * ayE - cyE * axE) +
    c2E * (axE * byE - ayE * bxE);
  const detSign = signOfBigInt(detE);
  if (detSign === 0) {
    return 0;
  }
  const orientValue =
    (bxE - axE) * (cyE - ayE) - (byE - ayE) * (cxE - axE);
  const orientSign = signOfBigInt(orientValue);
  return (detSign * orientSign) as -1 | 1;
}

/** O(1): alias for {@link incircleSign} matching the usual predicate name. */
export function incircle(
  a: Point2D,
  b: Point2D,
  c: Point2D,
  d: Point2D,
): -1 | 0 | 1 {
  return incircleSign(a, b, c, d);
}

/**
 * O(1): robust 3D orientation sign. Positive when `d` lies on the positive side of the plane
 * `(a, b, c)` using the right-hand rule.
 */
export function orient3dSign(
  a: Point3D,
  b: Point3D,
  c: Point3D,
  d: Point3D,
): -1 | 0 | 1 {
  const bx = b[0] - a[0];
  const by = b[1] - a[1];
  const bz = b[2] - a[2];
  const cx = c[0] - a[0];
  const cy = c[1] - a[1];
  const cz = c[2] - a[2];
  const dx = d[0] - a[0];
  const dy = d[1] - a[1];
  const dz = d[2] - a[2];
  const first = by * cz - bz * cy;
  const second = bz * cx - bx * cz;
  const third = bx * cy - by * cx;
  const determinant = dx * first + dy * second + dz * third;
  const magnitude =
    Math.abs(dx * first) +
    Math.abs(dy * second) +
    Math.abs(dz * third);
  const bound = ORIENT3D_ERROR_BOUND * magnitude;
  if (Math.abs(determinant) > bound) {
    return determinant > 0 ? 1 : -1;
  }
  const { ints } = exactCoordinates([
    a[0],
    a[1],
    a[2],
    b[0],
    b[1],
    b[2],
    c[0],
    c[1],
    c[2],
    d[0],
    d[1],
    d[2],
  ]);
  const ax = ints[0] as bigint;
  const ay = ints[1] as bigint;
  const az = ints[2] as bigint;
  const bxE = (ints[3] as bigint) - ax;
  const byE = (ints[4] as bigint) - ay;
  const bzE = (ints[5] as bigint) - az;
  const cxE = (ints[6] as bigint) - ax;
  const cyE = (ints[7] as bigint) - ay;
  const czE = (ints[8] as bigint) - az;
  const dxE = (ints[9] as bigint) - ax;
  const dyE = (ints[10] as bigint) - ay;
  const dzE = (ints[11] as bigint) - az;
  const exact =
    dxE * (byE * czE - bzE * cyE) +
    dyE * (bzE * cxE - bxE * czE) +
    dzE * (bxE * cyE - byE * cxE);
  return signOfBigInt(exact);
}
