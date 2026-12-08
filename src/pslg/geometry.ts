/** A finite planar point. */
export type XY = readonly [number, number];

/** Base tolerance for dimensionless parameter comparisons; coordinate predicates scale it. */
export const EPSILON = 1e-9;

/** O(1): validates a `[x, y]` pair and returns a fresh tuple. */
export function readPoint(point: unknown, name = "point"): XY {
  if (!Array.isArray(point) || point.length !== 2) {
    throw new TypeError(`${name} must be an [x, y] pair`);
  }
  const x = point[0];
  const y = point[1];
  if (typeof x !== "number" || !Number.isFinite(x)) {
    throw new TypeError(`${name}[0] must be a finite number`);
  }
  if (typeof y !== "number" || !Number.isFinite(y)) {
    throw new TypeError(`${name}[1] must be a finite number`);
  }
  return [x, y];
}

/**
 * O(1): coordinate magnitude used to scale tolerances. It is never clamped to 1, so geometries
 * smaller than the former absolute epsilon keep a proportionally small tolerance.
 */
function magnitudeOf(...points: XY[]): number {
  let magnitude = 0;
  for (const point of points) {
    magnitude = Math.max(magnitude, Math.abs(point[0]), Math.abs(point[1]));
  }
  return magnitude;
}

/** O(1): machine-scaled coordinate tolerance that also honors an absolute caller tolerance. */
export function coordinateTolerance(
  a: XY,
  b?: XY,
  tolerance = 0,
): number {
  const magnitude = b === undefined ? magnitudeOf(a) : magnitudeOf(a, b);
  return Math.max(
    Number.EPSILON * magnitude * 64,
    tolerance * Math.min(1, magnitude),
  );
}

/** O(1): true when both coordinates are within the effective tolerance. */
export function samePoint(a: XY, b: XY, tolerance = 0): boolean {
  const effective = coordinateTolerance(a, b, tolerance);
  return (
    Math.abs(a[0] - b[0]) <= effective &&
    Math.abs(a[1] - b[1]) <= effective
  );
}

/** O(1): cross product of `(b - a)` and `(c - a)`; positive for a left turn. */
export function cross(a: XY, b: XY, c: XY): number {
  return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]);
}

/**
 * O(1): the sign-reliable orientation of `c` relative to the directed line `a`-`b`. Returns the
 * cross product when its magnitude exceeds a bound on its rounding error and `0` otherwise, so a
 * positive result is a left turn regardless of coordinate scale or translation.
 */
export function orientation(a: XY, b: XY, c: XY): number {
  const left = (b[0] - a[0]) * (c[1] - a[1]);
  const right = (b[1] - a[1]) * (c[0] - a[0]);
  const determinant = left - right;
  const bound = Number.EPSILON * 8 * (Math.abs(left) + Math.abs(right));
  return Math.abs(determinant) <= bound ? 0 : determinant;
}

/** O(n): the signed area of a ring (half the shoelace sum); positive when counterclockwise. */
export function signedArea(ring: readonly XY[]): number {
  const origin = ring[0];
  if (origin === undefined) {
    return 0;
  }
  let sum = 0;
  for (let index = 1; index + 1 < ring.length; index++) {
    const a = ring[index] as XY;
    const b = ring[index + 1] as XY;
    sum += cross(origin, a, b);
  }
  return sum / 2;
}

/**
 * O(n): the signed area of a ring together with a bound on its floating-point rounding error.
 * The bound is proportional to the sum of the absolute shoelace products (relative to `ring[0]`),
 * so a cycle that traverses edges in both directions (a tree, true area 0) always lands within it,
 * while a long, thin face with a genuinely positive area does not (a bound proportional to the
 * squared extent classified such slivers as degenerate and dropped the face).
 */
export function signedAreaWithError(ring: readonly XY[]): { area: number; error: number } {
  const origin = ring[0];
  if (origin === undefined) {
    return { area: 0, error: 0 };
  }
  let sum = 0;
  let magnitude = 0;
  for (let index = 1; index + 1 < ring.length; index++) {
    const a = ring[index] as XY;
    const b = ring[index + 1] as XY;
    const first = (a[0] - origin[0]) * (b[1] - origin[1]);
    const second = (a[1] - origin[1]) * (b[0] - origin[0]);
    sum += first - second;
    magnitude += Math.abs(first) + Math.abs(second);
  }
  return {
    area: sum / 2,
    error: (Number.EPSILON * (ring.length + 8) * magnitude) / 2,
  };
}

/** O(1): y coordinate of the non-vertical segment `a`-`b` at `x`. */
export function yAtX(a: XY, b: XY, x: number): number {
  const dx = b[0] - a[0];
  if (dx === 0) {
    return a[1];
  }
  return a[1] + ((x - a[0]) * (b[1] - a[1])) / dx;
}

/** O(1): true when `p` lies on the closed segment `a`-`b` within tolerance. */
export function pointOnSegment(
  p: XY,
  a: XY,
  b: XY,
  tolerance = EPSILON,
): boolean {
  const dx = b[0] - a[0];
  const dy = b[1] - a[1];
  const length = Math.hypot(dx, dy);
  const magnitude = Math.max(
    Math.abs(a[0]),
    Math.abs(a[1]),
    Math.abs(b[0]),
    Math.abs(b[1]),
    Math.abs(p[0]),
    Math.abs(p[1]),
  );
  const effective = Math.max(
    Number.EPSILON * magnitude * 64,
    tolerance * Math.min(1, magnitude),
  );
  // The cross product has area units, so the distance tolerance is multiplied by the edge
  // length once (not squared); otherwise long edges acquire a huge false "on-segment" band.
  const floatingError = Number.EPSILON * magnitude * length;
  const lineTolerance = Math.max(effective * length, floatingError);
  if (Math.abs(cross(a, b, p)) > lineTolerance) {
    return false;
  }
  const slack = Math.max(effective, Number.EPSILON * magnitude);
  return (
    p[0] >= Math.min(a[0], b[0]) - slack &&
    p[0] <= Math.max(a[0], b[0]) + slack &&
    p[1] >= Math.min(a[1], b[1]) - slack &&
    p[1] <= Math.max(a[1], b[1]) + slack
  );
}

/**
 * O(n): classifies `point` against a closed ring.
 * Returns `1` inside, `0` on the boundary, and `-1` outside.
 */
export function pointInPolygon(point: XY, ring: readonly XY[]): -1 | 0 | 1 {
  if (ring.length < 3) {
    return -1;
  }
  let inside = false;
  for (let index = 0; index < ring.length; index++) {
    const a = ring[index] as XY;
    const b = ring[(index + 1) % ring.length] as XY;
    if (pointOnSegment(point, a, b)) {
      return 0;
    }
    const aboveA = a[1] > point[1];
    const aboveB = b[1] > point[1];
    if (aboveA === aboveB) {
      continue;
    }
    const crossingX =
      a[0] + ((point[1] - a[1]) * (b[0] - a[0])) / (b[1] - a[1]);
    if (crossingX > point[0]) {
      inside = !inside;
    }
  }
  return inside ? 1 : -1;
}

/** One intersection between two closed segments. */
export type SegmentIntersection =
  | { kind: "none" }
  | { kind: "point"; t: number; u: number; point: XY }
  | { kind: "overlap"; t0: number; t1: number; u0: number; u1: number };

/**
 * O(1): intersects the closed segments `a`-`b` and `c`-`d`.
 * Parameters are measured along the first and second segment respectively.
 */
export function segmentIntersection(
  a: XY,
  b: XY,
  c: XY,
  d: XY,
): SegmentIntersection {
  const rx = b[0] - a[0];
  const ry = b[1] - a[1];
  const sx = d[0] - c[0];
  const sy = d[1] - c[1];
  const rr = rx * rx + ry * ry;
  const ss = sx * sx + sy * sy;
  const qpx = c[0] - a[0];
  const qpy = c[1] - a[1];

  const toleranceR = coordinateTolerance(a, b);
  const toleranceS = coordinateTolerance(c, d);
  if (rr <= toleranceR * toleranceR) {
    if (ss <= toleranceS * toleranceS) {
      return samePoint(a, c, EPSILON)
        ? { kind: "point", t: 0, u: 0, point: a }
        : { kind: "none" };
    }
    const u = (qpx * sx + qpy * sy) / ss;
    if (u < -EPSILON || u > 1 + EPSILON) {
      return { kind: "none" };
    }
    const clamped = Math.min(1, Math.max(0, u));
    const point: XY = [c[0] + clamped * sx, c[1] + clamped * sy];
    return samePoint(point, a, EPSILON)
      ? { kind: "point", t: 0, u: clamped, point }
      : { kind: "none" };
  }

  const denominator = rx * sy - ry * sx;
  const lengthR = Math.sqrt(rr);
  const lengthS = Math.sqrt(ss);
  const scale = Math.max(lengthR * lengthS, Number.MIN_VALUE);

  if (Math.abs(denominator) > EPSILON * scale) {
    const t = (qpx * sy - qpy * sx) / denominator;
    const u = (qpx * ry - qpy * rx) / denominator;
    if (
      t < -EPSILON ||
      t > 1 + EPSILON ||
      u < -EPSILON ||
      u > 1 + EPSILON
    ) {
      return { kind: "none" };
    }
    const clampedT = Math.min(1, Math.max(0, t));
    const clampedU = Math.min(1, Math.max(0, u));
    return {
      kind: "point",
      t: clampedT,
      u: clampedU,
      point: [a[0] + clampedT * rx, a[1] + clampedT * ry],
    };
  }

  // Collinearity is a distance test, not an absolute-area test: the cross product with the line
  // must stay below a per-length tolerance. A fixed EPSILON * lengthR * lengthS made long,
  // nearly-parallel segments look collinear and reported a false overlap.
  const distanceTolerance = Math.max(
    coordinateTolerance(a, b),
    coordinateTolerance(c, d),
    coordinateTolerance(a, c),
    coordinateTolerance(a, d),
    coordinateTolerance(c, b),
  );
  const areaTolerance = distanceTolerance * lengthR;
  if (
    Math.abs(cross(a, b, c)) > areaTolerance ||
    Math.abs(cross(a, b, d)) > areaTolerance
  ) {
    return { kind: "none" };
  }

  let tC = (qpx * rx + qpy * ry) / rr;
  let tD = ((d[0] - a[0]) * rx + (d[1] - a[1]) * ry) / rr;
  if (tC > tD) {
    const swap = tC;
    tC = tD;
    tD = swap;
  }
  const start = Math.max(0, tC);
  const end = Math.min(1, tD);
  if (start > end + EPSILON) {
    return { kind: "none" };
  }
  if (end - start <= EPSILON) {
    const t = Math.min(1, Math.max(0, start));
    const point: XY = [a[0] + t * rx, a[1] + t * ry];
    const u =
      ss <= toleranceS * toleranceS
        ? 0
        : ((point[0] - c[0]) * sx + (point[1] - c[1]) * sy) / ss;
    return {
      kind: "point",
      t,
      u: Math.min(1, Math.max(0, u)),
      point,
    };
  }

  const p0: XY = [a[0] + start * rx, a[1] + start * ry];
  const p1: XY = [a[0] + end * rx, a[1] + end * ry];
  const u0 =
    ss <= toleranceS * toleranceS
      ? 0
      : ((p0[0] - c[0]) * sx + (p0[1] - c[1]) * sy) / ss;
  const u1 =
    ss <= toleranceS * toleranceS
      ? 0
      : ((p1[0] - c[0]) * sx + (p1[1] - c[1]) * sy) / ss;
  return {
    kind: "overlap",
    t0: start,
    t1: end,
    u0: Math.min(1, Math.max(0, u0)),
    u1: Math.min(1, Math.max(0, u1)),
  };
}

/** O(1): true when two segments properly cross in their interiors. */
export function properCrossing(
  a: XY,
  b: XY,
  c: XY,
  d: XY,
): boolean {
  const intersection = segmentIntersection(a, b, c, d);
  return (
    intersection.kind === "point" &&
    intersection.t > EPSILON &&
    intersection.t < 1 - EPSILON &&
    intersection.u > EPSILON &&
    intersection.u < 1 - EPSILON
  );
}

/** O(1): true when two segments share a positive-length collinear overlap. */
export function positiveOverlap(
  a: XY,
  b: XY,
  c: XY,
  d: XY,
): boolean {
  const intersection = segmentIntersection(a, b, c, d);
  return intersection.kind === "overlap";
}

/** O(1): true when `p` lies inside or on the triangle `a`, `b`, `c` (counterclockwise). */
export function pointInTriangle(p: XY, a: XY, b: XY, c: XY): boolean {
  const scale = Math.max(
    Math.hypot(b[0] - a[0], b[1] - a[1]),
    Math.hypot(c[0] - b[0], c[1] - b[1]),
    Math.hypot(a[0] - c[0], a[1] - c[1]),
    Number.MIN_VALUE,
  );
  const slack = coordinateTolerance(a, b) * scale;
  return (
    cross(a, b, p) >= -slack &&
    cross(b, c, p) >= -slack &&
    cross(c, a, p) >= -slack
  );
}

/** O(1): squared distance between two points. */
export function distanceSquared(a: XY, b: XY): number {
  const dx = a[0] - b[0];
  const dy = a[1] - b[1];
  return dx * dx + dy * dy;
}

/**
 * O(n² ) worst case, O(n + Σ|slab|) in general: for every open slab between consecutive sorted,
 * distinct `xs`, the indices of the non-vertical segments that span it, ordered bottom to top.
 * A left-to-right sweep keeps one ordered list of the active segments; each endpoint event inserts
 * (binary search at the slab's mid x) or removes one segment with an O(n) splice, and each slab
 * copies the list. Non-crossing segments never swap order between slabs, so no per-slab sort is
 * needed (a sort per slab would cost O(n² log n)). Every `xs` entry must be an exact endpoint
 * x-coordinate of some segment.
 */
export function sweepSlabOrders(
  segments: ReadonlyArray<{ readonly a: XY; readonly b: XY }>,
  xs: readonly number[],
): number[][] {
  const slabCount = Math.max(0, xs.length - 1);
  const position = new Map<number, number>();
  for (let index = 0; index < xs.length; index++) {
    position.set(xs[index] as number, index);
  }
  const startAt: number[][] = Array.from({ length: xs.length }, () => []);
  const endAt: number[][] = Array.from({ length: xs.length }, () => []);
  for (let index = 0; index < segments.length; index++) {
    const segment = segments[index] as { a: XY; b: XY };
    const minX = Math.min(segment.a[0], segment.b[0]);
    const maxX = Math.max(segment.a[0], segment.b[0]);
    if (minX === maxX) {
      continue;
    }
    const first = position.get(minX);
    const last = position.get(maxX);
    if (first === undefined || last === undefined) {
      throw new RangeError("slab boundaries must include every segment endpoint");
    }
    (startAt[first] as number[]).push(index);
    (endAt[last] as number[]).push(index);
  }
  const active: number[] = [];
  const result: number[][] = [];
  for (let slab = 0; slab < slabCount; slab++) {
    for (const index of endAt[slab] as number[]) {
      const at = active.indexOf(index);
      if (at >= 0) {
        active.splice(at, 1);
      }
    }
    const midX = ((xs[slab] as number) + (xs[slab + 1] as number)) / 2;
    for (const index of startAt[slab] as number[]) {
      const segment = segments[index] as { a: XY; b: XY };
      const y = yAtX(segment.a, segment.b, midX);
      let lo = 0;
      let hi = active.length;
      while (lo < hi) {
        const middle = (lo + hi) >> 1;
        const other = active[middle] as number;
        const otherSegment = segments[other] as { a: XY; b: XY };
        const otherY = yAtX(otherSegment.a, otherSegment.b, midX);
        if (otherY < y || (otherY === y && other < index)) {
          lo = middle + 1;
        } else {
          hi = middle;
        }
      }
      active.splice(lo, 0, index);
    }
    result.push(active.slice());
  }
  return result;
}
