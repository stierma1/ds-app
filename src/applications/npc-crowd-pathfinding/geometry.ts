import type { Bounds } from "../../core/index.ts";
import type { CrowdPoint, CrowdSegment } from "./types.ts";

/** O(1): validates a two-dimensional point and returns a fresh tuple. */
export function readCrowdPoint(value: unknown, name = "point"): CrowdPoint {
  if (
    !Array.isArray(value) ||
    value.length < 2 ||
    typeof value[0] !== "number" ||
    typeof value[1] !== "number" ||
    !Number.isFinite(value[0]) ||
    !Number.isFinite(value[1])
  ) {
    throw new TypeError(`${name} must be a pair of finite numbers`);
  }
  return [value[0], value[1]];
}

/** O(1): validates a finite non-negative number. */
export function readNonNegative(value: unknown, name: string): number {
  if (typeof value !== "number" || !Number.isFinite(value) || value < 0) {
    throw new RangeError(`${name} must be a finite non-negative number`);
  }
  return value;
}

/** O(1): validates a finite positive number. */
export function readPositive(value: unknown, name: string): number {
  if (typeof value !== "number" || !Number.isFinite(value) || value <= 0) {
    throw new RangeError(`${name} must be a finite positive number`);
  }
  return value;
}

/** O(1): validates a two-dimensional closed bounds object. */
export function readCrowdBounds(value: unknown, name = "bounds"): Bounds {
  if (value === null || typeof value !== "object") {
    throw new TypeError(`${name} must be an object with min and max`);
  }
  const record = value as { min?: unknown; max?: unknown };
  const min = readCrowdPoint(record.min, `${name}.min`);
  const max = readCrowdPoint(record.max, `${name}.max`);
  if (min[0] > max[0] || min[1] > max[1]) {
    throw new RangeError(`${name}.min must not exceed ${name}.max`);
  }
  return { min, max };
}

/** O(1): axis-aligned bounds enclosing a point. */
export function pointBounds(point: CrowdPoint, pad = 0): Bounds {
  return {
    min: [point[0] - pad, point[1] - pad],
    max: [point[0] + pad, point[1] + pad],
  };
}

/** O(1): axis-aligned bounds enclosing a segment. */
export function segmentBounds(a: CrowdPoint, b: CrowdPoint, pad = 0): Bounds {
  return {
    min: [Math.min(a[0], b[0]) - pad, Math.min(a[1], b[1]) - pad],
    max: [Math.max(a[0], b[0]) + pad, Math.max(a[1], b[1]) + pad],
  };
}

/** O(1): axis-aligned bounds enclosing a list of points. */
export function boundsOfPoints(
  points: readonly CrowdPoint[],
  pad = 0,
): Bounds {
  if (points.length === 0) {
    throw new RangeError("boundsOfPoints requires at least one point");
  }
  let minX = Number.POSITIVE_INFINITY;
  let minY = Number.POSITIVE_INFINITY;
  let maxX = Number.NEGATIVE_INFINITY;
  let maxY = Number.NEGATIVE_INFINITY;
  for (const point of points) {
    if (point[0] < minX) minX = point[0];
    if (point[1] < minY) minY = point[1];
    if (point[0] > maxX) maxX = point[0];
    if (point[1] > maxY) maxY = point[1];
  }
  return {
    min: [minX - pad, minY - pad],
    max: [maxX + pad, maxY + pad],
  };
}

/** O(1): squared Euclidean distance. */
export function distanceSquared2D(a: CrowdPoint, b: CrowdPoint): number {
  const dx = a[0] - b[0];
  const dy = a[1] - b[1];
  return dx * dx + dy * dy;
}

/** O(1): Euclidean distance. */
export function distance2D(a: CrowdPoint, b: CrowdPoint): number {
  return Math.sqrt(distanceSquared2D(a, b));
}

/** O(1): 2D dot product. */
export function dot2(a: CrowdPoint, b: CrowdPoint): number {
  return a[0] * b[0] + a[1] * b[1];
}

/** O(1): 2D scalar cross product. */
export function cross2(a: CrowdPoint, b: CrowdPoint): number {
  return a[0] * b[1] - a[1] * b[0];
}

/** O(1): `(b - a) × (c - a)`, the signed doubled area of triangle abc. */
export function triArea2(a: CrowdPoint, b: CrowdPoint, c: CrowdPoint): number {
  return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]);
}

/** O(1): unsigned area of a triangle. */
export function triangleArea(
  a: CrowdPoint,
  b: CrowdPoint,
  c: CrowdPoint,
): number {
  return Math.abs(triArea2(a, b, c)) / 2;
}

/** O(1): centroid of a triangle. */
export function triangleCentroid(
  a: CrowdPoint,
  b: CrowdPoint,
  c: CrowdPoint,
): CrowdPoint {
  return [(a[0] + b[0] + c[0]) / 3, (a[1] + b[1] + c[1]) / 3];
}

/** O(1): radius of the largest disc inscribed in triangle abc (its inradius). */
export function triangleInradius(
  a: CrowdPoint,
  b: CrowdPoint,
  c: CrowdPoint,
): number {
  const ab = distance2D(a, b);
  const bc = distance2D(b, c);
  const ca = distance2D(c, a);
  const perimeter = ab + bc + ca;
  if (perimeter === 0) {
    return 0;
  }
  return (2 * triangleArea(a, b, c)) / perimeter;
}

/** O(1): true when `p` lies in or on triangle abc. */
export function pointInTriangle(
  p: CrowdPoint,
  a: CrowdPoint,
  b: CrowdPoint,
  c: CrowdPoint,
): boolean {
  const area = triArea2(a, b, c);
  if (area === 0) {
    return false;
  }
  const sign = area > 0 ? 1 : -1;
  const epsilon = 1e-12 * Math.max(
    1,
    Math.abs(a[0]) + Math.abs(a[1]) + Math.abs(b[0]) + Math.abs(b[1]) +
      Math.abs(c[0]) + Math.abs(c[1]) + Math.abs(p[0]) + Math.abs(p[1]),
  );
  const d1 = triArea2(a, b, p) * sign;
  const d2 = triArea2(b, c, p) * sign;
  const d3 = triArea2(c, a, p) * sign;
  return d1 >= -epsilon && d2 >= -epsilon && d3 >= -epsilon;
}

/** Closest point on a line segment to `p`, with its parameter and distance. */
export function closestPointOnSegment(
  p: CrowdPoint,
  a: CrowdPoint,
  b: CrowdPoint,
): { point: CrowdPoint; t: number; distance: number } {
  const abx = b[0] - a[0];
  const aby = b[1] - a[1];
  const lengthSq = abx * abx + aby * aby;
  let t = 0;
  if (lengthSq > 0) {
    t = ((p[0] - a[0]) * abx + (p[1] - a[1]) * aby) / lengthSq;
    t = t < 0 ? 0 : t > 1 ? 1 : t;
  }
  const point: CrowdPoint = [a[0] + abx * t, a[1] + aby * t];
  return { point, t, distance: distance2D(p, point) };
}

/** Total length of a polyline. */
export function polylineLength(path: readonly CrowdPoint[]): number {
  let total = 0;
  for (let i = 1; i < path.length; i++) {
    total += distance2D(path[i - 1] as CrowdPoint, path[i] as CrowdPoint);
  }
  return total;
}

/** Minimum distance from `p` to any segment of the polyline. */
export function distancePointToPolyline(
  p: CrowdPoint,
  path: readonly CrowdPoint[],
): number {
  if (path.length === 0) {
    return Number.POSITIVE_INFINITY;
  }
  if (path.length === 1) {
    return distance2D(p, path[0] as CrowdPoint);
  }
  let best = Number.POSITIVE_INFINITY;
  for (let i = 1; i < path.length; i++) {
    const distance = closestPointOnSegment(
      p,
      path[i - 1] as CrowdPoint,
      path[i] as CrowdPoint,
    ).distance;
    if (distance < best) {
      best = distance;
    }
  }
  return best;
}

/** Unit vector from `a` to `b`; returns [0, 0] for coincident points. */
export function unitDirection(a: CrowdPoint, b: CrowdPoint): CrowdPoint {
  const dx = b[0] - a[0];
  const dy = b[1] - a[1];
  const length = Math.sqrt(dx * dx + dy * dy);
  if (length === 0) {
    return [0, 0];
  }
  return [dx / length, dy / length];
}

/** Clamps a vector to a maximum Euclidean norm. */
export function clampLength(v: CrowdPoint, maxLength: number): CrowdPoint {
  const length = Math.sqrt(v[0] * v[0] + v[1] * v[1]);
  if (length <= maxLength || length === 0) {
    return [v[0], v[1]];
  }
  const scale = maxLength / length;
  return [v[0] * scale, v[1] * scale];
}

/**
 * Simple Stupid Funnel (string-pulling) through an ordered portal sequence.
 * Each portal is `[left, right]` as seen in the direction of travel. Returns the
 * shortest polyline from `start` to `goal` inside the corridor.
 */
export function funnelPath(
  start: CrowdPoint,
  goal: CrowdPoint,
  portals: ReadonlyArray<readonly [CrowdPoint, CrowdPoint]>,
): CrowdPoint[] {
  const path: CrowdPoint[] = [[start[0], start[1]]];
  let apex: CrowdPoint = start;
  let left: CrowdPoint = start;
  let right: CrowdPoint = start;
  let apexIndex = 0;
  let leftIndex = 0;
  let rightIndex = 0;
  const points: Array<readonly [CrowdPoint, CrowdPoint]> = [
    ...portals,
    [[goal[0], goal[1]], [goal[0], goal[1]]],
  ];
  let i = 0;
  while (i < points.length) {
    const portal = points[i] as readonly [CrowdPoint, CrowdPoint];
    const leftPoint = portal[0];
    const rightPoint = portal[1];
    // Tighten the right side of the funnel.
    if (triArea2(apex, right, rightPoint) <= 0) {
      if (
        samePoint2D(apex, right) ||
        triArea2(apex, left, rightPoint) > 0
      ) {
        right = rightPoint;
        rightIndex = i;
      } else {
        path.push([left[0], left[1]]);
        apex = left;
        apexIndex = leftIndex;
        left = apex;
        right = apex;
        leftIndex = apexIndex;
        rightIndex = apexIndex;
        i = apexIndex + 1;
        continue;
      }
    }
    // Tighten the left side of the funnel.
    if (triArea2(apex, left, leftPoint) >= 0) {
      if (
        samePoint2D(apex, left) ||
        triArea2(apex, right, leftPoint) < 0
      ) {
        left = leftPoint;
        leftIndex = i;
      } else {
        path.push([right[0], right[1]]);
        apex = right;
        apexIndex = rightIndex;
        left = apex;
        right = apex;
        leftIndex = apexIndex;
        rightIndex = apexIndex;
        i = apexIndex + 1;
        continue;
      }
    }
    i++;
  }
  const last = path[path.length - 1] as CrowdPoint;
  if (!samePoint2D(last, goal)) {
    path.push([goal[0], goal[1]]);
  }
  return path;
}

/** O(1): exact coordinate equality. */
export function samePoint2D(a: CrowdPoint, b: CrowdPoint): boolean {
  return a[0] === b[0] && a[1] === b[1];
}

/** Deterministic integer key for a point used to weld shared triangle vertices. */
export function pointWeldKey(point: CrowdPoint): string {
  const scale = 1e9;
  return `${Math.round(point[0] * scale)},${Math.round(point[1] * scale)}`;
}

/** Deterministic canonical key for an undirected segment. */
export function segmentWeldKey(a: CrowdPoint, b: CrowdPoint): string {
  const ka = pointWeldKey(a);
  const kb = pointWeldKey(b);
  return ka < kb ? `${ka}|${kb}` : `${kb}|${ka}`;
}

/** O(1): reads and validates a segment `[a, b]`. */
export function readCrowdSegment(value: unknown, name = "segment"): CrowdSegment {
  if (!Array.isArray(value) || value.length !== 2) {
    throw new TypeError(`${name} must be a pair of endpoints`);
  }
  return [
    readCrowdPoint(value[0], `${name}[0]`),
    readCrowdPoint(value[1], `${name}[1]`),
  ];
}

/** O(1): signed area of a closed ring. */
export function ringSignedArea(ring: readonly CrowdPoint[]): number {
  let sum = 0;
  for (let i = 0; i < ring.length; i++) {
    const a = ring[i] as CrowdPoint;
    const b = ring[(i + 1) % ring.length] as CrowdPoint;
    sum += a[0] * b[1] - b[0] * a[1];
  }
  return sum / 2;
}

/** O(n): average of a set of points. */
export function ringCentroid(ring: readonly CrowdPoint[]): CrowdPoint {
  if (ring.length === 0) {
    return [0, 0];
  }
  let x = 0;
  let y = 0;
  for (const point of ring) {
    x += point[0];
    y += point[1];
  }
  return [x / ring.length, y / ring.length];
}
