import type { RoutePoint } from "./types.ts";

const EARTH_RADIUS_M = 6_371_008.8;
const DEG = Math.PI / 180;

/** O(1): validates a `[lon, lat]` point and returns a defensive copy. */
export function normalizePoint(value: unknown, name = "point"): RoutePoint {
  if (!Array.isArray(value) || value.length !== 2) {
    throw new TypeError(`${name} must be a [longitude, latitude] pair`);
  }
  const lon = value[0];
  const lat = value[1];
  if (
    typeof lon !== "number" ||
    typeof lat !== "number" ||
    !Number.isFinite(lon) ||
    !Number.isFinite(lat)
  ) {
    throw new TypeError(`${name} must contain finite numbers`);
  }
  return [
    Object.is(lon, -0) ? 0 : lon,
    Object.is(lat, -0) ? 0 : lat,
  ];
}

/** O(1): validates an existing point without copying when possible. */
export function pointOf(value: unknown, name = "point"): RoutePoint {
  return normalizePoint(value, name);
}

/** O(1): great-circle distance in metres between two longitude/latitude points. */
export function greatCircleDistance(a: RoutePoint, b: RoutePoint): number {
  if (a[0] === b[0] && a[1] === b[1]) {
    return 0;
  }
  const lat1 = a[1] * DEG;
  const lat2 = b[1] * DEG;
  const dLat = lat2 - lat1;
  const dLon = (b[0] - a[0]) * DEG;
  const sinLat = Math.sin(dLat / 2);
  const sinLon = Math.sin(dLon / 2);
  const h =
    sinLat * sinLat +
    Math.cos(lat1) * Math.cos(lat2) * sinLon * sinLon;
  const c = 2 * Math.atan2(Math.sqrt(h), Math.sqrt(Math.max(0, 1 - h)));
  return EARTH_RADIUS_M * c;
}

/** O(1): linear interpolation between two coordinates at fraction `t`. */
export function interpolatePoint(
  a: RoutePoint,
  b: RoutePoint,
  t: number,
): RoutePoint {
  if (t <= 0 || a === b) {
    return [a[0], a[1]];
  }
  if (t >= 1) {
    return [b[0], b[1]];
  }
  return [
    a[0] + (b[0] - a[0]) * t,
    a[1] + (b[1] - a[1]) * t,
  ];
}

/** O(1): `[lon, lat]` axis-aligned bounds of a segment. */
export function segmentBounds(
  a: RoutePoint,
  b: RoutePoint,
): { readonly min: RoutePoint; readonly max: RoutePoint } {
  return {
    min: [Math.min(a[0], b[0]), Math.min(a[1], b[1])],
    max: [Math.max(a[0], b[0]), Math.max(a[1], b[1])],
  };
}

/** Result of projecting a point onto a geographic segment. */
export interface ProjectionResult {
  readonly fraction: number;
  readonly point: RoutePoint;
  readonly distance: number;
}

/**
 * O(1): projects `point` onto segment `a -> b` in a local equirectangular plane around the
 * segment. Returns the clamped fraction, the projected coordinate, and the great-circle
 * distance from the query point to the projection.
 */
export function projectPointToSegment(
  point: RoutePoint,
  a: RoutePoint,
  b: RoutePoint,
): ProjectionResult {
  if (a[0] === b[0] && a[1] === b[1]) {
    return {
      fraction: 0,
      point: [a[0], a[1]],
      distance: greatCircleDistance(point, a),
    };
  }
  const referenceLat = ((a[1] + b[1] + point[1]) / 3) * DEG;
  const scaleX = EARTH_RADIUS_M * DEG * Math.cos(referenceLat);
  const scaleY = EARTH_RADIUS_M * DEG;
  const ax = 0;
  const ay = 0;
  const bx = (b[0] - a[0]) * scaleX;
  const by = (b[1] - a[1]) * scaleY;
  const px = (point[0] - a[0]) * scaleX;
  const py = (point[1] - a[1]) * scaleY;
  const dx = bx - ax;
  const dy = by - ay;
  const lengthSquared = dx * dx + dy * dy;
  let fraction = lengthSquared === 0 ? 0 : ((px - ax) * dx + (py - ay) * dy) / lengthSquared;
  if (fraction < 0) {
    fraction = 0;
  } else if (fraction > 1) {
    fraction = 1;
  }
  const projected = interpolatePoint(a, b, fraction);
  return {
    fraction,
    point: projected,
    distance: greatCircleDistance(point, projected),
  };
}

/** O(n): great-circle length of a polyline. */
export function polylineLength(points: readonly RoutePoint[]): number {
  let total = 0;
  for (let index = 1; index < points.length; index++) {
    total += greatCircleDistance(points[index - 1] as RoutePoint, points[index] as RoutePoint);
  }
  return total;
}

/** O(n log n): convex hull (monotone chain) of 2-D coordinates, closed when 3+ points. */
export function convexHullRing(points: Iterable<RoutePoint>): RoutePoint[] {
  const unique = new Map<string, RoutePoint>();
  for (const point of points) {
    const key = `${point[0]},${point[1]}`;
    if (!unique.has(key)) {
      unique.set(key, [point[0], point[1]]);
    }
  }
  const sorted = [...unique.values()].sort((a, b) =>
    a[0] === b[0] ? a[1] - b[1] : a[0] - b[0]
  );
  if (sorted.length <= 1) {
    return sorted;
  }
  const cross = (o: RoutePoint, a: RoutePoint, b: RoutePoint): number =>
    (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]);
  const lower: RoutePoint[] = [];
  for (const point of sorted) {
    while (lower.length >= 2) {
      const a = lower[lower.length - 2] as RoutePoint;
      const b = lower[lower.length - 1] as RoutePoint;
      if (cross(a, b, point) > 0) {
        break;
      }
      lower.pop();
    }
    lower.push(point);
  }
  const upper: RoutePoint[] = [];
  for (let index = sorted.length - 1; index >= 0; index--) {
    const point = sorted[index] as RoutePoint;
    while (upper.length >= 2) {
      const a = upper[upper.length - 2] as RoutePoint;
      const b = upper[upper.length - 1] as RoutePoint;
      if (cross(a, b, point) > 0) {
        break;
      }
      upper.pop();
    }
    upper.push(point);
  }
  lower.pop();
  upper.pop();
  const hull = lower.concat(upper);
  if (hull.length >= 3) {
    hull.push([hull[0][0], hull[0][1]]);
  }
  return hull;
}

/** O(1): linear interpolation between two numeric arrays/ranges. */
export function clampFraction(value: number): number {
  if (!Number.isFinite(value)) {
    return 0;
  }
  if (value < 0) {
    return 0;
  }
  if (value > 1) {
    return 1;
  }
  return value;
}

/** O(1): twice signed area of a ring; useful for validation. */
export function ringSignedArea(ring: readonly RoutePoint[]): number {
  let area = 0;
  for (let index = 0; index < ring.length; index++) {
    const a = ring[index] as RoutePoint;
    const b = ring[(index + 1) % ring.length] as RoutePoint;
    area += a[0] * b[1] - b[0] * a[1];
  }
  return area / 2;
}
