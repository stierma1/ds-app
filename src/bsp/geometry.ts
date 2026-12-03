import type { Point } from "../core/index.ts";

import type { Classification, Plane, Polygon } from "./types.ts";

/** Smallest supported polygon dimension. */
export const MIN_DIMENSIONS = 2;

/** Default relative coplanarity tolerance. */
export const DEFAULT_EPSILON = 1e-9;

/**
 * Relative floor applied to every tolerance. Floating-point evaluation of `dot(normal, p) +
 * offset` is only accurate to a few ulps of `max(|offset|, |p|)`, so even `epsilon: 0` accepts
 * points that lie on a plane up to rounding.
 */
export const ROUNDING_SLACK = 1e-12;

/**
 * O(d): the single tolerance used for every plane test. A point is on `plane` when
 * `|signedDistance(plane, point)| <= planeTolerance(plane, point, epsilon)`, where the tolerance is
 * `max(epsilon, ROUNDING_SLACK) · max(|offset|, max_i |point_i|)`. Scaling by the magnitudes that
 * enter the distance makes `epsilon` relative, so classification behaves the same at 1e-10 and at
 * 1e8.
 */
export function planeTolerance(
  plane: Plane,
  point: Point,
  epsilon: number,
): number {
  let scale = Math.abs(plane.offset);
  for (let index = 0; index < point.length; index++) {
    const magnitude = Math.abs(point[index] as number);
    if (magnitude > scale) {
      scale = magnitude;
    }
  }
  return Math.max(epsilon, ROUNDING_SLACK) * scale;
}

/**
 * O(d): side of `point` relative to `plane` under `planeTolerance`: 1 front, -1 back, 0 on the
 * plane.
 */
export function pointSide(
  plane: Plane,
  point: Point,
  epsilon: number,
): -1 | 0 | 1 {
  const distance = signedDistance(plane, point);
  const tolerance = planeTolerance(plane, point, epsilon);
  if (distance > tolerance) {
    return 1;
  }
  if (distance < -tolerance) {
    return -1;
  }
  return 0;
}

/** O(d): true when two planes have bit-identical normals and offsets. */
export function samePlane(a: Plane, b: Plane): boolean {
  if (a === b) {
    return true;
  }
  if (a.offset !== b.offset || a.normal.length !== b.normal.length) {
    return false;
  }
  for (let index = 0; index < a.normal.length; index++) {
    if (a.normal[index] !== b.normal[index]) {
      return false;
    }
  }
  return true;
}

/** O(d): validates a point of a known dimension and returns a defensive copy. */
export function validatePoint(
  point: unknown,
  dimensions: number,
  name = "point",
): number[] {
  if (!Array.isArray(point)) {
    throw new TypeError(`${name} must be an array of ${dimensions} finite numbers`);
  }
  if (point.length !== dimensions) {
    throw new RangeError(`${name} must have ${dimensions} dimensions`);
  }
  const copy = new Array<number>(dimensions);
  for (let index = 0; index < dimensions; index++) {
    const coordinate = point[index];
    if (typeof coordinate !== "number" || !Number.isFinite(coordinate)) {
      throw new TypeError(`${name}[${index}] must be a finite number`);
    }
    copy[index] = coordinate;
  }
  return copy;
}

/** O(length): validates a point whose dimension is not known yet. */
function validateFreePoint(point: unknown, name: string): number[] {
  if (!Array.isArray(point) || point.length < MIN_DIMENSIONS) {
    throw new TypeError(
      `${name} must be an array of at least ${MIN_DIMENSIONS} finite numbers`,
    );
  }
  const copy = new Array<number>(point.length);
  for (let index = 0; index < point.length; index++) {
    const coordinate = point[index];
    if (typeof coordinate !== "number" || !Number.isFinite(coordinate)) {
      throw new TypeError(`${name}[${index}] must be a finite number`);
    }
    copy[index] = coordinate;
  }
  return copy;
}

/** O(d): true when two points have the same dimension and coordinates. */
export function pointsEqual(a: Point, b: Point): boolean {
  if (a.length !== b.length) {
    return false;
  }
  for (let index = 0; index < a.length; index++) {
    if (a[index] !== b[index]) {
      return false;
    }
  }
  return true;
}

/**
 * O(d): normalizes a plane to unit normal length. Coordinates are scaled by the largest component
 * first, so very large and very small normals do not overflow or underflow while normalizing.
 */
export function normalizePlane(
  plane: unknown,
  dimensions: number,
  name = "plane",
): Plane {
  if (plane === null || typeof plane !== "object" || Array.isArray(plane)) {
    throw new TypeError(`${name} must be an object with normal and offset`);
  }
  const record = plane as { normal?: unknown; offset?: unknown };
  const raw = validatePoint(record.normal, dimensions, `${name}.normal`);
  const offset = record.offset;
  if (typeof offset !== "number" || !Number.isFinite(offset)) {
    throw new TypeError(`${name}.offset must be a finite number`);
  }
  let scale = 0;
  for (const coordinate of raw) {
    scale = Math.max(scale, Math.abs(coordinate));
  }
  if (scale === 0) {
    throw new TypeError(`${name}.normal must not be the zero vector`);
  }
  const scaled = raw.map((coordinate) => coordinate / scale);
  const length = Math.hypot(...scaled);
  const normal = scaled.map((coordinate) => coordinate / length);
  return { normal, offset: offset / scale / length };
}

/** O(1): true when the plane normal is unit length within floating-point tolerance. */
export function planeIsNormalized(plane: Plane): boolean {
  if (!Array.isArray(plane.normal)) {
    return false;
  }
  const length = Math.hypot(...plane.normal);
  return Number.isFinite(length) && Math.abs(length - 1) <= 1e-9;
}

/** O(d): signed distance from `point` to `plane`. */
export function signedDistance(plane: Plane, point: Point): number {
  let sum = plane.offset;
  for (let index = 0; index < plane.normal.length; index++) {
    sum += (plane.normal[index] as number) * (point[index] as number);
  }
  return sum;
}

/** O(d): dot product of two vectors. */
export function dot(a: Point, b: Point): number {
  let sum = 0;
  for (let index = 0; index < a.length; index++) {
    sum += (a[index] as number) * (b[index] as number);
  }
  return sum;
}

/**
 * O(v·d): validates and copies a polygon. The supporting plane is normalized; vertices keep their
 * order and `data` is copied by reference. Every vertex must lie on the plane within
 * `planeTolerance(plane, vertex, epsilon)`; an off-plane vertex throws `TypeError`.
 */
export function normalizePolygon(
  polygon: unknown,
  dimensions: number,
  name = "polygon",
  epsilon = DEFAULT_EPSILON,
): Polygon {
  if (
    polygon === null ||
    typeof polygon !== "object" ||
    Array.isArray(polygon)
  ) {
    throw new TypeError(`${name} must be an object`);
  }
  const record = polygon as {
    vertices?: unknown;
    plane?: unknown;
    data?: unknown;
  };
  if (!Array.isArray(record.vertices) || record.vertices.length < 3) {
    throw new TypeError(`${name}.vertices must contain at least three points`);
  }
  const vertices: number[][] = [];
  for (let index = 0; index < record.vertices.length; index++) {
    vertices.push(
      validatePoint(
        record.vertices[index],
        dimensions,
        `${name}.vertices[${index}]`,
      ),
    );
  }
  const plane = normalizePlane(record.plane, dimensions, `${name}.plane`);
  for (let index = 0; index < vertices.length; index++) {
    if (pointSide(plane, vertices[index] as number[], epsilon) !== 0) {
      throw new TypeError(
        `${name}.vertices[${index}] does not lie on ${name}.plane`,
      );
    }
  }
  const result: Polygon = { vertices, plane };
  if (record.data !== undefined) {
    result.data = record.data;
  }
  return result;
}

/** O(1): dimension inferred from a validated polygon's first vertex. */
export function polygonDimensions(polygon: Polygon): number {
  return (polygon.vertices[0] as Point).length;
}

/** O(1): validates a point for an empty tree, where no dimension is fixed yet. */
export function validateFreeQueryPoint(point: unknown, name = "point"): number[] {
  return validateFreePoint(point, name);
}

/** O(v): deep-copies a validated polygon. */
export function clonePolygon(polygon: Polygon): Polygon {
  const result: Polygon = {
    vertices: polygon.vertices.map((vertex) => [...vertex]),
    plane: {
      normal: [...polygon.plane.normal],
      offset: polygon.plane.offset,
    },
  };
  if (polygon.data !== undefined) {
    result.data = polygon.data;
  }
  return result;
}

/**
 * O(v·d): classification of a polygon against a plane. A vertex within
 * `planeTolerance(plane, vertex, epsilon)` of the plane is coplanar, so `epsilon` is relative to
 * the coordinate magnitude; the polygon spans when it has vertices strictly on both sides.
 */
export function classifyPolygon(
  polygon: Polygon,
  plane: Plane,
  epsilon: number,
): Classification {
  let front = false;
  let back = false;
  for (const vertex of polygon.vertices) {
    const side = pointSide(plane, vertex, epsilon);
    if (side > 0) {
      front = true;
    } else if (side < 0) {
      back = true;
    }
    if (front && back) {
      return "spanning";
    }
  }
  if (front) {
    return "front";
  }
  if (back) {
    return "back";
  }
  return "coplanar";
}

/**
 * O(d): true when two vertices coincide within the relative tolerance
 * `max(epsilon, ROUNDING_SLACK) · max_i(|a_i|, |b_i|)`.
 */
function verticesCoincide(a: Point, b: Point, epsilon: number): boolean {
  let scale = 0;
  let squared = 0;
  for (let axis = 0; axis < a.length; axis++) {
    const x = a[axis] as number;
    const y = b[axis] as number;
    scale = Math.max(scale, Math.abs(x), Math.abs(y));
    const difference = x - y;
    squared += difference * difference;
  }
  const tolerance = Math.max(epsilon, ROUNDING_SLACK) * scale;
  return squared <= tolerance * tolerance;
}

/** O(v·d): removes consecutive duplicate vertices and returns `undefined` below three vertices. */
function cleanVertices(vertices: number[][], epsilon: number): number[][] | undefined {
  if (vertices.length === 0) {
    return undefined;
  }
  const cleaned: number[][] = [];
  for (const vertex of vertices) {
    const previous = cleaned[cleaned.length - 1];
    if (previous !== undefined && verticesCoincide(vertex, previous, epsilon)) {
      continue;
    }
    cleaned.push(vertex);
  }
  while (
    cleaned.length >= 2 &&
    verticesCoincide(
      cleaned[0] as number[],
      cleaned[cleaned.length - 1] as number[],
      epsilon,
    )
  ) {
    cleaned.pop();
  }
  return cleaned.length >= 3 ? cleaned : undefined;
}

/** O(1): a polygon sharing `plane` and `data` with the source. */
function makeFragment(
  source: Polygon,
  vertices: number[][],
  epsilon: number,
): Polygon | undefined {
  const cleaned = cleanVertices(vertices, epsilon);
  if (cleaned === undefined) {
    return undefined;
  }
  const result: Polygon = {
    vertices: cleaned,
    plane: {
      normal: [...source.plane.normal],
      offset: source.plane.offset,
    },
  };
  if (source.data !== undefined) {
    result.data = source.data;
  }
  return result;
}

/**
 * Result of splitting a polygon by a plane. `front` and `back` are both present only for a
 * `spanning` polygon whose two pieces survive vertex cleanup; `front` alone accompanies `front`,
 * `back` alone accompanies `back`, and `coplanarFront` accompanies `coplanar`.
 */
export interface PolygonSplit {
  classification: Classification;
  front?: Polygon;
  back?: Polygon;
  /** Orientation of a coplanar polygon relative to the splitting plane. */
  coplanarFront?: boolean;
}

/**
 * O(v·d): splits a convex polygon by a plane. Spanning polygons produce front and back fragments
 * in the source plane; coplanar polygons report whether their normals point the same way as the
 * splitting plane.
 */
export function splitPolygon(
  polygon: Polygon,
  plane: Plane,
  epsilon: number,
): PolygonSplit {
  const classification = classifyPolygon(polygon, plane, epsilon);
  if (classification === "coplanar") {
    return {
      classification,
      coplanarFront: dot(polygon.plane.normal, plane.normal) >= 0,
    };
  }
  if (classification === "front") {
    return { classification, front: polygon };
  }
  if (classification === "back") {
    return { classification, back: polygon };
  }

  const frontVertices: number[][] = [];
  const backVertices: number[][] = [];
  const vertices = polygon.vertices;
  for (let index = 0; index < vertices.length; index++) {
    const current = vertices[index] as Point;
    const next = vertices[(index + 1) % vertices.length] as Point;
    const currentDistance = signedDistance(plane, current);
    const nextDistance = signedDistance(plane, next);
    const currentSide = pointSide(plane, current, epsilon);
    const nextSide = pointSide(plane, next, epsilon);

    if (currentSide >= 0) {
      frontVertices.push([...current]);
    }
    if (currentSide <= 0) {
      backVertices.push([...current]);
    }
    if (currentSide * nextSide < 0) {
      const t = currentDistance / (currentDistance - nextDistance);
      const intersection = current.map(
        (coordinate, axis) =>
          coordinate + ((next[axis] as number) - coordinate) * t,
      );
      frontVertices.push(intersection);
      backVertices.push([...intersection]);
    }
  }

  const front = makeFragment(polygon, frontVertices, epsilon);
  const back = makeFragment(polygon, backVertices, epsilon);
  return {
    classification,
    ...(front === undefined ? {} : { front }),
    ...(back === undefined ? {} : { back }),
  };
}

/** O(v): squared length of the polygon's longest edge. */
export function longestEdgeSquared(polygon: Polygon): number {
  let longest = 0;
  const vertices = polygon.vertices;
  for (let index = 0; index < vertices.length; index++) {
    const current = vertices[index] as Point;
    const next = vertices[(index + 1) % vertices.length] as Point;
    let squared = 0;
    for (let axis = 0; axis < current.length; axis++) {
      const difference =
        (current[axis] as number) - (next[axis] as number);
      squared += difference * difference;
    }
    longest = Math.max(longest, squared);
  }
  return longest;
}

/** O(d): signed distance from a point to a plane, exposed for tests and callers. */
export function planeDistance(plane: Plane, point: Point): number {
  return signedDistance(plane, point);
}
