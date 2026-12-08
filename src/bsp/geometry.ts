import type { Point } from "../core/index.ts";

import type { Classification, Plane, Polygon } from "./types.ts";

/** Smallest supported polygon dimension. */
export const MIN_DIMENSIONS = 2;

/** Default relative coplanarity tolerance. */
export const DEFAULT_EPSILON = 1e-9;

/**
 * Relative rounding allowance. Floating-point evaluation of `dot(normal, p) + offset` (and of the
 * cut points `splitPolygon` creates) is only accurate to a few ulps of the magnitudes involved, so
 * every tolerance includes `ROUNDING_SLACK · magnitude` on top of the caller's `epsilon`. Even
 * `epsilon: 0` therefore accepts points that lie on a plane up to rounding.
 */
export const ROUNDING_SLACK = 1e-12;

/**
 * Size of a polygon for tolerance purposes. `extent` is the largest axis-aligned side of its
 * bounding box (translation invariant); `magnitude` is the largest absolute coordinate or plane
 * offset (what floating-point rounding is relative to).
 */
export interface PolygonScale {
  extent: number;
  magnitude: number;
}

/** O(v·d): the extent and magnitude of a polygon (see `PolygonScale`). */
export function polygonScale(polygon: Polygon): PolygonScale {
  let magnitude = Math.abs(polygon.plane.offset);
  let extent = 0;
  const first = polygon.vertices[0] as Point;
  for (let axis = 0; axis < first.length; axis++) {
    let lo = first[axis] as number;
    let hi = lo;
    for (const vertex of polygon.vertices) {
      const coordinate = vertex[axis] as number;
      if (coordinate < lo) {
        lo = coordinate;
      } else if (coordinate > hi) {
        hi = coordinate;
      }
    }
    extent = Math.max(extent, hi - lo);
    magnitude = Math.max(magnitude, Math.abs(lo), Math.abs(hi));
  }
  return { extent, magnitude };
}

/** O(1): the larger of two scales, component-wise. */
export function maxScale(a: PolygonScale, b: PolygonScale): PolygonScale {
  return {
    extent: Math.max(a.extent, b.extent),
    magnitude: Math.max(a.magnitude, b.magnitude),
  };
}

/**
 * O(1): the polygon tolerance `epsilon · extent + ROUNDING_SLACK · magnitude`. `epsilon` is
 * therefore relative to the polygon's size, not to its distance from the origin: translating the
 * geometry (even by 1e9) or scaling it uniformly does not change which tests pass, down to the
 * rounding allowance.
 */
export function scaleTolerance(scale: PolygonScale, epsilon: number): number {
  return epsilon * scale.extent + ROUNDING_SLACK * scale.magnitude;
}

/**
 * O(d): side of `point` relative to `plane` under the tolerance `tolerance + ROUNDING_SLACK ·
 * max(|offset|, max_i |point_i|)`: 1 front, -1 back, 0 on the plane. `tolerance` is the
 * size-relative part (see `scaleTolerance`); the rounding part covers the evaluation itself.
 */
export function pointSide(
  plane: Plane,
  point: Point,
  tolerance: number,
): -1 | 0 | 1 {
  const distance = signedDistance(plane, point);
  let scale = Math.abs(plane.offset);
  for (let index = 0; index < point.length; index++) {
    const magnitude = Math.abs(point[index] as number);
    if (magnitude > scale) {
      scale = magnitude;
    }
  }
  const limit = tolerance + ROUNDING_SLACK * scale;
  if (distance > limit) {
    return 1;
  }
  if (distance < -limit) {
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
 * O(v·d): true when the vertices collapse to fewer than three distinct points under `tolerance`,
 * or all lie within `tolerance` of the line through the first vertex and the vertex farthest from
 * it.
 */
function isDegenerate(vertices: ReadonlyArray<Point>, tolerance: number): boolean {
  const cleaned = cleanVertices(vertices.map((vertex) => [...vertex]), tolerance);
  if (cleaned === undefined) {
    return true;
  }
  const origin = cleaned[0] as Point;
  const relative = cleaned.map((vertex) =>
    vertex.map((coordinate, axis) => coordinate - (origin[axis] as number)),
  );
  let far: number[] = relative[0] as number[];
  let farLength = 0;
  for (const vector of relative) {
    const length = Math.hypot(...vector);
    if (length > farLength) {
      farLength = length;
      far = vector;
    }
  }
  if (farLength <= tolerance) {
    return true;
  }
  const direction = far.map((coordinate) => coordinate / farLength);
  for (const vector of relative) {
    const along = dot(vector, direction);
    const off = Math.hypot(
      ...vector.map((coordinate, axis) => coordinate - along * (direction[axis] as number)),
    );
    if (off > tolerance) {
      return false;
    }
  }
  return true;
}

/**
 * O(v·d): validates and copies a polygon. The supporting plane is normalized; vertices keep their
 * order and `data` is copied by reference. Every vertex must lie on the plane within the polygon
 * tolerance `epsilon · extent + ROUNDING_SLACK · magnitude` (see `scaleTolerance`); an off-plane
 * vertex throws `TypeError`. A degenerate polygon — fewer than three distinct vertices, or all
 * vertices on one line, within the same tolerance — also throws `TypeError`, because it has no
 * area and could vanish entirely when split.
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
  const result: Polygon = { vertices, plane };
  const tolerance = scaleTolerance(polygonScale(result), epsilon);
  for (let index = 0; index < vertices.length; index++) {
    if (pointSide(plane, vertices[index] as number[], tolerance) !== 0) {
      throw new TypeError(
        `${name}.vertices[${index}] does not lie on ${name}.plane`,
      );
    }
  }
  if (isDegenerate(vertices, tolerance)) {
    throw new TypeError(
      `${name} is degenerate: its vertices do not span an area`,
    );
  }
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
 * O(v·d): classification of a polygon against a plane. A vertex is on the plane when its distance
 * is within `pointSide`'s limit for the polygon tolerance `scaleTolerance(scale, epsilon)`, so
 * `epsilon` is relative to the polygon's size. `scale` defaults to the polygon's own scale;
 * callers classifying fragments pass the scale of the polygon they were cut from, so a fragment
 * is judged with the same tolerance as its source. The polygon spans when it has vertices
 * strictly on both sides.
 */
export function classifyPolygon(
  polygon: Polygon,
  plane: Plane,
  epsilon: number,
  scale: PolygonScale = polygonScale(polygon),
): Classification {
  const tolerance = scaleTolerance(scale, epsilon);
  let front = false;
  let back = false;
  for (const vertex of polygon.vertices) {
    const side = pointSide(plane, vertex, tolerance);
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

/** O(d): true when two vertices are within the absolute `tolerance` of each other. */
function verticesCoincide(a: Point, b: Point, tolerance: number): boolean {
  let squared = 0;
  for (let axis = 0; axis < a.length; axis++) {
    const difference = (a[axis] as number) - (b[axis] as number);
    squared += difference * difference;
  }
  return squared <= tolerance * tolerance;
}

/** O(v·d): removes consecutive duplicate vertices and returns `undefined` below three vertices. */
function cleanVertices(vertices: number[][], tolerance: number): number[][] | undefined {
  if (vertices.length === 0) {
    return undefined;
  }
  const cleaned: number[][] = [];
  for (const vertex of vertices) {
    const previous = cleaned[cleaned.length - 1];
    if (previous !== undefined && verticesCoincide(vertex, previous, tolerance)) {
      continue;
    }
    cleaned.push(vertex);
  }
  while (
    cleaned.length >= 2 &&
    verticesCoincide(
      cleaned[0] as number[],
      cleaned[cleaned.length - 1] as number[],
      tolerance,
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
  tolerance: number,
): Polygon | undefined {
  const cleaned = cleanVertices(vertices, tolerance);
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
 * splitting plane. Side tests and the collapse of near-coincident cut vertices use the tolerance
 * of `scale` (the polygon's own scale by default; see `classifyPolygon`).
 */
export function splitPolygon(
  polygon: Polygon,
  plane: Plane,
  epsilon: number,
  scale: PolygonScale = polygonScale(polygon),
): PolygonSplit {
  const tolerance = scaleTolerance(scale, epsilon);
  const classification = classifyPolygon(polygon, plane, epsilon, scale);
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
    const currentSide = pointSide(plane, current, tolerance);
    const nextSide = pointSide(plane, next, tolerance);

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

  const front = makeFragment(polygon, frontVertices, tolerance);
  const back = makeFragment(polygon, backVertices, tolerance);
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
