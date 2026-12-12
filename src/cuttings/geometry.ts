import type { Point } from "../core/index.ts";
import type { Hyperplane } from "./types.ts";

/** Supported spatial dimensions. The constructions are written for 2D and 3D. */
export type Dimension = 2 | 3;

/** A mutable coordinate vector used while building cells. */
export type Vector = number[];

export function assertDimension(dimensions: number): asserts dimensions is Dimension {
  if (dimensions !== 2 && dimensions !== 3) {
    throw new RangeError("cuttings support 2 and 3 dimensions");
  }
}

export function readPoint(
  point: Point | readonly number[],
  dimensions: number,
  name = "point",
): Vector {
  if (!Array.isArray(point) || point.length !== dimensions) {
    throw new TypeError(`${name} must have ${dimensions} coordinates`);
  }
  const copy: Vector = new Array(dimensions);
  for (let axis = 0; axis < dimensions; axis++) {
    const value = point[axis];
    if (typeof value !== "number" || !Number.isFinite(value)) {
      throw new TypeError(`${name}[${axis}] must be a finite number`);
    }
    copy[axis] = value;
  }
  return copy;
}

export function readHyperplane(hyperplane: Hyperplane, dimensions: number): Hyperplane {
  if (
    hyperplane === null ||
    typeof hyperplane !== "object" ||
    !Array.isArray(hyperplane.normal)
  ) {
    throw new TypeError("hyperplane must have a normal vector and an offset");
  }
  const normal = readPoint(hyperplane.normal, dimensions, "hyperplane.normal");
  const offset = hyperplane.offset;
  if (typeof offset !== "number" || !Number.isFinite(offset)) {
    throw new TypeError("hyperplane.offset must be a finite number");
  }
  let squared = 0;
  for (const value of normal) {
    squared += value * value;
  }
  if (squared === 0) {
    throw new RangeError("hyperplane normal must be non-zero");
  }
  return { normal, offset };
}

export function dot(a: readonly number[], b: readonly number[]): number {
  let sum = 0;
  for (let index = 0; index < a.length; index++) {
    sum += a[index] * b[index];
  }
  return sum;
}

export function sub(a: readonly number[], b: readonly number[]): Vector {
  const result: Vector = new Array(a.length);
  for (let index = 0; index < a.length; index++) {
    result[index] = a[index] - b[index];
  }
  return result;
}

export function add(a: readonly number[], b: readonly number[]): Vector {
  const result: Vector = new Array(a.length);
  for (let index = 0; index < a.length; index++) {
    result[index] = a[index] + b[index];
  }
  return result;
}

export function scale(vector: readonly number[], factor: number): Vector {
  const result: Vector = new Array(vector.length);
  for (let index = 0; index < vector.length; index++) {
    result[index] = vector[index] * factor;
  }
  return result;
}

export function lerp(a: readonly number[], b: readonly number[], t: number): Vector {
  const result: Vector = new Array(a.length);
  for (let index = 0; index < a.length; index++) {
    result[index] = a[index] + (b[index] - a[index]) * t;
  }
  return result;
}

export function cross2(a: readonly number[], b: readonly number[]): number {
  return a[0] * b[1] - a[1] * b[0];
}

export function cross3(a: readonly number[], b: readonly number[]): Vector {
  return [
    a[1] * b[2] - a[2] * b[1],
    a[2] * b[0] - a[0] * b[2],
    a[0] * b[1] - a[1] * b[0],
  ];
}

export function determinant3(a: readonly number[], b: readonly number[], c: readonly number[]): number {
  return dot(a, cross3(b, c));
}

export function norm(vector: readonly number[]): number {
  return Math.sqrt(dot(vector, vector));
}

export function planeValue(hyperplane: Hyperplane, point: readonly number[]): number {
  return dot(hyperplane.normal, point) - hyperplane.offset;
}

function coordinateMagnitude(point: readonly number[]): number {
  let magnitude = 1;
  for (const value of point) {
    magnitude = Math.max(magnitude, Math.abs(value));
  }
  return magnitude;
}

function magnitudeOfAll(points: readonly (readonly number[])[]): number {
  let magnitude = 1;
  for (const point of points) {
    magnitude = Math.max(magnitude, coordinateMagnitude(point));
  }
  return magnitude;
}

export function crossTolerance(points: readonly (readonly number[])[]): number {
  const magnitude = magnitudeOfAll(points);
  return Number.EPSILON * 8192 * magnitude * magnitude;
}

export function volumeTolerance(points: readonly (readonly number[])[]): number {
  const magnitude = magnitudeOfAll(points);
  return Number.EPSILON * 8192 * magnitude * magnitude * magnitude;
}

/** Rounding bound for the signed value of a hyperplane at a point. */
export function planeTolerance(hyperplane: Hyperplane, point: readonly number[]): number {
  const n = norm(hyperplane.normal);
  const p = coordinateMagnitude(point);
  return Number.EPSILON * 2048 * (n * p + Math.abs(hyperplane.offset) + 1);
}

/** Plane tolerance for a whole cell; it accounts for large vertices used to compute intersections. */
export function cellPlaneTolerance(
  hyperplane: Hyperplane,
  vertices: readonly (readonly number[])[],
): number {
  let magnitude = 1;
  for (const vertex of vertices) {
    magnitude = Math.max(magnitude, coordinateMagnitude(vertex));
  }
  return Number.EPSILON * 16384 * (norm(hyperplane.normal) * magnitude + Math.abs(hyperplane.offset) + 1);
}

export function pointTolerance(points: readonly (readonly number[])[]): number {
  let magnitude = 1;
  for (const point of points) {
    magnitude = Math.max(magnitude, coordinateMagnitude(point));
  }
  return Number.EPSILON * 512 * magnitude;
}

export function samePoint(
  a: readonly number[],
  b: readonly number[],
  tolerance: number,
): boolean {
  for (let index = 0; index < a.length; index++) {
    if (Math.abs(a[index] - b[index]) > tolerance) {
      return false;
    }
  }
  return true;
}

export function cleanVertices(
  vertices: readonly Vector[],
  dimensions: number,
  tolerance: number,
): Vector[] {
  const cleaned: Vector[] = [];
  for (const vertex of vertices) {
    const previous = cleaned[cleaned.length - 1];
    if (previous === undefined || !samePoint(previous, vertex, tolerance)) {
      cleaned.push(vertex);
    }
  }
  while (
    cleaned.length > 1 &&
    samePoint(cleaned[0], cleaned[cleaned.length - 1] as Vector, tolerance)
  ) {
    cleaned.pop();
  }
  if (cleaned.length < dimensions + 1) {
    return cleaned;
  }
  return cleaned;
}

export function uniqueVertices(
  vertices: readonly Vector[],
  tolerance: number,
): Vector[] {
  const unique: Vector[] = [];
  for (const vertex of vertices) {
    if (!unique.some((existing) => samePoint(existing, vertex, tolerance))) {
      unique.push(vertex);
    }
  }
  return unique;
}

export interface Bounds {
  readonly min: number[];
  readonly max: number[];
}

export function boundsOfPoints(points: readonly (readonly number[])[]): Bounds {
  const dimensions = points[0]?.length ?? 2;
  const min: number[] = new Array(dimensions).fill(Number.POSITIVE_INFINITY);
  const max: number[] = new Array(dimensions).fill(Number.NEGATIVE_INFINITY);
  for (const point of points) {
    for (let axis = 0; axis < dimensions; axis++) {
      min[axis] = Math.min(min[axis], point[axis]);
      max[axis] = Math.max(max[axis], point[axis]);
    }
  }
  return { min, max };
}

export function expandBounds(bounds: Bounds, padding: number): Bounds {
  return {
    min: bounds.min.map((value) => value - padding),
    max: bounds.max.map((value) => value + padding),
  };
}

/**
 * A simplex that contains the axis-aligned box `bounds`: `base` plus one axis-aligned
 * vertex per dimension, where `base` is the box's low corner shifted down by the
 * circumradius and the axis length is `2 * dimensions * radius`.
 */
export function simplexContainingBounds(bounds: Bounds): Vector[] {
  const dimensions = bounds.min.length;
  const center: number[] = new Array(dimensions);
  let radius = 1;
  for (let axis = 0; axis < dimensions; axis++) {
    center[axis] = (bounds.min[axis] + bounds.max[axis]) / 2;
    radius = Math.max(radius, (bounds.max[axis] - bounds.min[axis]) / 2);
  }
  radius = Math.max(radius, 1e-6);
  const base = center.map((value) => value - radius);
  const side = 2 * dimensions * radius;
  const vertices: Vector[] = [base];
  for (let axis = 0; axis < dimensions; axis++) {
    const vertex = base.slice();
    vertex[axis] = base[axis] + side;
    vertices.push(vertex);
  }
  return vertices;
}

export function simplexBounds(vertices: readonly (readonly number[])[]): Bounds {
  return boundsOfPoints(vertices);
}

export function boundsIntersect(a: Bounds, b: Bounds, tolerance = 0): boolean {
  for (let axis = 0; axis < a.min.length; axis++) {
    if (a.max[axis] + tolerance < b.min[axis] || b.max[axis] + tolerance < a.min[axis]) {
      return false;
    }
  }
  return true;
}

export function simplexMeasure(vertices: readonly (readonly number[])[], dimensions: number): number {
  if (vertices.length !== dimensions + 1) {
    return 0;
  }
  if (dimensions === 2) {
    const a = vertices[0];
    const b = vertices[1];
    const c = vertices[2];
    return Math.abs(cross2(sub(b, a), sub(c, a))) / 2;
  }
  const a = vertices[0];
  const b = vertices[1];
  const c = vertices[2];
  const d = vertices[3];
  return Math.abs(determinant3(sub(b, a), sub(c, a), sub(d, a))) / 6;
}

/** Closed point-in-simplex test with a scale-aware tolerance. */
export function pointInSimplex(
  point: readonly number[],
  vertices: readonly (readonly number[])[],
  dimensions: number,
): boolean {
  if (vertices.length !== dimensions + 1) {
    return false;
  }
  if (dimensions === 2) {
    const tolerance = crossTolerance([point, ...vertices]);
    const a = vertices[0];
    const b = vertices[1];
    const c = vertices[2];
    const area = cross2(sub(b, a), sub(c, a));
    if (Math.abs(area) <= tolerance) {
      return false;
    }
    const ab = cross2(sub(b, a), sub(point, a));
    const bc = cross2(sub(c, b), sub(point, b));
    const ca = cross2(sub(a, c), sub(point, c));
    if (area > 0) {
      return ab >= -tolerance && bc >= -tolerance && ca >= -tolerance;
    }
    return ab <= tolerance && bc <= tolerance && ca <= tolerance;
  }
  const tolerance = volumeTolerance([point, ...vertices]);
  const a = vertices[0];
  const b = vertices[1];
  const c = vertices[2];
  const d = vertices[3];
  const u = sub(b, a);
  const v = sub(c, a);
  const w = sub(d, a);
  const p = sub(point, a);
  const volume = determinant3(u, v, w);
  if (Math.abs(volume) <= tolerance) {
    return false;
  }
  const first = determinant3(p, v, w) / volume;
  const second = determinant3(u, p, w) / volume;
  const third = determinant3(u, v, p) / volume;
  const fourth = 1 - first - second - third;
  const epsilon = Number.EPSILON * 16384;
  return (
    first >= -epsilon &&
    second >= -epsilon &&
    third >= -epsilon &&
    fourth >= -epsilon
  );
}

/** Strict interior test used by coverage validation. */
export function pointInSimplexInterior(
  point: readonly number[],
  vertices: readonly (readonly number[])[],
  dimensions: number,
): boolean {
  if (vertices.length !== dimensions + 1) {
    return false;
  }
  if (dimensions === 2) {
    const tolerance = crossTolerance([point, ...vertices]);
    const a = vertices[0];
    const b = vertices[1];
    const c = vertices[2];
    const area = cross2(sub(b, a), sub(c, a));
    if (Math.abs(area) <= tolerance) {
      return false;
    }
    const sign = area > 0 ? 1 : -1;
    return (
      sign * cross2(sub(b, a), sub(point, a)) > tolerance &&
      sign * cross2(sub(c, b), sub(point, b)) > tolerance &&
      sign * cross2(sub(a, c), sub(point, c)) > tolerance
    );
  }
  const tolerance = volumeTolerance([point, ...vertices]);
  const a = vertices[0];
  const b = vertices[1];
  const c = vertices[2];
  const d = vertices[3];
  const u = sub(b, a);
  const v = sub(c, a);
  const w = sub(d, a);
  const p = sub(point, a);
  const volume = determinant3(u, v, w);
  if (Math.abs(volume) <= tolerance) {
    return false;
  }
  const first = determinant3(p, v, w) / volume;
  const second = determinant3(u, p, w) / volume;
  const third = determinant3(u, v, p) / volume;
  const fourth = 1 - first - second - third;
  const epsilon = 1e-6;
  return (
    first > epsilon &&
    second > epsilon &&
    third > epsilon &&
    fourth > epsilon
  );
}

export function segmentContains(
  point: readonly number[],
  a: readonly number[],
  b: readonly number[],
): boolean {
  const direction = sub(b, a);
  const lengthSquared = dot(direction, direction);
  if (lengthSquared === 0) {
    return samePoint(point, a, pointTolerance([point, a]));
  }
  const t = dot(sub(point, a), direction) / lengthSquared;
  if (t < -1e-12 || t > 1 + 1e-12) {
    return false;
  }
  const projection = add(a, scale(direction, t));
  return samePoint(point, projection, pointTolerance([point, a, b]) * 16);
}

export interface CellAnalysis {
  crossing: number[];
  above: number[];
  below: number[];
  boundary: number[];
}

/**
 * Classifies every hyperplane against a full-dimensional simplex. A hyperplane
 * crosses the cell when the cell's vertices lie strictly on both sides; a
 * non-crossing hyperplane is below the cell when the cell lies in its positive
 * half-space and above when it lies in its negative half-space.
 */
export function analyzeCell(
  vertices: readonly (readonly number[])[],
  hyperplanes: readonly Hyperplane[],
  indices: readonly number[],
): CellAnalysis {
  const crossing: number[] = [];
  const above: number[] = [];
  const below: number[] = [];
  const boundary: number[] = [];
  for (const index of indices) {
    const hyperplane = hyperplanes[index];
    const tolerance = cellPlaneTolerance(hyperplane, vertices);
    let hasPositive = false;
    let hasNegative = false;
    let touches = false;
    for (const vertex of vertices) {
      const value = planeValue(hyperplane, vertex);
      if (value > tolerance) {
        hasPositive = true;
      } else if (value < -tolerance) {
        hasNegative = true;
      }
      if (Math.abs(value) <= tolerance) {
        touches = true;
      }
      if (hasPositive && hasNegative) {
        break;
      }
    }
    if (hasPositive && hasNegative) {
      crossing.push(index);
      continue;
    }
    if (touches) {
      boundary.push(index);
    }
    if (!hasNegative) {
      below.push(index);
    } else if (!hasPositive) {
      above.push(index);
    }
  }
  return { crossing, above, below, boundary };
}

function clipPolygon(
  polygon: readonly Vector[],
  values: readonly number[],
  keepPositive: boolean,
  tolerance: number,
): Vector[] {
  const result: Vector[] = [];
  const length = polygon.length;
  for (let index = 0; index < length; index++) {
    const current = polygon[index];
    const next = polygon[(index + 1) % length];
    const currentValue = values[index];
    const nextValue = values[(index + 1) % length];
    const currentInside = keepPositive
      ? currentValue >= -tolerance
      : currentValue <= tolerance;
    const nextInside = keepPositive
      ? nextValue >= -tolerance
      : nextValue <= tolerance;
    if (currentInside) {
      result.push(current);
    }
    if (currentInside !== nextInside) {
      const denominator = currentValue - nextValue;
      if (denominator !== 0) {
        const t = currentValue / denominator;
        result.push(lerp(current, next, Math.min(1, Math.max(0, t))));
      }
    }
  }
  return cleanVertices(result, 2, tolerance);
}

function triangulatePolygon(polygon: readonly Vector[], tolerance: number): Vector[][] {
  const triangles: Vector[][] = [];
  if (polygon.length < 3) {
    return triangles;
  }
  for (let index = 1; index + 1 < polygon.length; index++) {
    const triangle = [polygon[0], polygon[index], polygon[index + 1]];
    if (simplexMeasure(triangle, 2) > 0) {
      triangles.push(triangle);
    }
  }
  return triangles;
}

interface FacePlane {
  normal: Vector;
  offset: number;
  points: Vector[];
  indices: number[];
}

function facePlanes(points: readonly Vector[]): FacePlane[] {
  const planes: FacePlane[] = [];
  const usedFaces = new Set<string>();
  const tolerance = pointTolerance(points) * 64;
  for (let i = 0; i < points.length; i++) {
    for (let j = i + 1; j < points.length; j++) {
      for (let k = j + 1; k < points.length; k++) {
        const a = points[i];
        const b = points[j];
        const c = points[k];
        let normal = cross3(sub(b, a), sub(c, a));
        const length = norm(normal);
        if (length <= tolerance) {
          continue;
        }
        normal = scale(normal, 1 / length);
        let offset = dot(normal, a);
        if (
          normal[0] < -tolerance ||
          (Math.abs(normal[0]) <= tolerance &&
            (normal[1] < -tolerance ||
              (Math.abs(normal[1]) <= tolerance && normal[2] < 0)))
        ) {
          normal = scale(normal, -1);
          offset = -offset;
        }
        let positive = false;
        let negative = false;
        for (const point of points) {
          const value = dot(normal, point) - offset;
          if (value > tolerance) {
            positive = true;
          } else if (value < -tolerance) {
            negative = true;
          }
        }
        if (positive && negative) {
          continue;
        }
        const face: Vector[] = [];
        const faceIndices: number[] = [];
        for (let index = 0; index < points.length; index++) {
          if (Math.abs(dot(normal, points[index]) - offset) <= tolerance) {
            face.push(points[index]);
            faceIndices.push(index);
          }
        }
        if (face.length < 3) {
          continue;
        }
        const key = faceIndices.join(",");
        if (usedFaces.has(key)) {
          continue;
        }
        usedFaces.add(key);
        planes.push({ normal, offset, points: face, indices: faceIndices });
      }
    }
  }
  return planes;
}

function triangulateConvex3D(points: readonly Vector[], tolerance: number): Vector[][] {
  if (points.length < 4) {
    return [];
  }
  if (points.length === 4) {
    return simplexMeasure(points, 3) > 0 ? [[...points]] : [];
  }
  const apex = points[0];
  const apexIndex = 0;
  const tetrahedra: Vector[][] = [];
  for (const face of facePlanes(points)) {
    if (face.indices.includes(apexIndex)) {
      continue;
    }
    const faceCentroid: Vector = new Array(3).fill(0);
    for (const point of face.points) {
      for (let axis = 0; axis < 3; axis++) {
        faceCentroid[axis] += point[axis] / face.points.length;
      }
    }
    const first = face.points[0];
    const u = sub(first, faceCentroid);
    const uLength = norm(u);
    if (uLength <= tolerance) {
      continue;
    }
    const uUnit = scale(u, 1 / uLength);
    const vUnit = cross3(face.normal, uUnit);
    const ordered = [...face.points].sort((left, right) => {
      const leftVector = sub(left, faceCentroid);
      const rightVector = sub(right, faceCentroid);
      return (
        Math.atan2(dot(leftVector, vUnit), dot(leftVector, uUnit)) -
        Math.atan2(dot(rightVector, vUnit), dot(rightVector, uUnit))
      );
    });
    for (let index = 1; index + 1 < ordered.length; index++) {
      const tetrahedron = [apex, ordered[0], ordered[index], ordered[index + 1]];
      if (simplexMeasure(tetrahedron, 3) > 0) {
        tetrahedra.push(tetrahedron);
      }
    }
  }
  return tetrahedra;
}

/**
 * Splits a simplex by a hyperplane and returns the non-degenerate simplices on
 * both sides. The returned pieces are interior-disjoint and cover the original
 * simplex.
 */
export function splitSimplex(
  vertices: readonly Vector[],
  hyperplane: Hyperplane,
  dimensions: number,
): Vector[][] {
  const values = vertices.map((vertex) => planeValue(hyperplane, vertex));
  const tolerance = cellPlaneTolerance(hyperplane, vertices);
  if (dimensions === 2) {
    const positive = clipPolygon(vertices as Vector[], values, true, tolerance);
    const negative = clipPolygon(vertices as Vector[], values, false, tolerance);
    return [...triangulatePolygon(positive, tolerance), ...triangulatePolygon(negative, tolerance)];
  }
  const children: Vector[][] = [];
  for (const keepPositive of [true, false]) {
    const inside = (value: number): boolean =>
      keepPositive ? value >= -tolerance : value <= tolerance;
    const points: Vector[] = [];
    for (let i = 0; i < vertices.length; i++) {
      if (inside(values[i])) {
        points.push(vertices[i]);
      }
    }
    for (let i = 0; i < vertices.length; i++) {
      for (let j = i + 1; j < vertices.length; j++) {
        if (inside(values[i]) === inside(values[j])) {
          continue;
        }
        const denominator = values[i] - values[j];
        if (denominator !== 0) {
          const t = values[i] / denominator;
          points.push(lerp(vertices[i], vertices[j], Math.min(1, Math.max(0, t))));
        }
      }
    }
    const unique = uniqueVertices(points, tolerance);
    children.push(...triangulateConvex3D(unique, tolerance));
  }
  return children;
}

/** The measure (area in 2D, volume in 3D) of a simplex. */
export function measureOfSimplex(
  vertices: readonly (readonly number[])[],
  dimensions: number,
): number {
  return simplexMeasure(vertices, dimensions);
}

export function convexHull2D(points: readonly Vector[]): Vector[] {
  if (points.length <= 2) {
    return [...points];
  }
  const sorted = [...points].sort((a, b) =>
    a[0] === b[0] ? a[1] - b[1] : a[0] - b[0],
  );
  const turn = (o: Vector, a: Vector, b: Vector): number =>
    cross2(sub(a, o), sub(b, o));
  const lower: Vector[] = [];
  for (const point of sorted) {
    while (
      lower.length >= 2 &&
      turn(lower[lower.length - 2], lower[lower.length - 1], point) <= 0
    ) {
      lower.pop();
    }
    lower.push(point);
  }
  const upper: Vector[] = [];
  for (let index = sorted.length - 1; index >= 0; index--) {
    const point = sorted[index];
    while (
      upper.length >= 2 &&
      turn(upper[upper.length - 2], upper[upper.length - 1], point) <= 0
    ) {
      upper.pop();
    }
    upper.push(point);
  }
  lower.pop();
  upper.pop();
  return [...lower, ...upper];
}

export function pointInConvexPolygon(point: readonly number[], polygon: readonly Vector[]): boolean {
  if (polygon.length === 0) {
    return false;
  }
  if (polygon.length === 1) {
    return samePoint(point, polygon[0], pointTolerance([point, polygon[0]]) * 8);
  }
  if (polygon.length === 2) {
    return segmentContains(point, polygon[0], polygon[1]);
  }
  const tolerance = crossTolerance([point, ...polygon]);
  let sign = 0;
  for (let index = 0; index < polygon.length; index++) {
    const a = polygon[index];
    const b = polygon[(index + 1) % polygon.length];
    const value = cross2(sub(b, a), sub(point, a));
    if (Math.abs(value) <= tolerance) {
      continue;
    }
    const current = value > 0 ? 1 : -1;
    if (sign === 0) {
      sign = current;
    } else if (sign !== current) {
      return false;
    }
  }
  return true;
}

export function centroid(vertices: readonly (readonly number[])[]): Vector {
  const dimensions = vertices[0]?.length ?? 2;
  const result: number[] = new Array(dimensions).fill(0);
  for (const vertex of vertices) {
    for (let axis = 0; axis < dimensions; axis++) {
      result[axis] += vertex[axis] / vertices.length;
    }
  }
  return result;
}
