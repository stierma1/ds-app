import type { Bounds } from "../../core/index.ts";
import type {
  Bounds2D,
  FeatureGeometry,
  FeatureProperties,
  Point2D,
} from "./types.ts";

/** O(1): relative coordinate tolerance for on-boundary tests. */
export function toleranceFor(...values: number[]): number {
  let magnitude = 0;
  for (const value of values) {
    const absolute = Math.abs(value);
    if (absolute > magnitude) {
      magnitude = absolute;
    }
  }
  return Math.max(
    Number.EPSILON * magnitude * 64,
    Number.MIN_VALUE * 16,
  );
}

/** O(1): finite 2-D coordinate pair, copied defensively. */
export function readPoint2D(value: unknown, name = "point"): Point2D {
  if (!Array.isArray(value) || value.length !== 2) {
    throw new TypeError(`${name} must be a [x, y] pair`);
  }
  const x = value[0];
  const y = value[1];
  if (typeof x !== "number" || !Number.isFinite(x)) {
    throw new TypeError(`${name}[0] must be a finite number`);
  }
  if (typeof y !== "number" || !Number.isFinite(y)) {
    throw new TypeError(`${name}[1] must be a finite number`);
  }
  return [x, y];
}

/** O(1): validates and copies closed bounds. */
export function readBounds2D(value: unknown, name = "bounds"): Bounds2D {
  if (value === null || typeof value !== "object" || Array.isArray(value)) {
    throw new TypeError(`${name} must be an object with min and max`);
  }
  const raw = value as { min?: unknown; max?: unknown };
  const min = readPoint2D(raw.min, `${name}.min`);
  const max = readPoint2D(raw.max, `${name}.max`);
  if (min[0] > max[0] || min[1] > max[1]) {
    throw new RangeError(`${name} must satisfy min <= max on every axis`);
  }
  return { min, max };
}

/** O(1): converts map bounds to the core bounds shape without copying. */
export function toCoreBounds(bounds: Bounds2D): Bounds {
  return { min: bounds.min, max: bounds.max };
}

/** O(1): converts core bounds to map bounds without copying. */
export function fromCoreBounds(bounds: Bounds): Bounds2D {
  return {
    min: [bounds.min[0] as number, bounds.min[1] as number],
    max: [bounds.max[0] as number, bounds.max[1] as number],
  };
}

/** O(1): true when `point` lies in the closed box. */
export function pointInBounds(point: Point2D, bounds: Bounds2D): boolean {
  return (
    point[0] >= bounds.min[0] &&
    point[0] <= bounds.max[0] &&
    point[1] >= bounds.min[1] &&
    point[1] <= bounds.max[1]
  );
}

/** O(1): true when two closed boxes overlap, including shared boundaries. */
export function boundsIntersect2D(a: Bounds2D, b: Bounds2D): boolean {
  return (
    a.max[0] >= b.min[0] &&
    a.min[0] <= b.max[0] &&
    a.max[1] >= b.min[1] &&
    a.min[1] <= b.max[1]
  );
}

/** O(1): smallest closed box covering two boxes. */
export function unionBounds2D(a: Bounds2D, b: Bounds2D): Bounds2D {
  return {
    min: [
      Math.min(a.min[0], b.min[0]),
      Math.min(a.min[1], b.min[1]),
    ],
    max: [
      Math.max(a.max[0], b.max[0]),
      Math.max(a.max[1], b.max[1]),
    ],
  };
}

/** O(1): expands a box by `padding` on every side. */
export function padBounds2D(bounds: Bounds2D, padding: number): Bounds2D {
  if (typeof padding !== "number" || !Number.isFinite(padding) || padding < 0) {
    throw new RangeError("padding must be a non-negative finite number");
  }
  return {
    min: [bounds.min[0] - padding, bounds.min[1] - padding],
    max: [bounds.max[0] + padding, bounds.max[1] + padding],
  };
}

/** O(1): Euclidean distance from a point to the closest point of a closed box. */
export function distancePointToBounds(
  point: Point2D,
  bounds: Bounds2D,
): number {
  const dx =
    point[0] < bounds.min[0]
      ? bounds.min[0] - point[0]
      : point[0] > bounds.max[0]
        ? point[0] - bounds.max[0]
        : 0;
  const dy =
    point[1] < bounds.min[1]
      ? bounds.min[1] - point[1]
      : point[1] > bounds.max[1]
        ? point[1] - bounds.max[1]
        : 0;
  return Math.hypot(dx, dy);
}

/** O(1): 2-D cross product `(b - a) x (c - a)`. */
export function cross2D(
  a: Point2D,
  b: Point2D,
  c: Point2D,
): number {
  return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]);
}

/** O(1): Euclidean distance between two points. */
export function distance2D(a: Point2D, b: Point2D): number {
  return Math.hypot(a[0] - b[0], a[1] - b[1]);
}

/** O(1): true when `point` lies on the closed segment `a`-`b`. */
export function pointOnSegment2D(
  point: Point2D,
  a: Point2D,
  b: Point2D,
  tolerance?: number,
): boolean {
  const eps =
    tolerance ??
    toleranceFor(point[0], point[1], a[0], a[1], b[0], b[1]);
  const dx = b[0] - a[0];
  const dy = b[1] - a[1];
  const lengthSquared = dx * dx + dy * dy;
  if (lengthSquared === 0) {
    return distance2D(point, a) <= eps;
  }
  const projection = ((point[0] - a[0]) * dx + (point[1] - a[1]) * dy) /
    lengthSquared;
  const clamped = Math.min(1, Math.max(0, projection));
  const closestX = a[0] + clamped * dx;
  const closestY = a[1] + clamped * dy;
  return Math.hypot(point[0] - closestX, point[1] - closestY) <= eps;
}

/** O(1): true when two closed segments intersect or touch. */
export function segmentsIntersect2D(
  a: Point2D,
  b: Point2D,
  c: Point2D,
  d: Point2D,
): boolean {
  const eps = toleranceFor(a[0], a[1], b[0], b[1], c[0], c[1], d[0], d[1]);
  const o1 = cross2D(a, b, c);
  const o2 = cross2D(a, b, d);
  const o3 = cross2D(c, d, a);
  const o4 = cross2D(c, d, b);
  const ab = distance2D(a, b);
  const cd = distance2D(c, d);
  const eps1 = eps * Math.max(ab, 1);
  const eps2 = eps * Math.max(cd, 1);
  if (
    ((o1 > eps1 && o2 < -eps1) || (o1 < -eps1 && o2 > eps1)) &&
    ((o3 > eps2 && o4 < -eps2) || (o3 < -eps2 && o4 > eps2))
  ) {
    return true;
  }
  if (Math.abs(o1) <= eps1 && pointOnSegment2D(c, a, b, eps)) return true;
  if (Math.abs(o2) <= eps1 && pointOnSegment2D(d, a, b, eps)) return true;
  if (Math.abs(o3) <= eps2 && pointOnSegment2D(a, c, d, eps)) return true;
  if (Math.abs(o4) <= eps2 && pointOnSegment2D(b, c, d, eps)) return true;
  return false;
}

/** O(1): true when a segment touches or crosses an axis-aligned closed box. */
export function segmentIntersectsBounds2D(
  a: Point2D,
  b: Point2D,
  bounds: Bounds2D,
): boolean {
  if (pointInBounds(a, bounds) || pointInBounds(b, bounds)) {
    return true;
  }
  const [minX, minY] = bounds.min;
  const [maxX, maxY] = bounds.max;
  const c0: Point2D = [minX, minY];
  const c1: Point2D = [maxX, minY];
  const c2: Point2D = [maxX, maxY];
  const c3: Point2D = [minX, maxY];
  return (
    segmentsIntersect2D(a, b, c0, c1) ||
    segmentsIntersect2D(a, b, c1, c2) ||
    segmentsIntersect2D(a, b, c2, c3) ||
    segmentsIntersect2D(a, b, c3, c0)
  );
}

/** O(1): distance from a point to a closed segment. */
export function distancePointToSegment2D(
  point: Point2D,
  a: Point2D,
  b: Point2D,
): number {
  const dx = b[0] - a[0];
  const dy = b[1] - a[1];
  const lengthSquared = dx * dx + dy * dy;
  if (lengthSquared === 0) {
    return distance2D(point, a);
  }
  const t = Math.min(
    1,
    Math.max(0, ((point[0] - a[0]) * dx + (point[1] - a[1]) * dy) / lengthSquared),
  );
  return Math.hypot(
    point[0] - (a[0] + t * dx),
    point[1] - (a[1] + t * dy),
  );
}

/** O(n): signed shoelace area of a ring; positive for counterclockwise rings. */
export function signedRingArea(ring: readonly Point2D[]): number {
  if (ring.length < 3) {
    return 0;
  }
  let sum = 0;
  for (let index = 0; index < ring.length; index++) {
    const current = ring[index] as Point2D;
    const next = ring[(index + 1) % ring.length] as Point2D;
    sum += current[0] * next[1] - next[0] * current[1];
  }
  return sum / 2;
}

/** O(n): absolute area of a ring. */
export function ringArea(ring: readonly Point2D[]): number {
  return Math.abs(signedRingArea(ring));
}

/** O(n): true when a point lies on any edge of a ring. */
export function pointOnRingBoundary(
  point: Point2D,
  ring: readonly Point2D[],
): boolean {
  if (ring.length < 2) {
    return false;
  }
  const eps = toleranceFor(point[0], point[1]);
  for (let index = 0; index < ring.length; index++) {
    const a = ring[index] as Point2D;
    const b = ring[(index + 1) % ring.length] as Point2D;
    if (pointOnSegment2D(point, a, b, eps)) {
      return true;
    }
  }
  return false;
}

/**
 * O(n): ray-casting point-in-ring test. With `includeBoundary` true, points on an edge count as
 * inside; otherwise the boundary returns false.
 */
export function pointInRing(
  point: Point2D,
  ring: readonly Point2D[],
  includeBoundary = true,
): boolean {
  if (ring.length < 3) {
    return false;
  }
  const onBoundary = pointOnRingBoundary(point, ring);
  if (onBoundary) {
    return includeBoundary;
  }
  let inside = false;
  for (let i = 0, j = ring.length - 1; i < ring.length; j = i++) {
    const a = ring[i] as Point2D;
    const b = ring[j] as Point2D;
    if (
      (a[1] > point[1]) !== (b[1] > point[1]) &&
      point[0] <
        ((b[0] - a[0]) * (point[1] - a[1])) / (b[1] - a[1]) + a[0]
    ) {
      inside = !inside;
    }
  }
  return inside;
}

/** O(ring lengths): true when a point is inside a polygon, with holes excluded. */
export function pointInPolygonRings(
  point: Point2D,
  rings: readonly (readonly Point2D[])[],
): boolean {
  if (rings.length === 0) {
    return false;
  }
  const outer = rings[0] as readonly Point2D[];
  if (!pointInRing(point, outer, true)) {
    return false;
  }
  for (let index = 1; index < rings.length; index++) {
    const hole = rings[index] as readonly Point2D[];
    if (pointOnRingBoundary(point, hole)) {
      return true;
    }
    if (pointInRing(point, hole, false)) {
      return false;
    }
  }
  return true;
}

/** O(rings): point-in-polygon for a `Polygon` geometry. */
export function pointInPolygon(
  point: Point2D,
  geometry: Extract<FeatureGeometry, { type: "Polygon" }>,
): boolean {
  return pointInPolygonRings(point, geometry.coordinates);
}

/** O(1): copies a properties object. */
export function cloneProperties(
  properties: FeatureProperties | undefined,
): FeatureProperties {
  if (properties === undefined) {
    return {};
  }
  if (
    properties === null ||
    typeof properties !== "object" ||
    Array.isArray(properties)
  ) {
    throw new TypeError("properties must be an object");
  }
  return { ...properties };
}

function readCoordinateList(
  value: unknown,
  name: string,
  minimum: number,
): Point2D[] {
  if (!Array.isArray(value)) {
    throw new TypeError(`${name} must be an array of positions`);
  }
  if (value.length < minimum) {
    throw new RangeError(`${name} must contain at least ${minimum} positions`);
  }
  const points: Point2D[] = [];
  for (let index = 0; index < value.length; index++) {
    points.push(readPoint2D(value[index], `${name}[${index}]`));
  }
  return points;
}

function readRing(value: unknown, name: string): Point2D[] {
  const points = readCoordinateList(value, name, 3);
  const first = points[0] as Point2D;
  const last = points[points.length - 1] as Point2D;
  if (first[0] !== last[0] || first[1] !== last[1]) {
    points.push([first[0], first[1]]);
  }
  if (points.length < 4) {
    throw new RangeError(`${name} must describe a non-degenerate ring`);
  }
  return points;
}

function readPolygonRings(value: unknown, name: string): Point2D[][] {
  if (!Array.isArray(value) || value.length === 0) {
    throw new RangeError(`${name} must contain an outer ring`);
  }
  const rings: Point2D[][] = [];
  for (let index = 0; index < value.length; index++) {
    rings.push(readRing(value[index], `${name}[${index}]`));
  }
  return rings;
}

/** O(size): validates and defensively copies a feature geometry. */
export function normalizeGeometry(input: unknown, name = "geometry"): FeatureGeometry {
  if (input === null || typeof input !== "object" || Array.isArray(input)) {
    throw new TypeError(`${name} must be a geometry object`);
  }
  const raw = input as { type?: unknown; coordinates?: unknown };
  if (typeof raw.type !== "string") {
    throw new TypeError(`${name}.type must be a string`);
  }
  switch (raw.type) {
    case "Point":
      return { type: "Point", coordinates: readPoint2D(raw.coordinates, `${name}.coordinates`) };
    case "LineString":
      return {
        type: "LineString",
        coordinates: readCoordinateList(raw.coordinates, `${name}.coordinates`, 2),
      };
    case "Polygon":
      return {
        type: "Polygon",
        coordinates: readPolygonRings(raw.coordinates, `${name}.coordinates`),
      };
    case "MultiPoint":
      return {
        type: "MultiPoint",
        coordinates: readCoordinateList(raw.coordinates, `${name}.coordinates`, 1),
      };
    case "MultiLineString": {
      if (!Array.isArray(raw.coordinates) || raw.coordinates.length === 0) {
        throw new RangeError(`${name}.coordinates must contain a line`);
      }
      const lines = raw.coordinates.map((line, index) =>
        readCoordinateList(line, `${name}.coordinates[${index}]`, 2)
      );
      return { type: "MultiLineString", coordinates: lines };
    }
    case "MultiPolygon": {
      if (!Array.isArray(raw.coordinates) || raw.coordinates.length === 0) {
        throw new RangeError(`${name}.coordinates must contain a polygon`);
      }
      const polygons = raw.coordinates.map((polygon, index) =>
        readPolygonRings(polygon, `${name}.coordinates[${index}]`)
      );
      return { type: "MultiPolygon", coordinates: polygons };
    }
    default:
      throw new TypeError(`${name}.type ${raw.type} is not supported`);
  }
}

/** O(size): tight bounding box of a validated geometry. */
export function geometryBounds(geometry: FeatureGeometry): Bounds2D {
  let minX = Number.POSITIVE_INFINITY;
  let minY = Number.POSITIVE_INFINITY;
  let maxX = Number.NEGATIVE_INFINITY;
  let maxY = Number.NEGATIVE_INFINITY;
  const add = (point: Point2D): void => {
    if (point[0] < minX) minX = point[0];
    if (point[1] < minY) minY = point[1];
    if (point[0] > maxX) maxX = point[0];
    if (point[1] > maxY) maxY = point[1];
  };
  switch (geometry.type) {
    case "Point":
      add(geometry.coordinates);
      break;
    case "MultiPoint":
    case "LineString":
      for (const point of geometry.coordinates) {
        add(point);
      }
      break;
    case "MultiLineString":
      for (const line of geometry.coordinates) {
        for (const point of line) {
          add(point);
        }
      }
      break;
    case "Polygon":
      for (const ring of geometry.coordinates) {
        for (const point of ring) {
          add(point);
        }
      }
      break;
    case "MultiPolygon":
      for (const polygon of geometry.coordinates) {
        for (const ring of polygon) {
          for (const point of ring) {
            add(point);
          }
        }
      }
      break;
  }
  return { min: [minX, minY], max: [maxX, maxY] };
}

/** O(1): the bounding-box centre of a geometry; used as its tile anchor. */
export function geometryAnchor(geometry: FeatureGeometry): Point2D {
  const bounds = geometryBounds(geometry);
  return [
    (bounds.min[0] + bounds.max[0]) / 2,
    (bounds.min[1] + bounds.max[1]) / 2,
  ];
}

/** O(1) typical: whether a geometry's exact set intersects a closed window. */
export function geometryIntersectsBounds(
  geometry: FeatureGeometry,
  bounds: Bounds2D,
): boolean {
  if (!boundsIntersect2D(geometryBounds(geometry), bounds)) {
    return false;
  }
  const lineHits = (line: readonly Point2D[]): boolean => {
    for (let index = 0; index + 1 < line.length; index++) {
      if (
        segmentIntersectsBounds2D(
          line[index] as Point2D,
          line[index + 1] as Point2D,
          bounds,
        )
      ) {
        return true;
      }
    }
    return false;
  };
  const anyVertexInBounds = (points: readonly Point2D[]): boolean => {
    for (const point of points) {
      if (pointInBounds(point, bounds)) {
        return true;
      }
    }
    return false;
  };
  const polygonHits = (rings: readonly (readonly Point2D[])[]): boolean => {
    for (const ring of rings) {
      if (anyVertexInBounds(ring) || lineHits(ring)) {
        return true;
      }
    }
    const corners: Point2D[] = [
      [bounds.min[0], bounds.min[1]],
      [bounds.max[0], bounds.min[1]],
      [bounds.max[0], bounds.max[1]],
      [bounds.min[0], bounds.max[1]],
    ];
    for (const corner of corners) {
      if (pointInPolygonRings(corner, rings)) {
        return true;
      }
    }
    return false;
  };
  switch (geometry.type) {
    case "Point":
      return pointInBounds(geometry.coordinates, bounds);
    case "MultiPoint":
      return anyVertexInBounds(geometry.coordinates);
    case "LineString":
      return anyVertexInBounds(geometry.coordinates) || lineHits(geometry.coordinates);
    case "MultiLineString":
      return geometry.coordinates.some(
        (line) => anyVertexInBounds(line) || lineHits(line),
      );
    case "Polygon":
      return polygonHits(geometry.coordinates);
    case "MultiPolygon":
      return geometry.coordinates.some((polygon) => polygonHits(polygon));
  }
}

/** O(1): true when a geometry contains a query point. */
export function geometryContainsPoint(
  geometry: FeatureGeometry,
  point: Point2D,
): boolean {
  switch (geometry.type) {
    case "Point":
      return geometry.coordinates[0] === point[0] && geometry.coordinates[1] === point[1];
    case "MultiPoint":
      return geometry.coordinates.some(
        (candidate) => candidate[0] === point[0] && candidate[1] === point[1],
      );
    case "LineString":
      return geometry.coordinates.some((a, index, points) => {
        const b = points[index + 1];
        return b !== undefined && pointOnSegment2D(point, a, b);
      });
    case "MultiLineString":
      return geometry.coordinates.some((line) =>
        line.some((a, index) => {
          const b = line[index + 1];
          return b !== undefined && pointOnSegment2D(point, a, b);
        })
      );
    case "Polygon":
      return pointInPolygonRings(point, geometry.coordinates);
    case "MultiPolygon":
      return geometry.coordinates.some((polygon) =>
        pointInPolygonRings(point, polygon)
      );
  }
}

/** O(vertices): exact Euclidean distance from a point to a geometry. */
export function distancePointToGeometry(
  point: Point2D,
  geometry: FeatureGeometry,
): number {
  let best = Number.POSITIVE_INFINITY;
  const lineDistance = (line: readonly Point2D[]): number => {
    let minimum = Number.POSITIVE_INFINITY;
    for (let index = 0; index + 1 < line.length; index++) {
      const distance = distancePointToSegment2D(
        point,
        line[index] as Point2D,
        line[index + 1] as Point2D,
      );
      if (distance < minimum) {
        minimum = distance;
      }
    }
    return minimum;
  };
  const update = (distance: number): void => {
    if (distance < best) {
      best = distance;
    }
  };
  switch (geometry.type) {
    case "Point":
      return distance2D(point, geometry.coordinates);
    case "MultiPoint":
      for (const candidate of geometry.coordinates) {
        update(distance2D(point, candidate));
      }
      return best;
    case "LineString":
      return lineDistance(geometry.coordinates);
    case "MultiLineString":
      for (const line of geometry.coordinates) {
        update(lineDistance(line));
      }
      return best;
    case "Polygon": {
      if (pointInPolygonRings(point, geometry.coordinates)) {
        return 0;
      }
      for (const ring of geometry.coordinates) {
        const closed = ring.length > 1 ? ring : [...ring, ring[0] as Point2D];
        update(lineDistance(closed));
      }
      return best;
    }
    case "MultiPolygon": {
      for (const polygon of geometry.coordinates) {
        if (pointInPolygonRings(point, polygon)) {
          return 0;
        }
        for (const ring of polygon) {
          const closed = ring.length > 1 ? ring : [...ring, ring[0] as Point2D];
          update(lineDistance(closed));
        }
      }
      return best;
    }
  }
}

/**
 * O(n): finds a point strictly inside a simple CCW outer ring minus any hole rings by intersecting
 * a horizontal scanline halfway between vertex y-values. Returns the midpoint of the widest legal
 * interval; falls back to the average vertex when the polygon is too thin for a stable sample.
 */
export function interiorPointOfRings(
  outer: readonly Point2D[],
  holes: readonly (readonly Point2D[])[] = [],
): Point2D {
  const ys = [...new Set(outer.map((point) => point[1]))].sort((a, b) => a - b);
  const allRings = [outer, ...holes];
  for (let index = 0; index + 1 < ys.length; index++) {
    const y = ((ys[index] as number) + (ys[index + 1] as number)) / 2;
    if (y === ys[index] || y === ys[index + 1]) {
      continue;
    }
    const intersections: number[] = [];
    for (const ring of allRings) {
      for (let edge = 0; edge < ring.length; edge++) {
        const a = ring[edge] as Point2D;
        const b = ring[(edge + 1) % ring.length] as Point2D;
        if ((a[1] > y) !== (b[1] > y)) {
          intersections.push(
            a[0] + ((y - a[1]) * (b[0] - a[0])) / (b[1] - a[1]),
          );
        }
      }
    }
    intersections.sort((a, b) => a - b);
    for (let pair = 0; pair + 1 < intersections.length; pair += 2) {
      const left = intersections[pair] as number;
      const right = intersections[pair + 1] as number;
      if (right - left <= toleranceFor(left, right)) {
        continue;
      }
      const candidate: Point2D = [(left + right) / 2, y];
      let inHole = false;
      for (const hole of holes) {
        if (pointInRing(candidate, hole, false)) {
          inHole = true;
          break;
        }
      }
      if (!inHole) {
        return candidate;
      }
    }
  }
  let sumX = 0;
  let sumY = 0;
  for (const point of outer) {
    sumX += point[0];
    sumY += point[1];
  }
  return [sumX / outer.length, sumY / outer.length];
}
