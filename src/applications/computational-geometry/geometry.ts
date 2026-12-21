import type {
  Polygon2D,
  PolygonInput,
  Point2D,
  Point3D,
  Ring2D,
} from "./types.ts";

/** O(1): validates and copies a finite `[x, y]` pair. */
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

/** O(1): validates and copies a finite `[x, y, z]` triple. */
export function readPoint3D(value: unknown, name = "point"): Point3D {
  if (!Array.isArray(value) || value.length !== 3) {
    throw new TypeError(`${name} must be a [x, y, z] triple`);
  }
  const x = value[0];
  const y = value[1];
  const z = value[2];
  for (const [index, coordinate] of [x, y, z].entries()) {
    if (typeof coordinate !== "number" || !Number.isFinite(coordinate)) {
      throw new TypeError(`${name}[${index}] must be a finite number`);
    }
  }
  return [x, y, z];
}

/** O(n): validates a point list and returns defensive copies. */
export function readPoints2D(
  points: Iterable<Point2D>,
  name = "points",
): Point2D[] {
  if (
    points === null ||
    typeof points !== "object" ||
    typeof (points as { [Symbol.iterator]?: unknown })[Symbol.iterator] !==
      "function"
  ) {
    throw new TypeError(`${name} must be an iterable of points`);
  }
  const result: Point2D[] = [];
  let index = 0;
  for (const point of points) {
    result.push(readPoint2D(point, `${name}[${index}]`));
    index++;
  }
  return result;
}

/** O(n): validates a 3D point list and returns defensive copies. */
export function readPoints3D(
  points: Iterable<Point3D>,
  name = "points",
): Point3D[] {
  if (
    points === null ||
    typeof points !== "object" ||
    typeof (points as { [Symbol.iterator]?: unknown })[Symbol.iterator] !==
      "function"
  ) {
    throw new TypeError(`${name} must be an iterable of points`);
  }
  const result: Point3D[] = [];
  let index = 0;
  for (const point of points) {
    result.push(readPoint3D(point, `${name}[${index}]`));
    index++;
  }
  return result;
}

/** O(1): squared Euclidean distance in 2D. */
export function distanceSquared2D(a: Point2D, b: Point2D): number {
  const dx = a[0] - b[0];
  const dy = a[1] - b[1];
  return dx * dx + dy * dy;
}

/** O(1): Euclidean distance in 2D. */
export function distance2D(a: Point2D, b: Point2D): number {
  return Math.hypot(a[0] - b[0], a[1] - b[1]);
}

/** O(1): squared Euclidean distance in 3D. */
export function distanceSquared3D(a: Point3D, b: Point3D): number {
  const dx = a[0] - b[0];
  const dy = a[1] - b[1];
  const dz = a[2] - b[2];
  return dx * dx + dy * dy + dz * dz;
}

/** O(1): two points with identical coordinates. */
export function samePoint2D(a: Point2D, b: Point2D): boolean {
  return a[0] === b[0] && a[1] === b[1];
}

/** O(1): exact coordinate key for deduplication maps. */
export function pointKey2D(point: Point2D): string {
  return `${point[0]},${point[1]}`;
}

/** O(n): signed shoelace area of an open or closed ring; positive when counterclockwise. */
export function signedRingArea(ring: readonly Point2D[]): number {
  if (ring.length < 3) {
    return 0;
  }
  let sum = 0;
  for (let index = 0; index < ring.length; index++) {
    const a = ring[index] as Point2D;
    const b = ring[(index + 1) % ring.length] as Point2D;
    sum += a[0] * b[1] - b[0] * a[1];
  }
  return sum / 2;
}

/** O(1): copies a ring and appends the first point when the ring is not already closed. */
export function closeRing(ring: readonly Point2D[]): Ring2D {
  const copy = ring.map((point) => [point[0], point[1]] as Point2D);
  if (copy.length > 1) {
    const first = copy[0] as Point2D;
    const last = copy[copy.length - 1] as Point2D;
    if (!samePoint2D(first, last)) {
      copy.push([first[0], first[1]]);
    }
  }
  return copy;
}

/** O(n): removes consecutive duplicate points and an optional repeated closing point. */
export function cleanRing(
  ring: readonly Point2D[],
  dropClosingPoint = true,
): Ring2D {
  const cleaned: Point2D[] = [];
  for (const point of ring) {
    const previous = cleaned[cleaned.length - 1];
    if (previous === undefined || !samePoint2D(previous, point)) {
      cleaned.push([point[0], point[1]]);
    }
  }
  if (
    dropClosingPoint &&
    cleaned.length > 1 &&
    samePoint2D(
      cleaned[0] as Point2D,
      cleaned[cleaned.length - 1] as Point2D,
    )
  ) {
    cleaned.pop();
  }
  return cleaned;
}

/** O(1): reads a ring, requiring at least three distinct vertices. */
export function readRing(
  value: unknown,
  name: string,
  minimumPoints = 3,
): Ring2D {
  if (!Array.isArray(value)) {
    throw new TypeError(`${name} must be an array of points`);
  }
  const ring: Point2D[] = [];
  for (let index = 0; index < value.length; index++) {
    ring.push(readPoint2D(value[index], `${name}[${index}]`));
  }
  const cleaned = cleanRing(ring);
  if (cleaned.length < minimumPoints) {
    throw new RangeError(`${name} must have at least ${minimumPoints} distinct points`);
  }
  return cleaned;
}

/**
 * O(1): detects whether an array of points is a single ring (first element is `[x, y]`) or an
 * array of rings (first element is itself an array of points).
 */
function isRingLike(value: unknown): value is ReadonlyArray<Point2D> {
  if (!Array.isArray(value) || value.length === 0) {
    return false;
  }
  const first = value[0];
  return (
    Array.isArray(first) &&
    first.length >= 2 &&
    typeof first[0] === "number"
  );
}

/**
 * O(n): normalizes any accepted polygon spelling into `{ outer, holes }` with an open,
 * counterclockwise outer ring and clockwise hole rings. The returned rings are clean copies; the
 * closing edge is implied by the polygon helpers.
 */
export function normalizePolygon(input: PolygonInput, name = "polygon"): Polygon2D {
  if (input === null || typeof input !== "object") {
    throw new TypeError(`${name} must be a ring, ring array, or { outer, holes } object`);
  }
  if (!Array.isArray(input)) {
    const candidate = input as { outer?: unknown; holes?: unknown };
    if (candidate.outer === undefined) {
      throw new TypeError(`${name} must provide an outer ring`);
    }
    const outer = normalizeOuterRing(candidate.outer, `${name}.outer`);
    const rawHoles = candidate.holes ?? [];
    if (!Array.isArray(rawHoles)) {
      throw new TypeError(`${name}.holes must be an array of rings`);
    }
    const holes = rawHoles.map((hole, index) => {
      const ring = readRing(hole, `${name}.holes[${index}]`);
      if (signedRingArea(ring) > 0) {
        ring.reverse();
      }
      return ring;
    });
    return { outer, holes };
  }
  if (isRingLike(input)) {
    return { outer: normalizeOuterRing(input, name), holes: [] };
  }
  const rings = input as ReadonlyArray<ReadonlyArray<Point2D>>;
  if (rings.length === 0) {
    throw new TypeError(`${name} must contain at least an outer ring`);
  }
  const outer = normalizeOuterRing(rings[0], `${name}[0]`);
  const holes: Ring2D[] = [];
  for (let index = 1; index < rings.length; index++) {
    const ring = readRing(rings[index], `${name}[${index}]`);
    if (signedRingArea(ring) > 0) {
      ring.reverse();
    }
    holes.push(ring);
  }
  return { outer, holes };
}

function normalizeOuterRing(value: unknown, name: string): Ring2D {
  const ring = readRing(value, name);
  if (signedRingArea(ring) < 0) {
    ring.reverse();
  }
  return ring;
}

/** O(n): validates and normalizes a polygon list. */
export function readPolygons(
  polygons: Iterable<PolygonInput>,
  name = "polygons",
): Polygon2D[] {
  if (
    polygons === null ||
    typeof polygons !== "object" ||
    typeof (polygons as { [Symbol.iterator]?: unknown })[Symbol.iterator] !==
      "function"
  ) {
    throw new TypeError(`${name} must be an iterable of polygons`);
  }
  const result: Polygon2D[] = [];
  let index = 0;
  for (const polygon of polygons) {
    result.push(normalizePolygon(polygon, `${name}[${index}]`));
    index++;
  }
  return result;
}

/**
 * O(n): signed area of a polygon, positive for a counterclockwise outer ring and with holes
 * subtracted.
 */
export function signedPolygonArea(polygon: Polygon2D): number {
  let area = signedRingArea(polygon.outer);
  for (const hole of polygon.holes) {
    area += signedRingArea(hole);
  }
  return area;
}

/**
 * O(1): tolerance used for boundary tests at a given coordinate scale.
 */
export function coordinateTolerance(...values: number[]): number {
  let magnitude = 0;
  for (const value of values) {
    const absolute = Math.abs(value);
    if (absolute > magnitude) {
      magnitude = absolute;
    }
  }
  return Math.max(Number.EPSILON * magnitude * 64, Number.MIN_VALUE * 16);
}
