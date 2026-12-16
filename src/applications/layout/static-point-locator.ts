import { buildTrapezoidalMap } from "../../pslg/index.ts";
import type { Point, TrapezoidalMap } from "../../pslg/index.ts";

/** A simple polygon shape accepted by {@link StaticPointLocator}. */
export interface PolygonShape<T = unknown> {
  /** Optional identifier preserved on the returned shape object. */
  readonly id?: string;
  /** Boundary vertices in order; a closed ring is implied (last connects to first). */
  readonly points: ReadonlyArray<readonly [number, number]>;
  /** Optional payload associated with the polygon. */
  readonly value?: T;
}

/** Options for {@link StaticPointLocator}. */
export interface StaticPointLocatorOptions {
  /** Reproducible seed passed to Part 16's location structure. */
  readonly rng?: number;
}

interface SegmentInfo<T> {
  readonly shape: PolygonShape<T>;
  readonly ax: number;
  readonly ay: number;
  readonly bx: number;
  readonly by: number;
}

function readFinite(value: unknown, name: string): asserts value is number {
  if (typeof value !== "number" || !Number.isFinite(value)) {
    throw new TypeError(`${name} must be a finite number`);
  }
}

/**
 * Static point location for non-overlapping, non-crossing simple polygons, including shapes with
 * 45-degree edges that corner stitching cannot represent. The boundaries are given to Part 16's
 * trapezoidal map (`buildTrapezoidalMap`); after the O(n²) slab-map build (the Part 16
 * implementation's build bound; O(n log n) in the textbook randomized variant), each query asks
 * the slab map for the segments immediately above and below the point in O(log n) slab steps, then
 * checks the directed edge orientation of those candidate boundaries in O(1).
 *
 * Space is O(n + s) for `n` input edges and `s` slab entries (O(n²) worst for the repository's
 * Part 16 slab map when long edges span many x slabs). Shapes must be simple, non-overlapping, and
 * must not share or cross boundary segments; the Part 16 builder reports crossings and overlaps by
 * throwing `RangeError`.
 */
export class StaticPointLocator<T = unknown> {
  private readonly shapes: PolygonShape<T>[];
  private readonly segments: SegmentInfo<T>[];
  private readonly map: TrapezoidalMap;

  /** O(n + s) building the Part 16 trapezoidal map after normalizing polygon orientation. */
  constructor(
    shapes: Iterable<PolygonShape<T>>,
    options: StaticPointLocatorOptions = {},
  ) {
    if (shapes === null || typeof shapes !== "object" || typeof (shapes as { [Symbol.iterator]?: unknown })[Symbol.iterator] !== "function") {
      throw new TypeError("shapes must be an iterable of polygons");
    }
    if (options === null || typeof options !== "object" || Array.isArray(options)) {
      throw new TypeError("options must be an object");
    }
    if (options.rng !== undefined && (!Number.isInteger(options.rng) || options.rng < 0)) {
      throw new TypeError("rng must be a non-negative integer seed");
    }
    this.shapes = [];
    this.segments = [];
    const rawSegments: Array<[Point, Point]> = [];
    for (const shape of shapes) {
      if (shape === null || typeof shape !== "object" || Array.isArray(shape)) {
        throw new TypeError("each shape must be an object with a points array");
      }
      if (!Array.isArray(shape.points) || shape.points.length < 3) {
        throw new TypeError("a polygon needs at least three points");
      }
      const points: Array<[number, number]> = [];
      for (let index = 0; index < shape.points.length; index++) {
        const pair = shape.points[index];
        if (!Array.isArray(pair) || pair.length !== 2) {
          throw new TypeError(`shape.points[${index}] must be a [x, y] pair`);
        }
        readFinite(pair[0], `shape.points[${index}][0]`);
        readFinite(pair[1], `shape.points[${index}][1]`);
        points.push([pair[0], pair[1]]);
      }
      let area2 = 0;
      for (let index = 0; index < points.length; index++) {
        const a = points[index] as [number, number];
        const b = points[(index + 1) % points.length] as [number, number];
        area2 += a[0] * b[1] - b[0] * a[1];
      }
      if (Math.abs(area2) <= Number.EPSILON) {
        throw new RangeError("a polygon must have non-zero area");
      }
      const ccw = area2 > 0;
      this.shapes.push(shape);
      for (let index = 0; index < points.length; index++) {
        const first = points[index] as [number, number];
        const second = points[(index + 1) % points.length] as [number, number];
        const a = ccw ? first : second;
        const b = ccw ? second : first;
        if (a[0] === b[0] && a[1] === b[1]) {
          throw new RangeError("a polygon edge must have positive length");
        }
        const segmentIndex = rawSegments.length;
        rawSegments.push([
          [a[0], a[1]],
          [b[0], b[1]],
        ]);
        this.segments.push({
          shape,
          ax: a[0],
          ay: a[1],
          bx: b[0],
          by: b[1],
        });
        void segmentIndex;
      }
    }
    this.map = buildTrapezoidalMap(rawSegments, options.rng === undefined ? undefined : { rng: options.rng });
  }

  /** Number of indexed polygons. */
  get size(): number {
    return this.shapes.length;
  }

  /**
   * O(log n + 1) expected for the slab lookup: locates the polygon containing `(x, y)`, or
   * `undefined` outside every polygon. Points on a boundary are attributed to the adjacent polygon
   * when the boundary segment is one of the two located candidates.
   */
  locate(x: number, y: number): PolygonShape<T> | undefined {
    readFinite(x, "x");
    readFinite(y, "y");
    const location = this.map.locate([x, y]);
    const candidates = [location.below, location.above];
    for (const segmentId of candidates) {
      if (segmentId === undefined) {
        continue;
      }
      const segment = this.segments[segmentId];
      if (segment === undefined) {
        continue;
      }
      const dx = segment.bx - segment.ax;
      const dy = segment.by - segment.ay;
      const cross = dx * (y - segment.ay) - dy * (x - segment.ax);
      const tolerance =
        Number.EPSILON *
        64 *
        Math.max(1, Math.abs(dx), Math.abs(dy), Math.abs(x), Math.abs(y));
      const minX = Math.min(segment.ax, segment.bx);
      const maxX = Math.max(segment.ax, segment.bx);
      const ambiguous =
        dx === 0 || Math.abs(x - minX) <= tolerance || Math.abs(x - maxX) <= tolerance;
      if (cross > tolerance) {
        // Edges are oriented counter-clockwise, so the polygon interior is on the left. At a
        // vertex x-coordinate or vertical edge the vertical ray only touches the boundary, so fall
        // back to an O(m) parity test for that candidate polygon.
        if (!ambiguous) {
          return segment.shape;
        }
        if (pointInPolygon(segment.shape.points, x, y, tolerance)) {
          return segment.shape;
        }
        continue;
      }
      if (Math.abs(cross) <= tolerance && withinSegment(segment, x, y, tolerance)) {
        return segment.shape;
      }
      if (ambiguous && pointInPolygon(segment.shape.points, x, y, tolerance)) {
        return segment.shape;
      }
    }
    return undefined;
  }

  /** O(n²) validation of the underlying Part 16 map and stored polygon list. */
  validate(): true | string {
    if (this.shapes.length * 3 > this.segments.length) {
      return "segment count is inconsistent with polygon count";
    }
    return this.map.validate();
  }
}

/** O(m): parity point-in-polygon used only on vertex/vertical-edge x-coordinates. */
function pointInPolygon(
  points: ReadonlyArray<readonly [number, number]>,
  x: number,
  y: number,
  tolerance: number,
): boolean {
  let inside = false;
  const count = points.length;
  for (let i = 0, j = count - 1; i < count; j = i++) {
    const xi = (points[i] as readonly [number, number])[0];
    const yi = (points[i] as readonly [number, number])[1];
    const xj = (points[j] as readonly [number, number])[0];
    const yj = (points[j] as readonly [number, number])[1];
    const minX = Math.min(xi, xj) - tolerance;
    const maxX = Math.max(xi, xj) + tolerance;
    const minY = Math.min(yi, yj) - tolerance;
    const maxY = Math.max(yi, yj) + tolerance;
    if (x >= minX && x <= maxX && y >= minY && y <= maxY) {
      const dx = xj - xi;
      const dy = yj - yi;
      const cross = dx * (y - yi) - dy * (x - xi);
      const edgeTolerance =
        Number.EPSILON * 64 * Math.max(1, Math.abs(dx), Math.abs(dy), Math.abs(x), Math.abs(y));
      if (Math.abs(cross) <= edgeTolerance) {
        return true;
      }
    }
    const crosses = yi > y !== yj > y;
    if (crosses) {
      const intersectX = xi + ((y - yi) * (xj - xi)) / (yj - yi);
      if (x < intersectX) {
        inside = !inside;
      }
    }
  }
  return inside;
}

function withinSegment<T>(
  segment: SegmentInfo<T>,
  x: number,
  y: number,
  tolerance: number,
): boolean {
  return (
    x >= Math.min(segment.ax, segment.bx) - tolerance &&
    x <= Math.max(segment.ax, segment.bx) + tolerance &&
    y >= Math.min(segment.ay, segment.by) - tolerance &&
    y <= Math.max(segment.ay, segment.by) + tolerance
  );
}

/** Convenience factory mirroring the standalone wrappers in the other applications. */
export function buildStaticPointLocator<T = unknown>(
  shapes: Iterable<PolygonShape<T>>,
  options?: StaticPointLocatorOptions,
): StaticPointLocator<T> {
  return new StaticPointLocator(shapes, options);
}
