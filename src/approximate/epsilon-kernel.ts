import { ContainerBase } from "../core/index.ts";
import type { Bounds, Point } from "../core/index.ts";
import {
  euclideanDistance,
  validatePoint,
} from "../spatial/geometry.ts";

import {
  validateEpsilon,
} from "./geometry.ts";
import { readKernelPoints, serializeKernelPoints } from "./serialization.ts";
import type { EpsilonKernelOptions, MinimumEnclosingBall } from "./types.ts";

/** A candidate point paired with its original insertion order for deterministic tie-breaking. */
interface IndexedPoint {
  point: number[];
  seq: number;
}

/** O(n): drops coincident points, keeping the earliest inserted representative. */
function dedupe(points: readonly IndexedPoint[]): IndexedPoint[] {
  const seen = new Set<string>();
  const unique: IndexedPoint[] = [];
  for (const item of points) {
    const key = item.point.join(",");
    if (seen.has(key)) {
      continue;
    }
    seen.add(key);
    unique.push(item);
  }
  return unique;
}

/** O(1): twice the signed area of the triangle `a, b, c`. */
function cross(a: IndexedPoint, b: IndexedPoint, c: IndexedPoint): number {
  return (
    ((b.point[0] as number) - (a.point[0] as number)) *
      ((c.point[1] as number) - (a.point[1] as number)) -
    ((b.point[1] as number) - (a.point[1] as number)) *
      ((c.point[0] as number) - (a.point[0] as number))
  );
}

/**
 * O(n log n): 2-D convex hull (Andrew's monotone chain). Collinear interior points are dropped, so
 * a collinear set reduces to its two endpoints and its width in every direction is preserved
 * exactly.
 */
function convexHull2D(points: readonly IndexedPoint[]): IndexedPoint[] {
  if (points.length <= 2) {
    return [...points];
  }
  const sorted = [...points].sort(
    (a, b) =>
      (a.point[0] as number) - (b.point[0] as number) ||
      (a.point[1] as number) - (b.point[1] as number) ||
      a.seq - b.seq,
  );
  const lower: IndexedPoint[] = [];
  for (const item of sorted) {
    while (
      lower.length >= 2 &&
      cross(
        lower[lower.length - 2] as IndexedPoint,
        lower[lower.length - 1] as IndexedPoint,
        item,
      ) <= 0
    ) {
      lower.pop();
    }
    lower.push(item);
  }
  const upper: IndexedPoint[] = [];
  for (let index = sorted.length - 1; index >= 0; index--) {
    const item = sorted[index] as IndexedPoint;
    while (
      upper.length >= 2 &&
      cross(
        upper[upper.length - 2] as IndexedPoint,
        upper[upper.length - 1] as IndexedPoint,
        item,
      ) <= 0
    ) {
      upper.pop();
    }
    upper.push(item);
  }
  lower.pop();
  upper.pop();
  return [...lower, ...upper];
}

/** O(n·d): centroid of a point list. */
function centroid(points: readonly IndexedPoint[], dimensions: number): number[] {
  const center = new Array<number>(dimensions).fill(0);
  for (const item of points) {
    for (let axis = 0; axis < dimensions; axis++) {
      center[axis] += item.point[axis] as number;
    }
  }
  for (let axis = 0; axis < dimensions; axis++) {
    center[axis] /= points.length;
  }
  return center;
}

/** O(n·d): squared distance between two coordinate arrays. */
function squaredDistance(a: readonly number[], b: readonly number[]): number {
  let sum = 0;
  for (let axis = 0; axis < a.length; axis++) {
    const difference = (a[axis] as number) - (b[axis] as number);
    sum += difference * difference;
  }
  return sum;
}

/**
 * O(n·k·d): deterministic farthest-point sampling. The first point is the one farthest from the
 * centroid; each later point maximizes its minimum distance to the selected set, which keeps the
 * kernel spread over the whole extent.
 */
function farthestPointSample(
  points: readonly IndexedPoint[],
  dimensions: number,
  targetSize: number,
): IndexedPoint[] {
  if (points.length <= targetSize) {
    return [...points];
  }
  const center = centroid(points, dimensions);
  let first = points[0] as IndexedPoint;
  let best = squaredDistance(first.point, center);
  for (let index = 1; index < points.length; index++) {
    const candidate = points[index] as IndexedPoint;
    const distance = squaredDistance(candidate.point, center);
    if (distance > best) {
      best = distance;
      first = candidate;
    }
  }

  const selected: IndexedPoint[] = [first];
  const chosen = new Set<number>([first.seq]);
  const nearest = new Float64Array(points.length).fill(
    Number.POSITIVE_INFINITY,
  );
  for (let index = 0; index < points.length; index++) {
    nearest[index] = squaredDistance(
      (points[index] as IndexedPoint).point,
      first.point,
    );
  }

  while (selected.length < targetSize) {
    let pick = -1;
    let pickDistance = 0;
    for (let index = 0; index < points.length; index++) {
      const candidate = points[index] as IndexedPoint;
      if (chosen.has(candidate.seq)) {
        continue;
      }
      const distance = nearest[index] as number;
      if (distance > pickDistance) {
        pickDistance = distance;
        pick = index;
      }
    }
    if (pick < 0 || pickDistance === 0) {
      break;
    }
    const item = points[pick] as IndexedPoint;
    selected.push(item);
    chosen.add(item.seq);
    for (let index = 0; index < points.length; index++) {
      const candidate = points[index] as IndexedPoint;
      if (chosen.has(candidate.seq)) {
        continue;
      }
      const distance = squaredDistance(candidate.point, item.point);
      if (distance < (nearest[index] as number)) {
        nearest[index] = distance;
      }
    }
  }
  return selected;
}

/** O(n·d): the points achieving the minimum and maximum coordinate on each axis. */
function axisExtremes(
  points: readonly IndexedPoint[],
  dimensions: number,
): IndexedPoint[] {
  const extremes: IndexedPoint[] = [];
  for (let axis = 0; axis < dimensions; axis++) {
    let min = points[0] as IndexedPoint;
    let max = points[0] as IndexedPoint;
    for (let index = 1; index < points.length; index++) {
      const candidate = points[index] as IndexedPoint;
      if ((candidate.point[axis] as number) < (min.point[axis] as number)) {
        min = candidate;
      }
      if ((candidate.point[axis] as number) > (max.point[axis] as number)) {
        max = candidate;
      }
    }
    extremes.push(min, max);
  }
  return extremes;
}

/**
 * Epsilon-kernel (core-set) for approximate extent, diameter, width, and minimum enclosing ball.
 *
 * In two dimensions the kernel is the exact convex hull, which preserves width in every direction
 * and is usually much smaller than the input. In one dimension it is the two endpoints. In higher
 * dimensions small inputs are retained exactly, while large inputs use deterministic farthest-point
 * sampling plus the per-axis extremes, giving a subset whose size grows with `epsilon^{-(d-1)/2}`.
 * A custom metric forces the exact kernel because coordinate-based sampling would not respect it.
 */
export class EpsilonKernel extends ContainerBase<Point> {
  readonly dimensions: number;
  readonly epsilon: number;
  readonly exactThreshold: number;
  private readonly _metricSupplied: boolean;
  private _kernel: Point[] = [];

  /** O(1); requires `dimensions` and `epsilon`. */
  constructor(options: EpsilonKernelOptions) {
    super();
    if (options === null || typeof options !== "object") {
      throw new TypeError(
        "EpsilonKernel requires a dimensions and epsilon option",
      );
    }
    const dimensions = options.dimensions;
    if (typeof dimensions !== "number" || !Number.isInteger(dimensions)) {
      throw new TypeError("dimensions must be an integer");
    }
    if (dimensions < 1) {
      throw new RangeError("dimensions must be at least 1");
    }
    this.dimensions = dimensions;
    this.epsilon = validateEpsilon(options.epsilon);
    if (options.metric !== undefined && typeof options.metric !== "function") {
      throw new TypeError("metric must be a function");
    }
    this._metricSupplied = options.metric !== undefined;
    const exactThreshold = options.exactThreshold ?? 256;
    if (typeof exactThreshold !== "number" || !Number.isInteger(exactThreshold)) {
      throw new TypeError("exactThreshold must be an integer");
    }
    if (exactThreshold < 0) {
      throw new RangeError("exactThreshold must be non-negative");
    }
    this.exactThreshold = exactThreshold;
  }

  /** O(k·d): validates a serialized kernel and restores it without re-sampling. */
  static deserialize(json: unknown, options?: Partial<EpsilonKernelOptions>): EpsilonKernel {
    const payload = readKernelPoints(json, "EpsilonKernel");
    if (
      options?.dimensions !== undefined &&
      options.dimensions !== payload.dimensions
    ) {
      throw new TypeError("dimensions do not match the serialized value");
    }
    const epsilon = options?.epsilon ?? payload.epsilon;
    if (options?.epsilon !== undefined && options.epsilon !== payload.epsilon) {
      throw new TypeError("epsilon does not match the serialized value");
    }
    const kernel = new EpsilonKernel({
      dimensions: payload.dimensions,
      epsilon,
      metric: options?.metric,
      exactThreshold: options?.exactThreshold,
    });
    kernel.restore(payload.points);
    return kernel;
  }

  /**
   * O(n log n) expected: replaces the kernel with a core-set of `points`.
   *
   * The input is validated before it is used, so a failed build leaves the previous kernel intact.
   */
  build(points: Iterable<Point>): void {
    const collected: IndexedPoint[] = [];
    let seq = 0;
    for (const point of points) {
      collected.push({
        point: validatePoint(point, this.dimensions),
        seq: seq++,
      });
    }

    let kernel: IndexedPoint[];
    if (collected.length === 0) {
      kernel = [];
    } else if (this._metricSupplied) {
      kernel = dedupe(collected);
    } else if (this.dimensions === 1) {
      kernel = dedupe(axisExtremes(dedupe(collected), 1));
    } else if (this.dimensions === 2) {
      kernel = convexHull2D(dedupe(collected));
    } else if (
      this.epsilon === 0 ||
      collected.length <= this.exactThreshold
    ) {
      kernel = dedupe(collected);
    } else {
      const unique = dedupe(collected);
      const target = Math.max(
        2 * this.dimensions + 2,
        Math.min(
          unique.length,
          Math.ceil(
            8 /
              Math.pow(
                Math.max(this.epsilon, 1e-6),
                (this.dimensions - 1) / 2,
              ),
          ) +
            2 * this.dimensions +
            2,
        ),
      );
      const sampled = farthestPointSample(unique, this.dimensions, target);
      const extras = axisExtremes(unique, this.dimensions);
      const seen = new Set<string>();
      kernel = [];
      for (const item of [...sampled, ...extras]) {
        const key = item.point.join(",");
        if (!seen.has(key)) {
          seen.add(key);
          kernel.push(item);
        }
      }
    }

    kernel.sort((a, b) => a.seq - b.seq);
    this._kernel = kernel.map((item) => [...item.point]);
    this._size = this._kernel.length;
    this._version++;
  }

  /** O(1): discards the kernel. */
  override clear(): void {
    this._kernel = [];
    this._size = 0;
    this._version++;
  }

  /** O(k·d): a fresh copy of every kernel point, in original insertion order. */
  override toArray(): Point[] {
    return this._kernel.map((point) => [...point]);
  }

  /** O(k) to snapshot, O(1) per step; mutating the kernel invalidates the iterator. */
  override [Symbol.iterator](): IterableIterator<Point> {
    return this.snapshotIterator(this.toArray());
  }

  /** O(k·d): tight bounding box of the kernel, or `undefined` when it is empty. */
  extent(): Bounds | undefined {
    if (this._kernel.length === 0) {
      return undefined;
    }
    const min = new Array<number>(this.dimensions).fill(
      Number.POSITIVE_INFINITY,
    );
    const max = new Array<number>(this.dimensions).fill(
      Number.NEGATIVE_INFINITY,
    );
    for (const point of this._kernel) {
      for (let axis = 0; axis < this.dimensions; axis++) {
        const coordinate = point[axis] as number;
        if (coordinate < (min[axis] as number)) {
          min[axis] = coordinate;
        }
        if (coordinate > (max[axis] as number)) {
          max[axis] = coordinate;
        }
      }
    }
    return { min, max };
  }

  /** O(k²·d): largest pairwise Euclidean distance in the kernel. */
  diameter(): number {
    let best = 0;
    for (let a = 0; a < this._kernel.length; a++) {
      for (let b = a + 1; b < this._kernel.length; b++) {
        const distance = euclideanDistance(
          this._kernel[a] as Point,
          this._kernel[b] as Point,
        );
        if (distance > best) {
          best = distance;
        }
      }
    }
    return best;
  }

  /**
   * O(k·d): exact width of the kernel along `direction` (the projection range divided by the
   * direction's Euclidean norm). A zero direction throws `RangeError`.
   */
  width(direction: Point): number {
    const unit = validatePoint(direction, this.dimensions, "direction");
    let norm = 0;
    for (const coordinate of unit) {
      norm += coordinate * coordinate;
    }
    if (norm === 0) {
      throw new RangeError("direction must be non-zero");
    }
    norm = Math.sqrt(norm);
    let min = Number.POSITIVE_INFINITY;
    let max = Number.NEGATIVE_INFINITY;
    for (const point of this._kernel) {
      let projection = 0;
      for (let axis = 0; axis < this.dimensions; axis++) {
        projection +=
          ((point[axis] as number) * (unit[axis] as number)) / norm;
      }
      if (projection < min) {
        min = projection;
      }
      if (projection > max) {
        max = projection;
      }
    }
    return min === Number.POSITIVE_INFINITY ? 0 : max - min;
  }

  /**
   * O(k·d·iterations): approximate minimum enclosing ball of the kernel by the Badoiu-Clarkson
   * iterative update. The returned radius is the true farthest distance from the returned centre,
   * so it is never smaller than the optimal radius.
   */
  minimumEnclosingBall(): MinimumEnclosingBall | undefined {
    const count = this._kernel.length;
    if (count === 0) {
      return undefined;
    }
    if (count === 1) {
      return { center: [...(this._kernel[0] as Point)], radius: 0 };
    }
    const items: IndexedPoint[] = this._kernel.map((point, seq) => ({
      point: [...point],
      seq,
    }));
    const center = centroid(items, this.dimensions);
    const iterations =
      this.epsilon === 0
        ? 4096
        : Math.min(
            4096,
            Math.max(128, Math.ceil(8 / Math.max(this.epsilon, 0.01) ** 2)),
          );
    let radius = 0;
    for (let iteration = 0; iteration < iterations; iteration++) {
      let farthest = this._kernel[0] as Point;
      radius = 0;
      for (const point of this._kernel) {
        const distance = euclideanDistance(center, point);
        if (distance > radius) {
          radius = distance;
          farthest = point;
        }
      }
      if (radius === 0) {
        break;
      }
      const step = 1 / (iteration + 2);
      for (let axis = 0; axis < this.dimensions; axis++) {
        center[axis] +=
          ((farthest[axis] as number) - (center[axis] as number)) * step;
      }
    }
    radius = 0;
    for (const point of this._kernel) {
      const distance = euclideanDistance(center, point);
      if (distance > radius) {
        radius = distance;
      }
    }
    return { center, radius };
  }

  /** O(k·d): validates epsilon, point dimensions, and the kernel's size counter. */
  override validate(): true | string {
    try {
      validateEpsilon(this.epsilon);
    } catch (error) {
      return error instanceof Error ? error.message : "invalid epsilon";
    }
    for (let index = 0; index < this._kernel.length; index++) {
      try {
        validatePoint(this._kernel[index], this.dimensions, `kernel[${index}]`);
      } catch (error) {
        return error instanceof Error ? error.message : "invalid kernel point";
      }
    }
    const seen = new Set<string>();
    for (const point of this._kernel) {
      const key = point.join(",");
      if (seen.has(key)) {
        return "kernel contains a duplicate point";
      }
      seen.add(key);
    }
    if (this._kernel.length !== this._size) {
      return `kernel has ${this._kernel.length} points but size is ${this._size}`;
    }
    return true;
  }

  /** O(k·d): serializes the kernel points in insertion order. */
  serialize(): string {
    return serializeKernelPoints(
      "EpsilonKernel",
      this.dimensions,
      this.epsilon,
      this._kernel,
    );
  }

  /** O(k·d): replaces the kernel from an already-validated payload. */
  private restore(points: readonly Point[]): void {
    this._kernel = points.map((point) => [...point]);
    this._size = this._kernel.length;
    this._version++;
  }
}
