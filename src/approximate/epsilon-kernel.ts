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

/** O(1): `value * 2^exponent`, applied in steps so neither factor overflows or underflows. */
function scaleByPowerOfTwo(value: number, exponent: number): number {
  let result = value;
  let remaining = exponent;
  while (remaining !== 0) {
    const step = Math.max(-1000, Math.min(1000, remaining));
    result *= Math.pow(2, step);
    remaining -= step;
  }
  return result;
}

/**
 * O(n·d): copies of the points multiplied by one power of two so the largest coordinate magnitude
 * is close to one. Scaling by a power of two is exact (barring underflow of coordinates negligible
 * next to the largest), so it preserves every orientation and width ratio while keeping products
 * of coordinate differences away from overflow and underflow.
 */
function normalizedCopies(points: readonly IndexedPoint[]): IndexedPoint[] {
  let largest = 0;
  for (const item of points) {
    for (const coordinate of item.point) {
      largest = Math.max(largest, Math.abs(coordinate));
    }
  }
  if (largest === 0) {
    return points.map((item) => ({ point: [...item.point], seq: item.seq }));
  }
  const exponent = -Math.floor(Math.log2(largest));
  return points.map((item) => ({
    point: item.point.map((coordinate) => scaleByPowerOfTwo(coordinate, exponent)),
    seq: item.seq,
  }));
}

/** O(k³): inverse of a small square matrix by Gauss-Jordan elimination with partial pivoting. */
function invert(matrix: readonly number[][]): number[][] | undefined {
  const size = matrix.length;
  const work = matrix.map((row, index) => [
    ...row,
    ...Array.from({ length: size }, (_, column) => (column === index ? 1 : 0)),
  ]);
  for (let column = 0; column < size; column++) {
    let pivot = column;
    for (let row = column + 1; row < size; row++) {
      if (Math.abs(work[row]![column]!) > Math.abs(work[pivot]![column]!)) {
        pivot = row;
      }
    }
    const pivotValue = work[pivot]![column]!;
    if (pivotValue === 0 || !Number.isFinite(pivotValue)) {
      return undefined;
    }
    [work[column], work[pivot]] = [work[pivot]!, work[column]!];
    const pivotRow = work[column]!;
    for (let entry = 0; entry < 2 * size; entry++) {
      pivotRow[entry] = pivotRow[entry]! / pivotValue;
    }
    for (let row = 0; row < size; row++) {
      if (row === column) {
        continue;
      }
      const factor = work[row]![column]!;
      if (factor === 0) {
        continue;
      }
      const target = work[row]!;
      for (let entry = 0; entry < 2 * size; entry++) {
        target[entry] = target[entry]! - factor * pivotRow[entry]!;
      }
    }
  }
  return work.map((row) => row.slice(size));
}

/**
 * O(n·d² + d³ + k log k): an epsilon-kernel of a (normalized, duplicate-free) point set in any
 * dimension, after Agarwal, Har-Peled, and Varadarajan.
 *
 * 1. Fatten: pick `p0`, then repeatedly the point farthest from the affine hull of the points
 *    picked so far. The Gram-Schmidt directions and distances `R_j` of those points define an
 *    affine frame in which every point has coordinates in `[-1, 1]^k` (`k` is the affine dimension)
 *    and the picked points form a simplex with computed inradius `r`, so every directional width of
 *    the set in that frame is at least `2r`.
 * 2. Grid: cut the first `k - 1` frame coordinates into cells of side `delta = epsilon r /
 *    sqrt(k - 1)` and keep, in each non-empty column, the points with the lowest and highest last
 *    coordinate. For any direction, the extreme point of the set shares a column with a kept
 *    segment that it lies within horizontal distance `delta sqrt(k - 1) = epsilon r` of, so each
 *    side of the width loses at most `epsilon r` and the width keeps a `(1 - epsilon)` fraction.
 *
 * Affine maps preserve width ratios, so the guarantee holds for every direction of the input.
 */
function gridKernel(
  points: readonly IndexedPoint[],
  dimensions: number,
  epsilon: number,
): IndexedPoint[] {
  const origin = (points[0] as IndexedPoint).point;
  const residuals = points.map((item) =>
    item.point.map((coordinate, axis) => coordinate - (origin[axis] as number)),
  );
  const basis: number[][] = [];
  const extents: number[] = [];
  const picked: number[] = [];
  for (let step = 0; step < dimensions; step++) {
    let best = -1;
    let bestNorm = 0;
    for (let index = 0; index < residuals.length; index++) {
      let sum = 0;
      for (const component of residuals[index] as number[]) {
        sum += component * component;
      }
      const norm = Math.sqrt(sum);
      if (norm > bestNorm) {
        bestNorm = norm;
        best = index;
      }
    }
    // Stop when the remaining spread is rounding noise next to the first extent.
    if (best < 0 || (step > 0 && bestNorm <= 1e-12 * (extents[0] as number))) {
      break;
    }
    const direction = (residuals[best] as number[]).map((component) => component / bestNorm);
    for (const previous of basis) {
      let dot = 0;
      for (let axis = 0; axis < dimensions; axis++) {
        dot += (direction[axis] as number) * (previous[axis] as number);
      }
      for (let axis = 0; axis < dimensions; axis++) {
        direction[axis] = (direction[axis] as number) - dot * (previous[axis] as number);
      }
    }
    const length = Math.hypot(...direction);
    for (let axis = 0; axis < dimensions; axis++) {
      direction[axis] = (direction[axis] as number) / length;
    }
    basis.push(direction);
    extents.push(bestNorm);
    picked.push(best);
    for (const residual of residuals) {
      let dot = 0;
      for (let axis = 0; axis < dimensions; axis++) {
        dot += (residual[axis] as number) * (direction[axis] as number);
      }
      for (let axis = 0; axis < dimensions; axis++) {
        residual[axis] = (residual[axis] as number) - dot * (direction[axis] as number);
      }
    }
  }

  const rank = basis.length;
  if (rank === 0) {
    return [points[0] as IndexedPoint];
  }
  const coordinates = points.map((item) =>
    basis.map((direction, index) => {
      let dot = 0;
      for (let axis = 0; axis < dimensions; axis++) {
        dot += ((item.point[axis] as number) - (origin[axis] as number)) * (direction[axis] as number);
      }
      return dot / (extents[index] as number);
    }),
  );
  const better = (a: number, b: number, sign: number): boolean => {
    const ca = (coordinates[a] as number[])[rank - 1] as number;
    const cb = (coordinates[b] as number[])[rank - 1] as number;
    return sign * (ca - cb) > 0 ||
      (ca === cb && (points[a] as IndexedPoint).seq < (points[b] as IndexedPoint).seq);
  };
  if (rank === 1) {
    let low = 0;
    let high = 0;
    for (let index = 1; index < points.length; index++) {
      if (better(index, low, -1)) {
        low = index;
      }
      if (better(index, high, 1)) {
        high = index;
      }
    }
    return [points[low] as IndexedPoint, points[high] as IndexedPoint];
  }

  // Inradius of the fattening simplex: 1 / sum of the barycentric gradient norms.
  const vertices = picked.map((index) => coordinates[index] as number[]);
  const matrix = Array.from({ length: rank }, (_, row) =>
    vertices.map((vertex) => vertex[row] as number),
  );
  const inverse = invert(matrix);
  if (inverse === undefined) {
    return [...points];
  }
  let gradientSum = 0;
  const total = new Array<number>(rank).fill(0);
  for (const row of inverse) {
    gradientSum += Math.hypot(...row);
    for (let axis = 0; axis < rank; axis++) {
      total[axis] = (total[axis] as number) + (row[axis] as number);
    }
  }
  gradientSum += Math.hypot(...total);
  const inradius = 1 / gradientSum;
  const cell = (epsilon * inradius) / Math.sqrt(rank - 1);
  if (!(cell > 0) || !Number.isFinite(cell)) {
    return [...points];
  }

  const columns = new Map<string, [number, number]>();
  for (let index = 0; index < points.length; index++) {
    const coordinate = coordinates[index] as number[];
    let key = "";
    for (let axis = 0; axis < rank - 1; axis++) {
      key += `${Math.floor(((coordinate[axis] as number) + 2) / cell)},`;
    }
    const column = columns.get(key);
    if (column === undefined) {
      columns.set(key, [index, index]);
      continue;
    }
    if (better(index, column[0], -1)) {
      column[0] = index;
    }
    if (better(index, column[1], 1)) {
      column[1] = index;
    }
  }
  const kept = new Set<number>();
  for (const [low, high] of columns.values()) {
    kept.add(low);
    kept.add(high);
  }
  return [...kept].map((index) => points[index] as IndexedPoint);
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
 * dimensions inputs up to `exactThreshold` points (or with `epsilon = 0`) are retained exactly,
 * while larger inputs use the Agarwal-Har-Peled-Varadarajan grid kernel (fattening affine frame,
 * then the lowest and highest point of every grid column) plus the per-axis extremes, which keeps
 * every directional width within a factor `1 - epsilon`; its size is O(min(n, epsilon^{-(d-1)})).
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
      // The hull is computed on power-of-two-scaled copies so orientation tests neither overflow
      // nor underflow at extreme scales; the original points are kept.
      const unique = dedupe(collected);
      const bySeq = new Map(unique.map((item) => [item.seq, item]));
      kernel = convexHull2D(normalizedCopies(unique)).map(
        (item) => bySeq.get(item.seq) as IndexedPoint,
      );
    } else if (
      this.epsilon === 0 ||
      collected.length <= this.exactThreshold
    ) {
      kernel = dedupe(collected);
    } else {
      const unique = dedupe(collected);
      const bySeq = new Map(unique.map((item) => [item.seq, item]));
      const core = gridKernel(normalizedCopies(unique), this.dimensions, this.epsilon).map(
        (item) => bySeq.get(item.seq) as IndexedPoint,
      );
      // The per-axis extremes keep the extent exact; adding points never shrinks a width.
      const chosen = new Set<number>();
      kernel = [];
      for (const item of [...core, ...axisExtremes(unique, this.dimensions)]) {
        if (!chosen.has(item.seq)) {
          chosen.add(item.seq);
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
    // Rescale by the largest magnitude before taking the norm so neither squaring a huge
    // component nor squaring a tiny one can overflow or underflow. Normalizing before projecting
    // keeps the products finite, and `Math.hypot` is exact enough for the unit-length step.
    const scale = Math.max(...unit.map((coordinate) => Math.abs(coordinate)));
    if (scale === 0) {
      throw new RangeError("direction must be non-zero");
    }
    const scaled = unit.map((coordinate) => coordinate / scale);
    const norm = Math.hypot(...scaled);
    const normalized = scaled.map((coordinate) => coordinate / norm);
    let min = Number.POSITIVE_INFINITY;
    let max = Number.NEGATIVE_INFINITY;
    for (const point of this._kernel) {
      let projection = 0;
      for (let axis = 0; axis < this.dimensions; axis++) {
        projection +=
          (point[axis] as number) * (normalized[axis] as number);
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
    // Run the iteration on power-of-two-scaled copies so neither the centroid nor a squared
    // distance can overflow near the double range limit. The scale is exact, so unscaling the
    // centre and radius leaves the result unchanged in exact arithmetic.
    let largest = 0;
    for (const point of this._kernel) {
      for (const coordinate of point) {
        largest = Math.max(largest, Math.abs(coordinate as number));
      }
    }
    const exponent = largest === 0 ? 0 : -Math.floor(Math.log2(largest));
    const points = this._kernel.map((point) => ({
      point: point.map((coordinate) =>
        scaleByPowerOfTwo(coordinate as number, exponent),
      ),
    }));
    const center = new Array<number>(this.dimensions).fill(0);
    for (const item of points) {
      for (let axis = 0; axis < this.dimensions; axis++) {
        center[axis] = (center[axis] as number) + (item.point[axis] as number);
      }
    }
    for (let axis = 0; axis < this.dimensions; axis++) {
      center[axis] = (center[axis] as number) / count;
    }
    const iterations =
      this.epsilon === 0
        ? 4096
        : Math.min(
            4096,
            Math.max(128, Math.ceil(8 / Math.max(this.epsilon, 0.01) ** 2)),
          );
    let radius = 0;
    for (let iteration = 0; iteration < iterations; iteration++) {
      let farthest = (points[0] as { point: Point }).point;
      radius = 0;
      for (const item of points) {
        const distance = euclideanDistance(center, item.point);
        if (distance > radius) {
          radius = distance;
          farthest = item.point;
        }
      }
      if (radius === 0) {
        break;
      }
      const step = 1 / (iteration + 2);
      for (let axis = 0; axis < this.dimensions; axis++) {
        center[axis] =
          (center[axis] as number) +
          ((farthest[axis] as number) - (center[axis] as number)) * step;
      }
    }
    radius = 0;
    for (const item of points) {
      const distance = euclideanDistance(center, item.point);
      if (distance > radius) {
        radius = distance;
      }
    }
    return {
      center: center.map((coordinate) => scaleByPowerOfTwo(coordinate, -exponent)),
      radius: scaleByPowerOfTwo(radius, -exponent),
    };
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
