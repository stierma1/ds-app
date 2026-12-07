import type { Bounds, Point } from "../core/index.ts";
import {
  boxDistance,
  pruneTolerance,
  validatePoint,
} from "../spatial/geometry.ts";
import type { SpatialEntry } from "../spatial/types.ts";

export { boxDistance, validatePoint };

/** O(d): a defensive copy of a closed box. */
export function copyBounds(bounds: Bounds): Bounds {
  return { min: [...bounds.min], max: [...bounds.max] };
}

/**
 * O(d): expands a closed box by `epsilon` times each axis's span, using a span of at least one so
 * a degenerate (point or line) query still has a non-empty tolerance band. `epsilon = 0` returns
 * an exact copy.
 */
export function expandBounds(
  bounds: Bounds,
  epsilon: number,
  dimensions: number,
): Bounds {
  if (epsilon === 0) {
    return copyBounds(bounds);
  }
  const min = new Array<number>(dimensions);
  const max = new Array<number>(dimensions);
  for (let axis = 0; axis < dimensions; axis++) {
    const lower = bounds.min[axis] as number;
    const upper = bounds.max[axis] as number;
    const slack = epsilon * Math.max(upper - lower, 1);
    min[axis] = lower - slack;
    max[axis] = upper + slack;
  }
  return { min, max };
}

/** O(d): true when two closed boxes share at least one point. */
export function boundsIntersect(a: Bounds, b: Bounds): boolean {
  const dimensions = a.min.length;
  for (let axis = 0; axis < dimensions; axis++) {
    if (
      (a.max[axis] as number) < (b.min[axis] as number) ||
      (b.max[axis] as number) < (a.min[axis] as number)
    ) {
      return false;
    }
  }
  return true;
}

/** O(d): true when every point of `inner` is contained in `outer`. */
export function boundsContains(outer: Bounds, inner: Bounds): boolean {
  const dimensions = outer.min.length;
  for (let axis = 0; axis < dimensions; axis++) {
    if (
      (outer.min[axis] as number) > (inner.min[axis] as number) ||
      (inner.max[axis] as number) > (outer.max[axis] as number)
    ) {
      return false;
    }
  }
  return true;
}

/**
 * O(d): distance from `point` to the farthest corner of a closed box. Used to discard a node whose
 * every point lies strictly inside an annulus hole.
 */
export function boundsFarthestDistance(
  point: Point,
  bounds: Bounds,
): number {
  const dimensions = point.length;
  let largest = 0;
  for (let axis = 0; axis < dimensions; axis++) {
    const coordinate = point[axis] as number;
    const toMin = Math.abs(coordinate - (bounds.min[axis] as number));
    const toMax = Math.abs(coordinate - (bounds.max[axis] as number));
    const far = toMin > toMax ? toMin : toMax;
    if (far > largest) {
      largest = far;
    }
  }
  if (largest === 0) {
    return 0;
  }
  let scaled = 0;
  for (let axis = 0; axis < dimensions; axis++) {
    const coordinate = point[axis] as number;
    const toMin = Math.abs(coordinate - (bounds.min[axis] as number));
    const toMax = Math.abs(coordinate - (bounds.max[axis] as number));
    const far = toMin > toMax ? toMin : toMax;
    const ratio = far / largest;
    scaled += ratio * ratio;
  }
  return largest * Math.sqrt(scaled);
}

/** O(1): axis comparator with insertion-order tie-breaking, used by median-split builds. */
export function compareEntriesOnAxis<T>(
  a: SpatialEntry<T>,
  b: SpatialEntry<T>,
  axis: number,
): number {
  return (
    (a.point[axis] as number) - (b.point[axis] as number) || a.seq - b.seq
  );
}

/**
 * O(1): true when a node at `lower` distance can be discarded for a search that keeps `threshold`
 * as its current worst distance. Approximate pruning divides the threshold by `1 + epsilon`, which
 * is what gives the `1 + epsilon` distance guarantee.
 */
export function shouldPrune(
  lower: number,
  threshold: number,
  epsilon: number,
): boolean {
  if (!Number.isFinite(threshold)) {
    return false;
  }
  const limit = threshold / (1 + epsilon);
  return lower > limit + pruneTolerance(lower, limit);
}

/**
 * O(1): an honest upper bound on the ratio between the reported distance and the true distance.
 * `minPrunedLowerBound` is the smallest box-distance of any discarded node; every unvisited point
 * is at least that far away. The result is clamped to `[1, 1 + epsilon]`.
 */
export function nearestErrorBound(
  bestDistance: number,
  minPrunedLowerBound: number,
  epsilon: number,
): number {
  if (!Number.isFinite(bestDistance) || bestDistance <= 0) {
    return 1;
  }
  if (!Number.isFinite(minPrunedLowerBound)) {
    return 1;
  }
  if (minPrunedLowerBound <= 0) {
    return 1 + epsilon;
  }
  const ratio = bestDistance / minPrunedLowerBound;
  if (!Number.isFinite(ratio)) {
    return 1 + epsilon;
  }
  if (ratio < 1) {
    return 1;
  }
  return ratio > 1 + epsilon ? 1 + epsilon : ratio;
}

/** O(1): validates a relative error parameter and returns it. */
export function validateEpsilon(epsilon: unknown, name = "epsilon"): number {
  if (typeof epsilon !== "number" || !Number.isFinite(epsilon)) {
    throw new TypeError(`${name} must be a finite number`);
  }
  if (epsilon < 0) {
    throw new RangeError(`${name} must be non-negative`);
  }
  return epsilon;
}

/** O(1): validates a non-negative integer parameter. */
export function validateNonNegativeInteger(
  value: unknown,
  name: string,
): number {
  if (typeof value !== "number" || !Number.isInteger(value)) {
    throw new TypeError(`${name} must be an integer`);
  }
  if (value < 0) {
    throw new RangeError(`${name} must be non-negative`);
  }
  return value;
}

/** O(1): validates an annulus shell and returns its closed bounds. */
export function validateAnnulus(
  inner: unknown,
  outer: unknown,
): { inner: number; outer: number } {
  const lower = validateRadiusValue(inner, "inner");
  const upper = validateRadiusValue(outer, "outer");
  if (lower > upper) {
    throw new RangeError("inner must not exceed outer");
  }
  return { inner: lower, outer: upper };
}

/** O(1): validates a finite, non-negative radius-like value. */
export function validateRadiusValue(value: unknown, name: string): number {
  if (typeof value !== "number" || !Number.isFinite(value)) {
    throw new TypeError(`${name} must be a finite number`);
  }
  if (value < 0) {
    throw new RangeError(`${name} must be non-negative`);
  }
  return value;
}

/** O(n·d): tight bounding box of a non-empty entry list. */
export function boundsOfEntries<T>(
  entries: readonly SpatialEntry<T>[],
  dimensions: number,
): Bounds {
  const min = new Array<number>(dimensions).fill(Number.POSITIVE_INFINITY);
  const max = new Array<number>(dimensions).fill(Number.NEGATIVE_INFINITY);
  for (const entry of entries) {
    for (let axis = 0; axis < dimensions; axis++) {
      const coordinate = entry.point[axis] as number;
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

/** O(d): true when the box spans a positive distance on at least one axis. */
export function boundsHaveExtent(bounds: Bounds): boolean {
  for (let axis = 0; axis < bounds.min.length; axis++) {
    if ((bounds.max[axis] as number) > (bounds.min[axis] as number)) {
      return true;
    }
  }
  return false;
}

/** O(d): index of the widest axis, with lower indices winning ties. */
export function longestAxis(bounds: Bounds): number {
  let axis = 0;
  let width = (bounds.max[0] as number) - (bounds.min[0] as number);
  for (let index = 1; index < bounds.min.length; index++) {
    const candidate =
      (bounds.max[index] as number) - (bounds.min[index] as number);
    if (candidate > width) {
      width = candidate;
      axis = index;
    }
  }
  return axis;
}
