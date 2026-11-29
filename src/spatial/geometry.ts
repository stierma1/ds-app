import type { Bounds, Point } from "../core/index.ts";

import type { Metric, PointIndexOptions } from "./types.ts";

/** Squared Euclidean distance; the default pruning metric. O(d). */
export function euclideanDistanceSquared(a: Point, b: Point): number {
  let sum = 0;
  for (let index = 0; index < a.length; index++) {
    const difference = (a[index] as number) - (b[index] as number);
    sum += difference * difference;
  }
  return sum;
}

/** Euclidean distance; the default metric for every point index. O(d). */
export function euclideanDistance(a: Point, b: Point): number {
  return Math.sqrt(euclideanDistanceSquared(a, b));
}

/** O(1): validates a dimension count and throws TypeError/RangeError for invalid values. */
export function validateDimensions(dimensions: number, name = "dimensions"): number {
  if (typeof dimensions !== "number" || !Number.isInteger(dimensions)) {
    throw new TypeError(`${name} must be an integer`);
  }
  if (dimensions < 1) {
    throw new RangeError(`${name} must be at least 1`);
  }
  return dimensions;
}

/**
 * O(d): validates a point against the index dimension and returns a fresh, mutable copy so later
 * caller mutation cannot invalidate an index. Non-arrays, wrong lengths, non-numbers, and
 * non-finite coordinates throw TypeError/RangeError.
 */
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

/**
 * O(d): validates a closed axis-aligned box and returns defensive copies of both corners. Throws
 * RangeError when any `min` coordinate exceeds its `max`.
 */
export function validateBounds(bounds: unknown, dimensions: number): Bounds {
  if (bounds === null || typeof bounds !== "object") {
    throw new TypeError("bounds must be an object with min and max points");
  }
  const box = bounds as Partial<Bounds>;
  const min = validatePoint(box.min, dimensions, "bounds.min");
  const max = validatePoint(box.max, dimensions, "bounds.max");
  for (let index = 0; index < dimensions; index++) {
    if ((min[index] as number) > (max[index] as number)) {
      throw new RangeError("bounds.min must not exceed bounds.max");
    }
  }
  return { min, max };
}

/** O(1): validates a radius used by `range`. */
export function validateRadius(radius: number): number {
  if (typeof radius !== "number" || !Number.isFinite(radius)) {
    throw new TypeError("radius must be a finite number");
  }
  if (radius < 0) {
    throw new RangeError("radius must be non-negative");
  }
  return radius;
}

/** O(d): true when two points have identical coordinates. */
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

/** O(d): true when `point` lies inside the closed box. */
export function pointInBounds(point: Point, bounds: Bounds): boolean {
  for (let index = 0; index < point.length; index++) {
    if (
      (point[index] as number) < (bounds.min[index] as number) ||
      (point[index] as number) > (bounds.max[index] as number)
    ) {
      return false;
    }
  }
  return true;
}

/** One working result while a query walks a structure. */
export interface DistanceCandidate<T> {
  value: T;
  distance: number;
  seq: number;
}

/**
 * O(1): deterministic result order used by every query: increasing distance, then increasing
 * insertion sequence. Ties therefore follow insertion order.
 */
export function compareCandidates<T>(
  a: DistanceCandidate<T>,
  b: DistanceCandidate<T>,
): number {
  return a.distance - b.distance || a.seq - b.seq;
}

/** O(n log n): returns a sorted copy of `candidates`. */
export function sortCandidates<T>(
  candidates: readonly DistanceCandidate<T>[],
): DistanceCandidate<T>[] {
  return [...candidates].sort(compareCandidates);
}

/**
 * Bounded top-k collector. Candidates are kept in ascending (distance, sequence) order; the last
 * entry is the current worst result, so `threshold` is the pruning radius for branch-and-bound
 * nearest-neighbour searches.
 */
export class NearestCollector<T> {
  private readonly items: DistanceCandidate<T>[] = [];
  private readonly limit: number;

  constructor(limit: number) {
    this.limit = limit;
  }

  /** O(k): inserts one candidate and drops the worst when the limit is exceeded. */
  add(value: T, distance: number, seq: number): void {
    if (this.limit <= 0) {
      return;
    }
    const candidate: DistanceCandidate<T> = { value, distance, seq };
    let lo = 0;
    let hi = this.items.length;
    while (lo < hi) {
      const mid = (lo + hi) >> 1;
      if (compareCandidates(this.items[mid] as DistanceCandidate<T>, candidate) <= 0) {
        lo = mid + 1;
      } else {
        hi = mid;
      }
    }
    this.items.splice(lo, 0, candidate);
    if (this.items.length > this.limit) {
      this.items.pop();
    }
  }

  /** O(1): true once `limit` results are buffered. */
  get full(): boolean {
    return this.items.length >= this.limit;
  }

  /** O(1): current worst distance, or Infinity while the buffer is not full. */
  get threshold(): number {
    if (!this.full || this.items.length === 0) {
      return Number.POSITIVE_INFINITY;
    }
    return (this.items[this.items.length - 1] as DistanceCandidate<T>).distance;
  }

  /** O(k): a sorted snapshot. */
  results(): DistanceCandidate<T>[] {
    return this.items.slice();
  }
}

/**
 * O(n) average, O(n^2) worst: in-place selection of the element that would sort at index `k` under
 * `compare`. Partitioning is deterministic (median-of-three pivot) and is used for balanced
 * median-split construction.
 */
export function quickselect<T>(
  items: T[],
  k: number,
  compare: (a: T, b: T) => number,
): void {
  if (k < 0 || k >= items.length) {
    throw new RangeError("quickselect index is out of range");
  }
  let left = 0;
  let right = items.length - 1;
  while (left < right) {
    const mid = (left + right) >> 1;
    if (compare(items[mid] as T, items[left] as T) < 0) {
      swap(items, mid, left);
    }
    if (compare(items[right] as T, items[left] as T) < 0) {
      swap(items, right, left);
    }
    if (compare(items[right] as T, items[mid] as T) < 0) {
      swap(items, right, mid);
    }
    swap(items, mid, right);
    const pivot = items[right] as T;
    let store = left;
    for (let index = left; index < right; index++) {
      if (compare(items[index] as T, pivot) < 0) {
        swap(items, store, index);
        store++;
      }
    }
    swap(items, store, right);
    if (store === k) {
      return;
    }
    if (k < store) {
      right = store - 1;
    } else {
      left = store + 1;
    }
  }
}

/** O(1): swaps two array slots. */
function swap<T>(items: T[], a: number, b: number): void {
  const value = items[a] as T;
  items[a] = items[b] as T;
  items[b] = value;
}

/** Resolved construction options shared by every point index. */
export interface ResolvedPointOptions {
  dimensions: number;
  metric: Metric;
  euclidean: boolean;
  leafSize: number;
}

/**
 * O(1): validates `PointIndexOptions`. `dimensions` is required and must be a positive integer;
 * `metric` defaults to Euclidean distance; `leafSize` defaults to 1.
 */
export function resolvePointOptions(
  options: PointIndexOptions | undefined,
  name: string,
): ResolvedPointOptions {
  if (options === null || typeof options !== "object") {
    throw new TypeError(`${name} requires a dimensions option`);
  }
  const dimensions = validateDimensions(options.dimensions);
  const metric = options.metric ?? euclideanDistance;
  if (typeof metric !== "function") {
    throw new TypeError("metric must be a function");
  }
  const leafSize = options.leafSize ?? 1;
  if (typeof leafSize !== "number" || !Number.isInteger(leafSize)) {
    throw new TypeError("leafSize must be an integer");
  }
  if (leafSize < 1) {
    throw new RangeError("leafSize must be at least 1");
  }
  return {
    dimensions,
    metric,
    euclidean: options.metric === undefined,
    leafSize,
  };
}
