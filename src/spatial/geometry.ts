import type { Bounds, Point } from "../core/index.ts";

import type { Metric, PointIndexOptions } from "./types.ts";

/**
 * Squared Euclidean distance; the default pruning metric. O(d). The sum of squares may overflow to
 * Infinity for finite coordinates of very large magnitude; use `euclideanDistance` when the result
 * itself must stay finite.
 */
export function euclideanDistanceSquared(a: Point, b: Point): number {
  let sum = 0;
  for (let index = 0; index < a.length; index++) {
    const difference = (a[index] as number) - (b[index] as number);
    sum += difference * difference;
  }
  return sum;
}

/** Smallest positive normal double. A sum of squares below it has lost relative precision. */
const MIN_NORMAL = 2 ** -1022;

/** Reused buffer for squared terms, so computing a distance never allocates. */
let scratch = new Float64Array(16);

/**
 * Sums `scratch[0..n)` in ascending order. O(d²) insertion sort for d ≤ 16 (cheaper than a sort
 * call at these sizes), otherwise an O(d log d) typed-array sort.
 */
function sumAscending(n: number): number {
  if (n <= 16) {
    for (let index = 1; index < n; index++) {
      const value = scratch[index] as number;
      let slot = index - 1;
      while (slot >= 0 && (scratch[slot] as number) > value) {
        scratch[slot + 1] = scratch[slot] as number;
        slot--;
      }
      scratch[slot + 1] = value;
    }
  } else {
    scratch.subarray(0, n).sort();
  }
  let sum = 0;
  for (let index = 0; index < n; index++) {
    sum += scratch[index] as number;
  }
  return sum;
}

/**
 * O(d log d): Euclidean distance with every difference divided by the largest one first, so no
 * square can overflow or become subnormal. Used only when the plain sum of squares is unsafe.
 */
function scaledDistance(a: Point, b: Point): number {
  const n = a.length;
  let largest = 0;
  for (let index = 0; index < n; index++) {
    const magnitude = Math.abs((a[index] as number) - (b[index] as number));
    if (magnitude > largest) {
      largest = magnitude;
    }
  }
  if (largest === 0 || largest === Number.POSITIVE_INFINITY) {
    // A difference of two finite doubles can itself overflow; the distance is then Infinity.
    return largest;
  }
  for (let index = 0; index < n; index++) {
    const ratio = ((a[index] as number) - (b[index] as number)) / largest;
    scratch[index] = ratio * ratio;
  }
  return largest * Math.sqrt(sumAscending(n));
}

/**
 * Euclidean distance; the default metric for every point index. O(d) for d ≤ 2, otherwise
 * O(d²) up to d = 16 and O(d log d) above, with no allocation.
 *
 * The squared terms are summed in ascending order, so the result depends only on the multiset of
 * coordinate differences. Permuting coordinates therefore never changes a distance, mathematically
 * equal distances stay bit-for-bit equal, and their ties keep insertion order. When the sum
 * overflows, or falls below the smallest normal double (where squares have lost relative
 * precision), the differences are rescaled by their largest magnitude and summed again.
 */
export function euclideanDistance(a: Point, b: Point): number {
  const n = a.length;
  if (n === 1) {
    return Math.abs((a[0] as number) - (b[0] as number));
  }
  if (n === 2) {
    const x = (a[0] as number) - (b[0] as number);
    const y = (a[1] as number) - (b[1] as number);
    // Two-term addition is commutative, so no ordering is needed for permutation invariance.
    const sum = x * x + y * y;
    if (sum >= MIN_NORMAL && sum !== Number.POSITIVE_INFINITY) {
      return Math.sqrt(sum);
    }
    return scaledDistance(a, b);
  }
  if (n > scratch.length) {
    scratch = new Float64Array(Math.max(n, scratch.length * 2));
  }
  for (let index = 0; index < n; index++) {
    const difference = (a[index] as number) - (b[index] as number);
    scratch[index] = difference * difference;
  }
  const sum = sumAscending(n);
  if (sum >= MIN_NORMAL && sum !== Number.POSITIVE_INFINITY) {
    return Math.sqrt(sum);
  }
  return scaledDistance(a, b);
}

/**
 * O(1): finite, relative slack for pruning comparisons. It is far larger than the rounding error
 * of the compared quantities, so a point exactly on a ball, cell, or radius boundary is never
 * pruned; the exact predicate still filters the reported results. The slack scales with the
 * largest finite operand and has no absolute floor beyond a few subnormal units, so a universe of
 * tiny coordinates keeps its pruning. Non-finite operands (an unfilled k-NN threshold) are ignored.
 */
export function pruneTolerance(a: number, b = 0, c = 0): number {
  let scale = 0;
  if (Number.isFinite(a)) {
    scale = Math.abs(a);
  }
  if (Number.isFinite(b) && Math.abs(b) > scale) {
    scale = Math.abs(b);
  }
  if (Number.isFinite(c) && Math.abs(c) > scale) {
    scale = Math.abs(c);
  }
  return 1e-9 * scale + 64 * Number.MIN_VALUE;
}

/**
 * O(1): triangle-inequality lower bound `distance - radius` on the distance from a query to any
 * point inside a ball of `radius` whose center lies `distance` away. An overflowed (Infinity)
 * center distance stands for a finite real distance just beyond the double range, so it yields no
 * usable bound: the result is -Infinity and the ball is never pruned. NaN never arises.
 */
export function lowerBound(distance: number, radius: number): number {
  if (distance === Number.POSITIVE_INFINITY || radius === Number.POSITIVE_INFINITY) {
    return Number.NEGATIVE_INFINITY;
  }
  return distance - radius;
}

/**
 * O(1): lower bound `radius - distance` on the distance from a query to any point strictly outside
 * a ball of `radius` whose center lies `distance` away (the vantage-point "outside" shell). Like
 * `lowerBound`, an overflowed operand yields -Infinity, so the shell is never pruned on a NaN.
 */
export function shellLowerBound(distance: number, radius: number): number {
  if (distance === Number.POSITIVE_INFINITY || radius === Number.POSITIVE_INFINITY) {
    return Number.NEGATIVE_INFINITY;
  }
  return radius - distance;
}

/**
 * O(1): strict closed-radius predicate used for reported results. Tolerance belongs in pruning
 * comparisons only; applying it here would report points genuinely outside the radius.
 */
export function withinRadius(distance: number, radius: number): boolean {
  return distance <= radius;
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
 * Bounded top-k collector: a max-heap on (distance, sequence) whose root is the current worst
 * kept result, so `threshold` is the pruning radius for branch-and-bound nearest-neighbour
 * searches. A candidate replaces the root only when it orders strictly before it, which keeps
 * exactly the k smallest candidates under the deterministic (distance, insertion order) order.
 */
export class NearestCollector<T> {
  private readonly heap: DistanceCandidate<T>[] = [];
  private readonly limit: number;

  constructor(limit: number) {
    this.limit = limit;
  }

  /** O(log k): offers one candidate, evicting the current worst once `limit` are kept. */
  add(value: T, distance: number, seq: number): void {
    const heap = this.heap;
    if (this.limit <= 0) {
      return;
    }
    if (heap.length < this.limit) {
      heap.push({ value, distance, seq });
      let index = heap.length - 1;
      while (index > 0) {
        const parent = (index - 1) >> 1;
        const above = heap[parent] as DistanceCandidate<T>;
        const below = heap[index] as DistanceCandidate<T>;
        if (compareCandidates(below, above) <= 0) {
          break;
        }
        heap[parent] = below;
        heap[index] = above;
        index = parent;
      }
      return;
    }
    const root = heap[0] as DistanceCandidate<T>;
    if (distance > root.distance || (distance === root.distance && seq >= root.seq)) {
      return;
    }
    const candidate: DistanceCandidate<T> = { value, distance, seq };
    let index = 0;
    const length = heap.length;
    while (true) {
      const left = index * 2 + 1;
      if (left >= length) {
        break;
      }
      const right = left + 1;
      let larger = left;
      if (
        right < length &&
        compareCandidates(
          heap[right] as DistanceCandidate<T>,
          heap[left] as DistanceCandidate<T>,
        ) > 0
      ) {
        larger = right;
      }
      if (compareCandidates(heap[larger] as DistanceCandidate<T>, candidate) <= 0) {
        break;
      }
      heap[index] = heap[larger] as DistanceCandidate<T>;
      index = larger;
    }
    heap[index] = candidate;
  }

  /** O(1): true once `limit` results are kept. */
  get full(): boolean {
    return this.heap.length >= this.limit;
  }

  /** O(1): current worst kept distance, or Infinity while fewer than `limit` are kept. */
  get threshold(): number {
    if (!this.full || this.heap.length === 0) {
      return Number.POSITIVE_INFINITY;
    }
    return (this.heap[0] as DistanceCandidate<T>).distance;
  }

  /** O(k log k): the kept candidates sorted by (distance, insertion order). */
  results(): DistanceCandidate<T>[] {
    return this.heap.slice().sort(compareCandidates);
  }
}

/**
 * O(d): Euclidean distance from a point to a closed box (zero inside). Pruning bound for ball and
 * cover trees; it rescales like `euclideanDistance` so huge or tiny coordinates neither overflow to
 * Infinity (which would prune a reachable node) nor underflow.
 */
export function boxDistance(point: Point, bounds: Bounds): number {
  let sum = 0;
  let largest = 0;
  for (let index = 0; index < point.length; index++) {
    const coordinate = point[index] as number;
    const min = bounds.min[index] as number;
    const max = bounds.max[index] as number;
    const difference =
      coordinate < min ? min - coordinate : coordinate > max ? coordinate - max : 0;
    sum += difference * difference;
    if (difference > largest) {
      largest = difference;
    }
  }
  if (largest === 0 || largest === Number.POSITIVE_INFINITY) {
    return largest;
  }
  if (sum >= MIN_NORMAL && sum !== Number.POSITIVE_INFINITY) {
    return Math.sqrt(sum);
  }
  let scaled = 0;
  for (let index = 0; index < point.length; index++) {
    const coordinate = point[index] as number;
    const min = bounds.min[index] as number;
    const max = bounds.max[index] as number;
    const difference =
      coordinate < min ? min - coordinate : coordinate > max ? coordinate - max : 0;
    const ratio = difference / largest;
    scaled += ratio * ratio;
  }
  return largest * Math.sqrt(scaled);
}

/**
 * O(n) worst case: in-place selection of the element that would sort at index `k` under
 * `compare`, leaving every element before `k` ordered no later than it and every element after it
 * no earlier (a partition, as balanced median-split construction needs).
 *
 * Introselect: deterministic median-of-three pivots, with a three-way partition so runs of
 * comparator-equal elements cost one pass. If two consecutive partitions fail to halve the active
 * range (adversarial "median-of-three killer" inputs), the rest of the selection uses
 * median-of-medians pivots, which guarantee a constant-fraction reduction per pass. Every pass
 * therefore either halves the range or switches strategy, so the total work is O(n).
 */
export function quickselect<T>(
  items: T[],
  k: number,
  compare: (a: T, b: T) => number,
): void {
  if (k < 0 || k >= items.length) {
    throw new RangeError("quickselect index is out of range");
  }
  selectRange(items, 0, items.length - 1, k, compare, false);
}

/** O(right - left) worst case: introselect on `items[left..right]`; see `quickselect`. */
function selectRange<T>(
  items: T[],
  left: number,
  right: number,
  k: number,
  compare: (a: T, b: T) => number,
  guaranteed: boolean,
): void {
  let useMedians = guaranteed;
  let checkpoint = right - left + 1;
  let passes = 0;
  while (left < right) {
    if (!useMedians && passes === 2) {
      if (right - left + 1 > checkpoint / 2) {
        useMedians = true;
      }
      checkpoint = right - left + 1;
      passes = 0;
    }
    passes++;
    const pivotIndex = useMedians
      ? medianOfMedians(items, left, right, compare)
      : medianOfThree(items, left, right, compare);
    const pivot = items[pivotIndex] as T;
    // Three-way partition: [left, lt) < pivot, [lt, gt] == pivot, (gt, right] > pivot.
    let lt = left;
    let gt = right;
    let index = left;
    while (index <= gt) {
      const order = compare(items[index] as T, pivot);
      if (order < 0) {
        swap(items, lt, index);
        lt++;
        index++;
      } else if (order > 0) {
        swap(items, index, gt);
        gt--;
      } else {
        index++;
      }
    }
    if (k < lt) {
      right = lt - 1;
    } else if (k > gt) {
      left = gt + 1;
    } else {
      return;
    }
  }
}

/** O(1): index of the median of the first, middle, and last elements. */
function medianOfThree<T>(
  items: T[],
  left: number,
  right: number,
  compare: (a: T, b: T) => number,
): number {
  const mid = left + ((right - left) >> 1);
  const a = items[left] as T;
  const b = items[mid] as T;
  const c = items[right] as T;
  if (compare(a, b) < 0) {
    if (compare(b, c) < 0) {
      return mid;
    }
    return compare(a, c) < 0 ? right : left;
  }
  if (compare(a, c) < 0) {
    return left;
  }
  return compare(b, c) < 0 ? right : mid;
}

/**
 * O(right - left): Blum-Floyd-Pratt-Rivest-Tarjan pivot. Moves the median of each group of five
 * to the front of the range and selects the median of those medians (with guaranteed pivots), so
 * at least 3/10 of the range lies on each side of the returned element.
 */
function medianOfMedians<T>(
  items: T[],
  left: number,
  right: number,
  compare: (a: T, b: T) => number,
): number {
  let medians = left;
  for (let start = left; start <= right; start += 5) {
    const end = Math.min(start + 4, right);
    for (let index = start + 1; index <= end; index++) {
      const value = items[index] as T;
      let slot = index - 1;
      while (slot >= start && compare(items[slot] as T, value) > 0) {
        items[slot + 1] = items[slot] as T;
        slot--;
      }
      items[slot + 1] = value;
    }
    swap(items, medians, start + ((end - start) >> 1));
    medians++;
  }
  const middle = left + ((medians - 1 - left) >> 1);
  selectRange(items, left, medians - 1, middle, compare, true);
  return middle;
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
