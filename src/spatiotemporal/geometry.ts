import type { Bounds, Point } from "../core/index.ts";
import type {
  HistoricalRTreeOptions,
  MovingObjectOptions,
  ThreeDRTreeOptions,
  TPRTreeOptions,
} from "./types.ts";

/** Default node capacity for every structure in the module. */
export const DEFAULT_MAX_ENTRIES = 8;

/**
 * A time-parameterized axis-aligned box. At time `t` the side on `axis` spans
 * `[min + minVelocity·t, max + maxVelocity·t]`, where `t` is measured from the
 * structure's reference time. For a point object both velocity bounds equal
 * its velocity and `min === max` at the reference time.
 */
export interface MotionBox {
  min: number[];
  max: number[];
  minVelocity: number[];
  maxVelocity: number[];
}

/** Node capacities resolved from an option object. */
export interface ResolvedCapacity {
  dimensions: number;
  maxEntries: number;
  minEntries: number;
}

/** Fully resolved moving-index options. */
export interface ResolvedMovingOptions extends ResolvedCapacity {
  horizon: number;
}

/** O(1): true for a finite number. */
export function isFiniteNumber(value: unknown): value is number {
  return typeof value === "number" && Number.isFinite(value);
}

/**
 * O(1): validates a dimension count. The module accepts any positive integer;
 * the spatial package's implementation is reused so error messages match.
 */
export function checkDimensions(dimensions: number, name = "dimensions"): number {
  if (typeof dimensions !== "number" || !Number.isInteger(dimensions)) {
    throw new TypeError(`${name} must be an integer`);
  }
  if (dimensions < 1) {
    throw new RangeError(`${name} must be at least 1`);
  }
  return dimensions;
}

/** O(1): validates a wall-clock time. */
export function checkTime(time: number, name = "time"): number {
  if (!isFiniteNumber(time)) {
    throw new TypeError(`${name} must be a finite number`);
  }
  return time;
}

/** O(1): validates a non-negative horizon. */
export function checkHorizon(horizon: number, name = "horizon"): number {
  if (!isFiniteNumber(horizon)) {
    throw new TypeError(`${name} must be a finite number`);
  }
  if (horizon < 0) {
    throw new RangeError(`${name} must be non-negative`);
  }
  return horizon;
}

function resolveCapacity(
  options: MovingObjectOptions | ThreeDRTreeOptions | undefined,
  name: string,
): ResolvedCapacity {
  if (options === null || typeof options !== "object") {
    throw new TypeError(`${name} requires a dimensions option`);
  }
  const dimensions = checkDimensions(options.dimensions);
  const maxEntries = options.maxEntries ?? DEFAULT_MAX_ENTRIES;
  if (typeof maxEntries !== "number" || !Number.isInteger(maxEntries)) {
    throw new TypeError("maxEntries must be an integer");
  }
  if (maxEntries < 2) {
    throw new RangeError("maxEntries must be at least 2");
  }
  const minEntries = options.minEntries ?? Math.ceil(maxEntries / 2);
  if (typeof minEntries !== "number" || !Number.isInteger(minEntries)) {
    throw new TypeError("minEntries must be an integer");
  }
  if (minEntries < 1) {
    throw new RangeError("minEntries must be at least 1");
  }
  if (minEntries > Math.ceil(maxEntries / 2)) {
    throw new RangeError("minEntries must not exceed ceil(maxEntries / 2)");
  }
  return { dimensions, maxEntries, minEntries };
}

/** O(1): validates and resolves the options of a moving-object index. */
export function resolveMovingOptions(
  options: MovingObjectOptions | TPRTreeOptions | HistoricalRTreeOptions | undefined,
  name: string,
): ResolvedMovingOptions {
  const capacity = resolveCapacity(options, name);
  const horizon = checkHorizon(options?.horizon ?? 0);
  return { ...capacity, horizon };
}

/** O(1): validates and resolves the options of the trajectory index. */
export function resolveTrajectoryOptions(
  options: ThreeDRTreeOptions | undefined,
  name: string,
): ResolvedCapacity {
  return resolveCapacity(options, name);
}

/** O(d): a fresh copy of a point with finite coordinates already checked by the caller. */
export function clonePoint(point: Point): number[] {
  return point.map((coordinate) => coordinate);
}

/** O(d): position of an object at `time`, given its position at `anchor`. */
export function positionAt(
  position: Point,
  velocity: Point,
  anchor: number,
  time: number,
): number[] {
  const delta = time - anchor;
  const result = new Array<number>(position.length);
  for (let axis = 0; axis < position.length; axis++) {
    result[axis] = (position[axis] as number) + (velocity[axis] as number) * delta;
  }
  return result;
}

/** O(d): the time-parameterized box of one point object at the reference time. */
export function entryMotionBox(position: Point, velocity: Point): MotionBox {
  return {
    min: clonePoint(position),
    max: clonePoint(position),
    minVelocity: clonePoint(velocity),
    maxVelocity: clonePoint(velocity),
  };
}

/** O(d): sides of `box` at `time` relative to `anchor`. */
export function motionBoxAt(box: MotionBox, anchor: number, time: number): Bounds {
  const delta = time - anchor;
  const min = new Array<number>(box.min.length);
  const max = new Array<number>(box.min.length);
  for (let axis = 0; axis < box.min.length; axis++) {
    min[axis] = (box.min[axis] as number) + (box.minVelocity[axis] as number) * delta;
    max[axis] = (box.max[axis] as number) + (box.maxVelocity[axis] as number) * delta;
  }
  return { min, max };
}

/**
 * O(d): envelope of `box` over a closed time interval. Because every side is
 * linear in time, its extremes lie at the interval endpoints.
 */
export function motionBoxEnvelope(
  box: MotionBox,
  anchor: number,
  from: number,
  to: number,
): Bounds {
  const atFrom = motionBoxAt(box, anchor, from);
  const atTo = motionBoxAt(box, anchor, to);
  const min = new Array<number>(box.min.length);
  const max = new Array<number>(box.min.length);
  for (let axis = 0; axis < box.min.length; axis++) {
    min[axis] = Math.min(
      atFrom.min[axis] as number,
      atTo.min[axis] as number,
    );
    max[axis] = Math.max(
      atFrom.max[axis] as number,
      atTo.max[axis] as number,
    );
  }
  return { min, max };
}

/** O(k·d): smallest time-parameterized box covering every input; `undefined` for none. */
export function unionMotionBoxes(
  boxes: readonly MotionBox[],
): MotionBox | undefined {
  if (boxes.length === 0) {
    return undefined;
  }
  const first = boxes[0] as MotionBox;
  const dimensions = first.min.length;
  const min = new Array<number>(dimensions).fill(Number.POSITIVE_INFINITY);
  const max = new Array<number>(dimensions).fill(Number.NEGATIVE_INFINITY);
  const minVelocity = new Array<number>(dimensions).fill(
    Number.POSITIVE_INFINITY,
  );
  const maxVelocity = new Array<number>(dimensions).fill(
    Number.NEGATIVE_INFINITY,
  );
  for (const box of boxes) {
    for (let axis = 0; axis < dimensions; axis++) {
      const lower = box.min[axis] as number;
      const upper = box.max[axis] as number;
      const lowVelocity = box.minVelocity[axis] as number;
      const highVelocity = box.maxVelocity[axis] as number;
      if (lower < (min[axis] as number)) {
        min[axis] = lower;
      }
      if (upper > (max[axis] as number)) {
        max[axis] = upper;
      }
      if (lowVelocity < (minVelocity[axis] as number)) {
        minVelocity[axis] = lowVelocity;
      }
      if (highVelocity > (maxVelocity[axis] as number)) {
        maxVelocity[axis] = highVelocity;
      }
    }
  }
  return { min, max, minVelocity, maxVelocity };
}

/** O(d): true when two closed boxes intersect, including at their boundaries. */
export function boundsIntersect(a: Bounds, b: Bounds): boolean {
  for (let axis = 0; axis < a.min.length; axis++) {
    if (
      (a.max[axis] as number) < (b.min[axis] as number) ||
      (a.min[axis] as number) > (b.max[axis] as number)
    ) {
      return false;
    }
  }
  return true;
}

/** O(d): true when two time-parameterized boxes have identical fields. */
export function motionBoxesEqual(a: MotionBox, b: MotionBox): boolean {
  if (
    a.min.length !== b.min.length ||
    a.max.length !== b.max.length ||
    a.minVelocity.length !== b.minVelocity.length ||
    a.maxVelocity.length !== b.maxVelocity.length
  ) {
    return false;
  }
  for (let axis = 0; axis < a.min.length; axis++) {
    if (
      (a.min[axis] as number) !== (b.min[axis] as number) ||
      (a.max[axis] as number) !== (b.max[axis] as number) ||
      (a.minVelocity[axis] as number) !== (b.minVelocity[axis] as number) ||
      (a.maxVelocity[axis] as number) !== (b.maxVelocity[axis] as number)
    ) {
      return false;
    }
  }
  return true;
}

/** O(d): returns a human-readable defect, or `undefined` for a well-formed box. */
export function motionBoxDefect(
  box: MotionBox,
  dimensions: number,
): string | undefined {
  if (box === null || typeof box !== "object") {
    return "a bounding box is missing";
  }
  const fields: Array<[string, number[]]> = [
    ["min", box.min],
    ["max", box.max],
    ["minVelocity", box.minVelocity],
    ["maxVelocity", box.maxVelocity],
  ];
  for (const [name, values] of fields) {
    if (!Array.isArray(values) || values.length !== dimensions) {
      return `a bounding box has invalid ${name}`;
    }
    for (const value of values) {
      if (!isFiniteNumber(value)) {
        return `a bounding box has a non-finite ${name}`;
      }
    }
  }
  for (let axis = 0; axis < dimensions; axis++) {
    if ((box.min[axis] as number) > (box.max[axis] as number)) {
      return "a bounding box has min above max";
    }
    if (
      (box.minVelocity[axis] as number) >
      (box.maxVelocity[axis] as number)
    ) {
      return "a bounding box has a minimum velocity above its maximum";
    }
  }
  return undefined;
}

/** O(d): width of `box` on one axis at time `t` relative to `anchor`. */
function widthAt(box: MotionBox, anchor: number, axis: number, time: number): number {
  const delta = time - anchor;
  return (
    (box.max[axis] as number) -
    (box.min[axis] as number) +
    ((box.maxVelocity[axis] as number) -
      (box.minVelocity[axis] as number)) *
      delta
  );
}

/** O(d): hypervolume of `box` at time `t`; zero for any flat side. */
export function motionBoxAreaAt(
  box: MotionBox,
  anchor: number,
  time: number,
): number {
  let area = 1;
  for (let axis = 0; axis < box.min.length; axis++) {
    area *= widthAt(box, anchor, axis, time);
  }
  return area;
}

/**
 * O(d²): integral of the box volume over `[anchor, anchor + horizon]`. The side
 * widths are linear, so the product is a polynomial whose integral is exact.
 */
export function integratedArea(box: MotionBox, horizon: number): number {
  let coefficients = [1];
  for (let axis = 0; axis < box.min.length; axis++) {
    const width = (box.max[axis] as number) - (box.min[axis] as number);
    const slope =
      (box.maxVelocity[axis] as number) -
      (box.minVelocity[axis] as number);
    const next = new Array<number>(coefficients.length + 1).fill(0);
    for (let index = 0; index < coefficients.length; index++) {
      const coefficient = coefficients[index] as number;
      next[index] = (next[index] as number) + coefficient * width;
      next[index + 1] = (next[index + 1] as number) + coefficient * slope;
    }
    coefficients = next;
  }
  let integral = 0;
  for (let degree = 0; degree < coefficients.length; degree++) {
    integral +=
      ((coefficients[degree] as number) * horizon ** (degree + 1)) /
      (degree + 1);
  }
  return integral;
}

/** O(d): integral of the box margin (sum of side widths) over `[anchor, anchor + horizon]`. */
export function integratedMargin(box: MotionBox, horizon: number): number {
  let margin = 0;
  for (let axis = 0; axis < box.min.length; axis++) {
    const width = (box.max[axis] as number) - (box.min[axis] as number);
    const slope =
      (box.maxVelocity[axis] as number) -
      (box.minVelocity[axis] as number);
    margin += width * horizon + (slope * horizon * horizon) / 2;
  }
  return margin;
}

/** O(d): volume shared by two boxes at time `t`; zero when they only touch. */
export function motionBoxOverlapAt(
  a: MotionBox,
  b: MotionBox,
  anchor: number,
  time: number,
): number {
  const delta = time - anchor;
  let overlap = 1;
  for (let axis = 0; axis < a.min.length; axis++) {
    const lower = Math.max(
      (a.min[axis] as number) + (a.minVelocity[axis] as number) * delta,
      (b.min[axis] as number) + (b.minVelocity[axis] as number) * delta,
    );
    const upper = Math.min(
      (a.max[axis] as number) + (a.maxVelocity[axis] as number) * delta,
      (b.max[axis] as number) + (b.maxVelocity[axis] as number) * delta,
    );
    if (upper <= lower) {
      return 0;
    }
    overlap *= upper - lower;
  }
  return overlap;
}

/**
 * O(d): Simpson approximation of the overlap integral over `[anchor, anchor +
 * horizon]`. It drives the TPR* split and insertion heuristics; query
 * correctness does not depend on it.
 */
export function integratedOverlap(
  a: MotionBox,
  b: MotionBox,
  horizon: number,
): number {
  if (horizon === 0) {
    return motionBoxOverlapAt(a, b, 0, 0);
  }
  const middle = motionBoxOverlapAt(a, b, 0, horizon / 2);
  const start = motionBoxOverlapAt(a, b, 0, 0);
  const end = motionBoxOverlapAt(a, b, 0, horizon);
  return (horizon / 6) * (start + 4 * middle + end);
}

/** O(1): smallest group a split may produce while keeping the height logarithmic. */
export function splitMinimum(maxEntries: number, minEntries: number): number {
  return Math.max(minEntries, Math.min(2, Math.floor((maxEntries + 1) / 2)));
}

/**
 * O(m²·d + m log m): partitions `items` into two non-empty groups for a node
 * split. Candidate orders sort by centre at the reference time, at the horizon,
 * and by centre velocity; the split with the smallest integrated area (plus an
 * overlap penalty for the TPR* variant) is chosen. Ties keep the first
 * candidate, so the result is deterministic.
 */
export function partitionMotionItems<U>(
  items: readonly U[],
  boxOf: (item: U) => MotionBox,
  maxEntries: number,
  minEntries: number,
  horizon: number,
  overlapPenalty: boolean,
): [U[], U[]] {
  const minSize = splitMinimum(maxEntries, minEntries);
  const itemCount = items.length;
  if (itemCount < 2) {
    throw new Error("cannot split a node with fewer than two items");
  }
  const dimensions = boxOf(items[0] as U).min.length;
  const orders: U[][] = [];
  const keyModes = 3;
  for (let axis = 0; axis < dimensions; axis++) {
    for (let mode = 0; mode < keyModes; mode++) {
      const ordered = items.slice();
      ordered.sort((left, right) => {
        const leftBox = boxOf(left);
        const rightBox = boxOf(right);
        return (
          splitKey(leftBox, axis, mode, horizon) -
          splitKey(rightBox, axis, mode, horizon)
        );
      });
      orders.push(ordered);
    }
  }

  let best: [U[], U[]] | undefined;
  let bestPrimary = Number.POSITIVE_INFINITY;
  let bestSecondary = Number.POSITIVE_INFINITY;
  for (const order of orders) {
    for (let split = minSize; split <= itemCount - minSize; split++) {
      const left = order.slice(0, split);
      const right = order.slice(split);
      const leftBox = unionMotionBoxes(left.map(boxOf));
      const rightBox = unionMotionBoxes(right.map(boxOf));
      if (leftBox === undefined || rightBox === undefined) {
        continue;
      }
      let primary = integratedArea(leftBox, horizon) + integratedArea(rightBox, horizon);
      if (overlapPenalty) {
        primary += 2 * integratedOverlap(leftBox, rightBox, horizon);
      }
      const secondary =
        integratedMargin(leftBox, horizon) + integratedMargin(rightBox, horizon);
      if (
        primary < bestPrimary ||
        (primary === bestPrimary && secondary < bestSecondary)
      ) {
        bestPrimary = primary;
        bestSecondary = secondary;
        best = [left, right];
      }
    }
  }
  if (best === undefined) {
    const middle = Math.max(1, Math.floor(itemCount / 2));
    return [items.slice(0, middle), items.slice(middle)];
  }
  return best;
}

function splitKey(box: MotionBox, axis: number, mode: number, horizon: number): number {
  const center = ((box.min[axis] as number) + (box.max[axis] as number)) / 2;
  const velocityCenter =
    ((box.minVelocity[axis] as number) + (box.maxVelocity[axis] as number)) / 2;
  if (mode === 1) {
    return center + velocityCenter * horizon;
  }
  if (mode === 2) {
    return velocityCenter;
  }
  return center;
}

/** O(d): true when the point `position + velocity·(time - anchor)` lies in the closed box. */
function positionInBoxAt(
  position: Point,
  velocity: Point,
  anchor: number,
  bounds: Bounds,
  time: number,
): boolean {
  const delta = time - anchor;
  for (let axis = 0; axis < position.length; axis++) {
    const coordinate =
      (position[axis] as number) + (velocity[axis] as number) * delta;
    if (
      coordinate < (bounds.min[axis] as number) ||
      coordinate > (bounds.max[axis] as number)
    ) {
      return false;
    }
  }
  return true;
}

/**
 * O(d): true when a point moving linearly from `position` at `anchor` is inside
 * the closed box at some time in `[from, to]`, or in `[from, to)` when `openEnd`
 * is set. Each axis restricts the time to an interval; the answer is whether
 * all intervals share a common point. Times are measured relative to `anchor`
 * so a large reference time does not cancel the position, and the endpoints are
 * also tested with the exact extrapolation `searchAt` uses, so an object inside
 * the box at `from` (or a closed `to`) is never missed to rounding.
 */
export function motionIntersectsBox(
  position: Point,
  velocity: Point,
  anchor: number,
  bounds: Bounds,
  from: number,
  to: number,
  openEnd = false,
): boolean {
  if (openEnd && !(from < to)) {
    return false;
  }
  if (positionInBoxAt(position, velocity, anchor, bounds, from)) {
    return true;
  }
  if (!openEnd && positionInBoxAt(position, velocity, anchor, bounds, to)) {
    return true;
  }
  let low = from - anchor;
  const end = to - anchor;
  let high = end;
  for (let axis = 0; axis < position.length; axis++) {
    const start = position[axis] as number;
    const slope = velocity[axis] as number;
    const min = bounds.min[axis] as number;
    const max = bounds.max[axis] as number;
    if (slope === 0) {
      if (start < min || start > max) {
        return false;
      }
      continue;
    }
    const first = (min - start) / slope;
    const second = (max - start) / slope;
    const enters = Math.min(first, second);
    const leaves = Math.max(first, second);
    if (enters > low) {
      low = enters;
    }
    if (leaves < high) {
      high = leaves;
    }
    if (low > high) {
      return false;
    }
  }
  return openEnd ? low <= high && low < end : low <= high;
}

/**
 * O(d): true when `outer` contains `inner` for every time in `[anchor,
 * anchor + horizon]`. The difference on each side is linear, so testing both
 * endpoints is exact.
 */
export function motionBoxContainsOverHorizon(
  outer: MotionBox,
  inner: MotionBox,
  horizon: number,
): boolean {
  for (let axis = 0; axis < outer.min.length; axis++) {
    const lowerDelta =
      (outer.min[axis] as number) - (inner.min[axis] as number);
    const lowerDeltaEnd =
      lowerDelta +
      ((outer.minVelocity[axis] as number) -
        (inner.minVelocity[axis] as number)) *
        horizon;
    if (lowerDelta > 0 || lowerDeltaEnd > 0) {
      return false;
    }
    const upperDelta =
      (outer.max[axis] as number) - (inner.max[axis] as number);
    const upperDeltaEnd =
      upperDelta +
      ((outer.maxVelocity[axis] as number) -
        (inner.maxVelocity[axis] as number)) *
        horizon;
    if (upperDelta < 0 || upperDeltaEnd < 0) {
      return false;
    }
  }
  return true;
}
