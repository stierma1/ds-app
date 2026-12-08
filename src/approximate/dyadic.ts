import type { Bounds, Point } from "../core/index.ts";

/**
 * Dyadic (quadtree) geometry over IEEE-754 doubles, used by the BBD-tree build.
 *
 * Every axis is split first at zero (the "sign level") and then at every binary digit position
 * from 2^1023 down to 2^-1074, so each double has a unique path. The global split order visits
 * digit positions from high to low and, at one position, axes in increasing order; a box reached by
 * these splits is a quadtree box whose side lengths differ by at most a factor of two. Comparing
 * two points by the first split that separates them gives the Morton (Z-order) of the hierarchy,
 * and the first separating split of two Morton-adjacent points is their lowest common box.
 */

/** Digit position of the sign split, above every binary digit of a finite double. */
export const SIGN_POSITION = 1024;

const view = new DataView(new ArrayBuffer(8));

/**
 * O(1): highest binary digit position at which two finite doubles differ, `SIGN_POSITION` when
 * they lie on different sides of zero, and `-Infinity` when they are equal (`0 === -0`).
 */
export function digitDifference(a: number, b: number): number {
  if (a === b) {
    return Number.NEGATIVE_INFINITY;
  }
  if (a < 0 !== b < 0) {
    return SIGN_POSITION;
  }
  view.setFloat64(0, Math.abs(a));
  const highA = view.getUint32(0);
  const lowA = view.getUint32(4);
  view.setFloat64(0, Math.abs(b));
  const highB = view.getUint32(0);
  const lowB = view.getUint32(4);
  const exponentA = (highA >>> 20) & 0x7ff;
  const exponentB = (highB >>> 20) & 0x7ff;
  if (exponentA !== exponentB) {
    // The larger biased exponent is a normal number whose leading digit the other one lacks.
    return Math.max(exponentA, exponentB) - 1023;
  }
  const scale = exponentA === 0 ? -1074 : exponentA - 1075;
  const high = (highA ^ highB) & 0xfffff;
  if (high !== 0) {
    return 63 - Math.clz32(high) + scale;
  }
  return 31 - Math.clz32((lowA ^ lowB) >>> 0) + scale;
}

/**
 * O(1): order key of the split at digit `position` on `axis`; larger keys are closer to the root.
 * `-1` encodes "no split" (equal points).
 */
export function levelKey(position: number, axis: number, dimensions: number): number {
  if (position === Number.NEGATIVE_INFINITY) {
    return -1;
  }
  return (position + 1075) * dimensions + (dimensions - 1 - axis);
}

/** O(1): digit position of a level key. */
export function levelPosition(key: number, dimensions: number): number {
  return Math.floor(key / dimensions) - 1075;
}

/** O(1): split axis of a level key. */
export function levelAxis(key: number, dimensions: number): number {
  return dimensions - 1 - (key % dimensions);
}

/** O(d): key of the first split separating two points, or `-1` when they coincide. */
export function separatingLevel(a: Point, b: Point): number {
  const dimensions = a.length;
  let best = -1;
  for (let axis = 0; axis < dimensions; axis++) {
    const key = levelKey(
      digitDifference(a[axis] as number, b[axis] as number),
      axis,
      dimensions,
    );
    if (key > best) {
      best = key;
    }
  }
  return best;
}

/** O(d): Morton order of the dyadic hierarchy; `0` only for coincident points. */
export function compareMorton(a: Point, b: Point): number {
  const key = separatingLevel(a, b);
  if (key < 0) {
    return 0;
  }
  const axis = levelAxis(key, a.length);
  return (a[axis] as number) < (b[axis] as number) ? -1 : 1;
}

/** O(1): `value` (non-negative) with every binary digit below `position` cleared. */
export function truncateDigits(value: number, position: number): number {
  const unit = Math.pow(2, position);
  const ratio = value / unit;
  if (!Number.isFinite(ratio) || ratio >= 2 ** 53) {
    // No digit of `value` lies below `position`.
    return value;
  }
  return Math.floor(ratio) * unit;
}

/** O(1): closed interval of the dyadic cell of side `2^position` containing `value`. */
function dyadicInterval(value: number, position: number): [number, number] {
  if (position > SIGN_POSITION) {
    return [-Number.MAX_VALUE, Number.MAX_VALUE];
  }
  const negative = value < 0;
  if (position === SIGN_POSITION) {
    return negative ? [-Number.MAX_VALUE, 0] : [0, Number.MAX_VALUE];
  }
  const magnitude = Math.abs(value);
  const low = truncateDigits(magnitude, position);
  const high = Math.min(low + Math.pow(2, position), Number.MAX_VALUE);
  return negative ? [-high, -low] : [low, high];
}

/**
 * O(d): the quadtree box in which every split above level `key` is fixed, for a point inside it.
 * `key = -1` (a bucket of coincident points) yields the degenerate box of the point itself.
 */
export function dyadicBox(point: Point, key: number): Bounds {
  const dimensions = point.length;
  const min = new Array<number>(dimensions);
  const max = new Array<number>(dimensions);
  if (key < 0) {
    for (let axis = 0; axis < dimensions; axis++) {
      min[axis] = point[axis] as number;
      max[axis] = point[axis] as number;
    }
    return { min, max };
  }
  const position = levelPosition(key, dimensions);
  const splitAxis = levelAxis(key, dimensions);
  for (let axis = 0; axis < dimensions; axis++) {
    // Axes before the split axis already have digit `position` fixed.
    const fixed = axis < splitAxis ? position : position + 1;
    const [low, high] = dyadicInterval(point[axis] as number, fixed);
    min[axis] = low;
    max[axis] = high;
  }
  return { min, max };
}

/**
 * O(1): coordinate of the split at level `key`, given a point of the lower (`left`) and upper
 * (`right`) side. Left-side coordinates are at most the split and right-side ones at least it.
 */
export function splitCoordinate(
  key: number,
  left: Point,
  right: Point,
): number {
  const dimensions = left.length;
  const position = levelPosition(key, dimensions);
  const axis = levelAxis(key, dimensions);
  if (position === SIGN_POSITION) {
    return 0;
  }
  const upper = right[axis] as number;
  if (upper >= 0) {
    return truncateDigits(upper, position);
  }
  return -truncateDigits(Math.abs(left[axis] as number), position);
}
