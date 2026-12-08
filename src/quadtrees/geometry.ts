import type { Bounds, Point } from "../core/index.ts";

/** O(1): number of children of an internal node (`4` in 2D, `8` in 3D). */
export function childCount(dimensions: number): number {
  return 1 << dimensions;
}

/**
 * O(d): quadrant/octant index of `point` relative to `pivot`. A coordinate equal to the pivot
 * selects the high half, so boundary points have one deterministic child.
 */
export function childIndex(
  point: Point,
  pivot: Point,
  dimensions: number,
): number {
  let index = 0;
  for (let axis = 0; axis < dimensions; axis++) {
    if ((point[axis] as number) >= (pivot[axis] as number)) {
      index |= 1 << axis;
    }
  }
  return index;
}

/**
 * O(d): the geometric centre of a closed box, always finite and inside `[min, max]`. The plain
 * `(min + max) / 2` overflows to Infinity for a valid universe such as `[1e308, 1.7e308]`, which
 * would send every point to the low child and drive the tree to `maxDepth`; the span form is exact
 * for tiny cells, and the halved-sum form covers a span that itself overflows.
 */
export function midpoint(bounds: Bounds): number[] {
  const center = new Array<number>(bounds.min.length);
  for (let axis = 0; axis < center.length; axis++) {
    const min = bounds.min[axis] as number;
    const max = bounds.max[axis] as number;
    const span = max - min;
    const middle = Number.isFinite(span) ? min + span / 2 : min / 2 + max / 2;
    center[axis] = middle < min ? min : middle > max ? max : middle;
  }
  return center;
}

/**
 * O(d): bounds of child `index` after splitting `parent` at `pivot`. The two halves share the
 * split plane, so a point exactly on the plane belongs to both closed cells.
 */
export function childBounds(
  parent: Bounds,
  pivot: Point,
  index: number,
  dimensions: number,
): Bounds {
  const min = new Array<number>(dimensions);
  const max = new Array<number>(dimensions);
  for (let axis = 0; axis < dimensions; axis++) {
    if ((index & (1 << axis)) !== 0) {
      min[axis] = pivot[axis] as number;
      max[axis] = parent.max[axis] as number;
    } else {
      min[axis] = parent.min[axis] as number;
      max[axis] = pivot[axis] as number;
    }
  }
  return { min, max };
}

/** O(d): true when two closed boxes overlap, including at their boundaries. */
export function boxesIntersect(a: Bounds, b: Bounds): boolean {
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

/**
 * O(d), allocation-free: Euclidean distance from `point` to the closest point of the closed box.
 * The per-axis gaps are scaled by the largest gap before squaring, so the result neither overflows
 * for huge finite coordinates nor loses precision to subnormal squares for tiny ones; it stays
 * within a few ulps of the exact value at every scale (see `exceedsPruneBound`).
 */
export function boxDistance(point: Point, bounds: Bounds): number {
  let largest = 0;
  for (let axis = 0; axis < point.length; axis++) {
    const gap = axisGap(point, bounds, axis);
    if (gap > largest) {
      largest = gap;
    }
  }
  if (largest === 0 || largest === Number.POSITIVE_INFINITY) {
    return largest;
  }
  let sum = 0;
  for (let axis = 0; axis < point.length; axis++) {
    const ratio = axisGap(point, bounds, axis) / largest;
    sum += ratio * ratio;
  }
  return largest * Math.sqrt(sum);
}

/** O(1): distance from `point` to the closed box along one axis; zero inside the slab. */
function axisGap(point: Point, bounds: Bounds, axis: number): number {
  const coordinate = point[axis] as number;
  const min = bounds.min[axis] as number;
  if (coordinate < min) {
    return min - coordinate;
  }
  const max = bounds.max[axis] as number;
  return coordinate > max ? coordinate - max : 0;
}

/** Relative slack for pruning comparisons: about 2^-40, far above the few-ulp error of either side. */
const PRUNE_RELATIVE_SLACK = 2 ** -40;
/** Absolute floor of a few subnormal ulps, which only matters when both sides are subnormal. */
const PRUNE_ABSOLUTE_SLACK = 16 * Number.MIN_VALUE;

/**
 * O(1): true when a cell at `boxDistance` from the query can be skipped because every point in it
 * is farther than `limit` (the current k-th distance or the query radius). The slack is relative to
 * the compared magnitudes, so pruning behaves identically at every scale from subnormal to 1e308;
 * it only has to absorb the rounding difference between the box distance and a point distance
 * computed by the metric, so a point exactly on the boundary is never pruned. Reported results are
 * still filtered with the exact predicate.
 */
export function exceedsPruneBound(boxDistance: number, limit: number): boolean {
  if (!(boxDistance > limit)) {
    return false;
  }
  const scale = Math.max(Math.abs(boxDistance), Math.abs(limit));
  if (!Number.isFinite(scale)) {
    return boxDistance === Number.POSITIVE_INFINITY && Number.isFinite(limit);
  }
  return boxDistance - limit >
    Math.max(scale * PRUNE_RELATIVE_SLACK, PRUNE_ABSOLUTE_SLACK);
}

/**
 * O(d): squared Euclidean distance from `point` to the closest point of the closed box. It can
 * overflow for huge coordinates; the query walks use `boxDistance` instead.
 */
export function boxDistanceSquared(point: Point, bounds: Bounds): number {
  let sum = 0;
  for (let axis = 0; axis < point.length; axis++) {
    const coordinate = point[axis] as number;
    const min = bounds.min[axis] as number;
    const max = bounds.max[axis] as number;
    if (coordinate < min) {
      const difference = min - coordinate;
      sum += difference * difference;
    } else if (coordinate > max) {
      const difference = coordinate - max;
      sum += difference * difference;
    }
  }
  return sum;
}

/**
 * O(d·resolution): interleaves the quantized cell coordinates of `point` into a Morton code.
 * The point is clamped into the universe, and the maximum coordinate maps to the last cell.
 */
export function mortonCode(
  point: Point,
  bounds: Bounds,
  resolution: number,
): bigint {
  const dimensions = point.length;
  const scale = 2 ** resolution;
  const quantized = new Array<number>(dimensions);
  for (let axis = 0; axis < dimensions; axis++) {
    const min = bounds.min[axis] as number;
    const max = bounds.max[axis] as number;
    const coordinate = point[axis] as number;
    const span = max - min;
    let normalized: number;
    if (max === min) {
      normalized = 0;
    } else if (Number.isFinite(span)) {
      normalized = (coordinate - min) / span;
    } else {
      // The span overflows for a valid huge universe; normalize in a scaled space instead.
      const magnitude = Math.max(Math.abs(min), Math.abs(max), Math.abs(coordinate), 1);
      const low = min / magnitude;
      const high = max / magnitude;
      normalized = (coordinate / magnitude - low) / (high - low);
    }
    if (!Number.isFinite(normalized)) {
      normalized = 0;
    }
    const value = Math.floor(normalized * scale);
    quantized[axis] = Math.min(scale - 1, Math.max(0, value));
  }

  let code = 0n;
  for (let bit = 0; bit < resolution; bit++) {
    const weight = 2 ** bit;
    for (let axis = 0; axis < dimensions; axis++) {
      const digit = Math.floor((quantized[axis] as number) / weight) % 2;
      if (digit === 1) {
        code |= 1n << BigInt(dimensions * bit + axis);
      }
    }
  }
  return code;
}

/** O(d·resolution): bounds of the Morton cell encoded by `code` at `resolution`. */
export function mortonCellBounds(
  code: bigint,
  bounds: Bounds,
  resolution: number,
): Bounds {
  const dimensions = bounds.min.length;
  const scale = 2 ** resolution;
  const quantized = new Array<number>(dimensions).fill(0);
  for (let bit = 0; bit < resolution; bit++) {
    const weight = 2 ** bit;
    for (let axis = 0; axis < dimensions; axis++) {
      const digit = Number(
        (code >> BigInt(dimensions * bit + axis)) & 1n,
      );
      quantized[axis] += digit * weight;
    }
  }

  const min = new Array<number>(dimensions);
  const max = new Array<number>(dimensions);
  for (let axis = 0; axis < dimensions; axis++) {
    const low = bounds.min[axis] as number;
    const high = bounds.max[axis] as number;
    const cell = quantized[axis] as number;
    let lowValue = low;
    let highValue = high;
    if (high !== low) {
      // Interpolate in a scaled space so a span that overflows to Infinity still yields finite
      // cell corners (multiplying the normalized fraction back by the same magnitude).
      const magnitude = Math.max(Math.abs(low), Math.abs(high), 1);
      const normalizedLow = low / magnitude;
      const normalizedHigh = high / magnitude;
      const delta = normalizedHigh - normalizedLow;
      lowValue = (normalizedLow + (cell / scale) * delta) * magnitude;
      highValue =
        cell >= scale - 1
          ? high
          : (normalizedLow + ((cell + 1) / scale) * delta) * magnitude;
    }
    // Pad by a few ulps so floating-point round-off can never exclude the
    // point that generated the code. Exact point tests still filter results.
    // The interpolation error is relative to the universe's magnitude on this axis, not to the
    // cell's own corners, and there is no absolute floor other than a few subnormal ulps: a floor
    // of 1 would swamp every cell of a tiny universe.
    const pad = Math.max(
      Math.max(Math.abs(low), Math.abs(high)) * Number.EPSILON * 8,
      4 * Number.MIN_VALUE,
    );
    min[axis] = lowValue - pad;
    max[axis] = highValue + pad;
  }
  return { min, max };
}
