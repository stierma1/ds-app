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

/** O(d): the geometric centre of a closed box. */
export function midpoint(bounds: Bounds): number[] {
  const center = new Array<number>(bounds.min.length);
  for (let axis = 0; axis < center.length; axis++) {
    center[axis] =
      ((bounds.min[axis] as number) + (bounds.max[axis] as number)) / 2;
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

/** O(d): squared Euclidean distance from `point` to the closest point of the closed box. */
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
    const span = max - min;
    if (span <= 0) {
      quantized[axis] = 0;
      continue;
    }
    const normalized = ((point[axis] as number) - min) / span;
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
    const origin = bounds.min[axis] as number;
    const span = (bounds.max[axis] as number) - origin;
    const cell = quantized[axis] as number;
    // Pad by a few ulps so floating-point round-off can never exclude the
    // point that generated the code. Exact point tests still filter results.
    const pad = Math.abs(span) * Number.EPSILON * 8;
    min[axis] = origin + (cell / scale) * span - pad;
    max[axis] =
      cell >= scale - 1
        ? (bounds.max[axis] as number) + pad
        : origin + ((cell + 1) / scale) * span + pad;
  }
  return { min, max };
}
