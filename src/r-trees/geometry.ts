import type { Bounds } from "../core/index.ts";
import { validateDimensions } from "../spatial/geometry.ts";

import type {
  HilbertRTreeOptions,
  RPlusTreeOptions,
  RStarTreeOptions,
  RTreeOptions,
  RTreeSplit,
} from "./types.ts";

const DEFAULT_MAX_ENTRIES = 8;
const SPLITS: readonly RTreeSplit[] = ["quadratic", "linear", "rstar"];

/** Node capacities resolved from either R-tree option shape. */
export interface ResolvedRTreeCapacity {
  dimensions: number;
  maxEntries: number;
  minEntries: number;
}

/** Resolved construction options shared by every generic R-tree. */
export interface ResolvedRTreeOptions extends ResolvedRTreeCapacity {
  split: RTreeSplit;
}

/**
 * O(1): validates the dimension count and capacities shared by the R-tree and R+-tree. The
 * minimum occupancy is capped so that a node holding `B + 1` items can always be split into two
 * nodes that each respect it.
 */
function resolveCapacityOptions(
  options:
    | RTreeOptions
    | RPlusTreeOptions
    | RStarTreeOptions
    | HilbertRTreeOptions
    | undefined,
  name: string,
): ResolvedRTreeCapacity {
  if (options === null || typeof options !== "object") {
    throw new TypeError(`${name} requires a dimensions option`);
  }
  const dimensions = validateDimensions(options.dimensions);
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
    throw new RangeError(
      "minEntries must not exceed ceil(maxEntries / 2)",
    );
  }
  return { dimensions, maxEntries, minEntries };
}

/**
 * O(1): validates generic R-tree options. `dimensions` is required, `maxEntries` defaults to 8,
 * `minEntries` defaults to `ceil(maxEntries / 2)`, and the split heuristic defaults to
 * `quadratic`.
 */
export function resolveRTreeOptions(
  options: RTreeOptions | undefined,
  name: string,
): ResolvedRTreeOptions {
  const capacity = resolveCapacityOptions(options, name);
  const split = options?.split ?? "quadratic";
  if (typeof split !== "string") {
    throw new TypeError("split must be a string");
  }
  if (!SPLITS.includes(split as RTreeSplit)) {
    throw new RangeError(
      `split must be one of ${SPLITS.map((value) => `"${value}"`).join(", ")}`,
    );
  }
  return { ...capacity, split };
}

/** O(1): validates R+-tree options and resolves the default node capacities. */
export function resolveRPlusTreeOptions(
  options: RPlusTreeOptions | undefined,
  name: string,
): ResolvedRTreeCapacity {
  return resolveCapacityOptions(options, name);
}

/** O(1): validates R*-tree options and resolves the default node capacities. */
export function resolveRStarTreeOptions(
  options: RStarTreeOptions | undefined,
  name: string,
): ResolvedRTreeCapacity {
  return resolveCapacityOptions(options, name);
}

/** O(1): validates Hilbert R-tree options and resolves the default node capacities. */
export function resolveHilbertRTreeOptions(
  options: HilbertRTreeOptions | undefined,
  name: string,
): ResolvedRTreeCapacity {
  return resolveCapacityOptions(options, name);
}

/** O(d): smallest closed box containing both inputs. New arrays are always returned. */
export function unionBounds(a: Bounds, b: Bounds): Bounds {
  const dimensions = a.min.length;
  const min = new Array<number>(dimensions);
  const max = new Array<number>(dimensions);
  for (let axis = 0; axis < dimensions; axis++) {
    const aMin = a.min[axis] as number;
    const aMax = a.max[axis] as number;
    const bMin = b.min[axis] as number;
    const bMax = b.max[axis] as number;
    min[axis] = aMin < bMin ? aMin : bMin;
    max[axis] = aMax > bMax ? aMax : bMax;
  }
  return { min, max };
}

/** O(d): true when two boxes have identical corners. */
export function boundsEqual(a: Bounds, b: Bounds): boolean {
  for (let axis = 0; axis < a.min.length; axis++) {
    if (
      (a.min[axis] as number) !== (b.min[axis] as number) ||
      (a.max[axis] as number) !== (b.max[axis] as number)
    ) {
      return false;
    }
  }
  return true;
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

/** O(d): hypervolume of the box; zero for a flat or single-point box. */
export function boundsArea(bounds: Bounds): number {
  let area = 1;
  for (let axis = 0; axis < bounds.min.length; axis++) {
    area *= (bounds.max[axis] as number) - (bounds.min[axis] as number);
  }
  return area;
}

/**
 * O(d): hypervolume shared by two closed boxes. Boxes that only touch on a boundary have zero
 * overlap, which keeps the R+-tree split objective independent of rounding at shared edges.
 */
export function boundsIntersectionArea(a: Bounds, b: Bounds): number {
  let area = 1;
  for (let axis = 0; axis < a.min.length; axis++) {
    const min = Math.max(a.min[axis] as number, b.min[axis] as number);
    const max = Math.min(a.max[axis] as number, b.max[axis] as number);
    if (max <= min) {
      return 0;
    }
    area *= max - min;
  }
  return area;
}

/** O(d): sum of the box's edge lengths; used to break equal-area ties. */
export function boundsMargin(bounds: Bounds): number {
  let margin = 0;
  for (let axis = 0; axis < bounds.min.length; axis++) {
    margin += (bounds.max[axis] as number) - (bounds.min[axis] as number);
  }
  return margin;
}

/** O(d): additional area needed to cover `addition` with `current`. */
export function boundsEnlargement(current: Bounds, addition: Bounds): number {
  return boundsArea(unionBounds(current, addition)) - boundsArea(current);
}

/** O(d): midpoint of the box on one axis. */
export function boundsCenter(bounds: Bounds, axis: number): number {
  const min = bounds.min[axis] as number;
  const max = bounds.max[axis] as number;
  return (min + max) / 2;
}

/** O(d): true when `outer` contains `inner`. */
export function boundsContains(outer: Bounds, inner: Bounds): boolean {
  for (let axis = 0; axis < outer.min.length; axis++) {
    if (
      (inner.min[axis] as number) < (outer.min[axis] as number) ||
      (inner.max[axis] as number) > (outer.max[axis] as number)
    ) {
      return false;
    }
  }
  return true;
}

/**
 * O(1): smallest group size a split may produce. It is `minEntries`, raised to 2 whenever a node of
 * `B + 1` items can be split into two groups of two (`B >= 3`). With `minEntries = 1` a split could
 * otherwise create single-child nodes over and over (nested boxes do this), letting the height grow
 * linearly in `n`; groups of at least two keep the height logarithmic. `B = 2` must split three
 * items as 1 + 2, so it keeps the floor of one.
 */
export function splitMinimum(maxEntries: number, minEntries: number): number {
  return Math.max(minEntries, Math.min(2, Math.floor((maxEntries + 1) / 2)));
}

/** O(parts): balanced integer partition, e.g. 10 into 3 parts is [4, 3, 3]. */
export function distributeCounts(total: number, parts: number): number[] {
  const sizes = new Array<number>(parts);
  const base = Math.floor(total / parts);
  const extra = total % parts;
  for (let index = 0; index < parts; index++) {
    sizes[index] = base + (index < extra ? 1 : 0);
  }
  return sizes;
}

/** O(1): smallest integer `s` with `s^dimensions >= count`, computed without rounding drift. */
function sliceCount(count: number, dimensions: number): number {
  let slices = Math.max(1, Math.round(count ** (1 / dimensions)));
  while (slices > 1 && (slices - 1) ** dimensions >= count) {
    slices--;
  }
  while (slices ** dimensions < count) {
    slices++;
  }
  return slices;
}

/**
 * O(n log n): Sort-Tile-Recursive grouping. The `n` items are packed into `ceil(n / B)` groups whose
 * sizes differ by at most one, so every group holds between `ceil(B / 2)` and `B` items once
 * `n > B`. The first axis is sorted by box center and cut into `S = ceil(P^(1/d))` slabs of whole
 * groups (`P` groups in total); each slab recurses on the next axis, and the last axis is cut into
 * the groups themselves. Slab boundaries always fall on group boundaries, so no group straddles two
 * slabs. Ties order by lower corner and then `orderOf`.
 */
export function strGroups<U>(
  items: readonly U[],
  dimensions: number,
  maxEntries: number,
  boundsOf: (item: U) => Bounds,
  orderOf: (item: U) => number,
): U[][] {
  const work = items.slice();
  if (work.length === 0) {
    return [];
  }
  const groupCount = Math.ceil(work.length / maxEntries);
  const groupSizes = distributeCounts(work.length, groupCount);
  const groups: U[][] = [];

  const sortRange = (start: number, end: number, axis: number): void => {
    const segment = work.slice(start, end);
    segment.sort((a, b) => {
      const aBounds = boundsOf(a);
      const bBounds = boundsOf(b);
      return (
        boundsCenter(aBounds, axis) - boundsCenter(bBounds, axis) ||
        (aBounds.min[axis] as number) - (bBounds.min[axis] as number) ||
        orderOf(a) - orderOf(b)
      );
    });
    for (let index = 0; index < segment.length; index++) {
      work[start + index] = segment[index] as U;
    }
  };

  const tile = (
    start: number,
    end: number,
    firstGroup: number,
    count: number,
    axis: number,
  ): void => {
    const remaining = dimensions - axis;
    if (count > 1) {
      sortRange(start, end, axis);
    }
    if (remaining <= 1 || count <= 1) {
      let offset = start;
      for (let group = firstGroup; group < firstGroup + count; group++) {
        const size = groupSizes[group] as number;
        groups.push(work.slice(offset, offset + size));
        offset += size;
      }
      return;
    }
    const perSlab = distributeCounts(count, Math.min(count, sliceCount(count, remaining)));
    let offset = start;
    let group = firstGroup;
    for (const slabGroups of perSlab) {
      let size = 0;
      for (let index = group; index < group + slabGroups; index++) {
        size += groupSizes[index] as number;
      }
      tile(offset, offset + size, group, slabGroups, axis + 1);
      offset += size;
      group += slabGroups;
    }
  };

  tile(0, work.length, 0, groupCount, 0);
  return groups;
}
