import {
  assertDefined,
  ContainerBase,
  serializeRecord,
} from "../core/index.ts";
import type { Bounds, NearestResult, Point } from "../core/index.ts";
import {
  boxDistance,
  NearestCollector,
  pruneTolerance,
  quickselect,
  sortCandidates,
  validateBounds,
  validateDimensions,
  validatePoint,
  validateRadius,
  withinRadius,
} from "../spatial/geometry.ts";
import type { DistanceCandidate } from "../spatial/geometry.ts";

import { readBVHPayload, resolveBVHDeserializeOptions } from "./serialization.ts";
import type {
  BVH as BVHContract,
  BVHBuild,
  BVHOptions,
  RayHit,
} from "./types.ts";

/** Default maximum number of entries per leaf. */
const DEFAULT_LEAF_SIZE = 4;
/** Number of centroid bins per axis evaluated by the binned SAH builder. */
const SAH_BINS = 16;
/**
 * Above the leaf size, an SAH plane must leave at least floor(m / SAH_MIN_SIDE_DIVISOR) of the m
 * items on each side; otherwise the node falls back to the median split. Without this floor, skewed
 * centroids (e.g. geometric spacing) let every binned split peel off a handful of items, giving
 * depth Θ(n) and an Θ(n²) build. With it every chain of splits shrinks geometrically, so the depth
 * is O(log n) and the build O(n log n).
 */
const SAH_MIN_SIDE_DIVISOR = 32;
/** Cost of visiting one internal node, relative to testing one entry (cost 1). */
const SAH_TRAVERSAL_COST = 1;
/** Accepted build strategies. */
const BUILDS: readonly BVHBuild[] = ["sah", "median", "lbvh"];

/** One logical entry; `active` is false after deletion until the record list is compacted. */
interface BVHRecord<T> {
  bounds: Bounds;
  value: T;
  seq: number;
  active: boolean;
}

/** One BVH node. Leaves hold 1..leafSize entries; internal nodes have exactly two children. */
class BVHNode<T> {
  bounds: Bounds;
  leaf: boolean;
  entries: BVHRecord<T>[] = [];
  left: BVHNode<T> | null = null;
  right: BVHNode<T> | null = null;
  parent: BVHNode<T> | null = null;

  constructor(leaf: boolean, bounds: Bounds) {
    this.leaf = leaf;
    this.bounds = bounds;
  }
}

/** A record together with its precomputed centroid and Morton code while a tree is built. */
interface BuildItem<T> {
  record: BVHRecord<T>;
  centroid: number[];
  code: bigint;
}

/** O(d): a fresh copy of a box, so node bounds never alias stored entries. */
function cloneBounds(bounds: Bounds): Bounds {
  return { min: [...bounds.min], max: [...bounds.max] };
}

/** O(d): smallest box covering both inputs; new arrays are always returned. */
function unionOf(a: Bounds, b: Bounds): Bounds {
  const min = new Array<number>(a.min.length);
  const max = new Array<number>(a.min.length);
  for (let axis = 0; axis < a.min.length; axis++) {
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
function sameBounds(a: Bounds, b: Bounds): boolean {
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

/** O(d): true when two closed boxes intersect, including when they only touch. */
function intersects(a: Bounds, b: Bounds): boolean {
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

/** O(d): true when the closed box `outer` contains `inner`. */
function contains(outer: Bounds, inner: Bounds): boolean {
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

/** O(d): box centroid, computed from halves so huge coordinates cannot overflow. */
function centroidOf(bounds: Bounds): number[] {
  const centroid = new Array<number>(bounds.min.length);
  for (let axis = 0; axis < bounds.min.length; axis++) {
    centroid[axis] =
      (bounds.min[axis] as number) * 0.5 + (bounds.max[axis] as number) * 0.5;
  }
  return centroid;
}

/** O(d): largest half-extent of a box; the common scale for overflow-free area comparisons. */
function largestHalfExtent(bounds: Bounds): number {
  let scale = 0;
  for (let axis = 0; axis < bounds.min.length; axis++) {
    const half =
      (bounds.max[axis] as number) * 0.5 - (bounds.min[axis] as number) * 0.5;
    if (half > scale) {
      scale = half;
    }
  }
  return scale;
}

/** Scaled surface measures of one box: `area` is the SAH surface, `margin` the edge sum. */
interface SurfaceMeasure {
  area: number;
  margin: number;
}

/**
 * O(d): surface measures of the box `[min, max]` read from `offset`, with every half-extent divided
 * by `scale` so no product overflows. `area` is the sum over axis pairs of extent products (half the
 * surface area in 3-D, the area in 2-D) and the plain length in 1-D; `margin` is the extent sum.
 * Only ratios of measures taken with the same scale are meaningful.
 */
function surfaceMeasure(
  min: ArrayLike<number>,
  max: ArrayLike<number>,
  offset: number,
  dimensions: number,
  scale: number,
): SurfaceMeasure {
  let sum = 0;
  let pairs = 0;
  for (let axis = 0; axis < dimensions; axis++) {
    const half =
      ((max[offset + axis] as number) * 0.5 -
        (min[offset + axis] as number) * 0.5) /
      scale;
    pairs += half * sum;
    sum += half;
  }
  return { area: dimensions === 1 ? sum : pairs, margin: sum };
}

/** O(d) per item: smallest box covering every item's record. */
function itemsBounds<T>(items: readonly BuildItem<T>[]): Bounds {
  const bounds = cloneBounds((items[0] as BuildItem<T>).record.bounds);
  const min = bounds.min as number[];
  const max = bounds.max as number[];
  for (let index = 1; index < items.length; index++) {
    const box = (items[index] as BuildItem<T>).record.bounds;
    for (let axis = 0; axis < min.length; axis++) {
      const lo = box.min[axis] as number;
      const hi = box.max[axis] as number;
      if (lo < (min[axis] as number)) {
        min[axis] = lo;
      }
      if (hi > (max[axis] as number)) {
        max[axis] = hi;
      }
    }
  }
  return bounds;
}

/** O(m·d): smallest box covering every entry or both children of `node`, or null when empty. */
function nodeBounds<T>(node: BVHNode<T>): Bounds | null {
  if (node.leaf) {
    if (node.entries.length === 0) {
      return null;
    }
    let bounds = cloneBounds((node.entries[0] as BVHRecord<T>).bounds);
    for (let index = 1; index < node.entries.length; index++) {
      bounds = unionOf(bounds, (node.entries[index] as BVHRecord<T>).bounds);
    }
    return bounds;
  }
  if (node.left === null || node.right === null) {
    return null;
  }
  return unionOf(node.left.bounds, node.right.bounds);
}

/** O(depth·d): recomputes every box on the path from `node` to the root. */
function refitUp<T>(node: BVHNode<T> | null): void {
  let current = node;
  while (current !== null) {
    const bounds = nodeBounds(current);
    if (bounds !== null) {
      current.bounds = bounds;
    }
    current = current.parent;
  }
}

/** O(n): every node, each child listed before its parent (reverse preorder). */
function postorderNodes<T>(root: BVHNode<T>): BVHNode<T>[] {
  const order: BVHNode<T>[] = [];
  const stack: BVHNode<T>[] = [root];
  while (stack.length > 0) {
    const node = stack.pop() as BVHNode<T>;
    order.push(node);
    if (!node.leaf) {
      if (node.left !== null) {
        stack.push(node.left);
      }
      if (node.right !== null) {
        stack.push(node.right);
      }
    }
  }
  order.reverse();
  return order;
}

/** O(m·d): axis on which the centroids spread the most (lowest axis on ties). */
function widestCentroidAxis<T>(
  items: readonly BuildItem<T>[],
  dimensions: number,
): number {
  let bestAxis = 0;
  let bestSpan = -1;
  for (let axis = 0; axis < dimensions; axis++) {
    let lo = Number.POSITIVE_INFINITY;
    let hi = Number.NEGATIVE_INFINITY;
    for (const item of items) {
      const c = item.centroid[axis] as number;
      if (c < lo) {
        lo = c;
      }
      if (c > hi) {
        hi = c;
      }
    }
    const span = hi * 0.5 - lo * 0.5;
    if (span > bestSpan) {
      bestSpan = span;
      bestAxis = axis;
    }
  }
  return bestAxis;
}

/**
 * O(m·d) worst case (introselect): splits at the median centroid on the widest centroid axis, ties
 * broken by insertion sequence. Both halves are non-empty for m ≥ 2 and hold at most ceil(m/2).
 * The order (centroid, then seq) is total, so the halves are fixed sets; a stable O(m) partition
 * around the selected median keeps each half in input order, so no half is ever re-sorted (sorting
 * both halves at every node made the median build O(n log² n)).
 */
function medianSplit<T>(
  items: readonly BuildItem<T>[],
  dimensions: number,
): [BuildItem<T>[], BuildItem<T>[]] {
  const axis = widestCentroidAxis(items, dimensions);
  const compare = (a: BuildItem<T>, b: BuildItem<T>): number =>
    (a.centroid[axis] as number) - (b.centroid[axis] as number) ||
    a.record.seq - b.record.seq;
  const copy = items.slice();
  const k = copy.length >> 1;
  quickselect(copy, k, compare);
  const pivot = copy[k] as BuildItem<T>;
  const left: BuildItem<T>[] = [];
  const right: BuildItem<T>[] = [];
  for (const item of items) {
    if (compare(item, pivot) < 0) {
      left.push(item);
    } else {
      right.push(item);
    }
  }
  return [left, right];
}

/**
 * O(m·d² + B·d²) where B is the bin count: binned surface-area heuristic. Centroids are binned on
 * every axis with a positive centroid spread and each of the B−1 bin planes is scored by
 * `area(L)·|L| + area(R)·|R|` (edge-sum cost breaks ties). Above leafSize a plane must leave at
 * least floor(m / SAH_MIN_SIDE_DIVISOR) items on each side; when none does, the node takes the
 * median split instead. Returns null for a leaf: when m ≤ leafSize and no split beats the leaf
 * cost `m`, or m ≤ leafSize with coincident centroids. When every centroid coincides but m >
 * leafSize the items are split in half in input order, so leaves never exceed leafSize. Flat nodes
 * (zero pair-area) are scored by edge sums instead.
 */
function sahSplit<T>(
  items: readonly BuildItem<T>[],
  bounds: Bounds,
  dimensions: number,
  leafSize: number,
): [BuildItem<T>[], BuildItem<T>[]] | null {
  const n = items.length;
  if (n <= 1) {
    return null;
  }
  const minSide = n > leafSize ? Math.max(1, Math.floor(n / SAH_MIN_SIDE_DIVISOR)) : 1;
  let spread = false;
  const scale = largestHalfExtent(bounds);
  let bestAxis = -1;
  let bestPlane = -1;
  let bestPrimary = Number.POSITIVE_INFINITY;
  let bestSecondary = Number.POSITIVE_INFINITY;
  let nodeMetric = 1;
  let binLo = 0;
  let binSpan = 1;

  if (scale > 0) {
    const nodeMeasure = surfaceMeasure(bounds.min, bounds.max, 0, dimensions, scale);
    const useMargin = !(nodeMeasure.area > 0);
    nodeMetric = useMargin ? nodeMeasure.margin : nodeMeasure.area;
    const binMin = new Float64Array(SAH_BINS * dimensions);
    const binMax = new Float64Array(SAH_BINS * dimensions);
    const counts = new Int32Array(SAH_BINS);
    const runMin = new Float64Array(dimensions);
    const runMax = new Float64Array(dimensions);
    const rightPrimary = new Float64Array(SAH_BINS);
    const rightSecondary = new Float64Array(SAH_BINS);

    for (let axis = 0; axis < dimensions; axis++) {
      let lo = Number.POSITIVE_INFINITY;
      let hi = Number.NEGATIVE_INFINITY;
      for (const item of items) {
        const c = item.centroid[axis] as number;
        if (c < lo) {
          lo = c;
        }
        if (c > hi) {
          hi = c;
        }
      }
      const span = hi * 0.5 - lo * 0.5;
      if (!(span > 0)) {
        continue;
      }
      spread = true;
      binMin.fill(Number.POSITIVE_INFINITY);
      binMax.fill(Number.NEGATIVE_INFINITY);
      counts.fill(0);
      for (const item of items) {
        const bin = binIndex(item.centroid[axis] as number, lo, span);
        counts[bin]++;
        const base = bin * dimensions;
        const box = item.record.bounds;
        for (let k = 0; k < dimensions; k++) {
          const mn = box.min[k] as number;
          const mx = box.max[k] as number;
          if (mn < (binMin[base + k] as number)) {
            binMin[base + k] = mn;
          }
          if (mx > (binMax[base + k] as number)) {
            binMax[base + k] = mx;
          }
        }
      }

      // Suffix sweep: measures of the union of bins [plane, B).
      runMin.fill(Number.POSITIVE_INFINITY);
      runMax.fill(Number.NEGATIVE_INFINITY);
      let rightCount = 0;
      for (let bin = SAH_BINS - 1; bin >= 1; bin--) {
        accumulateBin(runMin, runMax, binMin, binMax, bin, dimensions);
        rightCount += counts[bin] as number;
        if (rightCount > 0) {
          const measure = surfaceMeasure(runMin, runMax, 0, dimensions, scale);
          rightPrimary[bin] = useMargin ? measure.margin : measure.area;
          rightSecondary[bin] = measure.margin;
        }
      }

      // Prefix sweep: score every plane with both sides non-empty.
      runMin.fill(Number.POSITIVE_INFINITY);
      runMax.fill(Number.NEGATIVE_INFINITY);
      let leftCount = 0;
      for (let bin = 0; bin < SAH_BINS - 1; bin++) {
        accumulateBin(runMin, runMax, binMin, binMax, bin, dimensions);
        leftCount += counts[bin] as number;
        const plane = bin + 1;
        const remaining = n - leftCount;
        if (leftCount < minSide || remaining < minSide) {
          continue;
        }
        const measure = surfaceMeasure(runMin, runMax, 0, dimensions, scale);
        const primary =
          (useMargin ? measure.margin : measure.area) * leftCount +
          (rightPrimary[plane] as number) * remaining;
        const secondary =
          measure.margin * leftCount + (rightSecondary[plane] as number) * remaining;
        if (
          primary < bestPrimary ||
          (primary === bestPrimary && secondary < bestSecondary)
        ) {
          bestPrimary = primary;
          bestSecondary = secondary;
          bestAxis = axis;
          bestPlane = plane;
          binLo = lo;
          binSpan = span;
        }
      }
    }
  }

  if (bestAxis < 0 && spread) {
    // Every plane is too lopsided (only possible above the leaf size): take the median split.
    return medianSplit(items, dimensions);
  }
  if (bestAxis < 0) {
    // Every centroid coincides: no plane separates them.
    if (n <= leafSize) {
      return null;
    }
    const mid = n >> 1;
    return [items.slice(0, mid), items.slice(mid)];
  }
  if (n <= leafSize) {
    const splitCost = SAH_TRAVERSAL_COST + bestPrimary / nodeMetric;
    if (!(splitCost < n)) {
      return null;
    }
  }
  const left: BuildItem<T>[] = [];
  const right: BuildItem<T>[] = [];
  for (const item of items) {
    if (binIndex(item.centroid[bestAxis] as number, binLo, binSpan) < bestPlane) {
      left.push(item);
    } else {
      right.push(item);
    }
  }
  return [left, right];
}

/** O(1): SAH bin of a centroid coordinate; `lo` is the centroid minimum, `span` its half-spread. */
function binIndex(c: number, lo: number, span: number): number {
  const ratio = (c * 0.5 - lo * 0.5) / span;
  const bin = Math.floor(ratio * SAH_BINS);
  return bin < 0 ? 0 : bin >= SAH_BINS ? SAH_BINS - 1 : bin;
}

/** O(d): grows the running box by bin `bin` of the per-bin boxes. */
function accumulateBin(
  runMin: Float64Array,
  runMax: Float64Array,
  binMin: Float64Array,
  binMax: Float64Array,
  bin: number,
  dimensions: number,
): void {
  const base = bin * dimensions;
  for (let k = 0; k < dimensions; k++) {
    if ((binMin[base + k] as number) < (runMin[k] as number)) {
      runMin[k] = binMin[base + k] as number;
    }
    if ((binMax[base + k] as number) > (runMax[k] as number)) {
      runMax[k] = binMax[base + k] as number;
    }
  }
}

/**
 * O(n·d·b): assigns Morton codes from the centroids quantized over the centroid bounds, with
 * `b = max(1, min(32, floor(64 / d)))` bits per axis interleaved from the most significant bit.
 * Axes with zero centroid spread quantize to zero.
 */
function assignMortonCodes<T>(items: BuildItem<T>[], dimensions: number): void {
  const bits = Math.max(1, Math.min(32, Math.floor(64 / dimensions)));
  const cells = 2 ** bits;
  const lo = new Array<number>(dimensions).fill(Number.POSITIVE_INFINITY);
  const hi = new Array<number>(dimensions).fill(Number.NEGATIVE_INFINITY);
  for (const item of items) {
    for (let axis = 0; axis < dimensions; axis++) {
      const c = item.centroid[axis] as number;
      if (c < (lo[axis] as number)) {
        lo[axis] = c;
      }
      if (c > (hi[axis] as number)) {
        hi[axis] = c;
      }
    }
  }
  const spans = lo.map((low, axis) => (hi[axis] as number) * 0.5 - low * 0.5);
  const quantized = new Array<number>(dimensions);
  for (const item of items) {
    for (let axis = 0; axis < dimensions; axis++) {
      const span = spans[axis] as number;
      if (!(span > 0)) {
        quantized[axis] = 0;
        continue;
      }
      const ratio =
        ((item.centroid[axis] as number) * 0.5 - (lo[axis] as number) * 0.5) / span;
      const cell = Math.floor(ratio * cells);
      quantized[axis] = cell < 0 ? 0 : cell >= cells ? cells - 1 : cell;
    }
    let digits = "0b";
    for (let bit = bits - 1; bit >= 0; bit--) {
      for (let axis = 0; axis < dimensions; axis++) {
        digits += ((quantized[axis] as number) >>> bit) & 1 ? "1" : "0";
      }
    }
    item.code = BigInt(digits);
  }
}

/**
 * O(log m + b): LBVH split of a Morton-sorted range at the highest bit where the first and last
 * codes differ (binary search for the first code with that bit set). Identical codes split at the
 * middle. Returns null when the range fits in a leaf.
 */
function lbvhSplit<T>(
  items: readonly BuildItem<T>[],
  leafSize: number,
): [BuildItem<T>[], BuildItem<T>[]] | null {
  const n = items.length;
  if (n <= leafSize) {
    return null;
  }
  const first = (items[0] as BuildItem<T>).code;
  const last = (items[n - 1] as BuildItem<T>).code;
  if (first === last) {
    const mid = n >> 1;
    return [items.slice(0, mid), items.slice(mid)];
  }
  const bit = BigInt((first ^ last).toString(2).length - 1);
  let low = 1;
  let high = n - 1;
  while (low < high) {
    const mid = (low + high) >> 1;
    if ((((items[mid] as BuildItem<T>).code >> bit) & 1n) === 1n) {
      high = mid;
    } else {
      low = mid + 1;
    }
  }
  return [items.slice(0, low), items.slice(low)];
}

/**
 * O(n log n) worst case for every strategy (d, B and the Morton width are constants): every split
 * is O(m) and the depth is O(log n) — median splits halve, SAH splits keep at least m/32 items on
 * each side above leafSize, and LBVH splits consume one of at most 64 code bits or halve a run of
 * identical codes. Items stay in input order except for the LBVH Morton sort, and nothing is
 * re-sorted per node. Builds with an explicit work stack, so deep splits cannot overflow the stack.
 */
function buildTree<T>(
  records: readonly BVHRecord<T>[],
  dimensions: number,
  leafSize: number,
  method: BVHBuild,
): BVHNode<T> | null {
  if (records.length === 0) {
    return null;
  }
  const items: BuildItem<T>[] = records.map((record) => ({
    record,
    centroid: centroidOf(record.bounds),
    code: 0n,
  }));
  if (method === "lbvh") {
    assignMortonCodes(items, dimensions);
    items.sort((a, b) =>
      a.code < b.code ? -1 : a.code > b.code ? 1 : a.record.seq - b.record.seq,
    );
  }
  const root = new BVHNode<T>(true, cloneBounds((records[0] as BVHRecord<T>).bounds));
  const stack: Array<{ items: BuildItem<T>[]; node: BVHNode<T> }> = [
    { items, node: root },
  ];
  while (stack.length > 0) {
    const task = stack.pop() as { items: BuildItem<T>[]; node: BVHNode<T> };
    const node = task.node;
    node.bounds = itemsBounds(task.items);
    let split: [BuildItem<T>[], BuildItem<T>[]] | null;
    if (method === "sah") {
      split = sahSplit(task.items, node.bounds, dimensions, leafSize);
    } else if (method === "median") {
      split =
        task.items.length <= leafSize ? null : medianSplit(task.items, dimensions);
    } else {
      split = lbvhSplit(task.items, leafSize);
    }
    if (split === null) {
      node.leaf = true;
      node.entries = task.items
        .map((item) => item.record)
        .sort((a, b) => a.seq - b.seq);
      continue;
    }
    node.leaf = false;
    const left = new BVHNode<T>(true, node.bounds);
    const right = new BVHNode<T>(true, node.bounds);
    left.parent = node;
    right.parent = node;
    node.left = left;
    node.right = right;
    stack.push({ items: split[1], node: right });
    stack.push({ items: split[0], node: left });
  }
  return root;
}

/**
 * O(d) per axis: slab test of the ray `origin + t·direction` against a closed box. Returns the
 * clipped interval `[max(0, tEnter), min(tExit, maxDistance)]` when it is non-empty, else null.
 * Zero direction components require the origin to lie within the slab on that axis. Because every
 * operation is monotone, a box inside another never reports a hit its container misses.
 */
function slab(
  origin: Point,
  direction: Point,
  maxDistance: number,
  bounds: Bounds,
): [number, number] | null {
  let enter = Number.NEGATIVE_INFINITY;
  let exit = Number.POSITIVE_INFINITY;
  for (let axis = 0; axis < origin.length; axis++) {
    const o = origin[axis] as number;
    const dir = direction[axis] as number;
    const min = bounds.min[axis] as number;
    const max = bounds.max[axis] as number;
    if (dir === 0) {
      if (o < min || o > max) {
        return null;
      }
      continue;
    }
    const t1 = (min - o) / dir;
    const t2 = (max - o) / dir;
    const near = t1 < t2 ? t1 : t2;
    const far = t1 < t2 ? t2 : t1;
    if (near > enter) {
      enter = near;
    }
    if (far < exit) {
      exit = far;
    }
  }
  const tMin = enter > 0 ? enter : 0;
  // `+ 0` normalizes a negative zero (a face exactly at the origin) to +0.
  const tMax = (exit < maxDistance ? exit : maxDistance) + 0;
  return tMin <= tMax ? [tMin, tMax] : null;
}

/** O(d): scaled edge sum used to decide which side of a node pair to descend first. */
function descentSize(bounds: Bounds): number {
  let sum = 0;
  for (let axis = 0; axis < bounds.min.length; axis++) {
    sum += (bounds.max[axis] as number) * 0.5 - (bounds.min[axis] as number) * 0.5;
  }
  return sum;
}

/**
 * O(n_a + n_b + output) typical, O(n_a·n_b) worst: simultaneous descent of two subtrees reporting
 * every intersecting record pair `(a-side, b-side)`. The larger internal node is split first.
 */
function collectPairs<T>(
  a: BVHNode<T>,
  b: BVHNode<T>,
  emit: (x: BVHRecord<T>, y: BVHRecord<T>) => void,
): void {
  const stack: Array<[BVHNode<T>, BVHNode<T>]> = [[a, b]];
  while (stack.length > 0) {
    const [x, y] = stack.pop() as [BVHNode<T>, BVHNode<T>];
    if (!intersects(x.bounds, y.bounds)) {
      continue;
    }
    if (x.leaf && y.leaf) {
      for (const p of x.entries) {
        for (const q of y.entries) {
          if (intersects(p.bounds, q.bounds)) {
            emit(p, q);
          }
        }
      }
      continue;
    }
    if (y.leaf || (!x.leaf && descentSize(x.bounds) >= descentSize(y.bounds))) {
      stack.push([x.left as BVHNode<T>, y], [x.right as BVHNode<T>, y]);
    } else {
      stack.push([x, y.left as BVHNode<T>], [x, y.right as BVHNode<T>]);
    }
  }
}

/** O(1): validates and resolves the construction options. */
function resolveBVHOptions(
  options: BVHOptions,
): { dimensions: number; build: BVHBuild; leafSize: number } {
  if (options === null || typeof options !== "object") {
    throw new TypeError("BVH requires a dimensions option");
  }
  const dimensions = validateDimensions(options.dimensions);
  const build = options.build ?? "sah";
  if (typeof build !== "string") {
    throw new TypeError("build must be a string");
  }
  if (!BUILDS.includes(build)) {
    throw new RangeError('build must be "sah", "median", or "lbvh"');
  }
  const leafSize = options.leafSize ?? DEFAULT_LEAF_SIZE;
  if (typeof leafSize !== "number" || !Number.isInteger(leafSize)) {
    throw new TypeError("leafSize must be an integer");
  }
  if (leafSize < 1) {
    throw new RangeError("leafSize must be at least 1");
  }
  return { dimensions, build, leafSize };
}

/**
 * Bounding-volume hierarchy over axis-aligned boxes in `d` dimensions: a binary, unbalanced tree
 * whose leaves hold up to `leafSize` entries. `build` constructs the tree top-down with the binned
 * surface-area heuristic (`sah`), median centroid splits (`median`), or Morton-ordered linear BVH
 * construction (`lbvh`). `insert` and `delete` update the tree incrementally (degrading quality),
 * and `refit` keeps the topology while recomputing every box after the entries move.
 *
 * Queries prune by box tests: `search` and `nearest`/`range` match the R-tree semantics, `raycast`
 * reports every box a ray passes through, and `overlaps`/`selfOverlaps` are broad-phase collision
 * queries. Every traversal uses explicit stacks, so deep trees cannot overflow the call stack.
 */
export class BVH<T> extends ContainerBase<T> implements BVHContract<T> {
  readonly dimensions: number;
  readonly buildMethod: BVHBuild;
  readonly leafSize: number;

  /** Shared entry list in insertion order; active records are the logical contents. */
  protected entries: BVHRecord<T>[] = [];
  protected root: BVHNode<T> | null = null;
  private _nextSeq = 0;
  /** Number of node boxes tested by the most recent `raycast`; exposed for benchmarks and tests. */
  private _nodesVisited = 0;

  /** O(1): resolves and validates the dimension count, build strategy, and leaf size. */
  constructor(options: BVHOptions) {
    super();
    const resolved = resolveBVHOptions(options);
    this.dimensions = resolved.dimensions;
    this.buildMethod = resolved.build;
    this.leafSize = resolved.leafSize;
  }

  /**
   * O(n log n): validates a serialized BVH completely (malformed input throws TypeError before
   * anything is built) and rebuilds it with `build`, using the serialized strategy unless overridden.
   */
  static deserialize<T>(json: unknown, options?: Partial<BVHOptions>): BVH<T> {
    const payload = readBVHPayload<T>(json, "BVH");
    const resolved = resolveBVHDeserializeOptions(payload, options, "BVH");
    const tree = new BVH<T>(resolved);
    tree.build(payload.entries);
    return tree;
  }

  /** O(n): number of node levels on the deepest path; zero when empty and one for a root leaf. */
  get height(): number {
    if (this.root === null) {
      return 0;
    }
    let height = 0;
    const stack: Array<[BVHNode<T>, number]> = [[this.root, 1]];
    while (stack.length > 0) {
      const [node, depth] = stack.pop() as [BVHNode<T>, number];
      if (depth > height) {
        height = depth;
      }
      if (!node.leaf) {
        stack.push([node.left as BVHNode<T>, depth + 1], [node.right as BVHNode<T>, depth + 1]);
      }
    }
    return height;
  }

  /**
   * O(depth·d), O(log n) depth on average for built trees: descends to the child whose surface area
   * grows least (ties: smaller edge-sum growth, smaller area, then left), appends to that leaf, and
   * splits an overfull leaf into two leaves at the median of its longest centroid axis.
   */
  insert(bounds: Bounds, value: T): void {
    const box = validateBounds(bounds, this.dimensions);
    assertDefined(value, "value");
    const record: BVHRecord<T> = {
      bounds: box,
      value,
      seq: this._nextSeq++,
      active: true,
    };
    this.entries.push(record);
    this._size++;
    this.insertRecord(record);
    this.touch();
  }

  /**
   * O(n·d) worst, O(depth·d) typical: removes the earliest-inserted active entry with exactly
   * `bounds` (and `=== value` when supplied), pruning by box containment. An emptied leaf is removed
   * and its sibling takes the parent's place; ancestors are refitted.
   */
  delete(bounds: Bounds, value?: T): boolean {
    const target = validateBounds(bounds, this.dimensions);
    if (this.root === null || this._size === 0) {
      return false;
    }
    let best: BVHRecord<T> | null = null;
    let bestLeaf: BVHNode<T> | null = null;
    const stack: BVHNode<T>[] = [this.root];
    while (stack.length > 0) {
      const node = stack.pop() as BVHNode<T>;
      if (!contains(node.bounds, target)) {
        continue;
      }
      if (!node.leaf) {
        stack.push(node.left as BVHNode<T>, node.right as BVHNode<T>);
        continue;
      }
      for (const entry of node.entries) {
        if (
          entry.active &&
          (best === null || entry.seq < best.seq) &&
          sameBounds(entry.bounds, target) &&
          (value === undefined || entry.value === value)
        ) {
          best = entry;
          bestLeaf = node;
        }
      }
    }
    if (best === null || bestLeaf === null) {
      return false;
    }
    best.active = false;
    this._size--;
    if (this._size === 0) {
      this.root = null;
      this.entries = [];
      this._nextSeq = 0;
      this.touch();
      return true;
    }
    const leaf = bestLeaf;
    leaf.entries.splice(leaf.entries.indexOf(best), 1);
    if (leaf.entries.length > 0) {
      refitUp(leaf);
    } else {
      const parent = leaf.parent as BVHNode<T>;
      const sibling = (parent.left === leaf ? parent.right : parent.left) as BVHNode<T>;
      const grand = parent.parent;
      sibling.parent = grand;
      leaf.parent = null;
      parent.parent = null;
      if (grand === null) {
        this.root = sibling;
      } else {
        if (grand.left === parent) {
          grand.left = sibling;
        } else {
          grand.right = sibling;
        }
        refitUp(grand);
      }
    }
    this.compactRecords();
    this.touch();
    return true;
  }

  /** O(n): discards every entry. */
  override clear(): void {
    this.root = null;
    this.entries = [];
    this._size = 0;
    this._nextSeq = 0;
    this.touch();
  }

  /** O(n): active values in insertion order. */
  override toArray(): T[] {
    const values: T[] = [];
    for (const record of this.entries) {
      if (record.active) {
        values.push(record.value);
      }
    }
    return values;
  }

  /** O(n) to snapshot, O(1) per step; a mutation invalidates live iterators. */
  override [Symbol.iterator](): IterableIterator<T> {
    return this.snapshotIterator(this.toArray());
  }

  /**
   * O(n log n) expected: validates every pair first (on error the old contents stay), then replaces
   * the contents with a tree built by the configured strategy. Insertion order is input order.
   */
  build(entries: Iterable<readonly [Bounds, T]>): void {
    const checked = this.checkEntries(entries, "build");
    this.entries = checked.map(([bounds, value], seq) => ({
      bounds,
      value,
      seq,
      active: true,
    }));
    this._size = this.entries.length;
    this._nextSeq = this.entries.length;
    this.root = buildTree(this.entries, this.dimensions, this.leafSize, this.buildMethod);
    this.touch();
  }

  /**
   * O(n·d): keeps the topology and recomputes every box bottom-up from new bounds. `entries` must
   * hold exactly the current values (matched by value, duplicates in insertion order), each with new
   * valid bounds. Bad bounds throw TypeError/RangeError and mismatched value sets throw RangeError,
   * both before anything is modified.
   */
  refit(entries: Iterable<readonly [Bounds, T]>): void {
    const checked = this.checkEntries(entries, "refit");
    const pending = new Map<T, BVHRecord<T>[]>();
    for (const record of this.entries) {
      if (!record.active) {
        continue;
      }
      const list = pending.get(record.value);
      if (list === undefined) {
        pending.set(record.value, [record]);
      } else {
        list.push(record);
      }
    }
    const cursor = new Map<T, number>();
    const assignments: Array<[BVHRecord<T>, Bounds]> = [];
    for (const [bounds, value] of checked) {
      const list = pending.get(value);
      const used = cursor.get(value) ?? 0;
      if (list === undefined || used >= list.length) {
        throw new RangeError("refit entries contain a value that is not in the BVH");
      }
      cursor.set(value, used + 1);
      assignments.push([list[used] as BVHRecord<T>, bounds]);
    }
    if (assignments.length !== this._size) {
      throw new RangeError("refit entries must contain every value in the BVH");
    }
    for (const [record, bounds] of assignments) {
      record.bounds = bounds;
    }
    if (this.root !== null) {
      for (const node of postorderNodes(this.root)) {
        node.bounds = nodeBounds(node) as Bounds;
      }
    }
    this.touch();
  }

  /** O(depth + k·d) typical, O(n·d) worst: values whose boxes intersect the closed query box, in insertion order. */
  search(bounds: Bounds): T[] {
    const query = validateBounds(bounds, this.dimensions);
    const found: BVHRecord<T>[] = [];
    if (this.root !== null) {
      const stack: BVHNode<T>[] = [this.root];
      while (stack.length > 0) {
        const node = stack.pop() as BVHNode<T>;
        if (!intersects(node.bounds, query)) {
          continue;
        }
        if (node.leaf) {
          for (const entry of node.entries) {
            if (intersects(entry.bounds, query)) {
              found.push(entry);
            }
          }
        } else {
          stack.push(node.right as BVHNode<T>, node.left as BVHNode<T>);
        }
      }
    }
    found.sort((a, b) => a.seq - b.seq);
    return found.map((record) => record.value);
  }

  /**
   * O((depth + k)·log k) typical, O(n log k) worst: up to `k` entries nearest to `point` by box
   * distance (zero inside), ordered by distance then insertion order. Ordered depth-first
   * branch-and-bound visits the nearer child first and prunes boxes beyond the k-th distance.
   */
  nearest(point: Point, k = 1): NearestResult<T>[] {
    const query = validatePoint(point, this.dimensions);
    if (typeof k !== "number" || !Number.isInteger(k)) {
      throw new TypeError("k must be an integer");
    }
    if (k < 0) {
      throw new RangeError("k must be non-negative");
    }
    if (k === 0 || this.root === null || this._size === 0) {
      return [];
    }
    const collector = new NearestCollector<T>(k);
    const stack: Array<[BVHNode<T>, number]> = [
      [this.root, boxDistance(query, this.root.bounds)],
    ];
    while (stack.length > 0) {
      const [node, distance] = stack.pop() as [BVHNode<T>, number];
      if (
        collector.full &&
        distance > collector.threshold + pruneTolerance(distance, collector.threshold)
      ) {
        continue;
      }
      if (node.leaf) {
        for (const entry of node.entries) {
          collector.add(entry.value, boxDistance(query, entry.bounds), entry.seq);
        }
        continue;
      }
      const left = node.left as BVHNode<T>;
      const right = node.right as BVHNode<T>;
      const leftDistance = boxDistance(query, left.bounds);
      const rightDistance = boxDistance(query, right.bounds);
      if (rightDistance < leftDistance) {
        stack.push([left, leftDistance], [right, rightDistance]);
      } else {
        stack.push([right, rightDistance], [left, leftDistance]);
      }
    }
    return collector.results().map((candidate) => ({
      value: candidate.value,
      distance: candidate.distance,
    }));
  }

  /**
   * O(depth + k log k) typical, O(n·d) worst: every entry whose box is within the closed Euclidean
   * `radius` of `point`, ordered by distance then insertion order.
   */
  range(point: Point, radius: number): NearestResult<T>[] {
    const query = validatePoint(point, this.dimensions);
    const limit = validateRadius(radius);
    const found: DistanceCandidate<T>[] = [];
    if (this.root !== null) {
      const stack: BVHNode<T>[] = [this.root];
      while (stack.length > 0) {
        const node = stack.pop() as BVHNode<T>;
        const nodeDistance = boxDistance(query, node.bounds);
        if (
          nodeDistance > limit &&
          nodeDistance - limit > pruneTolerance(nodeDistance, limit)
        ) {
          continue;
        }
        if (node.leaf) {
          for (const entry of node.entries) {
            const distance = boxDistance(query, entry.bounds);
            if (withinRadius(distance, limit)) {
              found.push({ value: entry.value, distance, seq: entry.seq });
            }
          }
        } else {
          stack.push(node.right as BVHNode<T>, node.left as BVHNode<T>);
        }
      }
    }
    return sortCandidates(found).map((candidate) => ({
      value: candidate.value,
      distance: candidate.distance,
    }));
  }

  /**
   * O(visited·d + h log h) for h hits: every entry whose closed box the ray `origin + t·direction`
   * (t ≥ 0) passes through within `maxDistance` (measured in `t`), as `{value, tMin, tMax}` sorted by
   * `tMin` then insertion order. Internal nodes are pruned by the same slab test; grazing a face,
   * edge, or corner counts as a hit. The number of node boxes tested is kept in `_nodesVisited`.
   */
  raycast(origin: Point, direction: Point, maxDistance = Number.POSITIVE_INFINITY): RayHit<T>[] {
    const start = validatePoint(origin, this.dimensions, "origin");
    const dir = validatePoint(direction, this.dimensions, "direction");
    if (dir.every((component) => component === 0)) {
      throw new RangeError("direction must not be the zero vector");
    }
    if (typeof maxDistance !== "number" || Number.isNaN(maxDistance)) {
      throw new TypeError("maxDistance must be a number");
    }
    if (maxDistance < 0) {
      throw new RangeError("maxDistance must be non-negative");
    }
    this._nodesVisited = 0;
    const hits: Array<{ record: BVHRecord<T>; tMin: number; tMax: number }> = [];
    if (this.root !== null) {
      const stack: BVHNode<T>[] = [this.root];
      while (stack.length > 0) {
        const node = stack.pop() as BVHNode<T>;
        this._nodesVisited++;
        if (slab(start, dir, maxDistance, node.bounds) === null) {
          continue;
        }
        if (node.leaf) {
          for (const entry of node.entries) {
            const interval = slab(start, dir, maxDistance, entry.bounds);
            if (interval !== null) {
              hits.push({ record: entry, tMin: interval[0], tMax: interval[1] });
            }
          }
        } else {
          stack.push(node.right as BVHNode<T>, node.left as BVHNode<T>);
        }
      }
    }
    hits.sort((a, b) => a.tMin - b.tMin || a.record.seq - b.record.seq);
    return hits.map((hit) => ({ value: hit.record.value, tMin: hit.tMin, tMax: hit.tMax }));
  }

  /**
   * O(n + m + p log p) typical for p reported pairs, O(n·m) worst: every `[a, b]` with `a` from this
   * BVH and `b` from `other` whose closed boxes intersect, sorted by this insertion order then the
   * other's. `overlaps(this)` reports every ordered pair, including `[x, x]`.
   */
  overlaps(other: BVHContract<T>): Array<[T, T]> {
    if (!(other instanceof BVH)) {
      throw new TypeError("overlaps requires a BVH");
    }
    const peer = other as BVH<T>;
    if (peer.dimensions !== this.dimensions) {
      throw new RangeError("overlaps requires a BVH with the same dimensions");
    }
    const pairs: Array<[BVHRecord<T>, BVHRecord<T>]> = [];
    if (this.root !== null && peer.root !== null) {
      collectPairs(this.root, peer.root, (a, b) => pairs.push([a, b]));
    }
    pairs.sort((x, y) => x[0].seq - y[0].seq || x[1].seq - y[1].seq);
    return pairs.map(([a, b]) => [a.value, b.value]);
  }

  /**
   * O(n + p log p) typical for p reported pairs, O(n²) worst: every unordered pair of distinct
   * entries whose closed boxes intersect, once, as `[earlier, later]` by insertion order and sorted
   * by those positions. Uses a self-descent: each node pairs within its children and across them.
   */
  selfOverlaps(): Array<[T, T]> {
    const pairs: Array<[BVHRecord<T>, BVHRecord<T>]> = [];
    const emit = (a: BVHRecord<T>, b: BVHRecord<T>): void => {
      pairs.push(a.seq < b.seq ? [a, b] : [b, a]);
    };
    if (this.root !== null) {
      const stack: BVHNode<T>[] = [this.root];
      while (stack.length > 0) {
        const node = stack.pop() as BVHNode<T>;
        if (node.leaf) {
          const list = node.entries;
          for (let i = 0; i < list.length; i++) {
            for (let j = i + 1; j < list.length; j++) {
              const a = list[i] as BVHRecord<T>;
              const b = list[j] as BVHRecord<T>;
              if (intersects(a.bounds, b.bounds)) {
                emit(a, b);
              }
            }
          }
          continue;
        }
        const left = node.left as BVHNode<T>;
        const right = node.right as BVHNode<T>;
        collectPairs(left, right, emit);
        stack.push(left, right);
      }
    }
    pairs.sort((x, y) => x[0].seq - y[0].seq || x[1].seq - y[1].seq);
    return pairs.map(([a, b]) => [a.value, b.value]);
  }

  /** O(n): serializes the options and the active boxes in insertion order. */
  override serialize(): string {
    const entries: Array<[Bounds, T]> = [];
    for (const record of this.entries) {
      if (!record.active) {
        continue;
      }
      if (record.value === undefined) {
        throw new TypeError("Cannot serialize an undefined value");
      }
      entries.push([cloneBounds(record.bounds), record.value]);
    }
    return serializeRecord("BVH", {
      dimensions: this.dimensions,
      build: this.buildMethod,
      leafSize: this.leafSize,
      entries,
    });
  }

  /**
   * O(n·d): checks the record list and size, parent links, binary internal nodes, leaf occupancy
   * (1..leafSize active entries), that every node box exactly equals the union of its contents, and
   * that every active record is reachable exactly once.
   */
  override validate(): true | string {
    let active = 0;
    let previousSeq = -1;
    for (const record of this.entries) {
      if (
        !Number.isInteger(record.seq) ||
        record.seq <= previousSeq ||
        record.seq >= this._nextSeq
      ) {
        return "entries are not in strictly increasing insertion order";
      }
      previousSeq = record.seq;
      if (record.value === undefined) {
        return "an entry has an undefined value";
      }
      try {
        validateBounds(record.bounds, this.dimensions);
      } catch (error) {
        return error instanceof Error ? error.message : "an entry has invalid bounds";
      }
      if (record.active) {
        active++;
      }
    }
    if (active !== this._size) {
      return `size is ${this._size} but ${active} entries are active`;
    }
    if (this._size === 0) {
      return this.root === null ? true : "bvh root is not empty";
    }
    if (this.root === null) {
      return "bvh root is missing";
    }
    if (this.root.parent !== null) {
      return "bvh root has a parent";
    }

    const seen = new Set<BVHRecord<T>>();
    const visited = new Set<BVHNode<T>>();
    const stack: BVHNode<T>[] = [this.root];
    const order: BVHNode<T>[] = [];
    while (stack.length > 0) {
      const node = stack.pop() as BVHNode<T>;
      if (visited.has(node)) {
        return "bvh node is reachable more than once";
      }
      visited.add(node);
      order.push(node);
      try {
        validateBounds(node.bounds, this.dimensions);
      } catch {
        return "bvh node has invalid bounds";
      }
      if (node.leaf) {
        if (node.left !== null || node.right !== null) {
          return "bvh leaf has children";
        }
        if (node.entries.length === 0) {
          return "bvh leaf is empty";
        }
        if (node.entries.length > this.leafSize) {
          return "bvh leaf exceeds leafSize";
        }
        for (const entry of node.entries) {
          if (!entry.active) {
            return "bvh leaf contains an inactive entry";
          }
          if (seen.has(entry)) {
            return "bvh stores an entry more than once";
          }
          seen.add(entry);
        }
        continue;
      }
      if (node.entries.length !== 0) {
        return "bvh internal node holds entries";
      }
      if (node.left === null || node.right === null || node.left === node.right) {
        return "bvh internal node must have exactly two children";
      }
      if (node.left.parent !== node || node.right.parent !== node) {
        return "bvh node has a broken parent link";
      }
      stack.push(node.left, node.right);
    }
    for (const node of order) {
      const bounds = nodeBounds(node);
      if (bounds === null || !sameBounds(bounds, node.bounds)) {
        return "bvh node bounds do not equal the union of its contents";
      }
    }
    if (seen.size !== this._size) {
      return `bvh has ${seen.size} records but size is ${this._size}`;
    }
    for (const record of this.entries) {
      if (record.active && !seen.has(record)) {
        return "an active entry is missing from the tree";
      }
    }
    return true;
  }

  /** O(n·d): validates `[bounds, value]` pairs without modifying anything. */
  private checkEntries(
    entries: Iterable<readonly [Bounds, T]>,
    operation: string,
  ): Array<[Bounds, T]> {
    if (
      entries === null ||
      typeof entries !== "object" ||
      typeof (entries as Partial<Iterable<unknown>>)[Symbol.iterator] !== "function"
    ) {
      throw new TypeError(`${operation} entries must be iterable`);
    }
    const checked: Array<[Bounds, T]> = [];
    for (const pair of entries) {
      if (!Array.isArray(pair) || pair.length !== 2) {
        throw new TypeError(`${operation} entries must be [bounds, value] pairs`);
      }
      const bounds = validateBounds(pair[0], this.dimensions);
      assertDefined(pair[1], "value");
      checked.push([bounds, pair[1] as T]);
    }
    return checked;
  }

  /** O(depth·d): places an already-counted record, splitting an overfull leaf in two. */
  private insertRecord(record: BVHRecord<T>): void {
    if (this.root === null) {
      const leaf = new BVHNode<T>(true, cloneBounds(record.bounds));
      leaf.entries.push(record);
      this.root = leaf;
      return;
    }
    let node = this.root;
    while (!node.leaf) {
      const left = node.left as BVHNode<T>;
      const right = node.right as BVHNode<T>;
      node = this.chooseLeft(left, right, record.bounds) ? left : right;
    }
    node.entries.push(record);
    if (node.entries.length > this.leafSize) {
      const items: BuildItem<T>[] = node.entries.map((entry) => ({
        record: entry,
        centroid: centroidOf(entry.bounds),
        code: 0n,
      }));
      const [first, second] = medianSplit(items, this.dimensions);
      const left = new BVHNode<T>(true, itemsBounds(first));
      const right = new BVHNode<T>(true, itemsBounds(second));
      left.entries = first.map((item) => item.record).sort((a, b) => a.seq - b.seq);
      right.entries = second.map((item) => item.record).sort((a, b) => a.seq - b.seq);
      left.parent = node;
      right.parent = node;
      node.leaf = false;
      node.entries = [];
      node.left = left;
      node.right = right;
    }
    refitUp(node);
  }

  /**
   * O(d): true when inserting `box` should descend into `left`: least surface-area growth, then
   * least edge-sum growth, then smaller area, then left. Areas share one scale to avoid overflow.
   */
  private chooseLeft(left: BVHNode<T>, right: BVHNode<T>, box: Bounds): boolean {
    const d = this.dimensions;
    const grownLeft = unionOf(left.bounds, box);
    const grownRight = unionOf(right.bounds, box);
    const scale = Math.max(largestHalfExtent(grownLeft), largestHalfExtent(grownRight));
    if (!(scale > 0)) {
      return true;
    }
    const beforeL = surfaceMeasure(left.bounds.min, left.bounds.max, 0, d, scale);
    const afterL = surfaceMeasure(grownLeft.min, grownLeft.max, 0, d, scale);
    const beforeR = surfaceMeasure(right.bounds.min, right.bounds.max, 0, d, scale);
    const afterR = surfaceMeasure(grownRight.min, grownRight.max, 0, d, scale);
    const areaGrowthL = afterL.area - beforeL.area;
    const areaGrowthR = afterR.area - beforeR.area;
    if (areaGrowthL !== areaGrowthR) {
      return areaGrowthL < areaGrowthR;
    }
    const marginGrowthL = afterL.margin - beforeL.margin;
    const marginGrowthR = afterR.margin - beforeR.margin;
    if (marginGrowthL !== marginGrowthR) {
      return marginGrowthL < marginGrowthR;
    }
    return beforeL.area <= beforeR.area;
  }

  /** O(n) when it runs, amortized O(1) per delete: drops inactive records once they dominate. */
  private compactRecords(): void {
    const inactive = this.entries.length - this._size;
    if (inactive >= 64 && inactive >= this._size) {
      this.entries = this.entries.filter((record) => record.active);
    }
  }
}
