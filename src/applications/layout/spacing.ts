import { BinaryHeap } from "../../heaps/index.ts";
import { AugmentedIntervalTree } from "../../interval-trees/index.ts";
import type { LayoutRectangle } from "./corner-stitched-plane.ts";

/** One overlapping or spacing-violating pair of rectangles. */
export interface LayoutPair {
  readonly a: LayoutRectangle;
  readonly b: LayoutRectangle;
  /** Euclidean distance between the closed rectangles; `0` when they overlap or touch. */
  readonly distance: number;
}

/** Options for {@link findClosePairs}. */
export interface ClosePairsOptions {
  /** Maximum allowed Euclidean gap; `0` finds overlapping/touching pairs. Default `0`. */
  spacing?: number;
}

interface SweepItem {
  readonly rect: LayoutRectangle;
  readonly index: number;
  readonly group: number;
  readonly x0: number;
  readonly x1: number;
  readonly y0: number;
  readonly y1: number;
  interval: { lo: number; hi: number } | null;
}

function gap1d(a0: number, a1: number, b0: number, b1: number): number {
  if (a1 < b0) return b0 - a1;
  if (b1 < a0) return a0 - b1;
  return 0;
}

function pairDistance(a: SweepItem, b: SweepItem): number {
  return Math.hypot(
    gap1d(a.x0, a.x1, b.x0, b.x1),
    gap1d(a.y0, a.y1, b.y0, b.y1),
  );
}

/**
 * Sweep-line overlap/spacing engine over `x` with a Part 17 `AugmentedIntervalTree` over active
 * `y` intervals and a Part 6 `BinaryHeap` for `x`-expiry.
 *
 * For `n` rectangles and `k` reported pairs: sorting is O(n log n), each insert/delete/query touches
 * the dynamic interval tree in O(log n) for the tree shell plus the reported candidates; exact
 * distance filtering is O(1) per candidate. Typical total is O((n + k) log n), and the documented
 * bound of the augmented tree makes a query O(min(n, k log n)) in the worst case. Space is O(n).
 */
function sweepPairs(
  items: SweepItem[],
  spacing: number,
  crossOnly: boolean,
): Array<{ a: SweepItem; b: SweepItem; distance: number }> {
  items.sort(
    (a, b) => a.x0 - b.x0 || a.y0 - b.y0 || a.index - b.index,
  );
  const tree = new AugmentedIntervalTree<SweepItem>();
  const active = new BinaryHeap<{ x1: number; item: SweepItem }>(
    (a, b) => a.x1 - b.x1 || a.item.index - b.item.index,
  );
  const found: Array<{ a: SweepItem; b: SweepItem; distance: number }> = [];
  for (const current of items) {
    while (active.peek() !== undefined && (active.peek() as { x1: number }).x1 + spacing < current.x0) {
      const expired = (active.pop() as { item: SweepItem }).item;
      const interval = expired.interval;
      if (interval !== null) {
        tree.delete(interval, expired);
        expired.interval = null;
      }
    }
    const candidates = tree.overlap({
      lo: current.y0 - spacing,
      hi: current.y1 + spacing,
    });
    for (const candidate of candidates) {
      if (crossOnly && candidate.group === current.group) {
        continue;
      }
      if (crossOnly) {
        // For cross-layer queries the two items can come from either side of the sweep; skip
        // duplicates only if both streams contain the same rectangle.
        if (candidate.rect === current.rect) {
          continue;
        }
      } else if (candidate.index === current.index) {
        continue;
      }
      const distance = pairDistance(candidate, current);
      if (distance <= spacing) {
        found.push({ a: candidate, b: current, distance });
      }
    }
    const interval = {
      lo: current.y0 - spacing,
      hi: current.y1 + spacing,
    };
    current.interval = interval;
    tree.insert(interval, current);
    active.push({ x1: current.x1, item: current });
  }
  return found;
}

function normalizeSpacing(options: ClosePairsOptions | undefined): number {
  if (options === undefined) {
    return 0;
  }
  if (options === null || typeof options !== "object" || Array.isArray(options)) {
    throw new TypeError("close-pair options must be an object");
  }
  const spacing = options.spacing ?? 0;
  if (typeof spacing !== "number" || !Number.isFinite(spacing)) {
    throw new TypeError("spacing must be a finite number");
  }
  if (spacing < 0) {
    throw new RangeError("spacing must be non-negative");
  }
  return spacing;
}

function makeItems(rectangles: Iterable<LayoutRectangle>, group = 0): SweepItem[] {
  const items: SweepItem[] = [];
  let index = 0;
  for (const rect of rectangles) {
    if (!(rect !== null && typeof rect === "object" && typeof rect.x0 === "number")) {
      throw new TypeError("rectangles must be LayoutRectangle handles");
    }
    items.push({
      rect,
      index: index++,
      group,
      x0: rect.x0,
      x1: rect.x1,
      y0: rect.y0,
      y1: rect.y1,
      interval: null,
    });
  }
  return items;
}

/**
 * Reports every overlapping or near pair within one rectangle set.
 *
 * Uses Part 17's dynamic `AugmentedIntervalTree` for active `y` intervals and Part 6's `BinaryHeap`
 * for sweeping expiry. `spacing` is a Euclidean distance between closed rectangles. Each pair is
 * reported once. Complexity: O((n + k) log n) typical, O(n log n + k log n) worst, O(n) space.
 */
export function findClosePairs(
  rectangles: Iterable<LayoutRectangle>,
  options?: ClosePairsOptions,
): LayoutPair[] {
  const spacing = normalizeSpacing(options);
  const items = makeItems(rectangles, 0);
  return sweepPairs(items, spacing, false).map((pair) => ({
    a: pair.a.rect,
    b: pair.b.rect,
    distance: pair.distance,
  }));
}

/**
 * Reports every pair with one rectangle from `layerA` and one from `layerB` whose Euclidean gap is
 * at most `spacing`. Uses the same Part 17 interval-tree sweep as {@link findClosePairs}; the
 * complexity is O((nA + nB + k) log(nA + nB)) typical with O(nA + nB) space.
 */
export function findCrossLayerPairs(
  layerA: Iterable<LayoutRectangle>,
  layerB: Iterable<LayoutRectangle>,
  options?: ClosePairsOptions,
): LayoutPair[] {
  const spacing = normalizeSpacing(options);
  const a = makeItems(layerA, 0);
  const b = makeItems(layerB, 1);
  // Index only needs to be unique across the combined sweep for tie-breaking.
  const items = [...a, ...b];
  items.forEach((item, position) => {
    (item as { index: number }).index = position;
  });
  return sweepPairs(items, spacing, true).map((pair) => {
    const first = pair.a.group === 0 ? pair.a : pair.b;
    const second = pair.a.group === 0 ? pair.b : pair.a;
    return {
      a: first.rect,
      b: second.rect,
      distance: pair.distance,
    };
  });
}
