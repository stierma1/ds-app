import type { Point } from "../core/index.ts";

import { quickselect } from "./geometry.ts";
import type { SpatialEntry } from "./types.ts";

/**
 * How one vantage-point / metric-tree node divides the entries other than its pivot. Either both
 * `inside` (distance <= `radius`) and `outside` (distance > `radius`) are non-empty, or the node is
 * a leaf whose `bucket` holds every remaining entry, all within `radius` of the pivot.
 */
export interface BallSplit<T> {
  radius: number;
  inside: SpatialEntry<T>[];
  outside: SpatialEntry<T>[];
  bucket: SpatialEntry<T>[];
}

/**
 * O(1): depth beyond which a node stops splitting and keeps its entries in a bucket. Twice the
 * balanced height plus slack, so ordinary data never reaches it; adversarial inputs (for example a
 * duplicated orthonormal basis, where every split peels off one pair) stop at O(log n) depth
 * instead of degenerating into an O(n)-deep chain with O(n²) construction.
 */
export function ballDepthLimit(size: number): number {
  return 2 * Math.ceil(Math.log2(size + 1)) + 8;
}

/**
 * O(m) worst case for m entries (introselect): splits `rest` around `pivot` at the lower-median distance found by
 * quickselect (ties broken by insertion sequence). When more than half of the distances equal the
 * maximum, the radius steps down to the largest smaller distance so both sides stay non-empty. If
 * every distance is equal, or `depth` has reached `limit`, the entries form a leaf bucket.
 */
export function splitByDistance<T>(
  pivot: Point,
  rest: readonly SpatialEntry<T>[],
  distance: (a: Point, b: Point) => number,
  depth: number,
  limit: number,
): BallSplit<T> {
  const items = rest.map((entry) => ({
    entry,
    distance: distance(pivot, entry.point),
  }));
  let minimum = Number.POSITIVE_INFINITY;
  let maximum = Number.NEGATIVE_INFINITY;
  for (const item of items) {
    if (item.distance < minimum) {
      minimum = item.distance;
    }
    if (item.distance > maximum) {
      maximum = item.distance;
    }
  }
  if (items.length === 0) {
    return { radius: 0, inside: [], outside: [], bucket: [] };
  }
  if (minimum === maximum || depth >= limit) {
    return {
      radius: maximum,
      inside: [],
      outside: [],
      bucket: items.map((item) => item.entry),
    };
  }

  const split = (items.length - 1) >> 1;
  quickselect(
    items,
    split,
    (a, b) => a.distance - b.distance || a.entry.seq - b.entry.seq,
  );
  let radius = (items[split] as { distance: number }).distance;
  if (radius === maximum) {
    // More than half tie at the maximum: split just below it instead.
    radius = minimum;
    for (const item of items) {
      if (item.distance < maximum && item.distance > radius) {
        radius = item.distance;
      }
    }
  }
  const inside: SpatialEntry<T>[] = [];
  const outside: SpatialEntry<T>[] = [];
  for (const item of items) {
    if (item.distance <= radius) {
      inside.push(item.entry);
    } else {
      outside.push(item.entry);
    }
  }
  return { radius, inside, outside, bucket: [] };
}
