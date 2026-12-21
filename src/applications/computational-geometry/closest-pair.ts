import { RedBlackTree } from "../../balanced-trees/index.ts";
import { readPoints2D } from "./geometry.ts";
import type { ClosestPairResult, Point2D } from "./types.ts";

interface SweepEntry {
  readonly point: Point2D;
  readonly index: number;
  readonly key: readonly [number, number];
}

/**
 * O(n log n): closest pair by the x-sweep with a Part 9 `RedBlackTree` as the active status,
 * ordered by `(y, inputIndex)`. Points are visited in x order; the tree holds only points whose
 * x-distance to the current sweep position is below the best distance found so far. A range scan
 * over `[y - d, y + d]` visits the constant-size strip inside the current best square (at most a
 * bounded number of points in a 2D packing argument), so each point does O(log n) tree work and
 * O(1) expected candidate comparisons. Returns `undefined` for fewer than two points; ties are
 * broken by original input indices.
 */
export function closestPair(
  points: Iterable<Point2D>,
): ClosestPairResult | undefined {
  const input = readPoints2D(points);
  if (input.length < 2) {
    return undefined;
  }
  const order = input
    .map((point, index) => ({ point, index }))
    .sort(
      (a, b) =>
        a.point[0] - b.point[0] ||
        a.point[1] - b.point[1] ||
        a.index - b.index,
    );
  const active = new RedBlackTree<readonly [number, number], SweepEntry>(
    (a, b) => a[0] - b[0] || a[1] - b[1],
  );
  const queue: SweepEntry[] = [];
  let bestDistanceSquared = Number.POSITIVE_INFINITY;
  let bestAIndex = -1;
  let bestBIndex = -1;

  for (const current of order) {
    const limit = Math.sqrt(bestDistanceSquared);
    while (queue.length > 0) {
      const oldest = queue[0] as SweepEntry;
      if (current.point[0] - oldest.point[0] <= limit) {
        break;
      }
      active.delete(oldest.key);
      queue.shift();
    }
    const low: readonly [number, number] = [
      current.point[1] - limit,
      Number.NEGATIVE_INFINITY,
    ];
    const high: readonly [number, number] = [
      current.point[1] + limit,
      Number.POSITIVE_INFINITY,
    ];
    for (const [, entry] of active.range(low, high)) {
      const dx = entry.point[0] - current.point[0];
      const dy = entry.point[1] - current.point[1];
      const distanceSquared = dx * dx + dy * dy;
      if (distanceSquared < bestDistanceSquared) {
        bestDistanceSquared = distanceSquared;
        bestAIndex = Math.min(entry.index, current.index);
        bestBIndex = Math.max(entry.index, current.index);
      } else if (
        distanceSquared === bestDistanceSquared &&
        bestAIndex >= 0 &&
        (Math.min(entry.index, current.index) < bestAIndex ||
          (Math.min(entry.index, current.index) === bestAIndex &&
            Math.max(entry.index, current.index) < bestBIndex))
      ) {
        bestAIndex = Math.min(entry.index, current.index);
        bestBIndex = Math.max(entry.index, current.index);
      }
    }
    const key: readonly [number, number] = [current.point[1], current.index];
    const sweepEntry: SweepEntry = { point: current.point, index: current.index, key };
    active.set(key, sweepEntry);
    queue.push(sweepEntry);
  }
  if (bestAIndex < 0) {
    return undefined;
  }
  const a = input[bestAIndex] as Point2D;
  const b = input[bestBIndex] as Point2D;
  const dx = a[0] - b[0];
  const dy = a[1] - b[1];
  const distanceSquared = dx * dx + dy * dy;
  return {
    a: [a[0], a[1]],
    b: [b[0], b[1]],
    distance: Math.sqrt(distanceSquared),
    distanceSquared,
    indexA: bestAIndex,
    indexB: bestBIndex,
  };
}
