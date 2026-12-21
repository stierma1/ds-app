import { distance2D, distanceSquared2D, readPoints2D } from "./geometry.ts";
import { convexHull } from "./convex-hull.ts";
import type {
  DiameterResult,
  MinimumAreaRectangle,
  Point2D,
  RotatingCalipersResult,
} from "./types.ts";

function cross(origin: Point2D, a: Point2D, b: Point2D): number {
  return (
    (a[0] - origin[0]) * (b[1] - origin[1]) -
    (a[1] - origin[1]) * (b[0] - origin[0])
  );
}

function prepareHull(points: Iterable<Point2D>): Point2D[] {
  return convexHull(points);
}

function diameterOfHull(hull: readonly Point2D[]): DiameterResult {
  const count = hull.length;
  if (count === 0) {
    return {
      distance: 0,
      a: [0, 0],
      b: [0, 0],
      indexA: -1,
      indexB: -1,
    };
  }
  if (count === 1) {
    const point = hull[0] as Point2D;
    return { distance: 0, a: point, b: point, indexA: 0, indexB: 0 };
  }
  if (count === 2) {
    const a = hull[0] as Point2D;
    const b = hull[1] as Point2D;
    return {
      distance: distance2D(a, b),
      a,
      b,
      indexA: 0,
      indexB: 1,
    };
  }
  let bestDistanceSquared = -1;
  let bestA = 0;
  let bestB = 0;
  const consider = (i: number, j: number): void => {
    const value = distanceSquared2D(
      hull[i] as Point2D,
      hull[j] as Point2D,
    );
    if (value > bestDistanceSquared) {
      bestDistanceSquared = value;
      bestA = i;
      bestB = j;
    }
  };
  let j = 1;
  for (let i = 0; i < count; i++) {
    const nextI = (i + 1) % count;
    const edgeA = hull[i] as Point2D;
    const edgeB = hull[nextI] as Point2D;
    let guard = 0;
    while (guard < count) {
      const nextJ = (j + 1) % count;
      const currentArea = Math.abs(cross(edgeA, edgeB, hull[j] as Point2D));
      const nextArea = Math.abs(cross(edgeA, edgeB, hull[nextJ] as Point2D));
      if (nextArea > currentArea) {
        j = nextJ;
        guard++;
      } else {
        break;
      }
    }
    consider(i, j);
    consider(nextI, j);
    const nextJ = (j + 1) % count;
    const currentArea = Math.abs(cross(edgeA, edgeB, hull[j] as Point2D));
    const nextArea = Math.abs(cross(edgeA, edgeB, hull[nextJ] as Point2D));
    if (nextArea === currentArea) {
      consider(i, nextJ);
      consider(nextI, nextJ);
    }
  }
  const a = hull[bestA] as Point2D;
  const b = hull[bestB] as Point2D;
  return {
    distance: Math.sqrt(bestDistanceSquared),
    a: [a[0], a[1]],
    b: [b[0], b[1]],
    indexA: bestA,
    indexB: bestB,
  };
}

function widthOfHull(hull: readonly Point2D[]): number {
  const count = hull.length;
  if (count < 3) {
    return 0;
  }
  let minimumWidth = Number.POSITIVE_INFINITY;
  let j = 1;
  for (let i = 0; i < count; i++) {
    const nextI = (i + 1) % count;
    const a = hull[i] as Point2D;
    const b = hull[nextI] as Point2D;
    const dx = b[0] - a[0];
    const dy = b[1] - a[1];
    const length = Math.hypot(dx, dy);
    if (length === 0) continue;
    let guard = 0;
    while (guard < count) {
      const nextJ = (j + 1) % count;
      const currentArea = Math.abs(cross(a, b, hull[j] as Point2D));
      const nextArea = Math.abs(cross(a, b, hull[nextJ] as Point2D));
      if (nextArea > currentArea) {
        j = nextJ;
        guard++;
      } else {
        break;
      }
    }
    const width = Math.abs(cross(a, b, hull[j] as Point2D)) / length;
    if (width < minimumWidth) {
      minimumWidth = width;
    }
  }
  return Number.isFinite(minimumWidth) ? minimumWidth : 0;
}

function dot(direction: Point2D, point: Point2D): number {
  return direction[0] * point[0] + direction[1] * point[1];
}

function advanceSupport(
  hull: readonly Point2D[],
  start: number,
  direction: Point2D,
): number {
  const count = hull.length;
  let index = start % count;
  for (let step = 0; step < count; step++) {
    const next = (index + 1) % count;
    if (
      dot(direction, hull[next] as Point2D) >=
      dot(direction, hull[index] as Point2D)
    ) {
      index = next;
    } else {
      break;
    }
  }
  return index;
}

function minimumAreaRectangleOfHull(
  hull: readonly Point2D[],
): MinimumAreaRectangle {
  const count = hull.length;
  if (count === 0) {
    return {
      area: 0,
      width: 0,
      height: 0,
      angle: 0,
      corners: [
        [0, 0],
        [0, 0],
        [0, 0],
        [0, 0],
      ],
    };
  }
  if (count === 1) {
    const p = hull[0] as Point2D;
    return {
      area: 0,
      width: 0,
      height: 0,
      angle: 0,
      corners: [p, p, p, p],
    };
  }
  if (count === 2) {
    const a = hull[0] as Point2D;
    const b = hull[1] as Point2D;
    const dx = b[0] - a[0];
    const dy = b[1] - a[1];
    const length = Math.hypot(dx, dy);
    return {
      area: 0,
      width: length,
      height: 0,
      angle: Math.atan2(dy, dx),
      corners: [a, b, b, a],
    };
  }
  let maxU = 0;
  let minU = 0;
  let maxV = 0;
  let minV = 0;
  let best: MinimumAreaRectangle | null = null;
  for (let i = 0; i < count; i++) {
    const next = (i + 1) % count;
    const a = hull[i] as Point2D;
    const b = hull[next] as Point2D;
    const dx = b[0] - a[0];
    const dy = b[1] - a[1];
    const length = Math.hypot(dx, dy);
    if (length === 0) continue;
    const u: Point2D = [dx / length, dy / length];
    const v: Point2D = [-u[1], u[0]];
    const negU: Point2D = [-u[0], -u[1]];
    const negV: Point2D = [-v[0], -v[1]];
    maxU = advanceSupport(hull, maxU, u);
    minU = advanceSupport(hull, minU, negU);
    maxV = advanceSupport(hull, maxV, v);
    minV = advanceSupport(hull, minV, negV);
    const uMax = dot(u, hull[maxU] as Point2D);
    const uMin = -dot(negU, hull[minU] as Point2D);
    const vMax = dot(v, hull[maxV] as Point2D);
    const vMin = -dot(negV, hull[minV] as Point2D);
    const width = uMax - uMin;
    const height = vMax - vMin;
    const area = width * height;
    if (best === null || area < best.area - 1e-12) {
      const corner = (uValue: number, vValue: number): Point2D => [
        u[0] * uValue + v[0] * vValue,
        u[1] * uValue + v[1] * vValue,
      ];
      best = {
        area,
        width,
        height,
        angle: Math.atan2(u[1], u[0]),
        corners: [
          corner(uMin, vMin),
          corner(uMax, vMin),
          corner(uMax, vMax),
          corner(uMin, vMax),
        ],
      };
    }
  }
  return best as MinimumAreaRectangle;
}

/**
 * O(n log n + h) for `n` points with hull `h`: rotating calipers diameter. The support point
 * opposite each hull edge advances monotonically around the hull, so every edge and its antipodal
 * vertex pair is visited once (`O(h)` after the hull).
 */
export function diameter(points: Iterable<Point2D>): DiameterResult {
  const input = readPoints2D(points);
  return diameterOfHull(convexHull(input));
}

/**
 * O(n log n + h): minimum width of a point set. Rotating calipers advance the farthest support
 * vertex for each hull edge; the minimum of `area(edge, support) / edgeLength` is the width.
 */
export function width(points: Iterable<Point2D>): number {
  const input = readPoints2D(points);
  return widthOfHull(convexHull(input));
}

/** Alias for {@link width}. */
export function minimumWidth(points: Iterable<Point2D>): number {
  return width(points);
}

/**
 * O(n log n + h): minimum-area enclosing rectangle. For each hull edge direction (by the rotating
 * calipers theorem an optimum has one side flush with a hull edge), four monotone support pointers
 * give the extents along and perpendicular to that edge.
 */
export function minimumAreaBoundingRectangle(
  points: Iterable<Point2D>,
): MinimumAreaRectangle {
  const input = readPoints2D(points);
  return minimumAreaRectangleOfHull(convexHull(input));
}

/**
 * O(n log n): one pass that builds the hull and runs all rotating-calipers queries (diameter,
 * width, minimum-area bounding rectangle) in O(h) after the hull.
 */
export function rotatingCalipers(
  points: Iterable<Point2D>,
): RotatingCalipersResult {
  const input = readPoints2D(points);
  const hull = prepareHull(input);
  return {
    hull,
    diameter: diameterOfHull(hull),
    width: widthOfHull(hull),
    minimumAreaRectangle: minimumAreaRectangleOfHull(hull),
  };
}

/**
 * O(h): antipodal vertex pairs of a counterclockwise convex hull. Useful for constructing the
 * calipers walk directly; each pair `[i, j]` indexes `hull`.
 */
export function antipodalPairs(hull: readonly Point2D[]): Array<[number, number]> {
  const count = hull.length;
  const pairs: Array<[number, number]> = [];
  if (count < 2) {
    return pairs;
  }
  if (count === 2) {
    return [[0, 1]];
  }
  let j = 1;
  for (let i = 0; i < count; i++) {
    const nextI = (i + 1) % count;
    const a = hull[i] as Point2D;
    const b = hull[nextI] as Point2D;
    let guard = 0;
    while (guard < count) {
      const nextJ = (j + 1) % count;
      const currentArea = Math.abs(cross(a, b, hull[j] as Point2D));
      const nextArea = Math.abs(cross(a, b, hull[nextJ] as Point2D));
      if (nextArea > currentArea) {
        j = nextJ;
        guard++;
      } else {
        break;
      }
    }
    pairs.push([i, j], [nextI, j]);
    const nextJ = (j + 1) % count;
    if (
      Math.abs(cross(a, b, hull[j] as Point2D)) ===
      Math.abs(cross(a, b, hull[nextJ] as Point2D))
    ) {
      pairs.push([i, nextJ], [nextI, nextJ]);
    }
  }
  return pairs;
}
