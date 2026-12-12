import type { Point } from "../core/index.ts";
import { boundsOfPoints, readPoint } from "./geometry.ts";
import type { Bounds, Vector } from "./geometry.ts";
import { onSegment, orient2d, orient3d } from "./exact.ts";

/**
 * A closed convex query region (the convex hull of the query vertices) with exact predicates.
 * `separated` is conservative: `true` guarantees the closed box misses the region.
 */
export interface QueryRegion {
  readonly bounds: Bounds;
  contains(point: readonly number[]): boolean;
  separated(min: readonly number[], max: readonly number[]): boolean;
}

function samePoint(a: readonly number[], b: readonly number[]): boolean {
  for (let axis = 0; axis < a.length; axis++) {
    if (a[axis] !== b[axis]) {
      return false;
    }
  }
  return true;
}

function uniquePoints(points: readonly Vector[]): Vector[] {
  const unique: Vector[] = [];
  for (const point of points) {
    if (!unique.some((existing) => samePoint(existing, point))) {
      unique.push(point);
    }
  }
  return unique;
}

function boxCorners(min: readonly number[], max: readonly number[]): Vector[] {
  const corners: Vector[] = [[]];
  for (let axis = 0; axis < min.length; axis++) {
    const next: Vector[] = [];
    for (const corner of corners) {
      next.push([...corner, min[axis]]);
      if (max[axis] !== min[axis]) {
        next.push([...corner, max[axis]]);
      }
    }
    corners.splice(0, corners.length, ...next);
  }
  return corners;
}

function boundsMiss(bounds: Bounds, min: readonly number[], max: readonly number[]): boolean {
  for (let axis = 0; axis < min.length; axis++) {
    if (max[axis] < bounds.min[axis] || min[axis] > bounds.max[axis]) {
      return true;
    }
  }
  return false;
}

/** Strict convex hull in counter-clockwise order with exact orientation; collinear points dropped. */
function hull2D(points: readonly Vector[]): Vector[] {
  const unique = uniquePoints(points);
  if (unique.length <= 2) {
    return unique;
  }
  const sorted = [...unique].sort((a, b) => (a[0] === b[0] ? a[1] - b[1] : a[0] - b[0]));
  const chain = (input: readonly Vector[]): Vector[] => {
    const result: Vector[] = [];
    for (const point of input) {
      while (
        result.length >= 2 &&
        orient2d(result[result.length - 2], result[result.length - 1], point) <= 0
      ) {
        result.pop();
      }
      result.push(point);
    }
    result.pop();
    return result;
  };
  const hull = [...chain(sorted), ...chain([...sorted].reverse())];
  if (hull.length < 3) {
    // Every point is collinear: keep the two extremes of the lexicographic order.
    return [sorted[0], sorted[sorted.length - 1]];
  }
  return hull;
}

interface Region2D {
  contains(point: readonly number[]): boolean;
  /** True when every corner lies strictly outside one supporting line. */
  separatedCorners(corners: readonly (readonly number[])[]): boolean;
}

function region2D(points: readonly Vector[]): Region2D {
  const hull = hull2D(points);
  if (hull.length === 1) {
    const vertex = hull[0];
    return {
      contains: (point) => samePoint(point, vertex),
      // The region's bounding box is the point itself, so the box test already decides.
      separatedCorners: () => false,
    };
  }
  if (hull.length === 2) {
    const [a, b] = hull;
    return {
      contains: (point) => onSegment(point, a, b),
      separatedCorners: (corners) => sideOfAll(corners, (corner) => orient2d(a, b, corner)),
    };
  }
  return {
    contains: (point) => {
      for (let index = 0; index < hull.length; index++) {
        if (orient2d(hull[index], hull[(index + 1) % hull.length], point) < 0) {
          return false;
        }
      }
      return true;
    },
    separatedCorners: (corners) => {
      for (let index = 0; index < hull.length; index++) {
        const a = hull[index];
        const b = hull[(index + 1) % hull.length];
        if (corners.every((corner) => orient2d(a, b, corner) < 0)) {
          return true;
        }
      }
      return false;
    },
  };
}

/** True when `side` is non-zero with one common sign for every corner. */
function sideOfAll(
  corners: readonly (readonly number[])[],
  side: (corner: readonly number[]) => number,
): boolean {
  let positive = true;
  let negative = true;
  for (const corner of corners) {
    const value = side(corner);
    positive &&= value > 0;
    negative &&= value < 0;
    if (!positive && !negative) {
      return false;
    }
  }
  return true;
}

function collinear3(a: readonly number[], b: readonly number[], c: readonly number[]): boolean {
  for (const [first, second] of [[0, 1], [0, 2], [1, 2]]) {
    if (orient2d([a[first], a[second]], [b[first], b[second]], [c[first], c[second]]) !== 0) {
      return false;
    }
  }
  return true;
}

function region3D(points: readonly Vector[]): Omit<QueryRegion, "bounds"> {
  const unique = uniquePoints(points);
  const a = unique[0];
  const b = unique.find((point) => !samePoint(point, a));
  if (b === undefined) {
    return {
      contains: (point) => samePoint(point, a),
      separated: () => false,
    };
  }
  const c = unique.find((point) => !collinear3(a, b, point));
  if (c === undefined) {
    // Collinear: the segment between the extremes along the line.
    let axis = 0;
    for (let candidate = 1; candidate < 3; candidate++) {
      if (Math.abs(b[candidate] - a[candidate]) > Math.abs(b[axis] - a[axis])) {
        axis = candidate;
      }
    }
    let low = unique[0];
    let high = unique[0];
    for (const point of unique) {
      if (point[axis] < low[axis]) {
        low = point;
      }
      if (point[axis] > high[axis]) {
        high = point;
      }
    }
    // Planes through the segment and a coordinate direction separate boxes beside it.
    const planes: Vector[] = [];
    for (let unit = 0; unit < 3; unit++) {
      const offset = low.slice();
      offset[unit] = low[unit] > 0 ? low[unit] / 2 - 1 : low[unit] / 2 + 1;
      if (!collinear3(low, high, offset)) {
        planes.push(offset);
      }
    }
    return {
      contains: (point) => onSegment(point, low, high),
      separated: (min, max) => {
        const corners = boxCorners(min, max);
        return planes.some((third) =>
          sideOfAll(corners, (corner) => orient3d(low, high, third, corner)));
      },
    };
  }
  const d = unique.find((point) => orient3d(a, b, c, point) !== 0);
  if (d === undefined) {
    // Coplanar polygon: exact coplanarity plus containment in a non-degenerate projection.
    let drop = 0;
    for (let axis = 0; axis < 3; axis++) {
      const keep = [0, 1, 2].filter((value) => value !== axis);
      const project = (point: readonly number[]): Vector => [point[keep[0]], point[keep[1]]];
      if (orient2d(project(a), project(b), project(c)) !== 0) {
        drop = axis;
        break;
      }
    }
    const keep = [0, 1, 2].filter((value) => value !== drop);
    const project = (point: readonly number[]): Vector => [point[keep[0]], point[keep[1]]];
    const flat = region2D(unique.map(project));
    return {
      contains: (point) => orient3d(a, b, c, point) === 0 && flat.contains(project(point)),
      separated: (min, max) => {
        const corners = boxCorners(min, max);
        return (
          sideOfAll(corners, (corner) => orient3d(a, b, c, corner)) ||
          flat.separatedCorners(boxCorners(
            [min[keep[0]], min[keep[1]]],
            [max[keep[0]], max[keep[1]]],
          ))
        );
      },
    };
  }
  // Full-dimensional polytope: brute-force supporting facets with exact orientation.
  const facets: { a: Vector; b: Vector; c: Vector; inside: number }[] = [];
  for (let i = 0; i < unique.length; i++) {
    for (let j = i + 1; j < unique.length; j++) {
      for (let k = j + 1; k < unique.length; k++) {
        if (collinear3(unique[i], unique[j], unique[k])) {
          continue;
        }
        let positive = false;
        let negative = false;
        for (const point of unique) {
          const side = orient3d(unique[i], unique[j], unique[k], point);
          positive ||= side > 0;
          negative ||= side < 0;
        }
        if (positive !== negative) {
          facets.push({ a: unique[i], b: unique[j], c: unique[k], inside: positive ? 1 : -1 });
        }
      }
    }
  }
  return {
    contains: (point) =>
      facets.every((facet) => orient3d(facet.a, facet.b, facet.c, point) * facet.inside >= 0),
    separated: (min, max) => {
      const corners = boxCorners(min, max);
      return facets.some((facet) =>
        corners.every((corner) => orient3d(facet.a, facet.b, facet.c, corner) * facet.inside < 0));
    },
  };
}

/** Validates the query vertices and prepares exact predicates for their closed convex hull. */
export function prepareQueryRegion(simplex: readonly Point[], dimensions: number): QueryRegion {
  if (!Array.isArray(simplex) || simplex.length === 0) {
    throw new RangeError("simplex must contain at least one vertex");
  }
  const vertices = simplex.map((vertex, index) =>
    readPoint(vertex, dimensions, `simplex[${index}]`));
  const bounds = boundsOfPoints(vertices);
  if (dimensions === 2) {
    const region = region2D(vertices);
    return {
      bounds,
      contains: region.contains,
      separated: (min, max) =>
        boundsMiss(bounds, min, max) || region.separatedCorners(boxCorners(min, max)),
    };
  }
  const region = region3D(vertices);
  return {
    bounds,
    contains: region.contains,
    separated: (min, max) => boundsMiss(bounds, min, max) || region.separated(min, max),
  };
}

/** True when the closed box lies inside the region (a convex region contains a box iff it contains its corners). */
export function regionCoversBox(
  region: QueryRegion,
  min: readonly number[],
  max: readonly number[],
): boolean {
  return boxCorners(min, max).every((corner) => region.contains(corner));
}
