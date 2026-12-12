import type { Point } from "../core/index.ts";
import {
  assertDimension,
  boundsIntersect,
  boundsOfPoints,
  convexHull2D,
  cross2,
  cross3,
  dot,
  norm,
  pointInConvexPolygon,
  pointInSimplex,
  readPoint,
  segmentContains,
  sub,
} from "./geometry.ts";
import type { Bounds, Vector } from "./geometry.ts";
import type {
  RangeEntry,
  RangeSearchOptions,
  SimplexRangeSearch,
} from "./types.ts";

type PartitionPoint<T> = Point | RangeEntry<T>;

interface PartitionNode {
  min: number[];
  max: number[];
  indices: number[] | undefined;
  left: PartitionNode | undefined;
  right: PartitionNode | undefined;
}

interface PreparedSimplex {
  bounds: Bounds;
  contains(point: readonly number[]): boolean;
}

function toleranceFor(points: readonly (readonly number[])[]): number {
  let magnitude = 1;
  for (const point of points) {
    for (const value of point) {
      magnitude = Math.max(magnitude, Math.abs(value));
    }
  }
  return Number.EPSILON * 2048 * magnitude;
}

function pointInTriangle3D(
  point: readonly number[],
  a: Vector,
  b: Vector,
  c: Vector,
): boolean {
  const normal = cross3(sub(b, a), sub(c, a));
  const length = norm(normal);
  const tolerance = toleranceFor([point, a, b, c]) * 8;
  if (length <= tolerance) {
    return (
      segmentContains(point, a, b) ||
      segmentContains(point, b, c) ||
      segmentContains(point, c, a)
    );
  }
  if (Math.abs(dot(sub(point, a), normal)) / length > tolerance) {
    return false;
  }
  let axis = 0;
  if (Math.abs(normal[1]) > Math.abs(normal[axis])) {
    axis = 1;
  }
  if (Math.abs(normal[2]) > Math.abs(normal[axis])) {
    axis = 2;
  }
  const first = axis === 0 ? 1 : 0;
  const second = axis === 2 ? 1 : 2;
  const project = (value: readonly number[]): Vector => [value[first], value[second]];
  return pointInConvexPolygon(project(point), [
    project(a),
    project(b),
    project(c),
  ]);
}

function pointInConvex3D(
  point: readonly number[],
  vertices: readonly Vector[],
): boolean {
  const tolerance = toleranceFor([point, ...vertices]) * 16;
  let sawSupporting = false;
  for (let i = 0; i < vertices.length; i++) {
    for (let j = i + 1; j < vertices.length; j++) {
      for (let k = j + 1; k < vertices.length; k++) {
        let normal = cross3(
          sub(vertices[j], vertices[i]),
          sub(vertices[k], vertices[i]),
        );
        const length = norm(normal);
        if (length <= tolerance) {
          continue;
        }
        normal = normal.map((value) => value / length);
        const offset = dot(normal, vertices[i]);
        let positive = false;
        let negative = false;
        for (const vertex of vertices) {
          const value = dot(normal, vertex) - offset;
          if (value > tolerance) {
            positive = true;
          } else if (value < -tolerance) {
            negative = true;
          }
        }
        if (positive && negative) {
          continue;
        }
        sawSupporting = true;
        const value = dot(normal, point) - offset;
        if (positive) {
          if (value < -tolerance) {
            return false;
          }
        } else if (negative) {
          if (value > tolerance) {
            return false;
          }
        } else if (Math.abs(value) > tolerance) {
          return false;
        }
      }
    }
  }
  return sawSupporting || pointInSimplex(point, vertices, 3);
}

function prepareSimplex(simplex: readonly Point[], dimensions: number): PreparedSimplex {
  if (!Array.isArray(simplex) || simplex.length === 0) {
    throw new RangeError("simplex must contain at least one vertex");
  }
  const vertices = simplex.map((vertex, index) =>
    readPoint(vertex, dimensions, `simplex[${index}]`));
  const bounds = boundsOfPoints(vertices);
  if (vertices.length === 1) {
    const vertex = vertices[0];
    const tolerance = toleranceFor([vertex]) * 8;
    return {
      bounds,
      contains: (point) =>
        vertex.every((value, axis) => Math.abs(value - point[axis]) <= tolerance),
    };
  }
  if (vertices.length === 2) {
    return {
      bounds,
      contains: (point) => segmentContains(point, vertices[0], vertices[1]),
    };
  }
  if (dimensions === 2) {
    const hull = convexHull2D(vertices);
    return {
      bounds,
      contains: (point) => pointInConvexPolygon(point, hull),
    };
  }
  if (vertices.length === 3) {
    return {
      bounds,
      contains: (point) =>
        pointInTriangle3D(point, vertices[0], vertices[1], vertices[2]),
    };
  }
  if (vertices.length === 4) {
    return {
      bounds,
      contains: (point) => pointInSimplex(point, vertices, 3),
    };
  }
  return {
    bounds,
    contains: (point) => pointInConvex3D(point, vertices),
  };
}

function nodeBounds(points: readonly Vector[], indices: readonly number[]): {
  min: number[];
  max: number[];
} {
  const bounds = boundsOfPoints(indices.map((index) => points[index]));
  return { min: [...bounds.min], max: [...bounds.max] };
}

function buildNode(
  points: readonly Vector[],
  indices: number[],
  dimensions: number,
  leafSize: number,
): PartitionNode {
  const bounds = nodeBounds(points, indices);
  if (indices.length <= leafSize) {
    return {
      min: bounds.min,
      max: bounds.max,
      indices: [...indices],
      left: undefined,
      right: undefined,
    };
  }
  let axis = 0;
  let spread = -1;
  for (let candidate = 0; candidate < dimensions; candidate++) {
    const current = bounds.max[candidate] - bounds.min[candidate];
    if (current > spread) {
      spread = current;
      axis = candidate;
    }
  }
  const sorted = [...indices].sort((left, right) => {
    const difference = points[left][axis] - points[right][axis];
    return difference !== 0 ? difference : left - right;
  });
  const middle = Math.max(1, Math.min(sorted.length - 1, Math.floor(sorted.length / 2)));
  const leftIndices = sorted.slice(0, middle);
  const rightIndices = sorted.slice(middle);
  return {
    min: bounds.min,
    max: bounds.max,
    indices: undefined,
    left: buildNode(points, leftIndices, dimensions, leafSize),
    right: buildNode(points, rightIndices, dimensions, leafSize),
  };
}

function flatten(node: PartitionNode | undefined, output: number[]): void {
  if (node === undefined) {
    return;
  }
  if (node.indices !== undefined) {
    output.push(...node.indices);
    return;
  }
  flatten(node.left, output);
  flatten(node.right, output);
}

function parseConstruction<T>(
  points: readonly PartitionPoint<T>[],
  valuesOrOptions?: readonly T[] | RangeSearchOptions<T>,
  maybeOptions?: RangeSearchOptions<T>,
): {
  points: Vector[];
  values: T[];
  dimensions: number;
  leafSize: number;
} {
  if (!Array.isArray(points)) {
    throw new TypeError("points must be an array");
  }
  const valuesAreParallel =
    valuesOrOptions !== undefined && Array.isArray(valuesOrOptions);
  const options: RangeSearchOptions<T> = valuesAreParallel
    ? (maybeOptions ?? {})
    : ((valuesOrOptions as RangeSearchOptions<T> | undefined) ?? {});
  const parallelValues = valuesAreParallel
    ? (valuesOrOptions as readonly T[])
    : options.values;
  const entries = points.filter(
    (item): item is RangeEntry<T> =>
      item !== null &&
      typeof item === "object" &&
      !Array.isArray(item) &&
      Array.isArray((item as RangeEntry<T>).point),
  );
  const hasEntries = entries.length > 0 && entries.length === points.length;
  if (entries.length > 0 && !hasEntries) {
    throw new TypeError("points must be all plain points or all { point, value } entries");
  }
  let dimensions = options.dimensions;
  if (dimensions === undefined) {
    const first = hasEntries
      ? (points[0] as RangeEntry<T>).point
      : (points[0] as Point | undefined);
    dimensions = first?.length ?? 2;
  }
  assertDimension(dimensions);
  if (
    parallelValues !== undefined &&
    parallelValues.length !== points.length
  ) {
    throw new RangeError("values must be parallel to points");
  }
  const normalizedPoints: Vector[] = [];
  const values: T[] = [];
  for (let index = 0; index < points.length; index++) {
    const item = points[index];
    if (hasEntries) {
      const entry = item as RangeEntry<T>;
      normalizedPoints.push(readPoint(entry.point, dimensions, `points[${index}].point`));
      values.push(parallelValues === undefined ? entry.value : parallelValues[index]);
    } else {
      const point = item as Point;
      normalizedPoints.push(readPoint(point, dimensions, `points[${index}]`));
      values.push(parallelValues === undefined ? (point as unknown as T) : parallelValues[index]);
    }
  }
  let leafSize = options.leafSize ?? 10;
  if (!Number.isInteger(leafSize) || leafSize < 1) {
    throw new RangeError("leafSize must be a positive integer");
  }
  leafSize = Math.min(leafSize, Math.max(1, normalizedPoints.length));
  return { points: normalizedPoints, values, dimensions, leafSize };
}

function compareNodeToChildren(node: PartitionNode): true | string {
  if (node.indices !== undefined) {
    return true;
  }
  const left = node.left;
  const right = node.right;
  if (left === undefined || right === undefined) {
    return "internal node is missing a child";
  }
  for (let axis = 0; axis < node.min.length; axis++) {
    if (
      Math.abs(node.min[axis] - Math.min(left.min[axis], right.min[axis])) >
        toleranceFor([[node.min[axis]], [left.min[axis]], [right.min[axis]]]) ||
      Math.abs(node.max[axis] - Math.max(left.max[axis], right.max[axis])) >
        toleranceFor([[node.max[axis]], [left.max[axis]], [right.max[axis]]])
    ) {
      return "internal node bounds do not match its children";
    }
    if (
      left.min[axis] < node.min[axis] - toleranceFor([node.min, left.min]) ||
      left.max[axis] > node.max[axis] + toleranceFor([node.max, left.max]) ||
      right.min[axis] < node.min[axis] - toleranceFor([node.min, right.min]) ||
      right.max[axis] > node.max[axis] + toleranceFor([node.max, right.max])
    ) {
      return "child bounds leave the parent node";
    }
  }
  return true;
}

/**
 * A linear-space partition tree for simplex range searching. The tree splits
 * the point set by its widest axis at the median; bounding boxes prune whole
 * subtrees, and leaves test the closed simplex exactly.
 */
export class PartitionTree<T = Point> implements SimplexRangeSearch<T> {
  readonly dimensions: number;
  readonly leafSize: number;
  private readonly points: Vector[];
  private readonly values: T[];
  private readonly root: PartitionNode | undefined;
  private readonly itemCount: number;

  constructor(points: readonly PartitionPoint<T>[], options?: RangeSearchOptions<T>);
  constructor(
    points: readonly Point[],
    values: readonly T[],
    options?: RangeSearchOptions<T>,
  );
  constructor(
    points: readonly PartitionPoint<T>[],
    valuesOrOptions?: readonly T[] | RangeSearchOptions<T>,
    maybeOptions?: RangeSearchOptions<T>,
  );
  constructor(
    points: readonly PartitionPoint<T>[],
    valuesOrOptions?: readonly T[] | RangeSearchOptions<T>,
    maybeOptions?: RangeSearchOptions<T>,
  ) {
    const parsed = parseConstruction(points, valuesOrOptions, maybeOptions);
    this.dimensions = parsed.dimensions;
    this.points = parsed.points;
    this.values = parsed.values;
    this.leafSize = parsed.leafSize;
    this.itemCount = parsed.points.length;
    this.root =
      parsed.points.length === 0
        ? undefined
        : buildNode(
            parsed.points,
            parsed.points.map((_, index) => index),
            parsed.dimensions,
            parsed.leafSize,
          );
  }

  get size(): number {
    return this.itemCount;
  }

  query(simplex: readonly Point[]): T[] {
    const prepared = prepareSimplex(simplex, this.dimensions);
    const found: number[] = [];
    const stack: PartitionNode[] = this.root === undefined ? [] : [this.root];
    while (stack.length > 0) {
      const node = stack.pop() as PartitionNode;
      if (
        !boundsIntersect(
          { min: node.min, max: node.max },
          prepared.bounds,
          toleranceFor([node.min, node.max, prepared.bounds.min, prepared.bounds.max]),
        )
      ) {
        continue;
      }
      if (node.indices !== undefined) {
        for (const index of node.indices) {
          if (prepared.contains(this.points[index])) {
            found.push(index);
          }
        }
        continue;
      }
      if (node.left !== undefined) {
        stack.push(node.left);
      }
      if (node.right !== undefined) {
        stack.push(node.right);
      }
    }
    found.sort((a, b) => a - b);
    return found.map((index) => this.values[index]);
  }

  count(simplex: readonly Point[]): number {
    const prepared = prepareSimplex(simplex, this.dimensions);
    let total = 0;
    const stack: PartitionNode[] = this.root === undefined ? [] : [this.root];
    while (stack.length > 0) {
      const node = stack.pop() as PartitionNode;
      if (
        !boundsIntersect(
          { min: node.min, max: node.max },
          prepared.bounds,
          toleranceFor([node.min, node.max, prepared.bounds.min, prepared.bounds.max]),
        )
      ) {
        continue;
      }
      if (node.indices !== undefined) {
        for (const index of node.indices) {
          if (prepared.contains(this.points[index])) {
            total++;
          }
        }
      } else {
        if (node.left !== undefined) {
          stack.push(node.left);
        }
        if (node.right !== undefined) {
          stack.push(node.right);
        }
      }
    }
    return total;
  }

  validate(): true | string {
    if (this.values.length !== this.itemCount) {
      return "values and points have different lengths";
    }
    if (this.itemCount === 0) {
      return this.root === undefined ? true : "empty tree has a root";
    }
    if (this.root === undefined) {
      return "tree has points but no root";
    }
    const seen = new Set<number>();
    const stack: PartitionNode[] = [this.root];
    while (stack.length > 0) {
      const node = stack.pop() as PartitionNode;
      if (node.min.length !== this.dimensions || node.max.length !== this.dimensions) {
        return "node bounds have the wrong dimension";
      }
      for (let axis = 0; axis < this.dimensions; axis++) {
        if (
          !Number.isFinite(node.min[axis]) ||
          !Number.isFinite(node.max[axis]) ||
          node.min[axis] > node.max[axis]
        ) {
          return "node has invalid bounds";
        }
      }
      const consistency = compareNodeToChildren(node);
      if (consistency !== true) {
        return consistency;
      }
      if (node.indices !== undefined) {
        if (node.indices.length === 0) {
          return "leaf is empty";
        }
        for (const index of node.indices) {
          if (!Number.isInteger(index) || index < 0 || index >= this.itemCount) {
            return "leaf contains an out-of-range index";
          }
          if (seen.has(index)) {
            return "point is stored more than once";
          }
          seen.add(index);
          const point = this.points[index];
          for (let axis = 0; axis < this.dimensions; axis++) {
            const tolerance = toleranceFor([point, node.min, node.max]);
            if (
              point[axis] < node.min[axis] - tolerance ||
              point[axis] > node.max[axis] + tolerance
            ) {
              return "leaf point leaves its bounding box";
            }
          }
        }
      } else {
        if (node.left !== undefined) {
          stack.push(node.left);
        }
        if (node.right !== undefined) {
          stack.push(node.right);
        }
      }
    }
    if (seen.size !== this.itemCount) {
      return "tree does not store every point exactly once";
    }
    return true;
  }
}

export function buildPartitionTree<T = Point>(
  points: readonly PartitionPoint<T>[],
  options?: RangeSearchOptions<T>,
): PartitionTree<T>;
export function buildPartitionTree<T = Point>(
  points: readonly Point[],
  values: readonly T[],
  options?: RangeSearchOptions<T>,
): PartitionTree<T>;
export function buildPartitionTree<T = Point>(
  points: readonly PartitionPoint<T>[],
  valuesOrOptions?: readonly T[] | RangeSearchOptions<T>,
  maybeOptions?: RangeSearchOptions<T>,
): PartitionTree<T> {
  return new PartitionTree<T>(points, valuesOrOptions as never, maybeOptions);
}

/** Alias matching the `SimplexRangeSearch` contract name. */
export function buildSimplexRangeSearch<T = Point>(
  points: readonly PartitionPoint<T>[],
  options?: RangeSearchOptions<T>,
): PartitionTree<T>;
export function buildSimplexRangeSearch<T = Point>(
  points: readonly Point[],
  values: readonly T[],
  options?: RangeSearchOptions<T>,
): PartitionTree<T>;
export function buildSimplexRangeSearch<T = Point>(
  points: readonly PartitionPoint<T>[],
  valuesOrOptions?: readonly T[] | RangeSearchOptions<T>,
  maybeOptions?: RangeSearchOptions<T>,
): PartitionTree<T> {
  return new PartitionTree<T>(points, valuesOrOptions as never, maybeOptions);
}

/** Short alias for callers that name the query operation rather than the contract. */
export const buildRangeSearch = buildSimplexRangeSearch;
