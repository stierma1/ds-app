import type { Point } from "../core/index.ts";
import { assertDimension, boundsOfPoints, readPoint } from "./geometry.ts";
import type { Vector } from "./geometry.ts";
import { prepareQueryRegion, regionCoversBox } from "./query-region.ts";
import type {
  RangeEntry,
  RangeSearchOptions,
  SimplexRangeSearch,
} from "./types.ts";

type PartitionPoint<T> = Point | RangeEntry<T>;

interface PartitionNode {
  min: number[];
  max: number[];
  /** Number of points stored in the subtree. */
  size: number;
  indices: number[] | undefined;
  left: PartitionNode | undefined;
  right: PartitionNode | undefined;
}

function nodeBounds(points: readonly Vector[], indices: readonly number[]): {
  min: number[];
  max: number[];
} {
  const bounds = boundsOfPoints(indices.map((index) => points[index]));
  return { min: [...bounds.min], max: [...bounds.max] };
}

/**
 * Expected O(n) selection (Hoare quickselect with a middle pivot over a strict total order):
 * afterwards every element before `k` compares below every element from `k` on.
 */
function selectMedian(values: number[], k: number, compare: (a: number, b: number) => number): void {
  let low = 0;
  let high = values.length - 1;
  while (low < high) {
    const pivot = values[low + ((high - low) >> 1)];
    let i = low;
    let j = high;
    while (i <= j) {
      while (compare(values[i], pivot) < 0) {
        i++;
      }
      while (compare(values[j], pivot) > 0) {
        j--;
      }
      if (i <= j) {
        const temporary = values[i];
        values[i] = values[j];
        values[j] = temporary;
        i++;
        j--;
      }
    }
    if (k <= j) {
      high = j;
    } else if (k >= i) {
      low = i;
    } else {
      return;
    }
  }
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
      size: indices.length,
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
  const sorted = [...indices];
  const middle = Math.max(1, Math.min(sorted.length - 1, Math.floor(sorted.length / 2)));
  selectMedian(sorted, middle, (left, right) => {
    const difference = points[left][axis] - points[right][axis];
    return difference !== 0 ? difference : left - right;
  });
  const leftIndices = sorted.slice(0, middle);
  const rightIndices = sorted.slice(middle);
  return {
    min: bounds.min,
    max: bounds.max,
    size: indices.length,
    indices: undefined,
    left: buildNode(points, leftIndices, dimensions, leafSize),
    right: buildNode(points, rightIndices, dimensions, leafSize),
  };
}

/** Appends every index stored in the subtree. */
function collect(node: PartitionNode | undefined, output: number[]): void {
  if (node === undefined) {
    return;
  }
  if (node.indices !== undefined) {
    output.push(...node.indices);
    return;
  }
  collect(node.left, output);
  collect(node.right, output);
}

export function parseConstruction<T>(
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
    return node.size === node.indices.length ? true : "leaf size is stale";
  }
  const left = node.left;
  const right = node.right;
  if (left === undefined || right === undefined) {
    return "internal node is missing a child";
  }
  if (node.size !== left.size + right.size) {
    return "internal node size does not match its children";
  }
  for (let axis = 0; axis < node.min.length; axis++) {
    // Bounds are minima and maxima of the same doubles, so they compare exactly.
    if (
      node.min[axis] !== Math.min(left.min[axis], right.min[axis]) ||
      node.max[axis] !== Math.max(left.max[axis], right.max[axis])
    ) {
      return "internal node bounds do not match its children";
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
    const found: number[] = [];
    this.traverse(simplex, (node) => collect(node, found), (index) => found.push(index));
    found.sort((a, b) => a - b);
    return found.map((index) => this.values[index]);
  }

  count(simplex: readonly Point[]): number {
    let total = 0;
    this.traverse(
      simplex,
      (node) => {
        total += node.size;
      },
      () => {
        total++;
      },
    );
    return total;
  }

  /**
   * Visits the subtrees whose boxes lie inside the closed query region (`covered`) and the
   * individual points inside it from boxes that straddle the boundary (`point`). Boxes separated
   * from the region are pruned, so only the nodes crossed by the region boundary are expanded.
   */
  private traverse(
    simplex: readonly Point[],
    covered: (node: PartitionNode) => void,
    point: (index: number) => void,
  ): void {
    const region = prepareQueryRegion(simplex, this.dimensions);
    const stack: PartitionNode[] = this.root === undefined ? [] : [this.root];
    while (stack.length > 0) {
      const node = stack.pop() as PartitionNode;
      if (region.separated(node.min, node.max)) {
        continue;
      }
      if (regionCoversBox(region, node.min, node.max)) {
        covered(node);
        continue;
      }
      if (node.indices !== undefined) {
        for (const index of node.indices) {
          if (region.contains(this.points[index])) {
            point(index);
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
            if (point[axis] < node.min[axis] || point[axis] > node.max[axis]) {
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
