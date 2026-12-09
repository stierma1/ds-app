import type { Bounds } from "../core/index.ts";
import type { Metric, PointIndex } from "../spatial/index.ts";

/**
 * Construction options shared by every quadtree and the octree. The universe `bounds` is fixed
 * for the lifetime of the structure; every inserted point must lie inside it.
 */
export interface QuadtreeOptions {
  /** Dimensionality of the universe: 2 for quadtrees, 3 for octrees. */
  dimensions: 2 | 3;
  /** Closed axis-aligned universe. Points outside it are rejected with `RangeError`. */
  bounds: Bounds;
  /** Maximum subdivision depth; defaults to 16. */
  maxDepth?: number;
  /** Leaf bucket capacity before a PR quadtree or octree leaf splits; defaults to 4. */
  leafCapacity?: number;
  /** Distance function; defaults to Euclidean distance and is not serialized. */
  metric?: Metric;
}

/**
 * Shared quadtree contract from Part 18. It is a `PointIndex` whose universe is bounded at
 * construction and whose subdivision depth is capped by `maxDepth`.
 */
export interface Quadtree<T> extends PointIndex<T> {
  readonly bounds: Bounds;
  readonly maxDepth: number;
  readonly leafCapacity: number;
  /** Maximum cell depth currently occupied; zero when the structure is empty. */
  readonly depth: number;
}
