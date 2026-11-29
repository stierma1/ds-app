import type { Bounds, Container, NearestResult, Point } from "../core/index.ts";

/** A distance function over points of the index's fixed dimension. */
export type Metric = (a: Point, b: Point) => number;

/** Construction options shared by every point index in Part 15. */
export interface PointIndexOptions {
  /** Fixed dimensionality of every point; required and at least one. */
  dimensions: number;
  /** Distance function; defaults to Euclidean distance. Must satisfy the metric axioms. */
  metric?: Metric;
  /** Nominal bucket capacity. Accepted by every index for API compatibility. */
  leafSize?: number;
}

/** Construction options for `SpatialHash`, which partitions coordinates into fixed-size cells. */
export interface SpatialHashOptions extends PointIndexOptions {
  /** Edge length of every hash cell; defaults to 1 and must be positive and finite. */
  cellSize?: number;
}

/**
 * Point index from Part 15. Insertion stores a point/value pair; `search` is an exact closed
 * orthogonal range query; `nearest` and `range` use the configured metric and return results
 * sorted by increasing distance with insertion-order tie-breaking.
 */
export interface PointIndex<T> extends Container<T> {
  readonly dimensions: number;
  readonly metric: Metric;
  insert(point: Point, value: T): void;
  delete(point: Point, value?: T): boolean;
  search(bounds: Bounds): T[];
  nearest(point: Point, k?: number): NearestResult<T>[];
  range(point: Point, radius: number): NearestResult<T>[];
  build(points: Iterable<readonly [Point, T]>): void;
}

/** One stored point/value pair. `seq` is the insertion order used for deterministic ties. */
export interface SpatialEntry<T> {
  point: readonly number[];
  value: T;
  seq: number;
  active: boolean;
}
