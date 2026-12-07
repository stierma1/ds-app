import type { Bounds, Container, Point } from "../core/index.ts";
import type { Metric } from "../spatial/types.ts";

/**
 * One answer from an approximate nearest-neighbour query. `distance` is measured with the index's
 * metric; `errorBound` is a guaranteed upper bound on `distance / trueDistance`, so it is at least
 * one and never exceeds `1 + epsilon` for a query that used `epsilon`.
 */
export interface ApproximateResult<T> {
  value: T;
  distance: number;
  errorBound: number;
}

/**
 * Construction options shared by the approximate point indexes in Part 21.
 *
 * `epsilon` is a non-negative relative error: `0` selects the exact mode that every shipped
 * implementation provides, and larger values trade accuracy for query speed.
 */
export interface ApproximateOptions {
  /** Fixed dimensionality of every point; required and at least one. */
  dimensions: number;
  /** Non-negative relative error; required. `0` means exact. */
  epsilon: number;
  /** Distance function; defaults to Euclidean distance and is not serialized. */
  metric?: Metric;
  /** Leaf bucket capacity for the box-decomposition and kd-tree builds; defaults to 8. */
  leafSize?: number;
  /** Maximum subdivision depth for the box-decomposition tree; defaults to 32. */
  maxDepth?: number;
}

/**
 * Approximate point index from Part 21. Every query that reports points or distances carries an
 * explicit error parameter; omitting it uses the index's construction `epsilon`.
 *
 * `search` never omits a point that lies inside the exact box, and may also report points inside
 * an `epsilon`-expanded box. `nearest`/`nearestK` report `errorBound <= 1 + epsilon`.
 */
export interface ApproximateSpatialIndex<T> extends Container<T> {
  readonly epsilon: number;
  readonly dimensions: number;
  insert(point: Point, value: T): void;
  delete(point: Point, value?: T): boolean;
  build(points: Iterable<readonly [Point, T]>): void;
  search(bounds: Bounds, epsilon?: number): T[];
  nearest(point: Point, epsilon?: number): ApproximateResult<T> | undefined;
  nearestK(point: Point, k: number, epsilon?: number): ApproximateResult<T>[];
  annulus(center: Point, inner: number, outer: number): T[];
}

/** One kernel query result: a centre and the radius of a ball that contains the kernel. */
export interface MinimumEnclosingBall {
  center: Point;
  radius: number;
}

/** Construction options for `EpsilonKernel`. */
export interface EpsilonKernelOptions {
  /** Fixed dimensionality of every point; required and at least one. */
  dimensions: number;
  /** Non-negative relative error; required. `0` selects exact mode. */
  epsilon: number;
  /** Distance function; supplied only for API symmetry and forces an exact kernel. */
  metric?: Metric;
  /** Point counts at or below this value are retained exactly; defaults to 256. */
  exactThreshold?: number;
}

/** Resolved construction options shared by the approximate point indexes. */
export interface ResolvedApproximateOptions {
  dimensions: number;
  epsilon: number;
  metric: Metric;
  euclidean: boolean;
  leafSize: number;
  maxDepth: number;
}

export type { Bounds, Point };
