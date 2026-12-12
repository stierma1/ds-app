import type { Bounds, NearestResult, Point } from "../core/index.ts";

/** One position of a trajectory at a wall-clock time. */
export interface Sample {
  time: number;
  position: Point;
}

/**
 * Handle-based index over linearly moving objects. `insert` and `update` take the
 * position at `time` (default: the current reference time) and a constant
 * velocity; queries extrapolate that motion.
 */
export interface MovingObjectIndex<T> {
  readonly size: number;
  readonly now: number;
  readonly dimensions: number;
  readonly horizon: number;
  insert(
    id: number,
    value: T,
    position: Point,
    velocity: Point,
    time?: number,
  ): void;
  update(
    id: number,
    position: Point,
    velocity: Point,
    time?: number,
  ): boolean;
  delete(id: number): boolean;
  searchAt(bounds: Bounds, time: number): T[];
  searchDuring(bounds: Bounds, from: number, to: number): T[];
  nearestAt(point: Point, time: number, k?: number): NearestResult<T>[];
  advance(time: number): void;
  validate(): true | string;
}

/**
 * Handle-based index over stored polylines. A trajectory is a non-empty sequence
 * of samples ordered by time; positions between samples are interpolated
 * linearly and no position is defined outside the sampled time range.
 */
export interface TrajectoryIndex<T> {
  readonly size: number;
  readonly dimensions: number;
  insert(id: number, value: T, samples: Sample[]): void;
  delete(id: number): boolean;
  searchAt(bounds: Bounds, time: number): T[];
  searchDuring(bounds: Bounds, from: number, to: number): T[];
  trajectory(id: number): Sample[] | undefined;
  validate(): true | string;
}

/** Construction options shared by the moving-object indexes. */
export interface MovingObjectOptions {
  /** Number of moving spatial coordinates. */
  dimensions: number;
  /** How far ahead queries are expected; defaults to `0`. */
  horizon?: number;
  /** Maximum entries or children per node; defaults to `8`. */
  maxEntries?: number;
  /** Minimum non-root occupancy; defaults to `ceil(maxEntries / 2)`. */
  minEntries?: number;
}

/** Construction options for the time-parameterized R-trees. */
export interface TPRTreeOptions extends MovingObjectOptions {
  /** How far ahead the split and insertion heuristics look; defaults to `0`. */
  horizon?: number;
}

/** Construction options for the historical R-tree. */
export interface HistoricalRTreeOptions extends MovingObjectOptions {}

/** Construction options for the 3D (space-time) trajectory R-tree. */
export interface ThreeDRTreeOptions {
  /** Number of spatial coordinates; the tree adds one time axis. */
  dimensions: number;
  /** Maximum entries or children per node; defaults to `8`. */
  maxEntries?: number;
  /** Minimum non-root occupancy; defaults to `ceil(maxEntries / 2)`. */
  minEntries?: number;
}
