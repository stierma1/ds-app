import type { Point, RandomSource } from "../core/index.ts";

/**
 * A hyperplane `normal · x = offset`. The positive (above) side has
 * `normal · x > offset`; the negative (below) side has `normal · x < offset`.
 */
export interface Hyperplane {
  normal: Point;
  offset: number;
}

/** One simplex of a cutting. */
export interface Cell {
  /** Simplex vertices, in any order. */
  vertices: Point[];
  /** Indices of the input hyperplanes that cross the cell's interior. */
  crossing: number[];
  /** Number of hyperplanes entirely below the cell (cell on the positive side). */
  below: number;
}

/** A `(1/r)`-cutting of a bounding simplex (containing every arrangement vertex) by a set of hyperplanes. */
export interface Cutting {
  readonly dimensions: number;
  readonly r: number;
  readonly cells: Cell[];
  /** Simplex containing every cell; useful for coverage checks and sampling. */
  readonly boundingSimplex: Point[];
  /** Axis-aligned bounds of `boundingSimplex`. */
  readonly bounds: { readonly min: Point; readonly max: Point };
  /** Cell containing `point`; boundary ties go to the lowest-index cell; `RangeError` outside the bounding simplex. */
  locate(point: Point): Cell;
  validate(): true | string;
}

/** Direct classification of a point against an arrangement of hyperplanes. */
export interface ArrangementLocation {
  above: number[];
  below: number[];
  on: number[];
}

/**
 * Point location in an arrangement of hyperplanes. `locate` descends a
 * hierarchy of cuttings and tests directly only the hyperplanes touching the
 * cells on its path or crossing the final leaf; signs are exact.
 */
export interface ArrangementLocator {
  readonly dimensions: number;
  locate(point: Point): ArrangementLocation;
  validate(): true | string;
}

/** Static simplex range search over a set of points. */
export interface SimplexRangeSearch<T> {
  readonly size: number;
  /** Values of the points inside the closed convex hull of `simplex` (exact), in insertion order. */
  query(simplex: Point[]): T[];
  /** Number of points that `query` would report. */
  count(simplex: Point[]): number;
  validate(): true | string;
}

/** Construction used by `buildCutting`. */
export type CuttingMethod = "random" | "deterministic";

/** Options accepted by `buildCutting` and the arrangement hierarchy. */
export interface CuttingOptions {
  dimensions: number;
  /** Random source or integer seed; construction is reproducible when seeded. Ignored by `method: "deterministic"`. */
  rng?: RandomSource | number;
  /**
   * `buildCutting` only. `"random"` (default): random-sampling refinement. `"deterministic"`:
   * Chazelle-style hierarchical refinement with deterministic samples (no random source).
   */
  method?: CuttingMethod;
}

/** One point/value pair accepted by the partition tree. */
export interface RangeEntry<T> {
  point: Point;
  value: T;
}

/** Options accepted by the partition tree and `buildPartitionTree`. */
export interface RangeSearchOptions<T> {
  /** Point dimension; inferred from the first point when omitted. */
  dimensions?: number;
  /** Values parallel to a plain point array. */
  values?: readonly T[];
  /** Maximum number of points stored in a leaf; defaults to 10. */
  leafSize?: number;
  /** Random source or integer seed (reserved for partition-tree variants). */
  rng?: RandomSource | number;
}
