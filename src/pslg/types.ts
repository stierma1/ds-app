import type { Point } from "../core/index.ts";

/** Handle for a vertex in a `PlanarGraph`. */
export type VertexId = number;

/** Handle for a directed half-edge in a `PlanarGraph`. */
export type HalfEdgeId = number;

/** Handle for a face in a `PlanarGraph`; face `0` is always the outer face. */
export type FaceId = number;

/** Handle for an input segment in a `TrapezoidalMap`. */
export type SegmentId = number;

/** Options accepted by the randomized location structures. */
export interface LocationOptions {
  /** Integer seed for reproducible construction of the search structure. */
  rng?: number;
}

/** Result of locating a point in a trapezoidal map. */
export interface TrapezoidalMapLocation {
  /** Segment directly above the point, if any. */
  above: SegmentId | undefined;
  /** Segment directly below the point, if any. */
  below: SegmentId | undefined;
  /** Trapezoid (vertical interval) containing the point. */
  trapezoid: number;
}

/**
 * Point-location structure over a set of non-crossing segments. `locate` reports the
 * segments immediately above and below the query point.
 */
export interface TrapezoidalMap {
  readonly segmentCount: number;
  /** Total number of trapezoids (vertical intervals) in the map. */
  readonly trapezoidCount: number;
  locate(point: Point): TrapezoidalMapLocation;
  validate(): true | string;
}
