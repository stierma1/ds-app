/**
 * One polynomial trajectory per dimension, coefficients low degree first:
 * `x(t) = c[0] + c[1]·t + c[2]·t² + …`. A trajectory shorter than the
 * configured maximum degree is padded with zeros.
 */
export type Trajectory = readonly number[];

/** Options shared by every kinetic structure. */
export interface KineticOptions {
  /** Number of moving coordinates each object carries. */
  dimensions: number;
  /** Maximum polynomial degree of a trajectory; defaults to `1` (linear). */
  degree?: number;
  /**
   * Relative tolerance `validate()` allows between a scheduled and a recomputed
   * event time; defaults to `1e-9`. Event times themselves are exact: the first
   * double at which a certificate's exact right-limit sign changes.
   */
  epsilon?: number;
}

/**
 * Common handle-based surface of a kinetic structure. Objects are addressed by
 * the integer id returned from `insert`; `size` counts live objects. Time never
 * moves backwards. `advance(t)` processes every event with time in `(now, t]`
 * and returns how many events were handled.
 */
export interface KineticStructure<T> {
  readonly now: number;
  readonly size: number;
  readonly pendingEvents: number;
  readonly processedEvents: number;
  insert(value: T, trajectory: Trajectory[]): number;
  delete(id: number): boolean;
  setTrajectory(id: number, trajectory: Trajectory[]): void;
  positionAt(id: number, t: number): number[];
  advance(t: number): number;
  nextEventTime(): number;
  validate(): true | string;
}

/** Kinetic structure that maintains a linear order over its objects. */
export interface KineticSortedList<T> extends KineticStructure<T> {
  /** Ids in maintained order at `now`; the first is the smallest. */
  order(): number[];
}

/** Kinetic structure that maintains the object with the maximum value. */
export interface KineticMaximum<T> extends KineticStructure<T> {
  /** Id of the current maximum, or `undefined` when empty. */
  max(): number | undefined;
}

/** Kinetic structure that maintains the convex hull of two-dimensional points. */
export interface KineticConvexHull<T> extends KineticStructure<T> {
  /** Hull vertex ids in counter-clockwise order at `now`. */
  hull(): number[];
}
