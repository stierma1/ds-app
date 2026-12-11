import { assertInteger } from "../core/container.ts";
import { EventQueue } from "./event-queue.ts";
import type { KineticEvent } from "./event-queue.ts";
import {
  CertificatePolynomial,
  evaluatePolynomial,
  nextSignTime,
} from "./polynomial.ts";
import type { KineticOptions, KineticStructure, Trajectory } from "./types.ts";

/** Internal record for one moving object. */
export interface KineticItem<T> {
  readonly id: number;
  readonly value: T;
  trajectories: number[][];
  /** Exact certificate forms of `trajectories`, built on first use. */
  certificates?: CertificatePolynomial[] | undefined;
}

/** Default polynomial degree when the caller does not supply one. */
export const DEFAULT_DEGREE = 1;
/** Default relative tolerance `validate()` allows between a scheduled and a recomputed event time. */
export const DEFAULT_EPSILON = 1e-9;

function assertTrajectories(
  trajectory: readonly Trajectory[],
  dimensions: number,
  degree: number,
): number[][] {
  if (!Array.isArray(trajectory)) {
    throw new TypeError("trajectory must be an array of polynomials");
  }
  if (trajectory.length !== dimensions) {
    throw new RangeError(
      `trajectory must have ${dimensions} dimension${dimensions === 1 ? "" : "s"}`,
    );
  }
  const result: number[][] = [];
  for (let dimension = 0; dimension < dimensions; dimension++) {
    const polynomial = trajectory[dimension];
    if (!Array.isArray(polynomial)) {
      throw new TypeError("each trajectory dimension must be an array");
    }
    if (polynomial.length === 0) {
      throw new RangeError("each trajectory polynomial needs at least one coefficient");
    }
    if (polynomial.length > degree + 1) {
      throw new RangeError(
        `trajectory degree exceeds the configured maximum of ${degree}`,
      );
    }
    const coefficients: number[] = [];
    for (const coefficient of polynomial) {
      if (typeof coefficient !== "number" || !Number.isFinite(coefficient)) {
        throw new TypeError("trajectory coefficients must be finite numbers");
      }
      coefficients.push(coefficient);
    }
    result.push(coefficients);
  }
  return result;
}

/**
 * Shared machinery for the kinetic structures: object registry, trajectory
 * validation, the certificate event queue, and time advancement. Subclasses own
 * the combinatorial attribute and implement the insert/delete/update hooks plus
 * `processEvent` and `validateStructure`.
 */
export abstract class KineticBase<T, E> implements KineticStructure<T> {
  protected readonly _dimensions: number;
  protected readonly _degree: number;
  protected readonly _epsilon: number;
  protected readonly _items = new Map<number, KineticItem<T>>();
  protected readonly _events = new EventQueue<E>();
  protected _now = 0;
  protected _size = 0;
  protected _nextId = 0;
  protected _processedEvents = 0;

  constructor(options: KineticOptions) {
    if (options === null || typeof options !== "object") {
      throw new TypeError("options must be an object");
    }
    const dimensions = options.dimensions;
    if (typeof dimensions !== "number" || !Number.isInteger(dimensions) || dimensions < 1) {
      throw new RangeError("dimensions must be a positive integer");
    }
    const degree = options.degree ?? DEFAULT_DEGREE;
    if (typeof degree !== "number" || !Number.isInteger(degree) || degree < 1) {
      throw new RangeError("degree must be a positive integer");
    }
    const epsilon = options.epsilon ?? DEFAULT_EPSILON;
    if (typeof epsilon !== "number" || !Number.isFinite(epsilon) || epsilon <= 0) {
      throw new RangeError("epsilon must be a positive finite number");
    }
    this._dimensions = dimensions;
    this._degree = degree;
    this._epsilon = epsilon;
  }

  /** O(1): number of live objects. */
  get size(): number {
    return this._size;
  }

  /** O(1): current time. */
  get now(): number {
    return this._now;
  }

  /** O(1): number of certificates with a currently scheduled finite event. */
  get pendingEvents(): number {
    return this._events.pending;
  }

  /** O(1): events handled since construction. */
  get processedEvents(): number {
    return this._processedEvents;
  }

  /** Configured dimensions. */
  get dimensions(): number {
    return this._dimensions;
  }

  /** Configured maximum trajectory degree. */
  get degree(): number {
    return this._degree;
  }

  /** Configured tolerance. */
  get epsilon(): number {
    return this._epsilon;
  }

  /** O(1) expected: registers an object and returns its handle. */
  insert(value: T, trajectory: Trajectory[]): number {
    if (value === undefined) {
      throw new TypeError("value must not be undefined");
    }
    const trajectories = assertTrajectories(
      trajectory,
      this._dimensions,
      this._degree,
    );
    const id = this._nextId++;
    this._items.set(id, { id, value, trajectories });
    this._size++;
    try {
      this.onInsert(id);
    } catch (error) {
      this._size--;
      this._items.delete(id);
      throw error;
    }
    return id;
  }

  /**
   * O(1) expected in the registry; the subclass repairs its attribute (sorted
   * list O(n) array shifting with O(1) certificates, tournament and heap
   * O(log n), hull an O(nh) rebuild).
   */
  delete(id: number): boolean {
    assertInteger(id, "id");
    const item = this._items.get(id);
    if (item === undefined) {
      return false;
    }
    this._items.delete(id);
    this._size--;
    try {
      this.onDelete(item);
    } catch (error) {
      this._items.set(id, item);
      this._size++;
      throw error;
    }
    return true;
  }

  /**
   * Flight-plan update at `now`: replaces the object's trajectories and
   * reschedules the affected certificates (same costs as `delete`).
   */
  setTrajectory(id: number, trajectory: Trajectory[]): void {
    assertInteger(id, "id");
    const item = this._items.get(id);
    if (item === undefined) {
      throw new RangeError("unknown object id");
    }
    item.trajectories = assertTrajectories(
      trajectory,
      this._dimensions,
      this._degree,
    );
    item.certificates = undefined;
    this.onSetTrajectory(item);
  }

  /** O(degree): evaluates every coordinate at `t`. */
  positionAt(id: number, t: number): number[] {
    assertInteger(id, "id");
    if (typeof t !== "number" || !Number.isFinite(t)) {
      throw new TypeError("time must be a finite number");
    }
    const item = this._items.get(id);
    if (item === undefined) {
      throw new RangeError("unknown object id");
    }
    return item.trajectories.map((polynomial) =>
      evaluatePolynomial(polynomial, t));
  }

  /**
   * Processes every certificate failure with time in `(now, t]`. Returns the
   * number of events actually applied; stale certificates are skipped without
   * counting.
   */
  advance(t: number): number {
    if (typeof t !== "number" || !Number.isFinite(t)) {
      throw new TypeError("time must be a finite number");
    }
    if (t < this._now) {
      throw new RangeError("time cannot move backwards");
    }
    let processed = 0;
    let guard = 0;
    for (;;) {
      const event = this._events.peek();
      if (event === undefined || event.time > t) {
        break;
      }
      this._events.pop();
      if (event.time > this._now) {
        this._now = event.time;
      }
      if (this.processEvent(event)) {
        this._processedEvents++;
        processed++;
      }
      guard++;
      if (guard > 10_000_000) {
        throw new Error("kinetic event loop did not converge");
      }
    }
    if (t > this._now) {
      this._now = t;
    }
    return processed;
  }

  /** O(1): time of the earliest live certificate failure, or `Infinity`. */
  nextEventTime(): number {
    return this._events.peek()?.time ?? Number.POSITIVE_INFINITY;
  }

  /** Object by handle, or `undefined`. */
  protected item(id: number): KineticItem<T> | undefined {
    return this._items.get(id);
  }

  /** Polynomial for coordinate `dimension` of an object. */
  protected polynomial(id: number, dimension: number): number[] {
    const item = this._items.get(id);
    if (item === undefined) {
      throw new RangeError("unknown object id");
    }
    return item.trajectories[dimension] as number[];
  }

  /** Exact certificate form of coordinate `dimension` of an object. */
  protected trajectoryPolynomial(
    id: number,
    dimension: number,
  ): CertificatePolynomial {
    const item = this._items.get(id);
    if (item === undefined) {
      throw new RangeError("unknown object id");
    }
    if (item.certificates === undefined) {
      item.certificates = item.trajectories.map((polynomial) =>
        CertificatePolynomial.of(polynomial));
    }
    return item.certificates[dimension] as CertificatePolynomial;
  }

  /**
   * Exact right-limit comparison of two objects along coordinate 0: the sign
   * of the first non-zero derivative of their difference at `now`, then
   * ascending id for identical trajectories.
   */
  protected compareAlongFirst(left: number, right: number): number {
    const sign = this.trajectoryPolynomial(left, 0)
      .minus(this.trajectoryPolynomial(right, 0))
      .rightSign(this._now);
    return sign !== 0 ? sign : left - right;
  }

  /**
   * Time at which `challenger` first moves above `holder` along coordinate 0
   * in the right-limit sense: `now` when it already is, otherwise the first
   * double after `now` where the exact difference turns positive, or
   * `Infinity`.
   */
  protected overtakeTime(challenger: number, holder: number): number {
    if (this.compareAlongFirst(challenger, holder) > 0) {
      return this._now;
    }
    return nextSignTime(
      this.trajectoryPolynomial(challenger, 0)
        .minus(this.trajectoryPolynomial(holder, 0)),
      this._now,
      1,
    );
  }

  /**
   * Tolerance-aware comparison of a recomputed certificate time with the
   * scheduled time. Returns `true` when they describe the same event.
   */
  protected sameTime(left: number, right: number | undefined): boolean {
    if (right === undefined) {
      return !Number.isFinite(left);
    }
    if (!Number.isFinite(left) || !Number.isFinite(right)) {
      return left === right;
    }
    const scale = Math.max(1, Math.abs(left), Math.abs(right));
    return Math.abs(left - right) <= this._epsilon * scale;
  }

  /** Checks the shared registry invariants before subclass validation. */
  protected validateBase(): true | string {
    if (this._now < 0 || !Number.isFinite(this._now)) {
      return "now must be a finite non-negative time";
    }
    if (this._size !== this._items.size) {
      return `size is ${this._size} but ${this._items.size} objects are registered`;
    }
    for (const item of this._items.values()) {
      if (item.trajectories.length !== this._dimensions) {
        return `object ${item.id} has the wrong number of dimensions`;
      }
      for (const polynomial of item.trajectories) {
        if (polynomial.length === 0 || polynomial.length > this._degree + 1) {
          return `object ${item.id} has an invalid trajectory degree`;
        }
        for (const coefficient of polynomial) {
          if (!Number.isFinite(coefficient)) {
            return `object ${item.id} has a non-finite coefficient`;
          }
        }
      }
    }
    for (const key of this._events.keys()) {
      const time = this._events.timeFor(key) as number;
      if (time < this._now) {
        return `certificate ${key} is scheduled in the past`;
      }
    }
    return true;
  }

  /** Validates the maintained attribute and every certificate. */
  validate(): true | string {
    const base = this.validateBase();
    if (base !== true) {
      return base;
    }
    return this.validateStructure();
  }

  /** Subclass hook: register an object's certificates. */
  protected abstract onInsert(id: number): void;
  /** Subclass hook: remove an object and repair its certificates. */
  protected abstract onDelete(item: KineticItem<T>): void;
  /** Subclass hook: apply a flight-plan update at the current time. */
  protected abstract onSetTrajectory(item: KineticItem<T>): void;
  /** Subclass hook: apply one certificate failure; returns whether it changed the attribute. */
  protected abstract processEvent(event: KineticEvent<E>): boolean;
  /** Subclass hook: attribute and certificate validation. */
  protected abstract validateStructure(): true | string;
}
