import { assertDefined, ContainerBase } from "../core/index.ts";
import type { Bounds, Point } from "../core/index.ts";
import {
  euclideanDistance,
  NearestCollector,
  pointInBounds,
  validateBounds,
  validatePoint,
} from "../spatial/geometry.ts";
import type { DistanceCandidate } from "../spatial/geometry.ts";
import type { SpatialEntry } from "../spatial/types.ts";

import {
  validateAnnulus,
  validateEpsilon,
  validateNonNegativeInteger,
} from "./geometry.ts";
import { serializeApproximateEntries } from "./serialization.ts";
import type {
  ApproximateOptions,
  ApproximateResult,
  ApproximateSpatialIndex,
  ResolvedApproximateOptions,
} from "./types.ts";

/** One approximation-aware nearest-neighbour collector result. */
export interface ApproximateCandidates<T> {
  candidates: DistanceCandidate<T>[];
  errorBound: number;
}

/** O(d): exact-coordinate key; `Number#toString` makes this a faithful map key. */
function pointKey(point: Point): string {
  return point.join(",");
}

/**
 * Default BBD-tree depth cap. The balanced decomposition has depth at most
 * `3 log_{3/2}(n / leafSize) + 3`, which stays below this for every array-sized input, so the cap
 * only binds when a caller lowers it.
 */
export const DEFAULT_MAX_DEPTH = 192;

/**
 * O(1): validates `ApproximateOptions`. `dimensions` is required and must be a positive integer;
 * `epsilon` is required and must be finite and non-negative; `leafSize` defaults to 8 and
 * `maxDepth` to `DEFAULT_MAX_DEPTH`.
 */
export function resolveApproximateOptions(
  options: ApproximateOptions | undefined,
  name: string,
): ResolvedApproximateOptions {
  if (options === null || typeof options !== "object") {
    throw new TypeError(`${name} requires a dimensions and epsilon option`);
  }
  const dimensions = options.dimensions;
  if (typeof dimensions !== "number" || !Number.isInteger(dimensions)) {
    throw new TypeError("dimensions must be an integer");
  }
  if (dimensions < 1) {
    throw new RangeError("dimensions must be at least 1");
  }
  const epsilon = validateEpsilon(options.epsilon);
  const metric = options.metric ?? euclideanDistance;
  if (typeof metric !== "function") {
    throw new TypeError("metric must be a function");
  }
  const leafSize = options.leafSize ?? 8;
  if (typeof leafSize !== "number" || !Number.isInteger(leafSize)) {
    throw new TypeError("leafSize must be an integer");
  }
  if (leafSize < 1) {
    throw new RangeError("leafSize must be at least 1");
  }
  const maxDepth = options.maxDepth ?? DEFAULT_MAX_DEPTH;
  if (typeof maxDepth !== "number" || !Number.isInteger(maxDepth)) {
    throw new TypeError("maxDepth must be an integer");
  }
  if (maxDepth < 1) {
    throw new RangeError("maxDepth must be at least 1");
  }
  return {
    dimensions,
    epsilon,
    metric,
    euclidean: options.metric === undefined,
    leafSize,
    maxDepth,
  };
}

/**
 * Shared container plumbing for the approximate point indexes: option and argument validation,
 * defensive point copies, insertion-order iteration, deterministic ordering, serialization, and
 * the common `ApproximateSpatialIndex` surface.
 *
 * Subclasses provide the per-structure insertion/deletion hooks and the query walks. A structure
 * may rebuild lazily after a mutation; it then reports `dirty` to `validate()`, which validates the
 * live entry set instead of a stale tree.
 */
export abstract class ApproximateIndexBase<T>
  extends ContainerBase<T>
  implements ApproximateSpatialIndex<T>
{
  readonly dimensions: number;
  readonly epsilon: number;
  readonly metric: (a: Point, b: Point) => number;
  readonly leafSize: number;
  readonly maxDepth: number;
  protected readonly euclidean: boolean;
  protected entries: SpatialEntry<T>[] = [];
  /** Live entries keyed by exact coordinates, so deletion does not scan every entry. */
  private _byPoint = new Map<string, SpatialEntry<T>[]>();
  protected _nextSeq = 0;

  protected constructor(options: ApproximateOptions, name: string) {
    super();
    const resolved = resolveApproximateOptions(options, name);
    this.dimensions = resolved.dimensions;
    this.epsilon = resolved.epsilon;
    this.metric = resolved.metric;
    this.euclidean = resolved.euclidean;
    this.leafSize = resolved.leafSize;
    this.maxDepth = resolved.maxDepth;
  }

  /** Serialized `type` tag used by `serialize` and the static `deserialize` factories. */
  protected abstract get serializationType(): string;

  /** Called after a new active entry has been appended and `size` has been incremented. */
  protected abstract onInsert(entry: SpatialEntry<T>): void;

  /** Called after an entry has been marked inactive and `size` has been decremented. */
  protected abstract onDelete(entry: SpatialEntry<T>): void;

  /** Called when every entry is discarded; resets structure-specific state. */
  protected abstract onClear(): void;

  /** True when the index records mutations and must rebuild before its next query. */
  protected abstract get dirty(): boolean;

  /** Approximate closed-box query; `epsilon` is already validated. */
  protected abstract searchApproximate(bounds: Bounds, epsilon: number): T[];

  /** Approximate k-NN; `epsilon` is already validated. */
  protected abstract nearestApproximate(
    point: Point,
    k: number,
    epsilon: number,
  ): ApproximateCandidates<T>;

  /** Exact annulus query over active entries. */
  protected abstract annulusExact(
    center: Point,
    inner: number,
    outer: number,
  ): T[];

  /** Structure-specific invariant check. Must not mutate the structure. */
  protected abstract validateStructure(): true | string;

  /** O(n): replaces the contents with the supplied point/value pairs. */
  abstract build(points: Iterable<readonly [Point, T]>): void;

  /** O(1): records `point`/`value`; the structure catches up before its next query. */
  insert(point: Point, value: T): void {
    const copy = validatePoint(point, this.dimensions);
    assertDefined(value, "value");
    const entry: SpatialEntry<T> = {
      point: copy,
      value,
      seq: this._nextSeq++,
      active: true,
    };
    this.entries.push(entry);
    const key = pointKey(copy);
    const bucket = this._byPoint.get(key);
    if (bucket === undefined) {
      this._byPoint.set(key, [entry]);
    } else {
      bucket.push(entry);
    }
    this._size++;
    this.onInsert(entry);
    this.touch();
  }

  /** O(d + m): removes the first active entry at `point` and, when supplied, with `value`. */
  delete(point: Point, value?: T): boolean {
    const target = validatePoint(point, this.dimensions);
    const key = pointKey(target);
    const bucket = this._byPoint.get(key);
    if (bucket === undefined) {
      return false;
    }
    for (let index = 0; index < bucket.length; index++) {
      const entry = bucket[index] as SpatialEntry<T>;
      if (value !== undefined && entry.value !== value) {
        continue;
      }
      entry.active = false;
      bucket.splice(index, 1);
      if (bucket.length === 0) {
        this._byPoint.delete(key);
      }
      this._size--;
      this.onDelete(entry);
      this.touch();
      if (this.entries.length - this._size > Math.max(32, this._size)) {
        this.compact();
      }
      return true;
    }
    return false;
  }

  /** O(1): discards all entries and resets structure-specific state. */
  override clear(): void {
    this.entries = [];
    this._byPoint = new Map();
    this._size = 0;
    this._nextSeq = 0;
    this.onClear();
    this.touch();
  }

  /** O(n): active values in insertion order. */
  override toArray(): T[] {
    const values: T[] = [];
    for (const entry of this.entries) {
      if (entry.active) {
        values.push(entry.value);
      }
    }
    return values;
  }

  /** O(n) to snapshot, O(1) per step; mutating the index invalidates the iterator. */
  override [Symbol.iterator](): IterableIterator<T> {
    return this.snapshotIterator(this.toArray());
  }

  /**
   * O(query): every point inside the exact box, optionally widened by `epsilon`. An exact-inside
   * point is never omitted, and every reported point lies inside the widened box.
   */
  search(bounds: Bounds, epsilon?: number): T[] {
    const query = validateBounds(bounds, this.dimensions);
    return this.searchApproximate(query, this.resolveEpsilon(epsilon));
  }

  /** Approximate nearest neighbour, or `undefined` when the index is empty. */
  nearest(point: Point, epsilon?: number): ApproximateResult<T> | undefined {
    const query = validatePoint(point, this.dimensions);
    const error = this.resolveEpsilon(epsilon);
    if (this._size === 0) {
      return undefined;
    }
    const result = this.nearestApproximate(query, 1, error);
    const candidate = result.candidates[0];
    if (candidate === undefined) {
      return undefined;
    }
    return {
      value: candidate.value,
      distance: candidate.distance,
      errorBound: result.errorBound,
    };
  }

  /** Up to `k` approximate nearest neighbours, sorted by distance then insertion order. */
  nearestK(
    point: Point,
    k: number,
    epsilon?: number,
  ): ApproximateResult<T>[] {
    const query = validatePoint(point, this.dimensions);
    const limit = validateNonNegativeInteger(k, "k");
    const error = this.resolveEpsilon(epsilon);
    if (limit === 0 || this._size === 0) {
      return [];
    }
    const result = this.nearestApproximate(query, limit, error);
    return result.candidates.map((candidate) => ({
      value: candidate.value,
      distance: candidate.distance,
      errorBound: result.errorBound,
    }));
  }

  /** Every active entry whose distance lies in the closed shell `[inner, outer]`, in insertion order. */
  annulus(center: Point, inner: number, outer: number): T[] {
    const query = validatePoint(center, this.dimensions);
    const shell = validateAnnulus(inner, outer);
    if (this._size === 0) {
      return [];
    }
    return this.annulusExact(query, shell.inner, shell.outer);
  }

  /** O(n·d + structure): validates stored entries, epsilon, size, and structure invariants. */
  override validate(): true | string {
    try {
      validateEpsilon(this.epsilon);
    } catch (error) {
      return error instanceof Error ? error.message : "invalid epsilon";
    }
    let active = 0;
    for (const entry of this.entries) {
      if (entry.value === undefined) {
        return "an entry has an undefined value";
      }
      try {
        validatePoint(entry.point, this.dimensions, "stored point");
      } catch (error) {
        return error instanceof Error ? error.message : "invalid stored point";
      }
      if (entry.active) {
        active++;
      }
    }
    if (active !== this._size) {
      return `size is ${this._size} but ${active} entries are active`;
    }
    const indexed = this.validatePointIndex();
    if (indexed !== true) {
      return indexed;
    }
    if (this.dirty) {
      return true;
    }
    return this.validateStructure();
  }

  /**
   * O(n·d): the coordinate-keyed delete index must hold exactly the active entries, each under its
   * own key and in insertion order, or `delete` would miss or misorder entries.
   */
  private validatePointIndex(): true | string {
    let indexed = 0;
    let lastSeq = -1;
    for (const entry of this.entries) {
      if (entry.seq <= lastSeq) {
        return "entries are not in insertion order";
      }
      lastSeq = entry.seq;
    }
    for (const [key, bucket] of this._byPoint) {
      if (bucket.length === 0) {
        return "the point index holds an empty bucket";
      }
      let previous = -1;
      for (const entry of bucket) {
        if (!entry.active) {
          return "the point index holds a deleted entry";
        }
        if (pointKey(entry.point) !== key) {
          return "the point index files an entry under the wrong point";
        }
        if (entry.seq <= previous) {
          return "the point index bucket is not in insertion order";
        }
        previous = entry.seq;
        indexed++;
      }
    }
    if (indexed !== this._size) {
      return `the point index holds ${indexed} entries but size is ${this._size}`;
    }
    return true;
  }

  /** O(n): serializes the active entries in insertion order. */
  serialize(): string {
    return serializeApproximateEntries(
      this.serializationType,
      this.dimensions,
      this.epsilon,
      this.activeEntries(),
      this.serializationExtras(),
    );
  }

  /** Extra structural fields written after `epsilon`; the default writes nothing. */
  protected serializationExtras(): Record<string, unknown> {
    return {};
  }

  /** O(1): the query epsilon, or the construction epsilon when omitted. */
  protected resolveEpsilon(epsilon?: number): number {
    return epsilon === undefined ? this.epsilon : validateEpsilon(epsilon);
  }

  /** O(d): distance under the configured metric, with result validation. */
  protected distance(a: Point, b: Point): number {
    if (this.euclidean) {
      return euclideanDistance(a, b);
    }
    const value = this.metric(a, b);
    if (typeof value !== "number" || !Number.isFinite(value)) {
      throw new TypeError("metric must return a finite number");
    }
    if (value < 0) {
      throw new RangeError("metric must return a non-negative number");
    }
    return value;
  }

  /**
   * O(n): drops deleted entries from the insertion-order list. Deletion leaves a tombstone so it
   * stays O(1); compaction runs once the tombstones outnumber the live entries (and at each
   * rebuild), so the list holds O(size) entries and compaction is amortized O(1) per deletion.
   */
  protected compact(): void {
    if (this.entries.length !== this._size) {
      this.entries = this.entries.filter((entry) => entry.active);
    }
  }

  /** O(n): the live entries in insertion order. */
  protected activeEntries(): SpatialEntry<T>[] {
    return this.entries.filter((entry) => entry.active);
  }

  /** O(n·d): replaces the contents from `[point, value]` pairs without touching the structure. */
  protected load(points: Iterable<readonly [Point, T]>): void {
    const entries: SpatialEntry<T>[] = [];
    let seq = 0;
    for (const pair of points) {
      if (!Array.isArray(pair) || pair.length !== 2) {
        throw new TypeError("build entries must be [point, value] pairs");
      }
      const point = validatePoint(pair[0], this.dimensions);
      assertDefined(pair[1], "value");
      entries.push({
        point,
        value: pair[1],
        seq: seq++,
        active: true,
      });
    }
    this.entries = entries;
    this._byPoint = new Map();
    for (const entry of entries) {
      const key = pointKey(entry.point);
      const bucket = this._byPoint.get(key);
      if (bucket === undefined) {
        this._byPoint.set(key, [entry]);
      } else {
        bucket.push(entry);
      }
    }
    this._size = entries.length;
    this._nextSeq = seq;
    this.onClear();
    this.touch();
  }

  /** O(n): exact closed-box scan over active entries in insertion order. */
  protected scanBounds(bounds: Bounds): T[] {
    const found: SpatialEntry<T>[] = [];
    for (const entry of this.entries) {
      if (entry.active && pointInBounds(entry.point, bounds)) {
        found.push(entry);
      }
    }
    return found.map((entry) => entry.value);
  }

  /** O(n log k + k log k): up to `k` nearest active entries from a linear scan. */
  protected scanNearest(point: Point, k: number): DistanceCandidate<T>[] {
    const collector = new NearestCollector<T>(k);
    for (const entry of this.entries) {
      if (entry.active) {
        collector.add(
          entry.value,
          this.distance(point, entry.point),
          entry.seq,
        );
      }
    }
    return collector.results();
  }

  /** O(n): every active entry in the closed annulus, sorted by distance then insertion order. */
  protected scanAnnulus(
    center: Point,
    inner: number,
    outer: number,
  ): DistanceCandidate<T>[] {
    const candidates: DistanceCandidate<T>[] = [];
    for (const entry of this.entries) {
      if (!entry.active) {
        continue;
      }
      const distance = this.distance(center, entry.point);
      if (distance >= inner && distance <= outer) {
        candidates.push({ value: entry.value, distance, seq: entry.seq });
      }
    }
    return candidates;
  }

  /** O(k log k): deterministic result ordering shared by every query hook. */
  protected sortedCandidates(
    candidates: readonly DistanceCandidate<T>[],
  ): DistanceCandidate<T>[] {
    return [...candidates].sort(
      (a, b) => a.distance - b.distance || a.seq - b.seq,
    );
  }
}

