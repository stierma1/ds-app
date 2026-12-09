import { assertDefined, ContainerBase } from "../core/index.ts";
import type { Bounds, NearestResult, Point } from "../core/index.ts";

import {
  euclideanDistance,
  euclideanDistanceSquared,
  NearestCollector,
  pointInBounds,
  resolvePointOptions,
  sortCandidates,
  validateBounds,
  validatePoint,
  validateRadius,
  withinRadius,
} from "./geometry.ts";
import type {
  DistanceCandidate,
  ResolvedPointOptions,
} from "./geometry.ts";
import { serializeSpatialEntries } from "./serialization.ts";
import type {
  Metric,
  PointIndex,
  PointIndexOptions,
  SpatialEntry,
} from "./types.ts";

/** Tombstone budget before the shared entry list is compacted in place. */
const COMPACTION_THRESHOLD = 32;

/** O(d): exact-coordinate key; `pointsEqual` and `Number#toString` make this a faithful map key. */
function pointKey(point: Point): string {
  return point.join(",");
}

/** An insertion-ordered queue whose inactive entries are skipped lazily from the front. */
interface EntryQueue<T> {
  items: SpatialEntry<T>[];
  head: number;
}

/** O(1) amortized: advances past inactive entries; each entry is skipped at most once. */
function firstActive<T>(queue: EntryQueue<T>): SpatialEntry<T> | undefined {
  const items = queue.items;
  while (queue.head < items.length && !(items[queue.head] as SpatialEntry<T>).active) {
    queue.head++;
  }
  if (queue.head >= 32 && queue.head * 2 >= items.length) {
    // Drop the dead prefix once it is at least half the queue: O(1) amortized per skipped entry.
    queue.items = items.slice(queue.head);
    queue.head = 0;
  }
  return queue.items[queue.head];
}

/**
 * Every entry stored at one exact coordinate, in insertion order, plus a per-value queue, so both
 * `delete(point)` and `delete(point, value)` find their entry in O(1) amortized time however many
 * duplicates share the coordinate. Values are matched by strict equality (`===`).
 */
class PointBucket<T> {
  readonly all: EntryQueue<T> = { items: [], head: 0 };
  readonly byValue = new Map<T, EntryQueue<T>>();
  live = 0;

  /** O(1) amortized. */
  add(entry: SpatialEntry<T>): void {
    this.all.items.push(entry);
    const queue = this.byValue.get(entry.value);
    if (queue === undefined) {
      this.byValue.set(entry.value, { items: [entry], head: 0 });
    } else {
      queue.items.push(entry);
    }
    this.live++;
  }

  /** O(1) amortized: the oldest live entry, restricted to `value` when it is supplied. */
  find(value: T | undefined): SpatialEntry<T> | undefined {
    if (value === undefined) {
      return firstActive(this.all);
    }
    // `delete` matches with ===, under which NaN equals nothing; a Map key would match it.
    if (value !== value) {
      return undefined;
    }
    const queue = this.byValue.get(value);
    return queue === undefined ? undefined : firstActive(queue);
  }

  /**
   * O(1) amortized: records that `entry` (already marked inactive) left the bucket. Dead entries
   * can only sit in the middle of `all` (a by-value delete skips older live duplicates), so `all`
   * is compacted once dead entries outnumber live ones; each value queue only ever loses a prefix.
   */
  remove(entry: SpatialEntry<T>): void {
    this.live--;
    const queue = this.byValue.get(entry.value);
    if (queue !== undefined && firstActive(queue) === undefined) {
      this.byValue.delete(entry.value);
    }
    firstActive(this.all);
    const dead = this.all.items.length - this.all.head - this.live;
    if (dead >= 32 && dead >= this.live) {
      this.all.items = this.all.items.filter((item) => item.active);
      this.all.head = 0;
    }
  }
}

/**
 * Shared container plumbing for the point indexes: dimension and metric resolution, defensive
 * point copies, insertion-order iteration, deterministic result ordering, serialization, argument
 * validation, and the common `PointIndex` surface.
 *
 * Subclasses supply the per-structure insertion/deletion hooks plus the actual range, nearest, and
 * structural-validation walks.
 */
export abstract class PointIndexBase<T>
  extends ContainerBase<T>
  implements PointIndex<T>
{
  readonly dimensions: number;
  readonly metric: Metric;
  readonly leafSize: number;
  protected readonly euclidean: boolean;
  protected entries: SpatialEntry<T>[] = [];
  /** Live entries keyed by exact coordinates, so deletion does not scan every entry. */
  private _byPoint = new Map<string, PointBucket<T>>();
  protected _nextSeq = 0;

  protected constructor(options: PointIndexOptions | undefined) {
    super();
    const resolved: ResolvedPointOptions = resolvePointOptions(
      options,
      this.constructor.name,
    );
    this.dimensions = resolved.dimensions;
    this.metric = resolved.metric;
    this.leafSize = resolved.leafSize;
    this.euclidean = resolved.euclidean;
  }

  /** Serialized `type` tag used by `serialize` and the static `deserialize` factories. */
  protected abstract get serializationType(): string;

  /** Called after a new active entry has been appended and `size` has been incremented. */
  protected abstract onInsert(entry: SpatialEntry<T>): void;

  /** Called after an entry has been marked inactive and `size` has been decremented. */
  protected abstract onDelete(entry: SpatialEntry<T>): void;

  /** Called when every entry is discarded; resets structure-specific state. */
  protected abstract onClear(): void;

  /** Exact closed-box query over active entries in insertion order. */
  protected abstract searchBounds(bounds: Bounds): T[];

  /** Up to `k` nearest candidates, already sorted by distance then insertion order. */
  protected abstract nearestCandidates(
    point: Point,
    k: number,
  ): DistanceCandidate<T>[];

  /** Every active entry within `radius`, sorted by distance then insertion order. */
  protected abstract rangeCandidates(
    point: Point,
    radius: number,
  ): DistanceCandidate<T>[];

  /** Structure-specific invariant check. Must not mutate the structure. */
  protected abstract validateStructure(): true | string;

  /** O(n): replaces the contents with the supplied point/value pairs. */
  abstract build(points: Iterable<readonly [Point, T]>): void;

  /** O(d): stores a defensive copy of `point` and a non-undefined value. */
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
    this.indexPoint(entry);
    this._size++;
    this.onInsert(entry);
    this.touch();
  }

  /**
   * O(d) amortized, plus the structure's own deletion hook: removes the oldest active entry at
   * `point` and, when supplied, with a strictly equal `value`. An exact-coordinate map with
   * per-value queues locates the entry without scanning the index or the coordinate's duplicates.
   */
  delete(point: Point, value?: T): boolean {
    const target = validatePoint(point, this.dimensions);
    const key = pointKey(target);
    const bucket = this._byPoint.get(key);
    if (bucket === undefined) {
      return false;
    }
    const entry = bucket.find(value);
    if (entry === undefined) {
      return false;
    }
    entry.active = false;
    bucket.remove(entry);
    if (bucket.live === 0) {
      this._byPoint.delete(key);
    }
    this._size--;
    this.onDelete(entry);
    this.compactEntries();
    this.touch();
    return true;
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

  /** O(n) for kd-trees, O(n) scan for the other indexes: exact closed-box query. */
  search(bounds: Bounds): T[] {
    return this.searchBounds(validateBounds(bounds, this.dimensions));
  }

  /** Up to `k` nearest values sorted by increasing distance, ties in insertion order. */
  nearest(point: Point, k = 1): NearestResult<T>[] {
    const query = validatePoint(point, this.dimensions);
    if (typeof k !== "number" || !Number.isInteger(k)) {
      throw new TypeError("k must be an integer");
    }
    if (k < 0) {
      throw new RangeError("k must be non-negative");
    }
    if (k === 0 || this._size === 0) {
      return [];
    }
    return this.nearestCandidates(query, k).map((candidate) => ({
      value: candidate.value,
      distance: candidate.distance,
    }));
  }

  /** Every active entry within `radius`, sorted by distance, ties in insertion order. */
  range(point: Point, radius: number): NearestResult<T>[] {
    const query = validatePoint(point, this.dimensions);
    const distance = validateRadius(radius);
    if (this._size === 0) {
      return [];
    }
    return this.rangeCandidates(query, distance).map((candidate) => ({
      value: candidate.value,
      distance: candidate.distance,
    }));
  }

  /** O(n·d): validates stored points, values, the size counter, and structure invariants. */
  override validate(): true | string {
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
    const order = this.validateEntryOrder();
    if (order !== true) {
      return order;
    }
    const index = this.validatePointIndex();
    if (index !== true) {
      return index;
    }
    return this.validateStructure();
  }

  /** O(n): entries are in strictly increasing insertion sequence, below the next sequence. */
  private validateEntryOrder(): true | string {
    let previous = -1;
    for (const entry of this.entries) {
      if (!Number.isInteger(entry.seq) || entry.seq <= previous) {
        return "entries are not in increasing insertion order";
      }
      previous = entry.seq;
    }
    if (previous >= this._nextSeq) {
      return "an entry sequence is not below the next insertion sequence";
    }
    return true;
  }

  /** O(n): the exact-coordinate index holds every live entry exactly once, under its own key. */
  private validatePointIndex(): true | string {
    const live = new Set<SpatialEntry<T>>();
    for (const entry of this.entries) {
      if (entry.active) {
        live.add(entry);
      }
    }
    const seen = new Set<SpatialEntry<T>>();
    for (const [key, bucket] of this._byPoint) {
      let count = 0;
      const items = bucket.all.items;
      for (let index = bucket.all.head; index < items.length; index++) {
        const entry = items[index] as SpatialEntry<T>;
        if (!entry.active) {
          continue;
        }
        if (!live.has(entry) || seen.has(entry)) {
          return "coordinate index holds an unknown or repeated entry";
        }
        if (pointKey(entry.point) !== key) {
          return "coordinate index files an entry under the wrong point";
        }
        seen.add(entry);
        count++;
      }
      if (count === 0 || count !== bucket.live) {
        return "coordinate index bucket count is stale";
      }
      let queued = 0;
      for (const [value, queue] of bucket.byValue) {
        for (let index = queue.head; index < queue.items.length; index++) {
          const entry = queue.items[index] as SpatialEntry<T>;
          if (!entry.active) {
            continue;
          }
          if (!Object.is(entry.value, value) && entry.value !== value) {
            return "coordinate index files an entry under the wrong value";
          }
          if (!seen.has(entry) || pointKey(entry.point) !== key) {
            return "coordinate index value queue holds a foreign entry";
          }
          queued++;
        }
      }
      if (queued !== count) {
        return "coordinate index value queues do not match the bucket";
      }
    }
    if (seen.size !== this._size) {
      return `coordinate index holds ${seen.size} entries but size is ${this._size}`;
    }
    return true;
  }

  /**
   * O(m): checks that the entries a structure stores are exactly the live entries: every active
   * stored entry is a live entry of this index, none is stored twice, and none is missing.
   * Tombstoned entries a structure still references are ignored.
   */
  protected checkStoredEntries(stored: Iterable<SpatialEntry<T>>, label: string): true | string {
    const live = new Set<SpatialEntry<T>>();
    for (const entry of this.entries) {
      if (entry.active) {
        live.add(entry);
      }
    }
    const seen = new Set<SpatialEntry<T>>();
    for (const entry of stored) {
      if (!entry.active) {
        continue;
      }
      if (!live.has(entry)) {
        return `${label} stores an entry that is not in the index`;
      }
      if (seen.has(entry)) {
        return `${label} stores an entry more than once`;
      }
      seen.add(entry);
    }
    if (seen.size !== this._size) {
      return `${label} stores ${seen.size} live entries but size is ${this._size}`;
    }
    return true;
  }

  /** O(n): serializes the active entries in insertion order. */
  serialize(): string {
    return serializeSpatialEntries(
      this.serializationType,
      this.dimensions,
      this.activeEntries(),
    );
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

  /** O(d): squared Euclidean distance, used for kd-tree pruning. */
  protected squaredDistance(a: Point, b: Point): number {
    return euclideanDistanceSquared(a, b);
  }

  /** O(n): the live entries in insertion order. */
  protected activeEntries(): SpatialEntry<T>[] {
    return this.entries.filter((entry) => entry.active);
  }

  /**
   * O(n) when it runs, O(1) amortized per delete: physically drops tombstoned entries once they
   * number at least 32 and at least the live count, so each O(n) pass is paid for by that many
   * deletions. The live entry objects are unchanged, so structure-specific references stay valid;
   * this only keeps the shared entry list (used by scans, serialization, and rebuilds) within
   * twice the live size.
   */
  protected compactEntries(): void {
    const inactive = this.entries.length - this._size;
    // Amortized O(1) per delete: compact only after tombstones outnumber live entries, so the
    // filtering cost is charged to at least as many deletions.
    if (inactive < COMPACTION_THRESHOLD || inactive < this._size) {
      return;
    }
    this.entries = this.entries.filter((entry) => entry.active);
  }

  /** O(d) amortized: files a live entry under its exact coordinates. */
  private indexPoint(entry: SpatialEntry<T>): void {
    const key = pointKey(entry.point);
    let bucket = this._byPoint.get(key);
    if (bucket === undefined) {
      bucket = new PointBucket<T>();
      this._byPoint.set(key, bucket);
    }
    bucket.add(entry);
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
      this.indexPoint(entry);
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

  /**
   * O(n log k + k log k): up to `k` nearest active entries from a linear scan through a bounded
   * max-heap; O(n) for a constant k.
   */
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

  /** O(n log n): every active entry within `radius` from a linear scan. */
  protected scanRange(point: Point, radius: number): DistanceCandidate<T>[] {
    const candidates: DistanceCandidate<T>[] = [];
    for (const entry of this.entries) {
      if (!entry.active) {
        continue;
      }
      const distance = this.distance(point, entry.point);
      if (withinRadius(distance, radius)) {
        candidates.push({ value: entry.value, distance, seq: entry.seq });
      }
    }
    return this.sortedCandidates(candidates);
  }

  /** O(k log k): deterministic result ordering shared by every query hook. */
  protected sortedCandidates(
    candidates: readonly DistanceCandidate<T>[],
  ): DistanceCandidate<T>[] {
    return sortCandidates(candidates);
  }
}
