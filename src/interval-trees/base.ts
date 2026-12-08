import {
  assertDefined,
  ContainerBase,
} from "../core/index.ts";
import type { Interval, IntervalEntry, IntervalIndex } from "./types.ts";
import {
  intervalsOverlap,
  serializeIntervalEntries,
  validateFinite,
  validateInterval,
} from "./validation.ts";

/**
 * Shared container plumbing for the interval indexes: insertion-order iteration, defensive interval
 * copies, deletion by endpoints and optional value, deterministic query ordering, serialization, and
 * the common `IntervalIndex` surface.
 *
 * Subclasses supply the mutation hooks, the structure-specific validation, and may override the
 * query methods with an index-specific walk.
 */
export abstract class IntervalIndexBase<T>
  extends ContainerBase<[Interval, T]>
  implements IntervalIndex<T>
{
  protected entries: IntervalEntry<T>[] = [];
  /**
   * Live entries keyed by their endpoints. Each endpoint bucket links its entries in insertion order
   * and, per value, in a second insertion-order list, so `delete` finds and unlinks the earliest
   * match in O(1) expected time however many duplicates share the endpoints.
   */
  private _byInterval = new Map<string, DeletionBucket<T>>();
  private _links = new Map<IntervalEntry<T>, DeletionLink<T>>();
  protected _nextSeq = 0;

  /** Serialized `type` tag used by `serialize` and the static `deserialize` factories. */
  protected abstract get serializationType(): string;

  /** Validates structure-specific insertion constraints before the entry is stored. */
  protected validateInsertion(_interval: Interval): void {}

  /** Called after a new active entry has been appended and `size` has been incremented. */
  protected abstract onInsert(entry: IntervalEntry<T>): void;

  /** Called after an entry has been marked inactive and `size` has been decremented. */
  protected abstract onDelete(entry: IntervalEntry<T>): void;

  /** Called when every entry is discarded; resets structure-specific state. */
  protected abstract onClear(): void;

  /** Structure-specific invariant check. Must not mutate the structure. */
  protected abstract validateStructure(): true | string;

  /** O(1): validates and stores a closed interval/value pair. */
  insert(interval: Interval, value: T): void {
    const copy = validateInterval(interval);
    this.validateInsertion(copy);
    assertDefined(value, "value");
    const entry: IntervalEntry<T> = {
      interval: copy,
      value,
      seq: this._nextSeq++,
      active: true,
    };
    this.entries.push(entry);
    this.link(intervalKey(copy), entry);
    this._size++;
    this.onInsert(entry);
    this.touch();
  }

  /**
   * O(1) expected plus the subclass hook: removes the earliest active entry matching the endpoints
   * and, when supplied, the value (compared with `SameValueZero`, so `NaN` matches `NaN`). Duplicate
   * intervals are found through per-endpoint and per-value insertion-order lists, never by a scan.
   */
  delete(interval: Interval, value?: T): boolean {
    const target = validateInterval(interval);
    const key = intervalKey(target);
    const bucket = this._byInterval.get(key);
    if (bucket === undefined) {
      return false;
    }
    let link: DeletionLink<T> | null;
    if (value === undefined) {
      link = bucket.head;
    } else {
      link = bucket.byValue.get(value)?.head ?? null;
    }
    if (link === null) {
      return false;
    }
    const entry = link.entry;
    this.unlink(key, bucket, link);
    entry.active = false;
    this._size--;
    this.onDelete(entry);
    this.compactEntries();
    this.touch();
    return true;
  }

  /** O(1): discards all entries and resets structure-specific state. */
  override clear(): void {
    this.entries = [];
    this._byInterval = new Map();
    this._links = new Map();
    this._size = 0;
    this._nextSeq = 0;
    this.onClear();
    this.touch();
  }

  /**
   * O(n): drops tombstoned entries once they outnumber the live entries, keeping the stored list
   * proportional to `size` at amortized O(1) cost per deletion.
   */
  protected compactEntries(): void {
    const inactive = this.entries.length - this._size;
    if (inactive < 32 || inactive < this._size) {
      return;
    }
    this.entries = this.entries.filter((entry) => entry.active);
  }

  /** O(n): active interval/value pairs in insertion order, with fresh interval copies. */
  override toArray(): Array<[Interval, T]> {
    const pairs: Array<[Interval, T]> = [];
    for (const entry of this.entries) {
      if (entry.active) {
        pairs.push([{ lo: entry.interval.lo, hi: entry.interval.hi }, entry.value]);
      }
    }
    return pairs;
  }

  /** O(n) to snapshot, O(1) per step; mutating the index invalidates the iterator. */
  override [Symbol.iterator](): IterableIterator<[Interval, T]> {
    return this.snapshotIterator(this.toArray());
  }

  /** O(n + k): every active interval containing `point`, in insertion order. */
  stab(point: number): T[] {
    const query = validateFinite(point, "point");
    return this.collect(
      (entry) =>
        entry.interval.lo <= query && query <= entry.interval.hi,
    );
  }

  /** O(n + k): every active interval intersecting `interval`, in insertion order. */
  overlap(interval: Interval): T[] {
    const query = validateInterval(interval);
    return this.collect((entry) => intervalsOverlap(entry.interval, query));
  }

  /** O(n + k): every active interval strictly containing `point`, in insertion order. */
  enclosing(point: number): T[] {
    const query = validateFinite(point, "point");
    return this.collect(
      (entry) => entry.interval.lo < query && query < entry.interval.hi,
    );
  }

  /** O(n): validates stored endpoints, values, the size counter, and structure invariants. */
  override validate(): true | string {
    let active = 0;
    for (const entry of this.entries) {
      if (entry.value === undefined) {
        return "an entry has an undefined value";
      }
      try {
        validateInterval(entry.interval, "stored interval");
      } catch (error) {
        return error instanceof Error ? error.message : "invalid stored interval";
      }
      if (entry.active) {
        active++;
      }
    }
    if (active !== this._size) {
      return `size is ${this._size} but ${active} entries are active`;
    }
    const indexed = this.validateDeletionIndex();
    if (indexed !== true) {
      return indexed;
    }
    return this.validateStructure();
  }

  /** O(n): serializes active entries in insertion order. */
  serialize(): string {
    return serializeIntervalEntries(
      this.serializationType,
      this.activeEntries(),
      this.serializationPayload(),
    );
  }

  /** Structure-specific fields added to the serialized payload. */
  protected serializationPayload(): Record<string, unknown> {
    return {};
  }

  /** O(n): the live entries in insertion order. */
  protected activeEntries(): IntervalEntry<T>[] {
    return this.entries.filter((entry) => entry.active);
  }

  /** O(n + k): insertion-order filter over the active entries. */
  protected collect(predicate: (entry: IntervalEntry<T>) => boolean): T[] {
    const values: T[] = [];
    for (const entry of this.entries) {
      if (entry.active && predicate(entry)) {
        values.push(entry.value);
      }
    }
    return values;
  }

  /** O(1) expected: appends `entry` to its endpoint list and its per-value list. */
  private link(key: string, entry: IntervalEntry<T>): void {
    let bucket = this._byInterval.get(key);
    if (bucket === undefined) {
      bucket = { head: null, tail: null, byValue: new Map() };
      this._byInterval.set(key, bucket);
    }
    const link: DeletionLink<T> = {
      entry,
      prev: null,
      next: null,
      prevSame: null,
      nextSame: null,
    };
    link.prev = bucket.tail;
    if (bucket.tail === null) {
      bucket.head = link;
    } else {
      bucket.tail.next = link;
    }
    bucket.tail = link;
    let same = bucket.byValue.get(entry.value);
    if (same === undefined) {
      same = { head: null, tail: null };
      bucket.byValue.set(entry.value, same);
    }
    link.prevSame = same.tail;
    if (same.tail === null) {
      same.head = link;
    } else {
      same.tail.nextSame = link;
    }
    same.tail = link;
    this._links.set(entry, link);
  }

  /** O(1) expected: removes `link` from both of its lists and drops emptied buckets. */
  private unlink(
    key: string,
    bucket: DeletionBucket<T>,
    link: DeletionLink<T>,
  ): void {
    if (link.prev === null) {
      bucket.head = link.next;
    } else {
      link.prev.next = link.next;
    }
    if (link.next === null) {
      bucket.tail = link.prev;
    } else {
      link.next.prev = link.prev;
    }
    const same = bucket.byValue.get(link.entry.value) as DeletionList<T>;
    if (link.prevSame === null) {
      same.head = link.nextSame;
    } else {
      link.prevSame.nextSame = link.nextSame;
    }
    if (link.nextSame === null) {
      same.tail = link.prevSame;
    } else {
      link.nextSame.prevSame = link.prevSame;
    }
    if (same.head === null) {
      bucket.byValue.delete(link.entry.value);
    }
    if (bucket.head === null) {
      this._byInterval.delete(key);
    }
    this._links.delete(link.entry);
  }

  /** O(n): the deletion index links exactly the active entries, in insertion order. */
  private validateDeletionIndex(): true | string {
    if (this._links.size !== this._size) {
      return `the deletion index holds ${this._links.size} entries but size is ${this._size}`;
    }
    let linked = 0;
    for (const [key, bucket] of this._byInterval) {
      let previous: DeletionLink<T> | null = null;
      for (let link = bucket.head; link !== null; link = link.next) {
        const entry = link.entry;
        if (
          !entry.active ||
          intervalKey(entry.interval) !== key ||
          this._links.get(entry) !== link ||
          link.prev !== previous ||
          (previous !== null && previous.entry.seq >= entry.seq)
        ) {
          return "the deletion index holds a stale or misordered entry";
        }
        previous = link;
        linked++;
      }
      if (bucket.tail !== previous) {
        return "the deletion index has a stale list tail";
      }
      let sameCount = 0;
      for (const [value, same] of bucket.byValue) {
        let prior: DeletionLink<T> | null = null;
        for (let link = same.head; link !== null; link = link.nextSame) {
          if (!sameValueZero(link.entry.value, value)) {
            return "the deletion index files an entry under the wrong value";
          }
          if (link.prevSame !== prior || (prior !== null && prior.entry.seq >= link.entry.seq)) {
            return "the deletion index has a misordered value list";
          }
          prior = link;
          sameCount++;
        }
        if (same.tail !== prior || prior === null) {
          return "the deletion index has a stale value list";
        }
      }
      if (previous === null) {
        return "the deletion index holds an empty bucket";
      }
      let bucketCount = 0;
      for (let link = bucket.head; link !== null; link = link.next) {
        bucketCount++;
      }
      if (sameCount !== bucketCount) {
        return "the deletion index value lists do not match the endpoint list";
      }
    }
    return linked === this._size
      ? true
      : `the deletion index links ${linked} entries but size is ${this._size}`;
  }
}

/** One linked deletion-index record. */
interface DeletionLink<T> {
  entry: IntervalEntry<T>;
  prev: DeletionLink<T> | null;
  next: DeletionLink<T> | null;
  prevSame: DeletionLink<T> | null;
  nextSame: DeletionLink<T> | null;
}

/** Head and tail of one insertion-order list of links. */
interface DeletionList<T> {
  head: DeletionLink<T> | null;
  tail: DeletionLink<T> | null;
}

/** All live entries sharing one pair of endpoints. */
interface DeletionBucket<T> extends DeletionList<T> {
  byValue: Map<T, DeletionList<T>>;
}

/** O(1): the `Map` key equality used by the per-value deletion lists. */
function sameValueZero(a: unknown, b: unknown): boolean {
  return a === b || (a !== a && b !== b);
}

/** O(1): exact endpoint key for the deletion index. */
function intervalKey(interval: Interval): string {
  return `${interval.lo}:${interval.hi}`;
}
