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
    this._size++;
    this.onInsert(entry);
    this.touch();
  }

  /** O(n): removes the first active entry matching the endpoints and, when supplied, the value. */
  delete(interval: Interval, value?: T): boolean {
    const target = validateInterval(interval);
    for (const entry of this.entries) {
      if (!entry.active) {
        continue;
      }
      if (
        entry.interval.lo !== target.lo ||
        entry.interval.hi !== target.hi
      ) {
        continue;
      }
      if (value !== undefined && entry.value !== value) {
        continue;
      }
      entry.active = false;
      this._size--;
      this.onDelete(entry);
      this.touch();
      return true;
    }
    return false;
  }

  /** O(1): discards all entries and resets structure-specific state. */
  override clear(): void {
    this.entries = [];
    this._size = 0;
    this._nextSeq = 0;
    this.onClear();
    this.touch();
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
}
