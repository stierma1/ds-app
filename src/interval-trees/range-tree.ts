import {
  assertDefined,
  ContainerBase,
  parseSerialized,
  readArray,
  readValue,
  serializeRecord,
} from "../core/index.ts";
import type { RangeTree as RangeTreeContract, RangeTreePoint } from "./types.ts";
import { validateFinite } from "./validation.ts";

interface RangeEntry<T> {
  key: number;
  value: T;
  seq: number;
  active: boolean;
}

/** One deletion-index record: an entry's place in its key list and in its (key, value) list. */
interface RangeLink<T> {
  entry: RangeEntry<T>;
  prev: RangeLink<T> | null;
  next: RangeLink<T> | null;
  prevSame: RangeLink<T> | null;
  nextSame: RangeLink<T> | null;
}

/** Head and tail of one insertion-order list of links. */
interface RangeLinkList<T> {
  head: RangeLink<T> | null;
  tail: RangeLink<T> | null;
}

/** Every live entry sharing one key, plus per-value sublists keyed with `SameValueZero`. */
interface RangeKeyBucket<T> extends RangeLinkList<T> {
  byValue: Map<T, RangeLinkList<T>>;
}

/** O(1): the `Map` key equality used by the deletion index (`NaN` matches `NaN`, `-0` matches `0`). */
function sameValueZero(a: unknown, b: unknown): boolean {
  return a === b || (a !== a && b !== b);
}

/** O(1) per call: ascending key, then insertion order. */
function byKey<T>(a: RangeEntry<T>, b: RangeEntry<T>): number {
  return a.key - b.key || a.seq - b.seq;
}

/**
 * One-dimensional range tree. Keys are kept in a sorted array with their insertion sequence, so a
 * closed `range(lo, hi)` query is a binary search followed by a linear report. Insertions and
 * deletions update the sorted view immediately, so queries never rebuild it.
 *
 * A deletion index maps each key to its live entries in insertion order, with per-value sublists
 * compared by `SameValueZero`, so `delete` finds the earliest match in O(1) expected time without
 * scanning the entries that share its key, then locates it in the sorted view by a binary search
 * on `(key, seq)`.
 */
export class RangeTree<T>
  extends ContainerBase<T>
  implements RangeTreeContract<T>
{
  private entries: RangeEntry<T>[] = [];
  private sorted: RangeEntry<T>[] = [];
  private nextSeq = 0;
  private byKey = new Map<number, RangeKeyBucket<T>>();
  private links = new Map<RangeEntry<T>, RangeLink<T>>();

  /** O(n log n): optionally builds from `[key, value]` pairs. */
  constructor(points?: Iterable<RangeTreePoint<T>>) {
    super();
    if (points !== undefined) {
      this.build(points);
    }
  }

  /** O(n log n): replaces the contents from `[key, value]` pairs, sorts the view, and indexes it. */
  build(points: Iterable<RangeTreePoint<T>>): void {
    const entries: RangeEntry<T>[] = [];
    let seq = 0;
    for (const point of points) {
      if (!Array.isArray(point) || point.length !== 2) {
        throw new TypeError("build entries must be [key, value] pairs");
      }
      const key = validateFinite(point[0], "key");
      assertDefined(point[1], "value");
      entries.push({ key, value: point[1], seq: seq++, active: true });
    }
    this.entries = entries;
    this._size = entries.length;
    this.nextSeq = seq;
    this.sorted = entries.slice().sort(byKey);
    this.byKey = new Map();
    this.links = new Map();
    for (const entry of entries) {
      this.link(entry);
    }
    this.touch();
  }

  /** O(n): inserts into the sorted view in place (the splice dominates); queries never rebuild. */
  insert(key: number, value: T): void {
    const resolved = validateFinite(key, "key");
    assertDefined(value, "value");
    const entry: RangeEntry<T> = {
      key: resolved,
      value,
      seq: this.nextSeq++,
      active: true,
    };
    this.entries.push(entry);
    this.sorted.splice(this.lowerBoundEntry(entry), 0, entry);
    this.link(entry);
    this._size++;
    this.touch();
  }

  /**
   * O(log n) plus the O(n) splice: removes the earliest-inserted active entry with `key` and, when
   * supplied, `value` (compared with `SameValueZero`, so `NaN` matches `NaN`). The deletion index
   * yields that entry in O(1) expected time, without scanning the entries that share `key`, and a
   * binary search on `(key, seq)` finds it in the sorted view. Tombstones in the insertion-order
   * list are compacted once they outnumber the live entries, so storage stays proportional to
   * `size`.
   */
  delete(key: number, value?: T): boolean {
    const resolved = validateFinite(key, "key");
    const bucket = this.byKey.get(resolved);
    if (bucket === undefined) {
      return false;
    }
    const link =
      value === undefined
        ? bucket.head
        : (bucket.byValue.get(value)?.head ?? null);
    if (link === null) {
      return false;
    }
    const entry = link.entry;
    const index = this.lowerBoundEntry(entry);
    if (this.sorted[index] !== entry) {
      throw new Error("RangeTree deletion index is out of sync with the sorted view");
    }
    this.unlink(resolved, bucket, link);
    entry.active = false;
    this._size--;
    this.sorted.splice(index, 1);
    this.compactEntries();
    this.touch();
    return true;
  }

  /** Amortized O(1): drops tombstones once they outnumber the live entries. */
  private compactEntries(): void {
    const inactive = this.entries.length - this._size;
    if (inactive < 32 || inactive < this._size) {
      return;
    }
    this.entries = this.entries.filter((entry) => entry.active);
  }

  /** O(1): discards every key. */
  override clear(): void {
    this.entries = [];
    this.sorted = [];
    this.byKey = new Map();
    this.links = new Map();
    this._size = 0;
    this.nextSeq = 0;
    this.touch();
  }

  /** O(log n + k): active values inside the closed range `[lo, hi]`. */
  range(lo: number, hi: number): T[] {
    const min = validateFinite(lo, "lo");
    const max = validateFinite(hi, "hi");
    if (min > max) {
      throw new RangeError("lo must not exceed hi");
    }
    const start = this.lowerBound(min);
    const values: T[] = [];
    for (let index = start; index < this.sorted.length; index++) {
      const entry = this.sorted[index] as RangeEntry<T>;
      if (entry.key > max) {
        break;
      }
      values.push(entry.value);
    }
    return values;
  }

  /** O(n): active values in ascending key order, ties in insertion order. */
  override toArray(): T[] {
    return this.sorted.map((entry) => entry.value);
  }

  /** O(n) to snapshot, O(1) per step; mutating the tree invalidates the iterator. */
  override [Symbol.iterator](): IterableIterator<T> {
    return this.snapshotIterator(this.toArray());
  }

  /** O(n log n): validates keys, values, the size counter, the sorted order, and the deletion index. */
  override validate(): true | string {
    let active = 0;
    for (const entry of this.entries) {
      if (entry.value === undefined) {
        return "an entry has an undefined value";
      }
      try {
        validateFinite(entry.key, "stored key");
      } catch (error) {
        return error instanceof Error ? error.message : "invalid stored key";
      }
      if (entry.active) {
        active++;
      }
    }
    if (active !== this._size) {
      return `size is ${this._size} but ${active} entries are active`;
    }
    const expected = this.entries.filter((entry) => entry.active).sort(byKey);
    if (expected.length !== this.sorted.length) {
      return "sorted view does not match the active entries";
    }
    for (let index = 0; index < expected.length; index++) {
      // Compare the entry records themselves: a value-based check would reject a stored NaN.
      if (expected[index] !== this.sorted[index]) {
        return "sorted view is stale or misordered";
      }
    }
    return this.validateDeletionIndex();
  }

  /** O(n): serializes active entries in insertion order. */
  serialize(): string {
    const entries: Array<[number, T]> = [];
    for (const entry of this.entries) {
      if (entry.active) {
        entries.push([entry.key, entry.value]);
      }
    }
    return serializeRecord("RangeTree", { entries });
  }

  /** O(n log n): validates a serialized range tree and rebuilds it. */
  static deserialize<T>(json: unknown): RangeTree<T> {
    const record = parseSerialized(json, "RangeTree");
    const raw = readArray(record, "entries");
    const points: RangeTreePoint<T>[] = [];
    for (let index = 0; index < raw.length; index++) {
      const pair = raw[index];
      if (!Array.isArray(pair) || pair.length !== 2) {
        throw new TypeError(`entries[${index}] must be a [key, value] pair`);
      }
      points.push([
        validateFinite(pair[0] as number, `entries[${index}][0]`),
        readValue<T>(pair[1], `entries[${index}][1]`),
      ]);
    }
    const tree = new RangeTree<T>();
    tree.build(points);
    return tree;
  }

  /** O(1) expected: appends `entry` to its key list and to its (key, value) list. */
  private link(entry: RangeEntry<T>): void {
    let bucket = this.byKey.get(entry.key);
    if (bucket === undefined) {
      bucket = { head: null, tail: null, byValue: new Map() };
      this.byKey.set(entry.key, bucket);
    }
    const link: RangeLink<T> = {
      entry,
      prev: bucket.tail,
      next: null,
      prevSame: null,
      nextSame: null,
    };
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
    this.links.set(entry, link);
  }

  /** O(1) expected: removes `link` from both of its lists and drops emptied lists. */
  private unlink(
    key: number,
    bucket: RangeKeyBucket<T>,
    link: RangeLink<T>,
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
    const same = bucket.byValue.get(link.entry.value) as RangeLinkList<T>;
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
      this.byKey.delete(key);
    }
    this.links.delete(link.entry);
  }

  /**
   * O(n): the deletion index links exactly the active entries, each under its own key and value,
   * in insertion order, so `delete` removes the earliest match.
   */
  private validateDeletionIndex(): true | string {
    if (this.links.size !== this._size) {
      return `the deletion index holds ${this.links.size} entries but size is ${this._size}`;
    }
    let linked = 0;
    for (const [key, bucket] of this.byKey) {
      let previous: RangeLink<T> | null = null;
      let bucketCount = 0;
      for (let link = bucket.head; link !== null; link = link.next) {
        const entry = link.entry;
        if (
          !entry.active ||
          entry.key !== key ||
          this.links.get(entry) !== link ||
          link.prev !== previous ||
          (previous !== null && previous.entry.seq >= entry.seq)
        ) {
          return "the deletion index holds a stale or misordered entry";
        }
        previous = link;
        bucketCount++;
      }
      if (previous === null) {
        return "the deletion index holds an empty bucket";
      }
      if (bucket.tail !== previous) {
        return "the deletion index has a stale list tail";
      }
      let sameCount = 0;
      for (const [value, same] of bucket.byValue) {
        let prior: RangeLink<T> | null = null;
        for (let link = same.head; link !== null; link = link.nextSame) {
          if (link.entry.key !== key || !sameValueZero(link.entry.value, value)) {
            return "the deletion index files an entry under the wrong value";
          }
          if (
            link.prevSame !== prior ||
            (prior !== null && prior.entry.seq >= link.entry.seq)
          ) {
            return "the deletion index has a misordered value list";
          }
          prior = link;
          sameCount++;
        }
        if (prior === null || same.tail !== prior) {
          return "the deletion index has a stale value list";
        }
      }
      if (sameCount !== bucketCount) {
        return "the deletion index value lists do not match the key list";
      }
      linked += bucketCount;
    }
    return linked === this._size
      ? true
      : `the deletion index links ${linked} entries but size is ${this._size}`;
  }

  private lowerBoundEntry(target: RangeEntry<T>): number {
    let lo = 0;
    let hi = this.sorted.length;
    while (lo < hi) {
      const mid = (lo + hi) >> 1;
      if (byKey(this.sorted[mid] as RangeEntry<T>, target) < 0) {
        lo = mid + 1;
      } else {
        hi = mid;
      }
    }
    return lo;
  }

  private lowerBound(key: number): number {
    let lo = 0;
    let hi = this.sorted.length;
    while (lo < hi) {
      const mid = (lo + hi) >> 1;
      if ((this.sorted[mid] as RangeEntry<T>).key < key) {
        lo = mid + 1;
      } else {
        hi = mid;
      }
    }
    return lo;
  }
}
