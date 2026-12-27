import {
  assertDefined,
  ContainerBase,
  readObject,
} from "../../core/index.ts";
import type { CacheOptions, CachePolicy, CacheStats } from "./types.ts";

export interface ResolvedCacheOptions<K> {
  readonly capacity: number;
  readonly hash?: (key: K) => number;
  readonly equals?: (a: K, b: K) => boolean;
}

export interface ResolvedLfuOptions<K> extends ResolvedCacheOptions<K> {
  readonly agingInterval: number;
}

function assertOptionalFunction(
  value: unknown,
  name: string,
): void {
  if (value !== undefined && typeof value !== "function") {
    throw new TypeError(`${name} must be a function`);
  }
}

/** O(1): validates capacity, hash, and equals; accepts `{ capacity }` or a bare capacity number. */
export function resolveCacheOptions<K>(
  options: CacheOptions<K> | number | undefined,
): ResolvedCacheOptions<K> {
  if (options === undefined) {
    throw new TypeError("cache options with a capacity are required");
  }
  if (typeof options === "number") {
    if (!Number.isInteger(options)) {
      throw new TypeError("capacity must be an integer");
    }
    if (options < 1) {
      throw new RangeError("capacity must be at least 1");
    }
    return { capacity: options };
  }
  if (options === null || typeof options !== "object" || Array.isArray(options)) {
    throw new TypeError("cache options must be an object or a capacity number");
  }
  const capacity = (options as CacheOptions<K>).capacity;
  if (typeof capacity !== "number" || !Number.isInteger(capacity)) {
    throw new TypeError("capacity must be an integer");
  }
  if (capacity < 1) {
    throw new RangeError("capacity must be at least 1");
  }
  assertOptionalFunction((options as CacheOptions<K>).hash, "hash");
  assertOptionalFunction((options as CacheOptions<K>).equals, "equals");
  return {
    capacity,
    hash: (options as CacheOptions<K>).hash,
    equals: (options as CacheOptions<K>).equals,
  };
}

/** O(1): resolves LFU capacity/hash/equals plus a non-negative integer aging interval. */
export function resolveLfuOptions<K>(
  options: CacheOptions<K> | number | undefined,
): ResolvedLfuOptions<K> {
  const base = resolveCacheOptions(options);
  const raw = typeof options === "object" && options !== null
    ? (options as { agingInterval?: unknown }).agingInterval
    : undefined;
  if (raw === undefined) {
    return { ...base, agingInterval: 0 };
  }
  if (typeof raw !== "number" || !Number.isInteger(raw)) {
    throw new TypeError("agingInterval must be an integer");
  }
  if (raw < 0) {
    throw new RangeError("agingInterval must be non-negative");
  }
  return { ...base, agingInterval: raw };
}

/** O(1): keys and values are never undefined, which is the library's absent sentinel. */
export function assertCacheKey<K>(key: K): void {
  assertDefined(key, "key");
}

export function assertCacheValue<V>(value: V): void {
  assertDefined(value, "value");
}

/** O(1): validates a non-negative integer counter read from a serialized payload. */
export function readCounter(
  record: Record<string, unknown>,
  key: string,
): number {
  const value = record[key];
  if (typeof value !== "number" || !Number.isInteger(value) || value < 0) {
    throw new TypeError(`${key} must be a non-negative integer`);
  }
  return value;
}

/**
 * Shared cache surface: hit/miss and eviction counters, container snapshot helpers, and
 * serialization of the common statistics block. Concrete caches own their replacement structure
 * and implement the five lookup/update operations.
 */
export abstract class CacheBase<K, V> extends ContainerBase<[K, V]> {
  readonly policy: CachePolicy;
  protected readonly _capacity: number;
  protected readonly _hash?: (key: K) => number;
  protected readonly _equals?: (a: K, b: K) => boolean;
  protected _hits = 0;
  protected _misses = 0;
  protected _evictions = 0;
  protected _insertions = 0;
  protected _updates = 0;
  protected _deletions = 0;
  protected _ghostHits = 0;

  protected constructor(policy: CachePolicy, options: ResolvedCacheOptions<K>) {
    super();
    this.policy = policy;
    this._capacity = options.capacity;
    this._hash = options.hash;
    this._equals = options.equals;
  }

  /** O(1): maximum number of resident entries. */
  get capacity(): number {
    return this._capacity;
  }

  /** O(1) expected: resident value, updating the replacement policy; counts a hit or miss. */
  abstract get(key: K): V | undefined;

  /** O(1) expected: inserts or updates a key, returning the stored value. */
  abstract set(key: K, value: V): V;

  /** O(1) expected: resident value without changing the policy or counters. */
  abstract peek(key: K): V | undefined;

  /** O(1) expected: whether the key is resident, without changing the policy or counters. */
  abstract has(key: K): boolean;

  /** O(1) expected: removes a key from the resident (and any ghost) state. */
  abstract delete(key: K): boolean;

  /** O(1): zeroes counters while preserving the cache contents and replacement state. */
  resetStats(): void {
    this._hits = 0;
    this._misses = 0;
    this._evictions = 0;
    this._insertions = 0;
    this._updates = 0;
    this._deletions = 0;
    this._ghostHits = 0;
    this.touch();
  }

  /** O(1): snapshot of policy, capacity, size, and counters. */
  stats(): CacheStats {
    const requests = this._hits + this._misses;
    const hitRate = requests === 0 ? 0 : this._hits / requests;
    return {
      policy: this.policy,
      capacity: this._capacity,
      size: this._size,
      hits: this._hits,
      misses: this._misses,
      requests,
      hitRate,
      missRate: requests === 0 ? 0 : this._misses / requests,
      evictions: this._evictions,
      insertions: this._insertions,
      updates: this._updates,
      deletions: this._deletions,
      ghostHits: this._ghostHits,
    };
  }

  /** O(n): snapshot iterator over resident keys. */
  keys(): IterableIterator<K> {
    return this.snapshotIterator(this.toArray().map(([key]) => key));
  }

  /** O(n): snapshot iterator over resident values. */
  values(): IterableIterator<V> {
    return this.snapshotIterator(this.toArray().map(([, value]) => value));
  }

  /** O(n): snapshot iterator over resident entries. */
  entries(): IterableIterator<[K, V]> {
    return this.snapshotIterator(this.toArray());
  }

  /** O(n) up front: snapshot entry iterator. */
  [Symbol.iterator](): IterableIterator<[K, V]> {
    return this.entries();
  }

  protected recordHit(): void {
    this._hits++;
  }

  protected recordMiss(): void {
    this._misses++;
  }

  protected recordEviction(): void {
    this._evictions++;
  }

  protected recordInsertion(): void {
    this._insertions++;
  }

  protected recordUpdate(): void {
    this._updates++;
  }

  protected recordDeletion(): void {
    this._deletions++;
  }

  protected recordGhostHit(): void {
    this._ghostHits++;
  }

  protected statsPayload(): Record<string, number> {
    return {
      hits: this._hits,
      misses: this._misses,
      evictions: this._evictions,
      insertions: this._insertions,
      updates: this._updates,
      deletions: this._deletions,
      ghostHits: this._ghostHits,
    };
  }

  /** Restores counters from a serialized stats block; rejects malformed blocks. */
  protected restoreStatsPayload(raw: unknown): void {
    const record = readObject(raw, "stats");
    this._hits = readCounter(record, "hits");
    this._misses = readCounter(record, "misses");
    this._evictions = readCounter(record, "evictions");
    this._insertions = readCounter(record, "insertions");
    this._updates = readCounter(record, "updates");
    this._deletions = readCounter(record, "deletions");
    this._ghostHits = record.ghostHits === undefined
      ? 0
      : readCounter(record, "ghostHits");
  }

  protected countersValid(): true | string {
    const counters: Array<[string, number]> = [
      ["hits", this._hits],
      ["misses", this._misses],
      ["evictions", this._evictions],
      ["insertions", this._insertions],
      ["updates", this._updates],
      ["deletions", this._deletions],
      ["ghostHits", this._ghostHits],
    ];
    for (const [name, value] of counters) {
      if (!Number.isInteger(value) || value < 0) {
        return `${name} counter is invalid`;
      }
    }
    return true;
  }
}
