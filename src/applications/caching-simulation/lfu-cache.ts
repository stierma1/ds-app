import {
  parseSerialized,
  readArray,
  readObject,
  readValue,
  serializeRecord,
} from "../../core/index.ts";
import { HashMap } from "../../hash-tables/index.ts";
import {
  assertCacheKey,
  assertCacheValue,
  CacheBase,
  readCounter,
  resolveLfuOptions,
} from "./cache-base.ts";
import type { CacheDeserializeOptions, CacheOptions, LfuCacheOptions } from "./types.ts";

class LfuNode<K, V> {
  key: K;
  value: V;
  frequency: number;
  lastAccess: number;
  bucket!: LfuBucket<K, V>;
  prev: LfuNode<K, V> | null = null;
  next: LfuNode<K, V> | null = null;

  constructor(key: K, value: V, frequency: number, lastAccess: number) {
    this.key = key;
    this.value = value;
    this.frequency = frequency;
    this.lastAccess = lastAccess;
  }
}

class LfuBucket<K, V> {
  readonly frequency: number;
  head: LfuNode<K, V> | null = null;
  tail: LfuNode<K, V> | null = null;
  count = 0;
  prev: LfuBucket<K, V> | null = null;
  next: LfuBucket<K, V> | null = null;

  constructor(frequency: number) {
    this.frequency = frequency;
  }

  pushFront(node: LfuNode<K, V>): void {
    node.bucket = this;
    node.prev = null;
    node.next = this.head;
    if (this.head !== null) {
      this.head.prev = node;
    } else {
      this.tail = node;
    }
    this.head = node;
    this.count++;
  }

  remove(node: LfuNode<K, V>): void {
    if (node.prev !== null) {
      node.prev.next = node.next;
    } else {
      this.head = node.next;
    }
    if (node.next !== null) {
      node.next.prev = node.prev;
    } else {
      this.tail = node.prev;
    }
    node.prev = null;
    node.next = null;
    this.count--;
  }
}

/**
 * Least-frequently-used cache with LRU tie-breaking. Nodes live in per-frequency doubly linked
 * lists held in a frequency-ordered linked list; the first bucket is the minimum frequency and its
 * tail is the eviction victim. `get` and `set` move a node to the next frequency bucket in expected
 * O(1). `age()` halves every frequency and rebuilds the buckets (O(n log n)); an optional automatic
 * `agingInterval` run of accesses triggers it periodically.
 */
export class LFUCache<K = string, V = unknown> extends CacheBase<K, V> {
  private readonly _map: HashMap<K, LfuNode<K, V>>;
  private _head: LfuBucket<K, V> | null = null;
  private readonly _agingInterval: number;
  private _sinceAging = 0;
  private _ageCount = 0;
  private _accessClock = 0;

  constructor(options: LfuCacheOptions<K> | CacheOptions<K> | number | undefined) {
    const resolved = resolveLfuOptions(options);
    super("lfu", resolved);
    this._map = new HashMap<K, LfuNode<K, V>>({
      hash: resolved.hash,
      equals: resolved.equals,
    });
    this._agingInterval = resolved.agingInterval;
  }

  /** O(1): automatic aging interval in accesses; 0 disables automatic aging. */
  get agingInterval(): number {
    return this._agingInterval;
  }

  /** O(1): number of aging steps since construction or the last clear. */
  get ageCount(): number {
    return this._ageCount;
  }

  private bucketOne(): LfuBucket<K, V> {
    if (this._head !== null && this._head.frequency === 1) {
      return this._head;
    }
    const bucket = new LfuBucket<K, V>(1);
    bucket.next = this._head;
    if (this._head !== null) {
      this._head.prev = bucket;
    }
    this._head = bucket;
    return bucket;
  }

  private insertBucketAfter(
    previous: LfuBucket<K, V>,
    frequency: number,
  ): LfuBucket<K, V> {
    const bucket = new LfuBucket<K, V>(frequency);
    bucket.prev = previous;
    bucket.next = previous.next;
    if (previous.next !== null) {
      previous.next.prev = bucket;
    }
    previous.next = bucket;
    return bucket;
  }

  private unlinkBucket(bucket: LfuBucket<K, V>): void {
    if (bucket.prev !== null) {
      bucket.prev.next = bucket.next;
    } else {
      this._head = bucket.next;
    }
    if (bucket.next !== null) {
      bucket.next.prev = bucket.prev;
    }
    bucket.prev = null;
    bucket.next = null;
  }

  private insertNode(node: LfuNode<K, V>): void {
    const bucket = this.bucketOne();
    node.frequency = 1;
    bucket.pushFront(node);
    this._map.set(node.key, node);
    this._size++;
  }

  private removeNode(node: LfuNode<K, V>): void {
    const bucket = node.bucket;
    bucket.remove(node);
    if (bucket.count === 0) {
      this.unlinkBucket(bucket);
    }
    this._map.delete(node.key);
    this._size--;
  }

  private promote(node: LfuNode<K, V>): void {
    const oldBucket = node.bucket;
    const targetFrequency = oldBucket.frequency + 1;
    let target: LfuBucket<K, V>;
    if (oldBucket.next !== null && oldBucket.next.frequency === targetFrequency) {
      target = oldBucket.next;
    } else {
      target = this.insertBucketAfter(oldBucket, targetFrequency);
    }
    oldBucket.remove(node);
    if (oldBucket.count === 0) {
      this.unlinkBucket(oldBucket);
    }
    node.frequency = targetFrequency;
    target.pushFront(node);
  }

  private afterAccess(): void {
    this._sinceAging++;
    if (
      this._agingInterval > 0 &&
      this._sinceAging >= this._agingInterval
    ) {
      this.age();
    }
  }

  /**
   * O(n log n): halves every frequency (floored at 1), preserving recency order among nodes that
   * collapse into the same bucket, and rebuilds the frequency list. Resets the automatic-aging
   * counter.
   */
  age(): this {
    if (this._size === 0) {
      this._sinceAging = 0;
      this._ageCount++;
      this.touch();
      return this;
    }
    const nodes: LfuNode<K, V>[] = [];
    for (let bucket = this._head; bucket !== null; bucket = bucket.next) {
      for (let node: LfuNode<K, V> | null = bucket.head; node !== null; node = node.next) {
        nodes.push(node);
      }
    }
    nodes.sort((left, right) => left.lastAccess - right.lastAccess);
    const buckets = new Map<number, LfuBucket<K, V>>();
    for (const node of nodes) {
      const frequency = Math.max(1, Math.floor(node.frequency / 2));
      node.frequency = frequency;
      node.bucket = undefined as unknown as LfuBucket<K, V>;
      node.prev = null;
      node.next = null;
      let bucket = buckets.get(frequency);
      if (bucket === undefined) {
        bucket = new LfuBucket<K, V>(frequency);
        buckets.set(frequency, bucket);
      }
      bucket.pushFront(node);
    }
    const frequencies = [...buckets.keys()].sort((a, b) => a - b);
    this._head = null;
    let previous: LfuBucket<K, V> | null = null;
    for (const frequency of frequencies) {
      const bucket = buckets.get(frequency) as LfuBucket<K, V>;
      bucket.prev = previous;
      bucket.next = null;
      if (previous === null) {
        this._head = bucket;
      } else {
        previous.next = bucket;
      }
      previous = bucket;
    }
    this._sinceAging = 0;
    this._ageCount++;
    this.touch();
    return this;
  }

  /** Alias for {@link age}. */
  decay(): this {
    return this.age();
  }

  /** Alias for {@link age}. */
  aging(): this {
    return this.age();
  }

  /** O(1) expected: a hit increments the node's frequency and moves it to the next bucket. */
  get(key: K): V | undefined {
    assertCacheKey(key);
    const node = this._map.get(key);
    if (node === undefined) {
      this.recordMiss();
      this.afterAccess();
      this.touch();
      return undefined;
    }
    this.recordHit();
    node.lastAccess = ++this._accessClock;
    this.promote(node);
    this.afterAccess();
    this.touch();
    return node.value;
  }

  /** O(1) expected: updates and promotes an existing key, or inserts at minimum frequency. */
  set(key: K, value: V): V {
    assertCacheKey(key);
    assertCacheValue(value);
    const existing = this._map.get(key);
    if (existing !== undefined) {
      existing.value = value;
      existing.lastAccess = ++this._accessClock;
      this.recordUpdate();
      this.promote(existing);
      this.afterAccess();
      this.touch();
      return value;
    }
    if (this._size >= this._capacity) {
      const bucket = this._head;
      const victim = bucket?.tail ?? null;
      if (victim !== null) {
        this.removeNode(victim);
        this.recordEviction();
      }
    }
    const node = new LfuNode<K, V>(key, value, 1, ++this._accessClock);
    this.insertNode(node);
    this.recordInsertion();
    this.afterAccess();
    this.touch();
    return value;
  }

  /** O(1) expected: value lookup without changing frequency or counters. */
  peek(key: K): V | undefined {
    assertCacheKey(key);
    return this._map.get(key)?.value;
  }

  /** O(1) expected: resident membership without changing frequency or counters. */
  has(key: K): boolean {
    assertCacheKey(key);
    return this._map.has(key);
  }

  /** O(1) expected: removes a resident key and cleans up its empty frequency bucket. */
  delete(key: K): boolean {
    assertCacheKey(key);
    const node = this._map.get(key);
    if (node === undefined) {
      return false;
    }
    this.removeNode(node);
    this.recordDeletion();
    this.touch();
    return true;
  }

  /** O(capacity) expected: drops every entry and resets counters and aging state. */
  override clear(): void {
    this._map.clear();
    this._head = null;
    this._size = 0;
    this._sinceAging = 0;
    this._ageCount = 0;
    this._accessClock = 0;
    this.resetCounters();
    this.touch();
  }

  private resetCounters(): void {
    this._hits = 0;
    this._misses = 0;
    this._evictions = 0;
    this._insertions = 0;
    this._updates = 0;
    this._deletions = 0;
    this._ghostHits = 0;
  }

  /** O(n): entries in eviction order: lowest frequency first, least recent first in each bucket. */
  override toArray(): Array<[K, V]> {
    const result: Array<[K, V]> = [];
    for (let bucket = this._head; bucket !== null; bucket = bucket.next) {
      for (let node = bucket.tail; node !== null; node = node.prev) {
        result.push([node.key, node.value]);
      }
    }
    return result;
  }

  /** O(n): validates bucket order, node membership, links, frequencies, size, and counters. */
  override validate(): true | string {
    if (this._map.size !== this._size) {
      return `map size ${this._map.size} does not match size ${this._size}`;
    }
    if (this._size > this._capacity) {
      return "size exceeds capacity";
    }
    if (!Number.isInteger(this._agingInterval) || this._agingInterval < 0) {
      return "agingInterval is invalid";
    }
    const counters = this.countersValid();
    if (counters !== true) {
      return counters;
    }
    const seenNodes = new Set<LfuNode<K, V>>();
    let previousBucket: LfuBucket<K, V> | null = null;
    let total = 0;
    let bucketCount = 0;
    for (let bucket = this._head; bucket !== null; bucket = bucket.next) {
      if (bucketCount > this._size + 1) {
        return "cycle detected in frequency list";
      }
      if (bucket.prev !== previousBucket) {
        return "broken prev link in frequency list";
      }
      if (!Number.isInteger(bucket.frequency) || bucket.frequency < 1) {
        return "frequency bucket has an invalid frequency";
      }
      if (
        previousBucket !== null &&
        bucket.frequency <= previousBucket.frequency
      ) {
        return "frequency buckets are not strictly increasing";
      }
      if (bucket.count <= 0 || bucket.head === null || bucket.tail === null) {
        return "empty frequency bucket is still linked";
      }
      let previousNode: LfuNode<K, V> | null = null;
      let nodeCount = 0;
      for (let node: LfuNode<K, V> | null = bucket.head; node !== null; node = node.next) {
        if (seenNodes.has(node)) {
          return "node appears more than once in frequency lists";
        }
        seenNodes.add(node);
        if (node.prev !== previousNode) {
          return "broken prev link in frequency bucket";
        }
        if (node.bucket !== bucket) {
          return "node points at the wrong frequency bucket";
        }
        if (node.frequency !== bucket.frequency) {
          return "node frequency does not match its bucket";
        }
        if (node.key === undefined || node.value === undefined) {
          return "frequency bucket holds an undefined key or value";
        }
        if (this._map.get(node.key) !== node) {
          return "frequency node is missing from the key map";
        }
        if (!Number.isInteger(node.lastAccess) || node.lastAccess < 0) {
          return "node has an invalid access timestamp";
        }
        previousNode = node;
        nodeCount++;
        if (nodeCount > this._size) {
          return "cycle detected in frequency bucket";
        }
      }
      if (nodeCount !== bucket.count) {
        return "frequency bucket count does not match its node count";
      }
      if (previousNode !== bucket.tail) {
        return "frequency bucket tail pointer is wrong";
      }
      total += nodeCount;
      previousBucket = bucket;
      bucketCount++;
    }
    if (total !== this._size) {
      return `frequency lists hold ${total} nodes but size is ${this._size}`;
    }
    return true;
  }

  /** O(n): serializes nodes in eviction order with their frequency, timestamp, and counters. */
  override serialize(): string {
    const entries: Array<Record<string, unknown>> = [];
    for (let bucket = this._head; bucket !== null; bucket = bucket.next) {
      for (let node = bucket.tail; node !== null; node = node.prev) {
        entries.push({
          key: node.key,
          value: node.value,
          frequency: node.frequency,
          lastAccess: node.lastAccess,
        });
      }
    }
    return serializeRecord("LFUCache", {
      capacity: this._capacity,
      agingInterval: this._agingInterval,
      sinceAging: this._sinceAging,
      ageCount: this._ageCount,
      accessClock: this._accessClock,
      entries,
      stats: this.statsPayload(),
    });
  }

  /** O(n): rebuilds frequency buckets, timestamps, and counters from a payload. */
  static deserialize<K = string, V = unknown>(
    json: unknown,
    options: CacheDeserializeOptions<K> = {},
  ): LFUCache<K, V> {
    const payload = parseSerialized(json, "LFUCache");
    const capacity = readValue<number>(payload.capacity, "capacity");
    const agingInterval = readValue<number>(
      payload.agingInterval,
      "agingInterval",
    );
    const cache = new LFUCache<K, V>({
      capacity,
      agingInterval,
      hash: options.hash,
      equals: options.equals,
    });
    const entries = readArray(payload, "entries");
    if (entries.length > capacity) {
      throw new TypeError("serialized entries exceed capacity");
    }
    let currentBucket: LfuBucket<K, V> | null = null;
    let lastFrequency = 0;
    let maxAccess = 0;
    for (let index = 0; index < entries.length; index++) {
      const raw = readObject(entries[index], `entries[${index}]`);
      const key = readValue<K>(raw.key, `entries[${index}].key`);
      const value = readValue<V>(raw.value, `entries[${index}].value`);
      const frequency = readValue<number>(
        raw.frequency,
        `entries[${index}].frequency`,
      );
      const lastAccess = readValue<number>(
        raw.lastAccess,
        `entries[${index}].lastAccess`,
      );
      if (!Number.isInteger(frequency) || frequency < 1) {
        throw new TypeError(`entries[${index}].frequency must be a positive integer`);
      }
      if (!Number.isInteger(lastAccess) || lastAccess < 0) {
        throw new TypeError(`entries[${index}].lastAccess must be a non-negative integer`);
      }
      if (cache._map.has(key)) {
        throw new TypeError("serialized cache contains a duplicate key");
      }
      if (frequency < lastFrequency) {
        throw new TypeError("serialized entries are not grouped by frequency");
      }
      if (currentBucket === null || frequency !== lastFrequency) {
        const bucket = new LfuBucket<K, V>(frequency);
        bucket.prev = currentBucket;
        if (currentBucket === null) {
          cache._head = bucket;
        } else {
          currentBucket.next = bucket;
        }
        currentBucket = bucket;
        lastFrequency = frequency;
      }
      const node = new LfuNode<K, V>(key, value, frequency, lastAccess);
      currentBucket.pushFront(node);
      cache._map.set(key, node);
      cache._size++;
      if (lastAccess > maxAccess) {
        maxAccess = lastAccess;
      }
    }
    cache._sinceAging = readCounter(payload, "sinceAging");
    cache._ageCount = readCounter(payload, "ageCount");
    cache._accessClock = readCounter(payload, "accessClock");
    cache._accessClock = Math.max(cache._accessClock, maxAccess);
    cache.restoreStatsPayload(payload.stats);
    const status = cache.validate();
    if (status !== true) {
      throw new TypeError(`Invalid LFUCache payload: ${status}`);
    }
    return cache;
  }
}
