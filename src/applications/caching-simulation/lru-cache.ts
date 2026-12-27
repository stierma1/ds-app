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
  resolveCacheOptions,
} from "./cache-base.ts";
import type { CacheOptions } from "./types.ts";
import type { CacheDeserializeOptions } from "./types.ts";

class LruNode<K, V> {
  key: K;
  value: V;
  prev: LruNode<K, V> | null = null;
  next: LruNode<K, V> | null = null;

  constructor(key: K, value: V) {
    this.key = key;
    this.value = value;
  }
}

/**
 * Least-recently-used cache. A Part 8 `HashMap` maps each key to an intrusive Part 1-style doubly
 * linked list node; the head is the most recently used entry and the tail is the eviction victim.
 * `get` and `set` are expected O(1); a hit unlinks its node and pushes it to the head, and an
 * insert at capacity drops the tail.
 */
export class LRUCache<K = string, V = unknown> extends CacheBase<K, V> {
  private readonly _map: HashMap<K, LruNode<K, V>>;
  private _head: LruNode<K, V> | null = null;
  private _tail: LruNode<K, V> | null = null;

  constructor(options: CacheOptions<K> | number | undefined) {
    const resolved = resolveCacheOptions(options);
    super("lru", resolved);
    this._map = new HashMap<K, LruNode<K, V>>({
      hash: resolved.hash,
      equals: resolved.equals,
    });
  }

  private pushFront(node: LruNode<K, V>): void {
    node.prev = null;
    node.next = this._head;
    if (this._head !== null) {
      this._head.prev = node;
    } else {
      this._tail = node;
    }
    this._head = node;
  }

  private unlink(node: LruNode<K, V>): void {
    if (node.prev !== null) {
      node.prev.next = node.next;
    } else {
      this._head = node.next;
    }
    if (node.next !== null) {
      node.next.prev = node.prev;
    } else {
      this._tail = node.prev;
    }
    node.prev = null;
    node.next = null;
  }

  private moveToFront(node: LruNode<K, V>): void {
    if (this._head === node) {
      return;
    }
    this.unlink(node);
    this.pushFront(node);
  }

  /** O(1) expected: a hit moves the node to the head; a miss returns undefined. */
  get(key: K): V | undefined {
    assertCacheKey(key);
    const node = this._map.get(key);
    if (node === undefined) {
      this.recordMiss();
      return undefined;
    }
    this.recordHit();
    this.moveToFront(node);
    this.touch();
    return node.value;
  }

  /** O(1) expected: updates and promotes an existing key, or inserts and evicts the LRU tail. */
  set(key: K, value: V): V {
    assertCacheKey(key);
    assertCacheValue(value);
    const existing = this._map.get(key);
    if (existing !== undefined) {
      existing.value = value;
      this.recordUpdate();
      this.moveToFront(existing);
      this.touch();
      return value;
    }
    const node = new LruNode(key, value);
    this._map.set(key, node);
    this.pushFront(node);
    this._size++;
    this.recordInsertion();
    if (this._size > this._capacity) {
      const victim = this._tail;
      if (victim !== null) {
        this.unlink(victim);
        this._map.delete(victim.key);
        this._size--;
        this.recordEviction();
      }
    }
    this.touch();
    return value;
  }

  /** O(1) expected: value lookup without touching recency or counters. */
  peek(key: K): V | undefined {
    assertCacheKey(key);
    return this._map.get(key)?.value;
  }

  /** O(1) expected: resident membership without touching recency or counters. */
  has(key: K): boolean {
    assertCacheKey(key);
    return this._map.has(key);
  }

  /** O(1) expected: removes a resident key; false when absent. */
  delete(key: K): boolean {
    assertCacheKey(key);
    const node = this._map.get(key);
    if (node === undefined) {
      return false;
    }
    this.unlink(node);
    this._map.delete(key);
    this._size--;
    this.recordDeletion();
    this.touch();
    return true;
  }

  /** O(capacity) expected: drops every entry and resets counters; capacity is retained. */
  override clear(): void {
    this._map.clear();
    this._head = null;
    this._tail = null;
    this._size = 0;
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

  /** O(n): entries from most recently used to least recently used. */
  override toArray(): Array<[K, V]> {
    const result: Array<[K, V]> = [];
    for (let node = this._head; node !== null; node = node.next) {
      result.push([node.key, node.value]);
    }
    return result;
  }

  /** O(n): checks map/list agreement, links, size, capacity, and counters. */
  override validate(): true | string {
    if (this._map.size !== this._size) {
      return `map size ${this._map.size} does not match size ${this._size}`;
    }
    if (this._size > this._capacity) {
      return "size exceeds capacity";
    }
    const counters = this.countersValid();
    if (counters !== true) {
      return counters;
    }
    const seen = new Set<LruNode<K, V>>();
    let previous: LruNode<K, V> | null = null;
    let count = 0;
    let node = this._head;
    while (node !== null) {
      if (count > this._size) {
        return "cycle detected in recency list";
      }
      if (seen.has(node)) {
        return "node appears more than once in recency list";
      }
      seen.add(node);
      if (node.prev !== previous) {
        return "broken prev link in recency list";
      }
      if (node.key === undefined || node.value === undefined) {
        return "recency list holds an undefined key or value";
      }
      if (this._map.get(node.key) !== node) {
        return "recency node is missing from the key map";
      }
      previous = node;
      node = node.next;
      count++;
    }
    if (count !== this._size) {
      return `recency list holds ${count} nodes but size is ${this._size}`;
    }
    if (this._tail !== previous) {
      return "tail does not point at the last recency node";
    }
    if (this._tail !== null && this._tail.next !== null) {
      return "tail has a next node";
    }
    return true;
  }

  /** O(n): serializes entries in MRU-to-LRU order plus capacity and counters. */
  override serialize(): string {
    return serializeRecord("LRUCache", {
      capacity: this._capacity,
      entries: this.toArray(),
      stats: this.statsPayload(),
    });
  }

  /** O(n): rebuilds a cache from a payload, preserving order and counters. */
  static deserialize<K = string, V = unknown>(
    json: unknown,
    options: CacheDeserializeOptions<K> = {},
  ): LRUCache<K, V> {
    const payload = parseSerialized(json, "LRUCache");
    const capacity = readValue<number>(payload.capacity, "capacity");
    const cache = new LRUCache<K, V>({
      capacity,
      hash: options.hash,
      equals: options.equals,
    });
    const entries = readArray(payload, "entries");
    if (entries.length > capacity) {
      throw new TypeError("serialized entries exceed capacity");
    }
    for (let index = 0; index < entries.length; index++) {
      const entry = entries[index];
      if (!Array.isArray(entry) || entry.length !== 2) {
        throw new TypeError(`entries[${index}] must be a [key, value] pair`);
      }
      const key = readValue<K>(entry[0], `entries[${index}][0]`);
      const value = readValue<V>(entry[1], `entries[${index}][1]`);
      if (cache._map.has(key)) {
        throw new TypeError("serialized cache contains a duplicate key");
      }
      cache._map.set(key, new LruNode(key, value));
    }
    // entries are MRU -> LRU: link from the tail so the first entry becomes the head.
    for (let index = entries.length - 1; index >= 0; index--) {
      const entry = entries[index] as [K, V];
      const node = cache._map.get(entry[0]);
      if (node !== undefined) {
        cache.pushFront(node);
      }
    }
    cache._size = entries.length;
    readObject(payload, "stats");
    cache.restoreStatsPayload(payload.stats);
    const status = cache.validate();
    if (status !== true) {
      throw new TypeError(`Invalid LRUCache payload: ${status}`);
    }
    return cache;
  }
}
