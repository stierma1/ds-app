import {
  parseSerialized,
  readArray,
  readNumber,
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
import type {
  ArcCacheStats,
  CacheDeserializeOptions,
  CacheOptions,
} from "./types.ts";

type ArcListName = "T1" | "T2" | "B1" | "B2";

class ArcNode<K, V> {
  key: K;
  value: V | undefined;
  list: ArcListName;
  prev: ArcNode<K, V> | null = null;
  next: ArcNode<K, V> | null = null;

  constructor(key: K, value: V | undefined, list: ArcListName) {
    this.key = key;
    this.value = value;
    this.list = list;
  }
}

class ArcList<K, V> {
  readonly name: ArcListName;
  head: ArcNode<K, V> | null = null;
  tail: ArcNode<K, V> | null = null;
  count = 0;

  constructor(name: ArcListName) {
    this.name = name;
  }

  pushFront(node: ArcNode<K, V>): void {
    node.list = this.name;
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

  remove(node: ArcNode<K, V>): void {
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

  popBack(): ArcNode<K, V> | null {
    const node = this.tail;
    if (node === null) {
      return null;
    }
    this.remove(node);
    return node;
  }

  clear(): void {
    for (let node = this.head; node !== null; node = node.next) {
      node.prev = null;
      node.next = null;
    }
    this.head = null;
    this.tail = null;
    this.count = 0;
  }

  entries(): Array<[K, V]> {
    const result: Array<[K, V]> = [];
    for (let node = this.head; node !== null; node = node.next) {
      result.push([node.key, node.value as V]);
    }
    return result;
  }

  keys(): K[] {
    const result: K[] = [];
    for (let node = this.head; node !== null; node = node.next) {
      result.push(node.key);
    }
    return result;
  }
}

/**
 * Adaptive Replacement Cache (Megiddo and Modha). Four LRU lists partition the key space:
 * resident `T1` (seen once), resident `T2` (seen at least twice), and ghost lists `B1`/`B2` that
 * remember recently evicted keys from each. A ghost hit shifts the adaptive target `p` toward the
 * side that would have benefited from more room, so the cache balances recency and frequency.
 * Every resident lookup and update is expected O(1); ghost lists hold keys only and are bounded by
 * `capacity`.
 */
export class ARCCache<K = string, V = unknown> extends CacheBase<K, V> {
  private readonly _map: HashMap<K, ArcNode<K, V>>;
  private readonly _t1: ArcList<K, V>;
  private readonly _t2: ArcList<K, V>;
  private readonly _b1: ArcList<K, V>;
  private readonly _b2: ArcList<K, V>;
  private _p = 0;

  constructor(options: CacheOptions<K> | number | undefined) {
    const resolved = resolveCacheOptions(options);
    super("arc", resolved);
    this._map = new HashMap<K, ArcNode<K, V>>({
      hash: resolved.hash,
      equals: resolved.equals,
    });
    this._t1 = new ArcList("T1");
    this._t2 = new ArcList("T2");
    this._b1 = new ArcList("B1");
    this._b2 = new ArcList("B2");
  }

  /** O(1): current adaptive target size for `T1`, in `[0, capacity]`. */
  get target(): number {
    return this._p;
  }

  /** O(1): snapshot of the four list lengths and the adaptive target. */
  sizes(): { t1: number; t2: number; b1: number; b2: number; target: number } {
    return {
      t1: this._t1.count,
      t2: this._t2.count,
      b1: this._b1.count,
      b2: this._b2.count,
      target: this._p,
    };
  }

  private listOf(name: ArcListName): ArcList<K, V> {
    switch (name) {
      case "T1":
        return this._t1;
      case "T2":
        return this._t2;
      case "B1":
        return this._b1;
      case "B2":
        return this._b2;
    }
  }

  private residentFull(): boolean {
    return this._t1.count + this._t2.count >= this._capacity;
  }

  private evictGhost(list: ArcList<K, V>): void {
    const node = list.popBack();
    if (node !== null) {
      this._map.delete(node.key);
      node.value = undefined;
    }
  }

  /**
   * REPLACE(x): evicts the LRU resident when the resident lists are full. `inB2` reports whether
   * the incoming key was found in `B2`, which selects `T2` when `|T1| == p`.
   */
  private replace(inB2: boolean): void {
    if (!this.residentFull()) {
      return;
    }
    const evictT1 =
      this._t1.count > 0 &&
      (this._t1.count > this._p || (inB2 && this._t1.count === this._p));
    if (evictT1) {
      const node = this._t1.popBack() as ArcNode<K, V>;
      node.value = undefined;
      this._b1.pushFront(node);
      this._size--;
      this.recordEviction();
      return;
    }
    let node = this._t2.popBack();
    if (node === null) {
      node = this._t1.popBack();
    }
    if (node === null) {
      return;
    }
    const fromT1 = node.list === "T1";
    node.value = undefined;
    if (fromT1) {
      this._b1.pushFront(node);
    } else {
      this._b2.pushFront(node);
    }
    this._size--;
    this.recordEviction();
  }

  private insertResidentT1(key: K, value: V): void {
    const node = new ArcNode<K, V>(key, value, "T1");
    this._map.set(key, node);
    this._t1.pushFront(node);
    this._size++;
    this.recordInsertion();
  }

  /** O(1) expected: a resident hit promotes the key to the MRU end of `T2`. */
  get(key: K): V | undefined {
    assertCacheKey(key);
    const node = this._map.get(key);
    if (node === undefined) {
      this.recordMiss();
      this.touch();
      return undefined;
    }
    if (node.list !== "T1" && node.list !== "T2") {
      this.recordMiss();
      this.touch();
      return undefined;
    }
    this.recordHit();
    const list = this.listOf(node.list);
    list.remove(node);
    this._t2.pushFront(node);
    this.touch();
    return node.value as V;
  }

  /**
   * O(1) expected: inserts, updates, or promotes a ghost key. Ghost hits adapt `p`, evict a
   * resident through `replace`, and move the key into `T2`.
   */
  set(key: K, value: V): V {
    assertCacheKey(key);
    assertCacheValue(value);
    const node = this._map.get(key);
    if (node !== undefined) {
      if (node.list === "T1" || node.list === "T2") {
        node.value = value;
        this.recordUpdate();
        if (node.list === "T1" || this._t2.head !== node) {
          const list = this.listOf(node.list);
          list.remove(node);
          this._t2.pushFront(node);
        }
        this.touch();
        return value;
      }
      this.recordGhostHit();
      const inB2 = node.list === "B2";
      if (inB2) {
        const delta = Math.max(this._b1.count / this._b2.count, 1);
        this._p = Math.max(0, this._p - delta);
      } else {
        const delta = Math.max(this._b2.count / this._b1.count, 1);
        this._p = Math.min(this._capacity, this._p + delta);
      }
      this.replace(inB2);
      const ghostList = this.listOf(node.list);
      ghostList.remove(node);
      node.value = value;
      this._t2.pushFront(node);
      this._size++;
      this.recordInsertion();
      this.touch();
      return value;
    }
    const recencySide = this._t1.count + this._b1.count;
    if (recencySide === this._capacity) {
      if (this._t1.count < this._capacity) {
        this.evictGhost(this._b1);
        this.replace(false);
      } else {
        const victim = this._t1.popBack();
        if (victim !== null) {
          this._map.delete(victim.key);
          this._size--;
          this.recordEviction();
        }
      }
    } else if (recencySide < this._capacity) {
      const total =
        this._t1.count + this._t2.count + this._b1.count + this._b2.count;
      if (total >= this._capacity * 2) {
        if (this._b2.count > 0) {
          this.evictGhost(this._b2);
        } else if (this._b1.count > 0) {
          this.evictGhost(this._b1);
        }
      }
      this.replace(false);
    }
    this.insertResidentT1(key, value);
    this.touch();
    return value;
  }

  /** O(1) expected: resident value without policy or counter changes. */
  peek(key: K): V | undefined {
    assertCacheKey(key);
    const node = this._map.get(key);
    if (node === undefined || (node.list !== "T1" && node.list !== "T2")) {
      return undefined;
    }
    return node.value;
  }

  /** O(1) expected: resident membership (ghost keys return false) without changes. */
  has(key: K): boolean {
    assertCacheKey(key);
    const node = this._map.get(key);
    return node !== undefined && (node.list === "T1" || node.list === "T2");
  }

  /** O(1) expected: removes a key from a resident or ghost list. */
  delete(key: K): boolean {
    assertCacheKey(key);
    const node = this._map.get(key);
    if (node === undefined) {
      return false;
    }
    const resident = node.list === "T1" || node.list === "T2";
    this.listOf(node.list).remove(node);
    this._map.delete(key);
    if (resident) {
      this._size--;
    }
    this.recordDeletion();
    this.touch();
    return true;
  }

  /** O(capacity) expected: clears all four lists, resets `p`, and resets counters. */
  override clear(): void {
    this._t1.clear();
    this._t2.clear();
    this._b1.clear();
    this._b2.clear();
    this._map.clear();
    this._p = 0;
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

  /** O(n): resident entries in list order: `T1` MRU-to-LRU, then `T2` MRU-to-LRU. */
  override toArray(): Array<[K, V]> {
    return [...this._t1.entries(), ...this._t2.entries()];
  }

  /** O(1): snapshot including the adaptive target and list sizes. */
  override stats(): ArcCacheStats {
    return {
      ...super.stats(),
      target: this._p,
      t1: this._t1.count,
      t2: this._t2.count,
      b1: this._b1.count,
      b2: this._b2.count,
    };
  }

  private validateList(
    list: ArcList<K, V>,
    seen: Set<ArcNode<K, V>>,
    resident: boolean,
  ): true | string {
    if (list.count < 0) {
      return `${list.name} count is negative`;
    }
    let previous: ArcNode<K, V> | null = null;
    let count = 0;
    for (let node = list.head; node !== null; node = node.next) {
      if (count > list.count) {
        return `cycle detected in ${list.name}`;
      }
      if (seen.has(node)) {
        return "node appears in more than one ARC list";
      }
      seen.add(node);
      if (node.prev !== previous) {
        return `broken prev link in ${list.name}`;
      }
      if (node.list !== list.name) {
        return `node in ${list.name} points at ${node.list}`;
      }
      if (node.key === undefined) {
        return `${list.name} holds an undefined key`;
      }
      if (resident && node.value === undefined) {
        return `${list.name} holds an undefined value`;
      }
      if (!resident && node.value !== undefined) {
        return `${list.name} ghost holds a value`;
      }
      if (this._map.get(node.key) !== node) {
        return `${list.name} node is missing from the key map`;
      }
      previous = node;
      count++;
    }
    if (count !== list.count) {
      return `${list.name} count ${list.count} does not match ${count} nodes`;
    }
    if (list.tail !== previous) {
      return `${list.name} tail pointer is wrong`;
    }
    if (list.tail !== null && list.tail.next !== null) {
      return `${list.name} tail has a next node`;
    }
    return true;
  }

  /** O(n): validates all four lists, unique membership, budgets, target, and counters. */
  override validate(): true | string {
    if (this._map.size !== this._size + this._b1.count + this._b2.count) {
      return "key map size does not match resident plus ghost entries";
    }
    if (this._size !== this._t1.count + this._t2.count) {
      return "size does not match T1 plus T2 counts";
    }
    if (this._size > this._capacity) {
      return "resident size exceeds capacity";
    }
    if (this._b1.count + this._b2.count > this._capacity) {
      return "ghost lists exceed capacity";
    }
    if (this._t1.count + this._b1.count > this._capacity) {
      return "T1 plus B1 exceeds capacity";
    }
    const total = this._size + this._b1.count + this._b2.count;
    if (total > this._capacity * 2) {
      return "T1 + T2 + B1 + B2 exceeds twice the capacity";
    }
    if (
      !Number.isFinite(this._p) ||
      this._p < 0 ||
      this._p > this._capacity
    ) {
      return "adaptive target p is outside [0, capacity]";
    }
    const counters = this.countersValid();
    if (counters !== true) {
      return counters;
    }
    const seen = new Set<ArcNode<K, V>>();
    for (const [list, resident] of [
      [this._t1, true],
      [this._t2, true],
      [this._b1, false],
      [this._b2, false],
    ] as const) {
      const status = this.validateList(list, seen, resident);
      if (status !== true) {
        return status;
      }
    }
    if (seen.size !== this._map.size) {
      return "ARC lists do not account for every mapped key";
    }
    return true;
  }

  /** O(n): serializes all four lists (MRU-to-LRU), the adaptive target, and counters. */
  override serialize(): string {
    return serializeRecord("ARCCache", {
      capacity: this._capacity,
      target: this._p,
      t1: this._t1.entries(),
      t2: this._t2.entries(),
      b1: this._b1.keys(),
      b2: this._b2.keys(),
      stats: this.statsPayload(),
    });
  }

  private static readResidentEntries<K, V>(
    cache: ARCCache<K, V>,
    raw: unknown,
    name: string,
  ): void {
    const entries = readArray({ [name]: raw }, name);
    for (let index = entries.length - 1; index >= 0; index--) {
      const entry = entries[index];
      if (!Array.isArray(entry) || entry.length !== 2) {
        throw new TypeError(`${name}[${index}] must be a [key, value] pair`);
      }
      const key = readValue<K>(entry[0], `${name}[${index}][0]`);
      const value = readValue<V>(entry[1], `${name}[${index}][1]`);
      if (cache._map.has(key)) {
        throw new TypeError("serialized ARC cache contains a duplicate key");
      }
      const node = new ArcNode<K, V>(key, value, name === "t1" ? "T1" : "T2");
      cache._map.set(key, node);
      cache.listOf(node.list).pushFront(node);
    }
  }

  private static readGhostKeys<K, V>(
    cache: ARCCache<K, V>,
    raw: unknown,
    name: "b1" | "b2",
  ): void {
    const keys = readArray({ [name]: raw }, name);
    for (let index = keys.length - 1; index >= 0; index--) {
      const key = readValue<K>(keys[index], `${name}[${index}]`);
      if (cache._map.has(key)) {
        throw new TypeError("serialized ARC cache contains a duplicate key");
      }
      const node = new ArcNode<K, V>(
        key,
        undefined,
        name === "b1" ? "B1" : "B2",
      );
      cache._map.set(key, node);
      cache.listOf(node.list).pushFront(node);
    }
  }

  /** O(n): rebuilds the four lists, adaptive target, and counters from a payload. */
  static deserialize<K = string, V = unknown>(
    json: unknown,
    options: CacheDeserializeOptions<K> = {},
  ): ARCCache<K, V> {
    const payload = parseSerialized(json, "ARCCache");
    const capacity = readValue<number>(payload.capacity, "capacity");
    const target = readNumber(payload, "target");
    const cache = new ARCCache<K, V>({
      capacity,
      hash: options.hash,
      equals: options.equals,
    });
    ARCCache.readResidentEntries(cache, payload.t1, "t1");
    ARCCache.readResidentEntries(cache, payload.t2, "t2");
    ARCCache.readGhostKeys(cache, payload.b1, "b1");
    ARCCache.readGhostKeys(cache, payload.b2, "b2");
    cache._size = cache._t1.count + cache._t2.count;
    cache._p = target;
    cache.restoreStatsPayload(payload.stats);
    const status = cache.validate();
    if (status !== true) {
      throw new TypeError(`Invalid ARCCache payload: ${status}`);
    }
    return cache;
  }
}
