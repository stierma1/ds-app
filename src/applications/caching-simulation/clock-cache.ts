import {
  parseSerialized,
  readArray,
  readNumber,
  readValue,
  serializeRecord,
} from "../../core/index.ts";
import { HashMap } from "../../hash-tables/index.ts";
import { ArrayDeque, ArrayStack } from "../../lists/index.ts";
import {
  assertCacheKey,
  assertCacheValue,
  CacheBase,
  resolveCacheOptions,
} from "./cache-base.ts";
import type { CacheDeserializeOptions, CacheOptions } from "./types.ts";

interface ClockSlot<K, V> {
  key: K | undefined;
  value: V | undefined;
  referenced: boolean;
  occupied: boolean;
}

function emptySlot<K, V>(): ClockSlot<K, V> {
  return { key: undefined, value: undefined, referenced: false, occupied: false };
}

/**
 * CLOCK page-replacement cache. A fixed ring of `capacity` slots lives in a Part 1 `ArrayDeque`;
 * each slot has a reference bit, and a hand sweeps the ring clearing set bits until it finds a
 * clear slot to overwrite. Hits only set the reference bit, so no list nodes move. `get` and `set`
 * are O(1) expected with an O(capacity) worst-case sweep per eviction (amortized O(1) per
 * reference bit set).
 */
export class ClockCache<K = string, V = unknown> extends CacheBase<K, V> {
  private readonly _map: HashMap<K, number>;
  private readonly _slots: ArrayDeque<ClockSlot<K, V>>;
  private readonly _free: ArrayStack<number>;
  private _hand = 0;

  constructor(options: CacheOptions<K> | number | undefined) {
    const resolved = resolveCacheOptions(options);
    super("clock", resolved);
    this._map = new HashMap<K, number>({
      hash: resolved.hash,
      equals: resolved.equals,
    });
    this._slots = new ArrayDeque<ClockSlot<K, V>>();
    this._free = new ArrayStack<number>();
    for (let index = 0; index < resolved.capacity; index++) {
      this._slots.pushBack(emptySlot<K, V>());
      this._free.push(resolved.capacity - 1 - index);
    }
  }

  /** O(1): current physical position of the clock hand, in `[0, capacity)`. */
  get hand(): number {
    return this._hand;
  }

  /** O(1) expected: slot lookup and reference-bit set on a hit. */
  get(key: K): V | undefined {
    assertCacheKey(key);
    const index = this._map.get(key);
    if (index === undefined) {
      this.recordMiss();
      this.touch();
      return undefined;
    }
    const slot = this._slots.get(index) as ClockSlot<K, V>;
    slot.referenced = true;
    this.recordHit();
    this.touch();
    return slot.value as V;
  }

  /** O(1) expected: inserts or updates a key, sweeping the hand when full. */
  set(key: K, value: V): V {
    assertCacheKey(key);
    assertCacheValue(value);
    const existing = this._map.get(key);
    if (existing !== undefined) {
      const slot = this._slots.get(existing) as ClockSlot<K, V>;
      slot.value = value;
      slot.referenced = true;
      this.recordUpdate();
      this.touch();
      return value;
    }
    this.recordInsertion();
    let index: number;
    if (this._size === this._capacity) {
      index = this.evictSlot();
    } else {
      const free = this._free.pop();
      if (free === undefined) {
        throw new Error("clock cache invariant violated: no free slot");
      }
      index = free;
    }
    const slot = this._slots.get(index) as ClockSlot<K, V>;
    slot.key = key;
    slot.value = value;
    slot.referenced = true;
    slot.occupied = true;
    this._map.set(key, index);
    this._size++;
    this.touch();
    return value;
  }

  private evictSlot(): number {
    for (let steps = 0; steps <= this._capacity * 2; steps++) {
      const index = this._hand;
      const slot = this._slots.get(index) as ClockSlot<K, V>;
      if (!slot.occupied) {
        this._hand = (index + 1) % this._capacity;
        continue;
      }
      if (slot.referenced) {
        slot.referenced = false;
        this._hand = (index + 1) % this._capacity;
        continue;
      }
      const victim = slot.key as K;
      this._map.delete(victim);
      this._size--;
      this.recordEviction();
      slot.key = undefined;
      slot.value = undefined;
      slot.referenced = false;
      slot.occupied = false;
      this._hand = (index + 1) % this._capacity;
      return index;
    }
    throw new Error("clock cache invariant violated: no evictable slot");
  }

  /** O(1) expected: value lookup without setting the reference bit or counters. */
  peek(key: K): V | undefined {
    assertCacheKey(key);
    const index = this._map.get(key);
    if (index === undefined) {
      return undefined;
    }
    return (this._slots.get(index) as ClockSlot<K, V>).value;
  }

  /** O(1) expected: resident membership without touching the reference bit or counters. */
  has(key: K): boolean {
    assertCacheKey(key);
    return this._map.has(key);
  }

  /** O(1) expected: frees the key's slot; the next insert reuses it without eviction. */
  delete(key: K): boolean {
    assertCacheKey(key);
    const index = this._map.get(key);
    if (index === undefined) {
      return false;
    }
    const slot = this._slots.get(index) as ClockSlot<K, V>;
    slot.key = undefined;
    slot.value = undefined;
    slot.referenced = false;
    slot.occupied = false;
    this._map.delete(key);
    this._free.push(index);
    this._size--;
    this.recordDeletion();
    this.touch();
    return true;
  }

  /** O(capacity): clears the ring, resets the hand, frees all slots, and resets counters. */
  override clear(): void {
    this._map.clear();
    for (let index = 0; index < this._capacity; index++) {
      const slot = this._slots.get(index) as ClockSlot<K, V>;
      slot.key = undefined;
      slot.value = undefined;
      slot.referenced = false;
      slot.occupied = false;
    }
    this._free.clear();
    for (let index = this._capacity - 1; index >= 0; index--) {
      this._free.push(index);
    }
    this._hand = 0;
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

  /** O(capacity): resident entries in physical ring order. */
  override toArray(): Array<[K, V]> {
    const result: Array<[K, V]> = [];
    for (let index = 0; index < this._capacity; index++) {
      const slot = this._slots.get(index) as ClockSlot<K, V>;
      if (slot.occupied) {
        result.push([slot.key as K, slot.value as V]);
      }
    }
    return result;
  }

  /** O(capacity): checks the ring, free stack, map, hand, slots, and counters. */
  override validate(): true | string {
    if (this._slots.size !== this._capacity) {
      return "slot ring length does not match capacity";
    }
    if (this._map.size !== this._size) {
      return `map size ${this._map.size} does not match size ${this._size}`;
    }
    if (this._size > this._capacity) {
      return "size exceeds capacity";
    }
    if (
      !Number.isInteger(this._hand) ||
      this._hand < 0 ||
      this._hand >= this._capacity
    ) {
      return "clock hand is out of range";
    }
    const counters = this.countersValid();
    if (counters !== true) {
      return counters;
    }
    const free = this._free.toArray();
    if (free.length !== this._capacity - this._size) {
      return "free slot stack length does not match unoccupied slots";
    }
    const freeSet = new Set<number>();
    for (const index of free) {
      if (!Number.isInteger(index) || index < 0 || index >= this._capacity) {
        return "free slot stack contains an invalid index";
      }
      if (freeSet.has(index)) {
        return "free slot stack contains a duplicate index";
      }
      freeSet.add(index);
    }
    let occupied = 0;
    for (let index = 0; index < this._capacity; index++) {
      const slot = this._slots.get(index) as ClockSlot<K, V>;
      if (slot.occupied) {
        occupied++;
        if (slot.key === undefined || slot.value === undefined) {
          return `occupied slot ${index} has an undefined key or value`;
        }
        if (typeof slot.referenced !== "boolean") {
          return `occupied slot ${index} has an invalid reference bit`;
        }
        if (this._map.get(slot.key) !== index) {
          return `slot ${index} does not match the key map`;
        }
        if (freeSet.has(index)) {
          return `occupied slot ${index} is also free`;
        }
      } else {
        if (
          slot.key !== undefined ||
          slot.value !== undefined ||
          slot.referenced
        ) {
          return `unoccupied slot ${index} is not clean`;
        }
        if (!freeSet.has(index)) {
          return `unoccupied slot ${index} is missing from the free stack`;
        }
      }
    }
    if (occupied !== this._size) {
      return `slot occupied count ${occupied} does not match size ${this._size}`;
    }
    return true;
  }

  /** O(capacity): serializes physical slots, the hand, capacity, and counters. */
  override serialize(): string {
    const slots: Array<[K, V, boolean] | null> = [];
    for (let index = 0; index < this._capacity; index++) {
      const slot = this._slots.get(index) as ClockSlot<K, V>;
      slots.push(
        slot.occupied
          ? [slot.key as K, slot.value as V, slot.referenced]
          : null,
      );
    }
    return serializeRecord("ClockCache", {
      capacity: this._capacity,
      hand: this._hand,
      slots,
      stats: this.statsPayload(),
    });
  }

  /** O(capacity): restores physical slots, the hand, free stack, and counters. */
  static deserialize<K = string, V = unknown>(
    json: unknown,
    options: CacheDeserializeOptions<K> = {},
  ): ClockCache<K, V> {
    const payload = parseSerialized(json, "ClockCache");
    const capacity = readValue<number>(payload.capacity, "capacity");
    const hand = readNumber(payload, "hand");
    const cache = new ClockCache<K, V>({
      capacity,
      hash: options.hash,
      equals: options.equals,
    });
    const slots = readArray(payload, "slots");
    if (slots.length !== capacity) {
      throw new TypeError("serialized slots length does not match capacity");
    }
    const freeIndices: number[] = [];
    for (let index = 0; index < slots.length; index++) {
      const raw = slots[index];
      const slot = cache._slots.get(index) as ClockSlot<K, V>;
      if (raw === null || raw === undefined) {
        freeIndices.push(index);
        continue;
      }
      if (!Array.isArray(raw) || raw.length !== 3) {
        throw new TypeError(`slots[${index}] must be null or [key, value, referenced]`);
      }
      const key = readValue<K>(raw[0], `slots[${index}][0]`);
      const value = readValue<V>(raw[1], `slots[${index}][1]`);
      const referenced = raw[2];
      if (typeof referenced !== "boolean") {
        throw new TypeError(`slots[${index}][2] must be a boolean`);
      }
      if (cache._map.has(key)) {
        throw new TypeError("serialized cache contains a duplicate key");
      }
      slot.key = key;
      slot.value = value;
      slot.referenced = referenced;
      slot.occupied = true;
      cache._map.set(key, index);
      cache._size++;
    }
    cache._free.clear();
    for (let index = freeIndices.length - 1; index >= 0; index--) {
      cache._free.push(freeIndices[index] as number);
    }
    cache._hand = hand;
    cache.restoreStatsPayload(payload.stats);
    const status = cache.validate();
    if (status !== true) {
      throw new TypeError(`Invalid ClockCache payload: ${status}`);
    }
    return cache;
  }
}

/** Uppercase alias matching the policy name. */
export { ClockCache as CLOCKCache };
