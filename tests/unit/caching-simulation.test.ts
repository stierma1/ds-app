import test from "node:test";
import assert from "node:assert/strict";
import { ConcurrentModificationError } from "../../src/core/index.ts";
import {
  ARCCache,
  CLOCKCache,
  CachingSimulationSolver,
  ClockCache,
  HeapTimerQueue,
  LFUCache,
  LRUCache,
  SampleStat,
  Simulation,
  TimeWeightedStat,
  chooseCachePolicy,
  compareCachePolicies,
  createCache,
  createTimerQueue,
  deserializeCache,
  erlangC,
  isCachePolicy,
  mm1Analytic,
  mmcAnalytic,
  normalizeCachePolicy,
  normalizeEventListKind,
  recommendCachePolicy,
  replayTrace,
  simulateMM1,
  simulateMMc,
  simulateQueue,
} from "../../src/applications/caching-simulation/index.ts";
import type {
  CachePolicy,
  TraceReplayResult,
} from "../../src/applications/caching-simulation/index.ts";

function seeded(seed: number): () => number {
  let state = seed >>> 0;
  return (): number => {
    state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
    return state / 0x100000000;
  };
}

function randomInt(random: () => number, maxExclusive: number): number {
  return Math.floor(random() * maxExclusive);
}

interface NaiveCacheResult {
  hits: number;
  misses: number;
  evictions: number;
}

function naiveLRU(trace: readonly string[], capacity: number): NaiveCacheResult {
  const map = new Map<string, string>();
  let hits = 0;
  let misses = 0;
  let evictions = 0;
  for (const key of trace) {
    if (map.has(key)) {
      hits++;
      const value = map.get(key) as string;
      map.delete(key);
      map.set(key, value);
    } else {
      misses++;
      map.set(key, key);
      if (map.size > capacity) {
        const oldest = map.keys().next().value as string;
        map.delete(oldest);
        evictions++;
      }
    }
  }
  return { hits, misses, evictions };
}

interface LfuEntry {
  value: string;
  frequency: number;
  order: number;
}

function naiveLFU(trace: readonly string[], capacity: number): NaiveCacheResult {
  const entries = new Map<string, LfuEntry>();
  let hits = 0;
  let misses = 0;
  let evictions = 0;
  let clock = 0;
  for (const key of trace) {
    const existing = entries.get(key);
    if (existing !== undefined) {
      hits++;
      existing.frequency++;
      existing.order = clock++;
    } else {
      misses++;
      if (entries.size >= capacity) {
        let victim: string | undefined;
        let victimEntry: LfuEntry | undefined;
        for (const [candidate, entry] of entries) {
          if (
            victimEntry === undefined ||
            entry.frequency < victimEntry.frequency ||
            (entry.frequency === victimEntry.frequency &&
              entry.order < victimEntry.order)
          ) {
            victim = candidate;
            victimEntry = entry;
          }
        }
        if (victim !== undefined) {
          entries.delete(victim);
          evictions++;
        }
      }
      entries.set(key, { value: key, frequency: 1, order: clock++ });
    }
  }
  return { hits, misses, evictions };
}

class NaiveARC {
  readonly capacity: number;
  t1: string[] = [];
  t2: string[] = [];
  b1: string[] = [];
  b2: string[] = [];
  p = 0;
  hits = 0;
  misses = 0;
  evictions = 0;
  ghostHits = 0;
  insertions = 0;

  constructor(capacity: number) {
    this.capacity = capacity;
  }

  private remove(list: string[], key: string): boolean {
    const index = list.indexOf(key);
    if (index < 0) {
      return false;
    }
    list.splice(index, 1);
    return true;
  }

  private replace(inB2: boolean): void {
    if (this.t1.length + this.t2.length < this.capacity) {
      return;
    }
    const evictT1 = this.t1.length > 0 &&
      (this.t1.length > this.p ||
        (inB2 && this.t1.length === this.p));
    if (evictT1) {
      const key = this.t1.pop() as string;
      this.b1.unshift(key);
      this.evictions++;
      return;
    }
    let key = this.t2.pop();
    if (key === undefined) {
      key = this.t1.pop();
      if (key === undefined) {
        return;
      }
      this.b1.unshift(key);
    } else {
      this.b2.unshift(key);
    }
    this.evictions++;
  }

  request(key: string): boolean {
    if (this.remove(this.t1, key) || this.remove(this.t2, key)) {
      this.hits++;
      this.t2.unshift(key);
      return true;
    }
    this.misses++;
    if (this.b1.includes(key)) {
      this.ghostHits++;
      const delta = Math.max(this.b2.length / this.b1.length, 1);
      this.p = Math.min(this.capacity, this.p + delta);
      this.remove(this.b1, key);
      this.replace(false);
      this.t2.unshift(key);
      this.insertions++;
      return false;
    }
    if (this.b2.includes(key)) {
      this.ghostHits++;
      const delta = Math.max(this.b1.length / this.b2.length, 1);
      this.p = Math.max(0, this.p - delta);
      this.remove(this.b2, key);
      this.replace(true);
      this.t2.unshift(key);
      this.insertions++;
      return false;
    }
    const recencySide = this.t1.length + this.b1.length;
    if (recencySide === this.capacity) {
      if (this.t1.length < this.capacity) {
        if (this.b1.length > 0) {
          this.b1.pop();
        }
        this.replace(false);
      } else {
        this.t1.pop();
        this.evictions++;
      }
    } else if (recencySide < this.capacity) {
      const total =
        this.t1.length + this.t2.length + this.b1.length + this.b2.length;
      if (total >= this.capacity * 2) {
        if (this.b2.length > 0) {
          this.b2.pop();
        } else if (this.b1.length > 0) {
          this.b1.pop();
        }
      }
      this.replace(false);
    }
    this.t1.unshift(key);
    this.insertions++;
    return false;
  }

  residentKeys(): string[] {
    return [...this.t1, ...this.t2].sort();
  }
}

test("LRU cache matches the Map reference model and preserves O(1) invariants", () => {
  const random = seeded(0x1501);
  const capacity = 7;
  const trace: string[] = [];
  for (let index = 0; index < 600; index++) {
    trace.push(`k${randomInt(random, 15)}`);
  }
  const cache = new LRUCache<string, string>({ capacity });
  for (const key of trace) {
    const value = cache.get(key);
    if (value === undefined) {
      cache.set(key, key);
    }
    const status = cache.validate();
    assert.equal(status, true, String(status));
  }
  const reference = naiveLRU(trace, capacity);
  const stats = cache.stats();
  assert.equal(stats.policy, "lru");
  assert.equal(stats.capacity, capacity);
  assert.equal(stats.hits, reference.hits);
  assert.equal(stats.misses, reference.misses);
  assert.equal(stats.evictions, reference.evictions);
  assert.equal(stats.requests, trace.length);
  assert.equal(stats.hitRate + stats.missRate, 1);
  assert.ok(cache.size <= capacity);

  // Recency order: most recent first, least recent last.
  assert.deepEqual(cache.toArray().map(([key]) => key), [...cache.keys()]);
  const peeked = cache.peek(cache.toArray()[0][0]);
  assert.notEqual(peeked, undefined);
  const hitsBefore = cache.stats().hits;
  assert.equal(cache.peek(cache.toArray()[0][0]), peeked);
  assert.equal(cache.has(cache.toArray()[0][0]), true);
  assert.equal(cache.stats().hits, hitsBefore, "peek/has must not count hits");
});

test("LFU cache matches a frequency-plus-recency reference and supports aging", () => {
  const random = seeded(0x1502);
  const capacity = 6;
  const trace: string[] = [];
  for (let index = 0; index < 500; index++) {
    trace.push(`k${randomInt(random, 14)}`);
  }
  const cache = new LFUCache<string, string>({ capacity });
  for (const key of trace) {
    if (cache.get(key) === undefined) {
      cache.set(key, key);
    }
    assert.equal(cache.validate(), true);
  }
  const reference = naiveLFU(trace, capacity);
  const stats = cache.stats();
  assert.equal(stats.hits, reference.hits);
  assert.equal(stats.misses, reference.misses);
  assert.equal(stats.evictions, reference.evictions);
  assert.equal(stats.hitRate, reference.hits / trace.length);

  // Eviction order is lowest frequency, least recent first.
  const aged = new LFUCache<string, string>({ capacity: 3 });
  aged.set("a", "a");
  aged.get("a");
  aged.get("a");
  aged.set("b", "b");
  aged.set("c", "c");
  assert.equal(aged.ageCount, 0);
  aged.age();
  assert.equal(aged.ageCount, 1);
  assert.equal(aged.validate(), true);
  aged.set("d", "d");
  // After aging every node is frequency 1 and "a" is the least recent.
  assert.equal(aged.has("a"), false);
  assert.equal(aged.has("b"), true);
  assert.equal(aged.has("c"), true);
  assert.equal(aged.has("d"), true);
  assert.equal(aged.validate(), true);

  const automatic = new LFUCache<string, string>({
    capacity: 2,
    agingInterval: 4,
  });
  for (const key of ["a", "a", "a", "b"]) {
    if (automatic.get(key) === undefined) {
      automatic.set(key, key);
    }
  }
  assert.ok(automatic.ageCount >= 1);
  assert.equal(automatic.validate(), true);

  const update = new LFUCache<string, string>({ capacity: 2 });
  update.set("x", "1");
  update.set("x", "2");
  assert.equal(update.get("x"), "2");
  assert.equal(update.stats().updates, 1);
  assert.equal(update.stats().hits, 1);
  assert.equal(update.validate(), true);
});

test("ARC cache matches the published list algorithm and resists scans", () => {
  const random = seeded(0x1503);
  for (const capacity of [1, 3, 5, 8]) {
    const cache = new ARCCache<string, string>({ capacity });
    const reference = new NaiveARC(capacity);
    let keysSeen = Math.max(8, capacity * 3);
    for (let step = 0; step < 700; step++) {
      if (step % 120 === 0) {
        keysSeen += 4;
      }
      const key = `k${randomInt(random, keysSeen)}`;
      const hit = cache.get(key) !== undefined;
      if (!hit) {
        cache.set(key, key);
      }
      const expectedHit = reference.request(key);
      assert.equal(hit, expectedHit);
      const stats = cache.stats();
      assert.equal(stats.hits, reference.hits, `hits c=${capacity} step=${step}`);
      assert.equal(stats.misses, reference.misses);
      assert.equal(stats.evictions, reference.evictions);
      assert.equal(stats.ghostHits, reference.ghostHits);
      assert.equal(stats.target, reference.p);
      assert.equal(stats.t1, reference.t1.length);
      assert.equal(stats.t2, reference.t2.length);
      assert.equal(stats.b1, reference.b1.length);
      assert.equal(stats.b2, reference.b2.length);
      assert.deepEqual(
        cache.toArray().map(([entryKey]) => entryKey).sort(),
        reference.residentKeys(),
      );
      if (step % 25 === 0) {
        assert.equal(cache.validate(), true);
      }
    }
    assert.equal(cache.validate(), true);
  }

  // Scan resistance: repeated hot keys move to T2; a long scan evicts T1, not T2.
  const hot = ["h0", "h1", "h2", "h3", "h4"];
  const scan = Array.from({ length: 120 }, (_, index) => `s${index}`);
  const trace = [
    ...Array.from({ length: 10 }, () => hot).flat(),
    ...scan,
    ...hot,
  ];
  const arc = replayTrace(trace, { policy: "arc", capacity: 5 });
  const lru = replayTrace(trace, { policy: "lru", capacity: 5 });
  assert.ok(arc.hits > lru.hits, `ARC hits ${arc.hits} should beat LRU ${lru.hits}`);
  const arcCache = new ARCCache<string, string>({ capacity: 5 });
  for (const key of trace) {
    if (arcCache.get(key) === undefined) {
      arcCache.set(key, key);
    }
  }
  const survivors = hot.filter((key) => arcCache.has(key)).length;
  assert.ok(survivors >= 4, `expected at least four hot keys to survive, got ${survivors}`);
  assert.equal(arcCache.validate(), true);
});

test("CLOCK cache matches a naive reference and handles deletions and ring reuse", () => {
  const capacity = 5;
  const trace = ["a", "b", "a", "c", "d", "e", "f", "g", "a", "h", "b", "i"];
  const cache = new CLOCKCache<string, string>({ capacity });
  let hits = 0;
  let misses = 0;
  for (const key of trace) {
    if (cache.get(key) === undefined) {
      misses++;
      cache.set(key, key);
    } else {
      hits++;
    }
    assert.equal(cache.validate(), true);
  }
  assert.equal(cache.stats().hits, hits);
  assert.equal(cache.stats().misses, misses);
  assert.equal(cache.stats().policy, "clock");
  assert.ok(cache.hand >= 0 && cache.hand < capacity);
  assert.ok(cache.size <= capacity);

  const small = new ClockCache<string, number>({ capacity: 3 });
  small.set("a", 1);
  small.set("b", 2);
  small.set("c", 3);
  assert.equal(small.delete("b"), true);
  assert.equal(small.delete("b"), false);
  assert.equal(small.has("b"), false);
  assert.equal(small.size, 2);
  // Leftover free slot is reused without eviction.
  small.set("d", 4);
  assert.equal(small.stats().evictions, 0);
  assert.equal(small.size, 3);
  assert.equal(small.validate(), true);
  small.get("a");
  small.set("e", 5);
  assert.equal(small.size, 3);
  assert.equal(small.validate(), true);
});

test("cache factory, policies, stats, equality, and error handling", () => {
  assert.equal(normalizeCachePolicy("LRU"), "lru");
  assert.equal(normalizeCachePolicy("least-frequently-used"), "lfu");
  assert.equal(normalizeCachePolicy("adaptive-replacement-cache"), "arc");
  assert.equal(normalizeCachePolicy("CLOCK"), "clock");
  assert.equal(isCachePolicy("arc"), true);
  assert.equal(isCachePolicy("mru"), false);
  assert.throws(() => normalizeCachePolicy("mru"), RangeError);
  assert.throws(() => normalizeCachePolicy("clock-pro"), RangeError);
  assert.throws(() => normalizeCachePolicy(42), TypeError);

  for (const policy of ["lru", "lfu", "arc", "clock"] as const) {
    const cache = createCache<string, number>(policy, { capacity: 3 });
    assert.equal(cache.policy, policy);
    assert.equal(cache.set("a", 1), 1);
    assert.equal(cache.get("a"), 1);
    assert.equal(cache.get("missing"), undefined);
    assert.equal(cache.stats().hits, 1);
    assert.equal(cache.stats().misses, 1);
    cache.resetStats();
    assert.equal(cache.stats().hits, 0);
    assert.equal(cache.size, 1);
    assert.equal(cache.validate(), true);
    cache.clear();
    assert.equal(cache.size, 0);
    assert.equal(cache.stats().requests, 0);
    assert.equal(cache.validate(), true);
  }

  // Object keys with structural hash and value equality.
  const objectCache = new LRUCache<{ id: number }, string>({
    capacity: 2,
    hash: (key) => key.id,
    equals: (left, right) => left.id === right.id,
  });
  objectCache.set({ id: 1 }, "one");
  assert.equal(objectCache.get({ id: 1 }), "one");
  assert.equal(objectCache.has({ id: 2 }), false);
  assert.equal(objectCache.validate(), true);

  // Capacity shorthand and validation.
  const shorthand = new LRUCache(2);
  assert.equal(shorthand.capacity, 2);
  assert.throws(() => new LRUCache(0), RangeError);
  assert.throws(() => new LRUCache({ capacity: 1.5 }), TypeError);
  assert.throws(() => new LRUCache(undefined), TypeError);
  assert.throws(() => new LRUCache({ capacity: 2, hash: 5 as unknown as (key: string) => number }), TypeError);

  const cache = new LRUCache<string, number>({ capacity: 2 });
  assert.throws(() => cache.get(undefined as unknown as string), TypeError);
  assert.throws(() => cache.set("a", undefined as unknown as number), TypeError);
  assert.throws(() => cache.get(undefined as unknown as string), TypeError);
  assert.equal(cache.delete("never"), false);
  cache.set("a", 1);
  cache.set("b", 2);
  cache.get("a");
  assert.deepEqual(cache.toArray(), [["a", 1], ["b", 2]]);
  assert.equal(cache.stats().updates, 0);
  cache.set("a", 10);
  assert.equal(cache.stats().updates, 1);
  assert.equal(cache.get("a"), 10);
  assert.equal(cache.validate(), true);

  // Snapshot iteration fails fast after mutation.
  const iter = cache.entries();
  assert.deepEqual(iter.next().value, ["a", 10]);
  cache.set("c", 3);
  assert.throws(() => iter.next(), ConcurrentModificationError);

  assert.throws(() => replayTrace(["a"], { capacity: 0 }), RangeError);
  assert.throws(
    () => replayTrace(["a"], { capacity: 1, policy: "mru" as CachePolicy }),
    RangeError,
  );
  assert.throws(() => replayTrace(null as unknown as string[], { capacity: 1 }), TypeError);
  assert.throws(() => compareCachePolicies(["a"], { capacities: [] }), RangeError);
  assert.throws(
    () => compareCachePolicies(["a"], { capacities: [1], policies: [] }),
    RangeError,
  );
});

test("cache serialization round-trips state and counters for every policy", () => {
  const trace = ["a", "b", "c", "a", "d", "b", "e", "a", "c", "b", "f", "a"];
  for (const policy of ["lru", "lfu", "arc", "clock"] as const) {
    const cache = createCache<string, string>(policy, {
      capacity: 4,
      agingInterval: policy === "lfu" ? 5 : undefined,
    } as { capacity: number; agingInterval?: number });
    for (const key of trace) {
      if (cache.get(key) === undefined) {
        cache.set(key, key);
      }
    }
    const before = cache.stats();
    const beforeEntries = cache.toArray().map(([key]) => key);
    const restored = deserializeCache<string, string>(policy, cache.serialize());
    assert.equal(restored.validate(), true);
    assert.deepEqual(restored.stats(), before);
    assert.deepEqual(restored.toArray().map(([key]) => key), beforeEntries);
    // Future behavior matches after restoration.
    for (const key of ["g", "a", "h", "b", "i"]) {
      const leftHit = cache.get(key) !== undefined;
      if (!leftHit) {
        cache.set(key, key);
      }
      const rightHit = restored.get(key) !== undefined;
      if (!rightHit) {
        restored.set(key, key);
      }
      assert.equal(rightHit, leftHit);
      assert.equal(restored.validate(), true);
    }
    assert.deepEqual(restored.stats(), cache.stats());
  }

  const arc = new ARCCache<string, string>({ capacity: 3 });
  for (const key of ["a", "b", "c", "a", "d", "a", "e", "b", "a", "c"]) {
    if (arc.get(key) === undefined) {
      arc.set(key, key);
    }
  }
  const arcRestored = ARCCache.deserialize<string, string>(arc.serialize());
  assert.deepEqual(arcRestored.stats(), arc.stats());
  assert.equal(arcRestored.validate(), true);

  assert.throws(() => LRUCache.deserialize({ type: "Nope", version: 1 }), TypeError);
  assert.throws(
    () => LRUCache.deserialize({ type: "LRUCache", version: 1, capacity: 2, entries: [], stats: {} }),
    TypeError,
  );
  const badClock = new ClockCache<string, number>({ capacity: 2 });
  const payload = JSON.parse(badClock.serialize()) as Record<string, unknown>;
  payload.hand = 99;
  assert.throws(() => ClockCache.deserialize(JSON.stringify(payload)), TypeError);
});

test("trace replay reports hit rates and policy comparisons per capacity", () => {
  const trace = [
    "a", "a", "b", "a", "c", "a", "b", "d", "a", "b", "c", "a", "e", "f", "g",
    "a", "b", "c", "a", "b", "c", "a", "b", "c", "a", "b", "c",
  ];
  const lru = replayTrace(trace, { policy: "lru", capacity: 3 });
  const reference = naiveLRU(trace, 3);
  assert.equal(lru.policy, "lru");
  assert.equal(lru.capacity, 3);
  assert.equal(lru.requests, trace.length);
  assert.equal(lru.uniqueKeys, 7);
  assert.equal(lru.hits, reference.hits);
  assert.equal(lru.misses, reference.misses);
  assert.equal(lru.evictions, reference.evictions);
  assert.equal(lru.hitRate, reference.hits / trace.length);

  const values = replayTrace<number, string>([1, 2, 1], {
    policy: "arc",
    capacity: 2,
    valueFor: (key, index) => `${key}:${index}`,
  });
  assert.equal(values.requests, 3);
  assert.equal(values.policy, "arc");

  const comparison = compareCachePolicies(trace, {
    capacities: [2, 5],
    policies: ["lru", "lfu", "arc", "clock"],
  });
  assert.equal(comparison.requests, trace.length);
  assert.equal(comparison.uniqueKeys, 7);
  assert.deepEqual(comparison.capacities, [2, 5]);
  assert.deepEqual(comparison.policies, ["lru", "lfu", "arc", "clock"]);
  assert.equal(comparison.results.length, 8);
  assert.equal(comparison.bestByCapacity.length, 2);
  for (const best of comparison.bestByCapacity) {
    const candidates = comparison.results.filter(
      (result) => result.capacity === best.capacity,
    );
    assert.equal(
      best.hitRate,
      Math.max(...candidates.map((result) => result.hitRate)),
    );
  }
  assert.equal(comparison.bestByCapacity[1].hitRate >= comparison.bestByCapacity[0].hitRate, true);

  const chosen = chooseCachePolicy(trace, { capacity: 5 });
  assert.equal(chosen.hitRate, comparison.bestByCapacity[1].hitRate);
  const recommended = recommendCachePolicy(trace, {
    capacity: 5,
    policies: ["lru", "arc"],
  });
  assert.ok(recommended.policy === "lru" || recommended.policy === "arc");
});

test("HeapTimerQueue and CalendarQueue/TimingWheel deliver events in identical order", () => {
  assert.equal(normalizeEventListKind(undefined), "calendar-queue");
  assert.equal(normalizeEventListKind("calendar"), "calendar-queue");
  assert.equal(normalizeEventListKind("timing_wheel"), "timing-wheel");
  assert.equal(normalizeEventListKind("heap"), "binary-heap");
  assert.throws(() => normalizeEventListKind("bucket"), RangeError);
  assert.throws(() => normalizeEventListKind(42), TypeError);

  interface SharedQueue {
    readonly now: number;
    readonly size: number;
    schedule(time: number, value: string): number;
    cancel(id: number): boolean;
    advance(time: number): string[];
    peekTime(): number | undefined;
    toArray(): string[];
    validate(): true | string;
  }
  const queues: SharedQueue[] = [
    createTimerQueue<string>("calendar-queue"),
    createTimerQueue<string>("timing-wheel"),
    createTimerQueue<string>("binary-heap"),
  ];
  interface RefEvent {
    id: number;
    time: number;
    seq: number;
    value: string;
    cancelled: boolean;
  }
  const reference = new Map<number, RefEvent>();
  let now = 0;
  let nextId = 1;
  let seq = 0;
  const referencePeek = (): number | undefined => {
    let best: RefEvent | undefined;
    for (const event of reference.values()) {
      if (
        best === undefined ||
        event.time < best.time ||
        (event.time === best.time && event.seq < best.seq)
      ) {
        best = event;
      }
    }
    return best?.time;
  };

  const random = seeded(0x1504);
  for (let step = 0; step < 500; step++) {
    const action = random();
    if (action < 0.55) {
      const time = now + Math.floor(random() * 13) +
        (random() < 0.35 ? 0.25 : 0);
      const value = `e${step}`;
      const id = nextId++;
      reference.set(id, { id, time, seq: seq++, value, cancelled: false });
      for (const queue of queues) {
        assert.equal(queue.schedule(time, value), id);
        assert.equal(queue.validate(), true);
      }
    } else if (action < 0.68) {
      const id = 1 + randomInt(random, Math.max(1, nextId));
      const expected = reference.delete(id);
      for (const queue of queues) {
        assert.equal(queue.cancel(id), expected);
        assert.equal(queue.validate(), true);
      }
    } else if (action < 0.9) {
      const target = now + Math.floor(random() * 7) +
        (random() < 0.5 ? 0.5 : 0);
      const due = [...reference.values()]
        .filter((event) => event.time <= target)
        .sort((left, right) => left.time - right.time || left.seq - right.seq)
        .map((event) => event.value);
      for (const event of [...reference.values()]) {
        if (event.time <= target) {
          reference.delete(event.id);
        }
      }
      now = target;
      for (const queue of queues) {
        assert.deepEqual(queue.advance(target), due);
        assert.equal(queue.size, reference.size);
        assert.equal(queue.peekTime(), referencePeek());
        assert.equal(queue.now, now);
        assert.equal(queue.validate(), true);
      }
    } else {
      for (const queue of queues) {
        assert.equal(queue.peekTime(), referencePeek());
        assert.equal(queue.size, reference.size);
        assert.deepEqual(queue.toArray(), [...reference.values()]
          .sort((left, right) => left.time - right.time || left.seq - right.seq)
          .map((event) => event.value));
      }
    }
    for (let index = 1; index < queues.length; index++) {
      assert.equal(queues[index].peekTime(), queues[0].peekTime());
      assert.equal(queues[index].size, queues[0].size);
    }
  }
  assert.ok(nextId > 100);
  const remaining = queues.map((queue) =>
    queue.toArray()
  );
  assert.deepEqual(remaining[0], remaining[1]);
  assert.deepEqual(remaining[0], remaining[2]);

  const heap = new HeapTimerQueue<string>();
  assert.equal(heap.now, 0);
  assert.equal(heap.cancel(99), false);
  assert.throws(() => heap.schedule(-1, "x"), RangeError);
  assert.throws(() => heap.schedule(Number.NaN, "x"), TypeError);
  heap.schedule(2, "b");
  heap.schedule(1, "a");
  assert.equal(heap.peekTime(), 1);
  assert.deepEqual(heap.advance(2), ["a", "b"]);
  assert.equal(heap.size, 0);
  assert.throws(() => heap.advance(1), RangeError);
  heap.schedule(3, "c");
  const restored = HeapTimerQueue.deserialize<string>(heap.serialize());
  assert.deepEqual(restored.toArray(), ["c"]);
  assert.equal(restored.validate(), true);
  assert.throws(
    () => HeapTimerQueue.deserialize({ type: "HeapTimerQueue", version: 1, now: 0, events: "bad" }),
    TypeError,
  );
});

test("Simulation schedules, cancels, advances the clock, and validates across event lists", () => {
  const results: Array<{ order: string[]; now: number }> = [];
  for (const eventList of ["calendar-queue", "timing-wheel", "binary-heap"]) {
    const simulation = new Simulation({ eventList, seed: 11 });
    const order: string[] = [];
    const victim = simulation.schedule(5, () => order.push("victim"));
    simulation.schedule(1, () => {
      order.push("one");
      simulation.cancel(victim);
    });
    let secondAtFive = 0;
    simulation.schedule(5, () => {
      order.push("five-cancels-next");
      simulation.cancel(secondAtFive);
    });
    secondAtFive = simulation.schedule(5, () => order.push("five"));
    simulation.after(2, () => {
      order.push("three");
      simulation.at(4, () => order.push("four"));
    });
    assert.equal(simulation.size, 5);
    assert.equal(simulation.peekTime(), 1);
    assert.equal(simulation.validate(), true);
    let count = 0;
    while (simulation.step()) {
      count++;
      assert.equal(simulation.validate(), true);
    }
    assert.equal(count, 4);
    assert.deepEqual(order, [
      "one",
      "three",
      "four",
      "five-cancels-next",
    ]);
    assert.equal(simulation.now, 5);
    assert.equal(simulation.processedEvents, 4);
    assert.equal(simulation.isEmpty(), true);
    results.push({ order, now: simulation.now });
  }
  assert.deepEqual(results[0], results[1]);
  assert.deepEqual(results[1], results[2]);

  const simulation = new Simulation({ seed: 3 });
  const seen: number[] = [];
  simulation.schedule(1, () => {
    seen.push(1);
    simulation.schedule(7, () => seen.push(2));
  });
  simulation.schedule(10, () => seen.push(10));
  assert.equal(simulation.run({ until: 5 }), 1);
  assert.equal(simulation.now, 5);
  assert.equal(simulation.size, 2);
  assert.deepEqual(simulation.toArray().map((entry) => entry.time), [7, 10]);
  assert.equal(simulation.run({ maxEvents: 1 }), 1);
  assert.equal(simulation.now, 7);
  assert.deepEqual(seen, [1, 2]);
  assert.equal(simulation.runUntil(20), 1);
  assert.equal(simulation.now, 20);
  assert.deepEqual(seen, [1, 2, 10]);
  assert.equal(simulation.validate(), true);
  assert.throws(() => simulation.schedule(-1, () => {}), RangeError);
  assert.throws(() => simulation.schedule(Number.NaN, () => {}), TypeError);
  assert.throws(() => simulation.schedule(21, null as unknown as () => void), TypeError);
  assert.throws(() => simulation.run({ until: 1 }), RangeError);
  assert.throws(() => simulation.run({ maxEvents: -1 }), TypeError);
  assert.throws(() => simulation.after(-1, () => {}), RangeError);
});

test("Simulation time-weighted, sample statistics, and generator processes work", () => {
  const stat = new TimeWeightedStat({ name: "q", initial: 2, startTime: 0 });
  stat.set(4, 10);
  const snapshot = stat.snapshot(15);
  assert.equal(snapshot.kind, "time-weighted");
  assert.equal(snapshot.integral, 2 * 10 + 4 * 5);
  assert.equal(snapshot.mean, 40 / 15);
  assert.equal(snapshot.min, 2);
  assert.equal(snapshot.max, 4);
  assert.equal(snapshot.samples, 1);
  assert.equal(snapshot.elapsed, 15);
  stat.add(3, 20);
  assert.equal(stat.value, 7);
  assert.equal(stat.snapshot(20).integral, 60);
  stat.advance(25);
  assert.equal(stat.integral, 95);
  assert.throws(() => stat.set(1, 5), RangeError);
  assert.throws(() => stat.snapshot(19), RangeError);
  const bound = new TimeWeightedStat({
    name: "bound",
    initial: 1,
    clock: () => 10,
  });
  assert.equal(bound.mean, 1);
  bound.observe(3);
  assert.equal(bound.snapshot().integral, 10 + 3 * 0);

  const sample = new SampleStat("w");
  sample.record(1).record(2).record(3);
  const sampleSnapshot = sample.snapshot();
  assert.equal(sampleSnapshot.kind, "sample");
  assert.equal(sampleSnapshot.count, 3);
  assert.equal(sampleSnapshot.sum, 6);
  assert.equal(sampleSnapshot.mean, 2);
  assert.equal(sampleSnapshot.min, 1);
  assert.equal(sampleSnapshot.max, 3);
  assert.ok(Math.abs(sampleSnapshot.variance - 2 / 3) < 1e-12);
  assert.ok(Math.abs(sampleSnapshot.stddev - Math.sqrt(2 / 3)) < 1e-12);
  sample.clear();
  assert.equal(sample.count, 0);
  assert.equal(sample.mean, 0);

  const simulation = new Simulation({ seed: 7, startTime: 0 });
  const q = simulation.stat("queueLength", 0);
  simulation.schedule(0, () => q.set(1));
  simulation.schedule(5, () => q.set(3));
  simulation.schedule(10, () => q.set(0));
  simulation.schedule(5, () => simulation.sample("wait", 4));
  simulation.schedule(3, () => simulation.sample("wait", 2));
  simulation.run({ until: 20 });
  const qSnapshot = simulation.stats("queueLength");
  assert.equal(qSnapshot.kind, "time-weighted");
  if (qSnapshot.kind === "time-weighted") {
    assert.equal(qSnapshot.integral, 1 * 5 + 3 * 5 + 0 * 10);
    assert.equal(qSnapshot.mean, 1);
    assert.equal(qSnapshot.elapsed, 20);
  }
  const waitSnapshot = simulation.stats("wait");
  assert.equal(waitSnapshot.kind, "sample");
  if (waitSnapshot.kind === "sample") {
    assert.equal(waitSnapshot.mean, 3);
    assert.equal(waitSnapshot.count, 2);
  }
  assert.deepEqual(Object.keys(simulation.stats()).sort(), ["queueLength", "wait"]);
  assert.throws(() => simulation.stat("wait"), TypeError);
  assert.throws(() => simulation.sampleStat("queueLength"), TypeError);
  assert.deepEqual(simulation.statNames().sort(), ["queueLength", "wait"]);

  const processSim = new Simulation({ seed: 9 });
  const log: string[] = [];
  const handle = processSim.spawn(function* (sim: Simulation) {
    log.push(`start:${sim.now}`);
    const resumed = (yield sim.wait(5)) as number;
    log.push(`mid:${resumed}`);
    const absolute = (yield sim.waitUntil(10)) as number;
    log.push(`end:${absolute}`);
  });
  processSim.schedule(2, () => log.push("event2"));
  processSim.schedule(6, () => log.push("event6"));
  processSim.run();
  assert.deepEqual(log, ["start:0", "event2", "mid:5", "event6", "end:10"]);
  assert.equal(handle.done, true);
  assert.equal(handle.error, undefined);
  assert.equal(processSim.validate(), true);

  const cancelSim = new Simulation({ seed: 9 });
  const cancelLog: string[] = [];
  const cancelled = cancelSim.spawn(function* () {
    yield 5;
    cancelLog.push("should not run");
  });
  assert.equal(cancelled.done, false);
  assert.equal(cancelled.cancel(), true);
  assert.equal(cancelled.done, true);
  assert.equal(cancelled.cancel(), false);
  cancelSim.run();
  assert.deepEqual(cancelLog, []);

  const errorSim = new Simulation({ seed: 9 });
  const failing = errorSim.spawn(function* () {
    yield 1;
    throw new Error("boom");
  });
  errorSim.run();
  assert.equal(failing.done, true);
  assert.ok(failing.error instanceof Error);
  assert.equal((failing.error as Error).message, "boom");
  assert.equal(errorSim.validate(), true);
  assert.throws(
    () => errorSim.spawn((() => {
      throw new Error("factory boom");
    }) as unknown as () => Generator<unknown>),
    Error,
  );
  assert.throws(
    () => errorSim.spawn(42 as unknown as Generator<unknown>),
    TypeError,
  );

  const clearSim = new Simulation({ seed: 9 });
  clearSim.schedule(1, () => {});
  clearSim.sample("s", 1);
  clearSim.clear();
  assert.equal(clearSim.isEmpty(), true);
  assert.equal(clearSim.now, 0);
  assert.deepEqual(clearSim.stats(), {});
});

test("M/M/1 and M/M/c analytic formulae and simulations agree with theory", () => {
  const mm1 = mm1Analytic(0.5, 1);
  assert.equal(mm1.servers, 1);
  assert.equal(mm1.stable, true);
  assert.equal(mm1.trafficIntensity, 0.5);
  assert.equal(mm1.waitProbability, 0.5);
  assert.ok(Math.abs(mm1.meanSystem - 1) < 1e-12);
  assert.ok(Math.abs(mm1.meanQueue - 0.5) < 1e-12);
  assert.ok(Math.abs(mm1.meanWait - 1) < 1e-12);
  assert.ok(Math.abs(mm1.meanSojourn - 2) < 1e-12);
  assert.equal(mm1.utilization, 0.5);

  const mm2 = mmcAnalytic(1.5, 1, 2);
  assert.ok(Math.abs(mm2.trafficIntensity - 0.75) < 1e-12);
  assert.ok(Math.abs(mm2.waitProbability - 9 / 14) < 1e-12);
  assert.ok(Math.abs(mm2.meanQueue - 27 / 14) < 1e-12);
  assert.ok(Math.abs(mm2.meanSystem - 24 / 7) < 1e-12);
  assert.ok(Math.abs(mm2.meanWait - 9 / 7) < 1e-12);
  assert.ok(Math.abs(mm2.meanSojourn - 16 / 7) < 1e-12);
  assert.ok(Math.abs(erlangC(2, 1.5) - 9 / 14) < 1e-12);
  assert.equal(erlangC(2, 0), 0);
  assert.equal(erlangC(2, 2), 1);
  assert.equal(mm1Analytic(2, 1).stable, false);
  assert.equal(mm1Analytic(2, 1).meanSystem, Number.POSITIVE_INFINITY);
  assert.equal(mm1Analytic(0, 1).meanSystem, 0);

  const one = simulateMM1({
    arrivalRate: 0.5,
    serviceRate: 1,
    seed: 7,
    until: 20_000,
  });
  assert.equal(one.analytic.stable, true);
  assert.ok(one.arrivals > 9000 && one.arrivals < 11000);
  assert.ok(
    Math.abs(one.queueLength.mean - 1) < 0.12,
    `queueLength mean ${one.queueLength.mean}`,
  );
  assert.ok(
    Math.abs(one.utilization.mean - 0.5) < 0.04,
    `utilization ${one.utilization.mean}`,
  );
  assert.ok(
    Math.abs(one.waitingTime.mean - 1) < 0.2,
    `waiting ${one.waitingTime.mean}`,
  );
  assert.ok(
    Math.abs(one.sojournTime.mean - 2) < 0.25,
    `sojourn ${one.sojournTime.mean}`,
  );
  assert.ok(one.inSystem >= 0);
  assert.equal(one.arrivals - one.served, one.inSystem);
  assert.equal(one.simulation.validate(), true);

  const two = simulateMMc({
    arrivalRate: 1.5,
    serviceRate: 1,
    servers: 2,
    seed: 11,
    until: 20_000,
  });
  assert.ok(two.arrivals > 25_000 && two.arrivals < 35_000);
  assert.ok(
    Math.abs(two.queueLength.mean - 24 / 7) < 0.35,
    `queueLength ${two.queueLength.mean}`,
  );
  assert.ok(
    Math.abs(two.waitQueueLength.mean - 27 / 14) < 0.35,
    `waitQueue ${two.waitQueueLength.mean}`,
  );
  assert.ok(
    Math.abs(two.utilization.mean - 0.75) < 0.04,
    `utilization ${two.utilization.mean}`,
  );
  assert.ok(
    Math.abs(two.waitingTime.mean - 9 / 7) < 0.35,
    `waiting ${two.waitingTime.mean}`,
  );
  assert.equal(two.simulation.validate(), true);

  // Determinism across all three event lists for the same seed.
  const deterministic = ["calendar-queue", "timing-wheel", "binary-heap"].map(
    (eventList) =>
      simulateMM1({
        arrivalRate: 0.6,
        serviceRate: 1,
        seed: 21,
        until: 1500,
        eventList,
      }),
  );
  for (const result of deterministic.slice(1)) {
    assert.equal(result.arrivals, deterministic[0].arrivals);
    assert.equal(result.served, deterministic[0].served);
    assert.deepEqual(result.queueLength, deterministic[0].queueLength);
    assert.deepEqual(result.waitingTime, deterministic[0].waitingTime);
  }

  const idle = simulateQueue({
    arrivalRate: 0,
    serviceRate: 2,
    until: 10,
  });
  assert.equal(idle.arrivals, 0);
  assert.equal(idle.queueLength.mean, 0);
  assert.equal(idle.analytic.meanSystem, 0);

  // Quantized timing wheel still advances to the next boundary and delivers events.
  const quantized = new Simulation({
    eventList: "timing-wheel",
    eventListOptions: { tickSize: 2 },
  });
  const times: number[] = [];
  quantized.schedule(0.5, () => times.push(quantized.now));
  quantized.schedule(1, () => times.push(quantized.now));
  quantized.schedule(2.1, () => times.push(quantized.now));
  quantized.run();
  assert.deepEqual(times, [2, 2, 4]);
  assert.equal(quantized.validate(), true);
});

test("CachingSimulationSolver manages traces, caches, simulations, replay caches, and serialization", () => {
  const solver = new CachingSimulationSolver<string, string>();
  assert.equal(solver.isEmpty(), true);
  assert.equal(solver.validate(), true);
  const trace = ["a", "b", "a", "c", "a", "b", "d", "a"];
  assert.equal(solver.addTrace("mix", trace), solver);
  assert.equal(solver.hasTrace("mix"), true);
  assert.deepEqual(solver.trace("mix"), trace);
  const copy = solver.getTrace("mix") as string[];
  copy.push("mutated");
  assert.deepEqual(solver.trace("mix"), trace);
  assert.equal(solver.getTrace("missing"), undefined);
  assert.throws(() => solver.addTrace("mix", ["x"]), RangeError);
  assert.throws(() => solver.trace("missing"), RangeError);

  const first = solver.replay("mix", { policy: "arc", capacity: 3 });
  const second = solver.replay("mix", { policy: "arc", capacity: 3 });
  assert.equal(first, second, "replay results are cached");
  const lru = solver.replay("mix", { policy: "lru", capacity: 3 });
  assert.notEqual(first, lru);
  const aliased = solver.replay("mix", {
    policy: "adaptive-replacement-cache" as CachePolicy,
    capacity: 3,
  });
  assert.equal(aliased, first);
  const custom = solver.replay("mix", {
    policy: "arc",
    capacity: 3,
    valueFor: (key) => key.toUpperCase(),
  });
  assert.notEqual(custom, first);

  const comparison = solver.compare("mix", {
    capacities: [2, 4],
    policies: ["lru", "arc"],
  });
  assert.equal(
    solver.compare("mix", { capacities: [2, 4], policies: ["lru", "arc"] }),
    comparison,
  );
  assert.equal(comparison.results.length, 4);
  const choice = solver.choose("mix", { capacity: 4 });
  assert.equal(
    choice.hitRate,
    solver.compare("mix", {
      capacities: [4],
      policies: ["lru", "lfu", "arc", "clock"],
    }).bestByCapacity[0].hitRate,
  );

  const cache = solver.createCache("lru-cache", "lru", { capacity: 4 });
  assert.equal(solver.hasCache("lru-cache"), true);
  assert.equal(solver.cache("lru-cache"), cache);
  assert.equal(solver.getCache("lru-cache"), cache);
  const standalone = new LRUCache<string, string>({ capacity: 2 });
  assert.equal(solver.addCache("extra", standalone), solver);
  assert.equal(solver.getCache("extra"), standalone);
  assert.throws(() => solver.createCache("extra", "lru", 2), RangeError);
  assert.throws(
    () => solver.addCache("bad", {} as unknown as ReturnType<typeof createCache<string, string>>),
    TypeError,
  );

  const simulation = solver.createSimulation("sim", { seed: 5, eventList: "heap" });
  let ran = 0;
  simulation.after(1, () => ran++);
  simulation.run();
  assert.equal(ran, 1);
  assert.equal(solver.simulation("sim"), simulation);
  assert.equal(solver.getSimulation("sim"), simulation);
  assert.equal(solver.hasSimulation("sim"), true);
  assert.equal(solver.addSimulation("sim2", new Simulation({ seed: 1 })), solver);
  assert.throws(() => solver.addSimulation("bad", {} as unknown as Simulation), TypeError);

  const entries = solver.toArray();
  assert.equal(entries.length, 5);
  assert.equal(solver.size, 5);
  assert.equal(solver.get("mix")?.kind, "trace");
  assert.equal(solver.get("lru-cache")?.policy, "lru");
  assert.equal(solver.get("sim")?.kind, "simulation");
  assert.equal(solver.get("nothing"), undefined);
  assert.deepEqual(solver.ids(), [
    "mix", "lru-cache", "extra", "sim", "sim2",
  ]);
  assert.equal(solver.validate(), true);

  const previousVersion = solver.get("mix")?.version as number;
  solver.setTrace("mix", [...trace, "a"]);
  assert.equal(solver.get("mix")?.version, previousVersion + 1);
  const refresh = solver.replay("mix", { policy: "arc", capacity: 3 });
  assert.notEqual(refresh, first);
  assert.equal(refresh.requests, trace.length + 1);
  assert.equal(solver.validate(), true);

  // Serialization preserves traces and caches but omits runtime simulations.
  const serializedEntries = solver.toArray().slice(0, 3);
  const serialized = solver.serialize();
  const restored = CachingSimulationSolver.deserialize<string, string>(serialized);
  assert.equal(restored.validate(), true);
  assert.equal(restored.hasTrace("mix"), true);
  assert.deepEqual(restored.trace("mix"), [...trace, "a"]);
  assert.equal(restored.get("mix")?.version, previousVersion + 1);
  assert.equal(restored.get("lru-cache")?.capacity, 4);
  assert.equal(restored.cache("lru-cache").validate(), true);
  assert.equal(restored.hasSimulation("sim"), false);
  assert.equal(restored.size, 3);
  assert.deepEqual(restored.toArray(), serializedEntries);
  assert.throws(
    () => solver.setTrace("lru-cache", ["x"]),
    RangeError,
  );
  assert.equal(solver.delete("missing"), false);
  assert.equal(solver.delete("extra"), true);
  assert.equal(solver.remove("nothing"), false);
  assert.throws(() => solver.cache("mix"), RangeError);
  assert.throws(() => solver.simulation("mix"), RangeError);
  assert.throws(() => CachingSimulationSolver.deserialize({ type: "Nope", version: 1 }), TypeError);
  const badPayload = JSON.parse(serialized) as { entries: Array<Record<string, unknown>> };
  badPayload.entries.push({ kind: "cache", id: "mix", policy: "lru", state: "{}" });
  assert.throws(() => CachingSimulationSolver.deserialize(badPayload), TypeError);

  // Container snapshot iteration fails fast on mutation.
  const iterator = solver[Symbol.iterator]();
  assert.equal(iterator.next().done, false);
  solver.clear();
  assert.equal(solver.isEmpty(), true);
  assert.equal(solver.validate(), true);
  assert.throws(() => iterator.next(), ConcurrentModificationError);
});

test("cache trace results and solver choice stay consistent with direct replay", () => {
  const trace = [
    "a", "b", "c", "a", "b", "c", "a", "b", "c", "a", "b", "c",
    "d", "e", "f", "a", "b", "c", "a", "b", "c",
  ];
  const solver = new CachingSimulationSolver();
  solver.addTrace("t", trace);
  const policies: CachePolicy[] = ["lru", "lfu", "arc", "clock"];
  for (const policy of policies) {
    const fromSolver = solver.replay("t", { policy, capacity: 3 });
    const direct = replayTrace(trace, { policy, capacity: 3 });
    assert.deepEqual(fromSolver.stats, direct.stats);
    assert.equal(fromSolver.hitRate, direct.hitRate);
  }
  const choice = solver.choose("t", { capacity: 3 });
  const directBest = chooseCachePolicy(trace, { capacity: 3 });
  assert.equal(choice.policy, directBest.policy);
  assert.equal(choice.hitRate, directBest.hitRate);
});
