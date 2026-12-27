import {
  assertDefined,
  ContainerBase,
  parseSerialized,
  readArray,
  readNumber,
  readObject,
  readString,
  readValue,
  serializeRecord,
} from "../../core/index.ts";
import {
  createCache,
  deserializeCache,
  normalizeCachePolicy,
} from "./caches.ts";
import type { CacheInstance, CreateCacheOptions } from "./caches.ts";
import {
  chooseCachePolicy,
  compareCachePolicies,
  replayTrace,
} from "./trace.ts";
import { Simulation } from "./simulation.ts";
import type {
  CachePolicy,
  CacheTraceComparison,
  CachingSimulationSolverEntry,
  CompareCacheOptions,
  SimulationOptions,
  TraceReplayOptions,
  TraceReplayResult,
} from "./types.ts";

interface TraceRecord<K> {
  readonly id: string;
  readonly kind: "trace";
  version: number;
  readonly keys: K[];
  readonly replays: Map<string, TraceReplayResult>;
  readonly comparisons: Map<string, CacheTraceComparison>;
}

interface CacheRecord<K, V> {
  readonly id: string;
  readonly kind: "cache";
  readonly cache: CacheInstance<K, V>;
}

interface SimulationRecord {
  readonly id: string;
  readonly kind: "simulation";
  readonly simulation: Simulation;
}

type SolverRecord<K, V> =
  | TraceRecord<K>
  | CacheRecord<K, V>
  | SimulationRecord;

function assertId(id: unknown, name = "id"): asserts id is string {
  if (typeof id !== "string" || id.length === 0) {
    throw new TypeError(`${name} must be a non-empty string`);
  }
}

function materializeKeys<K>(trace: Iterable<K>): K[] {
  if (
    trace === null ||
    trace === undefined ||
    typeof (trace as { [Symbol.iterator]?: unknown })[Symbol.iterator] !==
      "function"
  ) {
    throw new TypeError("trace must be an iterable of cache keys");
  }
  const keys: K[] = [];
  for (const key of trace) {
    assertDefined(key, "trace key");
    keys.push(key);
  }
  return keys;
}

function describeRecord<K, V>(
  record: SolverRecord<K, V>,
): CachingSimulationSolverEntry {
  switch (record.kind) {
    case "trace":
      return {
        id: record.id,
        kind: "trace",
        size: record.keys.length,
        version: record.version,
      };
    case "cache":
      return {
        id: record.id,
        kind: "cache",
        size: record.cache.size,
        policy: record.cache.policy,
        capacity: record.cache.capacity,
      };
    case "simulation":
      return {
        id: record.id,
        kind: "simulation",
        size: record.simulation.size,
        now: record.simulation.now,
      };
  }
}

/**
 * Stateful A15 solver. Owns named request traces, named caches, and named simulations. Trace replay
 * and policy-comparison results are cached per trace version and invalidated when a trace is
 * replaced. Simulations are runtime objects with handler closures and are intentionally omitted
 * from serialization; traces, caches, and container state round-trip.
 */
export class CachingSimulationSolver<K = string, V = unknown>
  extends ContainerBase<CachingSimulationSolverEntry>
{
  private readonly records = new Map<string, SolverRecord<K, V>>();

  constructor() {
    super();
  }

  private requireRecord(id: string): SolverRecord<K, V> {
    assertId(id);
    const record = this.records.get(id);
    if (record === undefined) {
      throw new RangeError(`unknown solver entry ${id}`);
    }
    return record;
  }

  private requireTrace(id: string): TraceRecord<K> {
    const record = this.requireRecord(id);
    if (record.kind !== "trace") {
      throw new RangeError(`solver entry ${id} is not a trace`);
    }
    return record;
  }

  /** O(n): adds a named request trace; duplicate ids throw RangeError. */
  addTrace(id: string, trace: Iterable<K>): this {
    assertId(id);
    if (this.records.has(id)) {
      throw new RangeError(`solver entry ${id} already exists`);
    }
    const keys = materializeKeys(trace);
    this.records.set(id, {
      id,
      kind: "trace",
      version: 1,
      keys,
      replays: new Map(),
      comparisons: new Map(),
    });
    this._size = this.records.size;
    this.touch();
    return this;
  }

  /** O(n): replaces or inserts a named trace; replacement bumps its version and clears caches. */
  setTrace(id: string, trace: Iterable<K>): this {
    assertId(id);
    const keys = materializeKeys(trace);
    const existing = this.records.get(id);
    if (existing === undefined) {
      this.records.set(id, {
        id,
        kind: "trace",
        version: 1,
        keys,
        replays: new Map(),
        comparisons: new Map(),
      });
    } else if (existing.kind !== "trace") {
      throw new RangeError(`solver entry ${id} is not a trace`);
    } else {
      this.records.set(id, {
        id,
        kind: "trace",
        version: existing.version + 1,
        keys,
        replays: new Map(),
        comparisons: new Map(),
      });
    }
    this._size = this.records.size;
    this.touch();
    return this;
  }

  /** O(1): true when a trace with this id exists. */
  hasTrace(id: string): boolean {
    assertId(id);
    return this.records.get(id)?.kind === "trace";
  }

  /** O(n): copy of a named trace's keys, or undefined. */
  getTrace(id: string): K[] | undefined {
    assertId(id);
    const record = this.records.get(id);
    if (record === undefined || record.kind !== "trace") {
      return undefined;
    }
    return [...record.keys];
  }

  /** O(n): copy of a named trace's keys; unknown ids throw RangeError. */
  trace(id: string): K[] {
    const record = this.requireTrace(id);
    return [...record.keys];
  }

  /** O(1): registers a cache under a new id. */
  addCache(id: string, cache: CacheInstance<K, V>): this {
    assertId(id);
    if (this.records.has(id)) {
      throw new RangeError(`solver entry ${id} already exists`);
    }
    if (
      cache === null ||
      typeof cache !== "object" ||
      typeof cache.policy !== "string" ||
      typeof cache.get !== "function" ||
      typeof cache.set !== "function" ||
      typeof cache.validate !== "function"
    ) {
      throw new TypeError("cache must be a cache instance");
    }
    this.records.set(id, { id, kind: "cache", cache });
    this._size = this.records.size;
    this.touch();
    return this;
  }

  /** O(1): creates and registers a named cache. */
  createCache(
    id: string,
    policy: CachePolicy | string,
    options: CreateCacheOptions<K>,
  ): CacheInstance<K, V> {
    assertId(id);
    if (this.records.has(id)) {
      throw new RangeError(`solver entry ${id} already exists`);
    }
    const cache = createCache<K, V>(policy, options);
    this.records.set(id, { id, kind: "cache", cache });
    this._size = this.records.size;
    this.touch();
    return cache;
  }

  /** O(1): true when a cache with this id exists. */
  hasCache(id: string): boolean {
    assertId(id);
    return this.records.get(id)?.kind === "cache";
  }

  /** O(1): a named cache; unknown ids throw RangeError. */
  cache(id: string): CacheInstance<K, V> {
    const record = this.requireRecord(id);
    if (record.kind !== "cache") {
      throw new RangeError(`solver entry ${id} is not a cache`);
    }
    return record.cache;
  }

  /** O(1): a named cache, or undefined. */
  getCache(id: string): CacheInstance<K, V> | undefined {
    assertId(id);
    const record = this.records.get(id);
    return record?.kind === "cache" ? record.cache : undefined;
  }

  /** O(1): registers a simulation under a new id. */
  addSimulation(id: string, simulation: Simulation): this {
    assertId(id);
    if (this.records.has(id)) {
      throw new RangeError(`solver entry ${id} already exists`);
    }
    if (!(simulation instanceof Simulation)) {
      throw new TypeError("simulation must be a Simulation instance");
    }
    this.records.set(id, { id, kind: "simulation", simulation });
    this._size = this.records.size;
    this.touch();
    return this;
  }

  /** O(1): constructs and registers a named simulation. */
  createSimulation(id: string, options?: SimulationOptions): Simulation {
    assertId(id);
    if (this.records.has(id)) {
      throw new RangeError(`solver entry ${id} already exists`);
    }
    const simulation = new Simulation(options);
    this.records.set(id, { id, kind: "simulation", simulation });
    this._size = this.records.size;
    this.touch();
    return simulation;
  }

  /** O(1): true when a simulation with this id exists. */
  hasSimulation(id: string): boolean {
    assertId(id);
    return this.records.get(id)?.kind === "simulation";
  }

  /** O(1): a named simulation; unknown ids throw RangeError. */
  simulation(id: string): Simulation {
    const record = this.requireRecord(id);
    if (record.kind !== "simulation") {
      throw new RangeError(`solver entry ${id} is not a simulation`);
    }
    return record.simulation;
  }

  /** O(1): a named simulation, or undefined. */
  getSimulation(id: string): Simulation | undefined {
    assertId(id);
    const record = this.records.get(id);
    return record?.kind === "simulation" ? record.simulation : undefined;
  }

  private replaySignature(
    options: TraceReplayOptions<K, V>,
  ): string | undefined {
    if (
      options.valueFor !== undefined ||
      options.hash !== undefined ||
      options.equals !== undefined
    ) {
      return undefined;
    }
    const policy = normalizeCachePolicy(options.policy ?? "lru");
    const aging = policy === "lfu"
      ? String(options.lfuAgingInterval ?? 0)
      : "0";
    return `${policy}|${String(options.capacity)}|${aging}`;
  }

  /**
   * Replays a named trace through one policy/capacity. Results are cached by trace version and
   * normalized policy/capacity/aging; custom functions bypass the cache.
   */
  replay(
    id: string,
    options: TraceReplayOptions<K, V>,
  ): TraceReplayResult {
    const record = this.requireTrace(id);
    if (options === null || typeof options !== "object" || Array.isArray(options)) {
      throw new TypeError("trace replay options must be an object");
    }
    const signature = this.replaySignature(options);
    if (signature !== undefined) {
      const cached = record.replays.get(signature);
      if (cached !== undefined) {
        return cached;
      }
    }
    const result = replayTrace<K, V>(record.keys, options);
    if (signature !== undefined) {
      record.replays.set(signature, result);
    }
    return result;
  }

  private comparisonSignature(
    options: CompareCacheOptions<K, V>,
  ): string | undefined {
    if (
      options.valueFor !== undefined ||
      options.hash !== undefined ||
      options.equals !== undefined
    ) {
      return undefined;
    }
    const policies = Array.from(
      options.policies ?? ["lru", "lfu", "arc", "clock"],
      (policy) => normalizeCachePolicy(policy),
    );
    const capacities = [...options.capacities].map((capacity) =>
      String(capacity)
    );
    return `${policies.join(",")}|${capacities.join(",")}|${
      String(options.lfuAgingInterval ?? 0)
    }`;
  }

  /** Replays a named trace across capacities and policies, caching the comparison result. */
  compare(
    id: string,
    options: CompareCacheOptions<K, V>,
  ): CacheTraceComparison {
    const record = this.requireTrace(id);
    if (options === null || typeof options !== "object" || Array.isArray(options)) {
      throw new TypeError("cache comparison options must be an object");
    }
    const signature = this.comparisonSignature(options);
    if (signature !== undefined) {
      const cached = record.comparisons.get(signature);
      if (cached !== undefined) {
        return cached;
      }
    }
    const result = compareCachePolicies<K, V>(record.keys, options);
    if (signature !== undefined) {
      record.comparisons.set(signature, result);
    }
    return result;
  }

  /** Recommends the best policy at one capacity for a named trace. */
  choose(
    id: string,
    options: TraceReplayOptions<K, V> & { policies?: readonly CachePolicy[] },
  ): TraceReplayResult {
    const record = this.requireTrace(id);
    return chooseCachePolicy<K, V>(record.keys, options);
  }

  /** O(1): descriptor for a named trace, cache, or simulation, or undefined. */
  get(id: string): CachingSimulationSolverEntry | undefined {
    assertId(id);
    const record = this.records.get(id);
    return record === undefined ? undefined : describeRecord(record);
  }

  /** O(n): resource ids in insertion order. */
  ids(): string[] {
    return [...this.records.keys()];
  }

  /** O(n): trace ids in insertion order. */
  traceIds(): string[] {
    const result: string[] = [];
    for (const record of this.records.values()) {
      if (record.kind === "trace") {
        result.push(record.id);
      }
    }
    return result;
  }

  /** O(n): cache ids in insertion order. */
  cacheIds(): string[] {
    const result: string[] = [];
    for (const record of this.records.values()) {
      if (record.kind === "cache") {
        result.push(record.id);
      }
    }
    return result;
  }

  /** O(n): simulation ids in insertion order. */
  simulationIds(): string[] {
    const result: string[] = [];
    for (const record of this.records.values()) {
      if (record.kind === "simulation") {
        result.push(record.id);
      }
    }
    return result;
  }

  /** O(1): removes a named trace, cache, or simulation. */
  delete(id: string): boolean {
    assertId(id);
    if (!this.records.delete(id)) {
      return false;
    }
    this._size = this.records.size;
    this.touch();
    return true;
  }

  /** Alias for {@link delete}. */
  remove(id: string): boolean {
    return this.delete(id);
  }

  /** O(n): descriptors in insertion order. */
  override toArray(): CachingSimulationSolverEntry[] {
    return [...this.records.values()].map(describeRecord);
  }

  /** O(n) up front: snapshot iterator. */
  override [Symbol.iterator](): IterableIterator<CachingSimulationSolverEntry> {
    return this.snapshotIterator(this.toArray());
  }

  /** O(1): drops every named resource. */
  override clear(): void {
    this.records.clear();
    this._size = 0;
    this.touch();
  }

  /** O(resources + cached results): validates every trace, cache, simulation, and cached result. */
  override validate(): true | string {
    if (this._size !== this.records.size) {
      return `size ${this._size} does not match resource count ${this.records.size}`;
    }
    for (const [id, record] of this.records) {
      if (record.id !== id || id.length === 0) {
        return "resource id is invalid";
      }
      if (record.kind === "trace") {
        if (!Number.isInteger(record.version) || record.version < 1) {
          return `trace ${id} has an invalid version`;
        }
        if (!Array.isArray(record.keys)) {
          return `trace ${id} does not store a key array`;
        }
        for (const [signature, result] of record.replays) {
          if (signature.length === 0) {
            return `trace ${id} has an empty replay signature`;
          }
          if (result.requests !== record.keys.length) {
            return `trace ${id} replay cache is stale`;
          }
          if (result.hits + result.misses !== result.requests) {
            return `trace ${id} replay counts are inconsistent`;
          }
        }
        for (const result of record.comparisons.values()) {
          if (result.requests !== record.keys.length) {
            return `trace ${id} comparison cache is stale`;
          }
          if (result.bestByCapacity.length !== result.capacities.length) {
            return `trace ${id} comparison best list is inconsistent`;
          }
        }
      } else if (record.kind === "cache") {
        const status = record.cache.validate();
        if (status !== true) {
          return `cache ${id}: ${status}`;
        }
      } else {
        const status = record.simulation.validate();
        if (status !== true) {
          return `simulation ${id}: ${status}`;
        }
      }
    }
    return true;
  }

  /** O(resources + cache sizes): serializes traces and caches in resource order; simulations omitted. */
  override serialize(): string {
    const entries: Array<Record<string, unknown>> = [];
    for (const record of this.records.values()) {
      if (record.kind === "trace") {
        entries.push({
          kind: "trace",
          id: record.id,
          version: record.version,
          keys: record.keys,
        });
      } else if (record.kind === "cache") {
        entries.push({
          kind: "cache",
          id: record.id,
          policy: record.cache.policy,
          state: record.cache.serialize(),
        });
      }
    }
    return serializeRecord("CachingSimulationSolver", { entries });
  }

  /** O(serialized entries): restores traces and caches; simulations are not serialized. */
  static deserialize<K = string, V = unknown>(
    json: unknown,
  ): CachingSimulationSolver<K, V> {
    const payload = parseSerialized(json, "CachingSimulationSolver");
    const entries = readArray(payload, "entries");
    const solver = new CachingSimulationSolver<K, V>();
    for (let index = 0; index < entries.length; index++) {
      const raw = readObject(entries[index], `entries[${index}]`);
      const kind = readString(raw, "kind");
      const id = readString(raw, "id");
      if (id.length === 0) {
        throw new TypeError(`entries[${index}].id must be non-empty`);
      }
      if (solver.records.has(id)) {
        throw new TypeError("serialized solver contains a duplicate id");
      }
      if (kind === "trace") {
        const keysRaw = readArray(raw, "keys");
        const keys: K[] = [];
        for (let keyIndex = 0; keyIndex < keysRaw.length; keyIndex++) {
          keys.push(readValue<K>(keysRaw[keyIndex], `entries[${index}].keys[${keyIndex}]`));
        }
        solver.addTrace(id, keys);
        const version = raw.version === undefined ? 1 : readNumber(raw, "version");
        if (!Number.isInteger(version) || version < 1) {
          throw new TypeError(`entries[${index}].version must be a positive integer`);
        }
        (solver.records.get(id) as TraceRecord<K>).version = version;
      } else if (kind === "cache") {
        const policy = readString(raw, "policy");
        const state = readString(raw, "state");
        let normalized: CachePolicy;
        try {
          normalized = normalizeCachePolicy(policy);
        } catch {
          throw new TypeError(`entries[${index}].policy is invalid`);
        }
        let cache: CacheInstance<K, V>;
        try {
          cache = deserializeCache<K, V>(normalized, state);
        } catch (error) {
          if (error instanceof TypeError) {
            throw error;
          }
          throw new TypeError(
            `Invalid cache payload in entries[${index}]: ${String(error)}`,
          );
        }
        solver.addCache(id, cache);
      } else {
        throw new TypeError(`entries[${index}].kind must be "trace" or "cache"`);
      }
    }
    const status = solver.validate();
    if (status !== true) {
      throw new TypeError(`Invalid CachingSimulationSolver payload: ${status}`);
    }
    return solver;
  }
}

export const CachingSolver = CachingSimulationSolver;
export const SimulationSolver = CachingSimulationSolver;
export const CachingSimulationIndex = CachingSimulationSolver;
