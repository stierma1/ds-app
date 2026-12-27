import { assertDefined } from "../../core/index.ts";
import { createCache, normalizeCachePolicy } from "./caches.ts";
import type { CreateCacheOptions } from "./caches.ts";
import type {
  CachePolicy,
  CacheTraceComparison,
  CompareCacheOptions,
  TraceReplayOptions,
  TraceReplayResult,
} from "./types.ts";

const ALL_POLICIES: readonly CachePolicy[] = ["lru", "lfu", "arc", "clock"];

function readOptions<T extends object>(
  options: T | undefined,
  name: string,
): Record<string, unknown> {
  if (options === undefined) {
    throw new TypeError(`${name} are required`);
  }
  if (options === null || typeof options !== "object" || Array.isArray(options)) {
    throw new TypeError(`${name} must be an object`);
  }
  return options as Record<string, unknown>;
}

function materializeTrace<K>(trace: Iterable<K>): {
  keys: K[];
  uniqueKeys: number;
} {
  if (
    trace === null ||
    trace === undefined ||
    typeof (trace as { [Symbol.iterator]?: unknown })[Symbol.iterator] !==
      "function"
  ) {
    throw new TypeError("trace must be an iterable of cache keys");
  }
  const keys: K[] = [];
  const unique = new Set<K>();
  for (const key of trace) {
    assertDefined(key, "trace key");
    keys.push(key);
    unique.add(key);
  }
  return { keys, uniqueKeys: unique.size };
}

function normalizePolicies(
  policies: readonly CachePolicy[] | undefined,
): CachePolicy[] {
  const source = policies === undefined ? ALL_POLICIES : policies;
  if (
    source === null ||
    typeof source !== "object" ||
    typeof (source as { [Symbol.iterator]?: unknown })[Symbol.iterator] !==
      "function"
  ) {
    throw new TypeError("policies must be an iterable of policy names");
  }
  const result: CachePolicy[] = [];
  for (const policy of source) {
    result.push(normalizeCachePolicy(policy));
  }
  if (result.length === 0) {
    throw new RangeError("policies must be non-empty");
  }
  return result;
}

function normalizeCapacity(value: unknown): number {
  if (typeof value !== "number" || !Number.isInteger(value)) {
    throw new TypeError("capacity must be an integer");
  }
  if (value < 1) {
    throw new RangeError("capacity must be at least 1");
  }
  return value;
}

interface ReplayInternals<K, V> {
  hash?: (key: K) => number;
  equals?: (a: K, b: K) => boolean;
  lfuAgingInterval?: number;
  valueFor?: (key: K, index: number) => V;
}

function replayKeys<K, V>(
  keys: readonly K[],
  uniqueKeys: number,
  policy: CachePolicy,
  capacity: number,
  options: ReplayInternals<K, V>,
): TraceReplayResult {
  if (
    options.valueFor !== undefined &&
    typeof options.valueFor !== "function"
  ) {
    throw new TypeError("valueFor must be a function");
  }
  const cacheOptions: CreateCacheOptions<K> = {
    capacity,
    hash: options.hash,
    equals: options.equals,
  };
  if (policy === "lfu" && options.lfuAgingInterval !== undefined) {
    (cacheOptions as { agingInterval?: number }).agingInterval =
      options.lfuAgingInterval;
  }
  const cache = createCache<K, V>(policy, cacheOptions);
  for (let index = 0; index < keys.length; index++) {
    const key = keys[index] as K;
    const value = options.valueFor === undefined
      ? (key as unknown as V)
      : options.valueFor(key, index);
    if (cache.get(key) === undefined) {
      cache.set(key, value);
    }
  }
  const stats = cache.stats();
  return {
    policy,
    capacity,
    requests: keys.length,
    uniqueKeys,
    hits: stats.hits,
    misses: stats.misses,
    hitRate: stats.hitRate,
    evictions: stats.evictions,
    stats,
  };
}

function internalsFromRaw<K, V>(
  raw: Record<string, unknown>,
): ReplayInternals<K, V> {
  return {
    hash: raw.hash as ((key: K) => number) | undefined,
    equals: raw.equals as ((a: K, b: K) => boolean) | undefined,
    lfuAgingInterval: raw.lfuAgingInterval as number | undefined,
    valueFor: raw.valueFor as ((key: K, index: number) => V) | undefined,
  };
}

/**
 * Replays a request trace through one cache policy at one capacity. A request is a `get`; a miss
 * is filled with a `set` whose value is `valueFor(key, index)` or the key itself. Returns hit
 * counts, hit rate, evictions, and the full cache statistics snapshot.
 */
export function replayTrace<K = string, V = K>(
  trace: Iterable<K>,
  options: TraceReplayOptions<K, V>,
): TraceReplayResult {
  const raw = readOptions(options, "trace replay options");
  const { keys, uniqueKeys } = materializeTrace(trace);
  const capacity = normalizeCapacity(raw.capacity);
  const policy = raw.policy === undefined
    ? "lru"
    : normalizeCachePolicy(raw.policy);
  return replayKeys<K, V>(
    keys,
    uniqueKeys,
    policy,
    capacity,
    internalsFromRaw<K, V>(raw),
  );
}

/**
 * Replays one trace across every requested capacity and policy. The best policy per capacity is
 * the one with the highest hit rate, with ties broken by the order of `policies`.
 */
export function compareCachePolicies<K = string, V = K>(
  trace: Iterable<K>,
  options: CompareCacheOptions<K, V>,
): CacheTraceComparison {
  const raw = readOptions(options, "cache comparison options");
  const { keys, uniqueKeys } = materializeTrace(trace);
  if (
    options.capacities === null ||
    options.capacities === undefined ||
    typeof (options.capacities as { [Symbol.iterator]?: unknown })[Symbol.iterator] !==
      "function"
  ) {
    throw new TypeError("capacities must be an iterable of capacities");
  }
  const capacities: number[] = [];
  for (const capacity of options.capacities) {
    capacities.push(normalizeCapacity(capacity));
  }
  if (capacities.length === 0) {
    throw new RangeError("capacities must be non-empty");
  }
  const policies = normalizePolicies(options.policies);
  const internals = internalsFromRaw<K, V>(raw);
  const results: TraceReplayResult[] = [];
  const bestByCapacity: TraceReplayResult[] = [];
  for (const capacity of capacities) {
    let best: TraceReplayResult | undefined;
    for (const policy of policies) {
      const result = replayKeys<K, V>(
        keys,
        uniqueKeys,
        policy,
        capacity,
        internals,
      );
      results.push(result);
      if (best === undefined || result.hitRate > best.hitRate) {
        best = result;
      }
    }
    bestByCapacity.push(best as TraceReplayResult);
  }
  return {
    requests: keys.length,
    uniqueKeys,
    capacities,
    policies,
    results,
    bestByCapacity,
  };
}

/**
 * Chooses the policy with the highest hit rate at the requested capacity. `policies` defaults to
 * the single `policy` option when provided, otherwise all four policies.
 */
export function chooseCachePolicy<K = string, V = K>(
  trace: Iterable<K>,
  options: TraceReplayOptions<K, V> & { policies?: readonly CachePolicy[] },
): TraceReplayResult {
  const raw = readOptions(options, "policy choice options");
  const capacity = normalizeCapacity(raw.capacity);
  const policies = options.policies !== undefined
    ? normalizePolicies(options.policies)
    : options.policy !== undefined
      ? [normalizeCachePolicy(options.policy)]
      : normalizePolicies(undefined);
  const comparison = compareCachePolicies(trace, {
    capacities: [capacity],
    policies,
    hash: options.hash,
    equals: options.equals,
    lfuAgingInterval: options.lfuAgingInterval,
    valueFor: options.valueFor,
  });
  return comparison.bestByCapacity[0] as TraceReplayResult;
}

export const recommendCachePolicy = chooseCachePolicy;
