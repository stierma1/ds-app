import { LRUCache } from "./lru-cache.ts";
import { LFUCache } from "./lfu-cache.ts";
import { ARCCache } from "./arc-cache.ts";
import { ClockCache } from "./clock-cache.ts";
import type {
  CacheDeserializeOptions,
  CacheOptions,
  CachePolicy,
  LfuCacheOptions,
} from "./types.ts";

/** Concrete cache instance union returned by {@link createCache}. */
export type CacheInstance<K = string, V = unknown> =
  | LRUCache<K, V>
  | LFUCache<K, V>
  | ARCCache<K, V>
  | ClockCache<K, V>;

/** Options accepted by {@link createCache}; `agingInterval` applies to LFU only. */
export type CreateCacheOptions<K = unknown> =
  | CacheOptions<K>
  | LfuCacheOptions<K>
  | number
  | undefined;

const POLICY_ALIASES: Readonly<Record<string, CachePolicy>> = {
  lru: "lru",
  "least-recently-used": "lru",
  lfu: "lfu",
  "least-frequently-used": "lfu",
  arc: "arc",
  "adaptive-replacement": "arc",
  "adaptive-replacement-cache": "arc",
  clock: "clock",
};

/**
 * O(1): normalizes a policy name or alias (case-insensitive) to one of the four policies.
 * Unknown names throw RangeError.
 */
export function normalizeCachePolicy(policy: unknown): CachePolicy {
  if (typeof policy !== "string") {
    throw new TypeError("policy must be a string");
  }
  const normalized = policy.trim().toLowerCase();
  const resolved = POLICY_ALIASES[normalized];
  if (resolved === undefined) {
    throw new RangeError(`unknown cache policy ${policy}`);
  }
  return resolved;
}

/** O(1): type guard for policy names and aliases accepted by {@link normalizeCachePolicy}. */
export function isCachePolicy(value: unknown): value is CachePolicy {
  return typeof value === "string" &&
    POLICY_ALIASES[value.trim().toLowerCase()] !== undefined;
}

/** O(1): constructs a cache for the named policy. */
export function createCache<K = string, V = unknown>(
  policy: CachePolicy | string,
  options: CreateCacheOptions<K>,
): CacheInstance<K, V> {
  const resolved = normalizeCachePolicy(policy);
  switch (resolved) {
    case "lru":
      return new LRUCache<K, V>(options as CacheOptions<K> | number | undefined);
    case "lfu":
      return new LFUCache<K, V>(options as LfuCacheOptions<K> | number | undefined);
    case "arc":
      return new ARCCache<K, V>(options as CacheOptions<K> | number | undefined);
    case "clock":
      return new ClockCache<K, V>(options as CacheOptions<K> | number | undefined);
  }
}

/** O(n): restores a cache from a serialized payload for the named policy. */
export function deserializeCache<K = string, V = unknown>(
  policy: CachePolicy | string,
  json: unknown,
  options: CacheDeserializeOptions<K> = {},
): CacheInstance<K, V> {
  const resolved = normalizeCachePolicy(policy);
  switch (resolved) {
    case "lru":
      return LRUCache.deserialize<K, V>(json, options);
    case "lfu":
      return LFUCache.deserialize<K, V>(json, options);
    case "arc":
      return ARCCache.deserialize<K, V>(json, options);
    case "clock":
      return ClockCache.deserialize<K, V>(json, options);
  }
}
