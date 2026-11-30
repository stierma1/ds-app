/**
 * SeparateChaining — the module's baseline chained table.
 *
 * Teaching visual: the bucket array itself. Bucket index, the chain that lives there, its length,
 * and a marker on the bucket the last operation touched. The demo hash is deliberately weak
 * (`demoHash`: integer keys keep their low bits) so chains really do form at capacity 8.
 */
import { SeparateChaining } from "@ds/hash-tables/index.ts";
import { defineStructure } from "../../registry/types.ts";
import { renderBars, renderGrid } from "../../viz/index.ts";
import {
  compose,
  DEMO_CAPACITY,
  demoHash,
  deserializeStatic,
  fmt,
  hashOf,
  lastOp,
  loadLine,
  mapMethods,
  readBuckets,
  shortLabel,
} from "./common.ts";
import type { BucketEntry, MapSurface } from "./common.ts";

const SEED_KEYS: readonly number[] = [3, 11, 19, 6, 14, 22, 1];
const MAX_LOAD = 0.9;

/** `key:value → key:value`, so a chain shows both what hashed there and what it holds. */
export function chainWithValues(entries: readonly BucketEntry[]): string {
  if (entries.length === 0) return "—";
  return entries
    .map((entry) => `${shortLabel(entry.key, 8)}:${shortLabel(entry.value, 8)}`)
    .join(" → ");
}

/**
 * Bucket arrays for the chaining family. Reads the live `_buckets` when available; when it is not,
 * `reconstruct` groups `toArray()` by `hash(key) & (capacity - 1)`, which is exact for every
 * subclass whose bucket index is the base hash (SeparateChaining, HashMap, HashSet).
 */
export function chainingBuckets(
  instance: object,
  entries: ReadonlyArray<readonly [unknown, unknown]>,
  capacity: number,
  reconstruct: boolean,
): BucketEntry[][] | null {
  const direct = readBuckets(instance);
  if (direct !== null) return direct;
  if (!reconstruct || capacity <= 0) return null;
  const hash = (key: unknown): number | null => hashOf(instance, key);
  const buckets: BucketEntry[][] = Array.from({ length: capacity }, () => []);
  for (const [key, value] of entries) {
    const value2 = hash(key);
    if (value2 === null) return null;
    const index = value2 & (capacity - 1);
    const bucket = buckets[index];
    if (bucket === undefined) return null;
    bucket.push({ key, value, hash: value2 });
  }
  return buckets;
}

export interface ChainingViewOptions {
  /** Group entries by hash when `_buckets` is unavailable (true for plain chaining). */
  reconstruct?: boolean;
  /** Skip the "bucket load" bar chart. */
  hideBars?: boolean;
  /** Extra line under the caption. */
  hint?: string;
}

/** Shared drawing for SeparateChaining, HashMap, UniversalHashing and the OrderedHashMap. */
export function renderChainingView(
  host: HTMLElement,
  map: MapSurface<unknown, unknown>,
  instance: object,
  options: ChainingViewOptions = {},
): void {
  const capacity = map.capacity;
  const entries = map.toArray();
  const buckets = chainingBuckets(instance, entries, capacity, options.reconstruct !== false);
  const last = lastOp(instance);
  const hash = last === undefined || last.key === undefined ? null : hashOf(instance, last.key);
  const homeBucket = hash === null ? null : hash & (capacity - 1);

  if (buckets === null) {
    compose(host, [
      {
        title: `${loadLine(map.size, capacity, map.loadFactor)} · layout unavailable`,
        render: (parent) =>
          renderGrid(
            parent,
            entries.map(([key, value]) => [shortLabel(key), shortLabel(value)]),
            {
              headers: ["key", "value"],
              caption: "Bucket layout is not readable on this instance; showing the entry list.",
              emptyLabel: "empty table",
            },
          ),
      },
    ]);
    return;
  }

  const rows = buckets.map((bucket, index) => [
    String(index),
    chainWithValues(bucket),
    String(bucket.length),
    homeBucket === index && last !== undefined
      ? `← ${last.op}(${shortLabel(last.key)})`
      : bucket.length === 0
        ? "·"
        : "",
  ]);
  const highlight = homeBucket === null || homeBucket >= buckets.length ? [] : [homeBucket];
  const caption =
    hash === null || last === undefined || last.key === undefined
      ? "bucket = hash(key) & (capacity − 1); run get/set/has to mark the bucket a key hashes to."
      : `${last.op}(${shortLabel(last.key)}) → hash ${hash} → bucket ${hash & (capacity - 1)}` +
        (last.detail === undefined ? "" : ` · ${last.detail}`);

  compose(host, [
    {
      title: `${loadLine(map.size, capacity, map.loadFactor)}${options.hint === undefined ? "" : ` · ${options.hint}`}`,
      render: (parent) =>
        renderGrid(parent, rows, {
          headers: ["bucket", "chain (head → tail)", "n", "last op"],
          caption,
          highlightRows: highlight,
          maxRows: 64,
          emptyLabel: "no buckets allocated",
        }),
    },
    ...(options.hideBars === true
      ? []
      : [
          {
            title: "chain length per bucket",
            render: (parent: HTMLElement) =>
              renderBars(
                parent,
                buckets.map((bucket, index) => ({
                  value: bucket.length,
                  label: String(index),
                  tone:
                    homeBucket === index
                      ? ("hot" as const)
                      : bucket.length > 1
                        ? ("good" as const)
                        : ("normal" as const),
                  caption: `${bucket.length} entr${bucket.length === 1 ? "y" : "ies"}`,
                })),
                { height: 140, caption: "a spike is clustering: several keys sharing one bucket" },
              ),
          },
        ]),
  ]);
}

/**
 * Set a key from the demo domain and describe what happened; used by the seeded factories so the
 * caption starts with the seed recipe visible in the code.
 */
export function seedChaining(map: { set(key: unknown, value: unknown): unknown }): void {
  for (const key of SEED_KEYS) map.set(key, key * 10);
}


/**
 * Metrics every chained adapter shows: capacity, fill, collisions, longest chain, and the bucket
 * the last operation hashed to. Uses the same read-only bucket view as the drawing.
 */
export function chainingMetrics(
  table: MapSurface<unknown, unknown>,
  instance: object = table,
): { label: string; value: string; hint?: string }[] {
  const buckets =
    chainingBuckets(instance, table.toArray(), table.capacity, true) ?? [];
  const longest = buckets.reduce((max, bucket) => Math.max(max, bucket.length), 0);
  const collisions = buckets.reduce((total, bucket) => total + Math.max(0, bucket.length - 1), 0);
  const used = buckets.filter((bucket) => bucket.length > 0).length;
  const op = lastOp(instance);
  const hash = op === undefined || op.key === undefined ? null : hashOf(instance, op.key);
  return [
    { label: "capacity", value: String(table.capacity), hint: "always a power of two" },
    {
      label: "fill ratio",
      value: fmt(table.capacity === 0 ? 0 : table.size / table.capacity, 3),
      hint: "size / capacity",
    },
    {
      label: "max load factor",
      value: fmt(table.loadFactor),
      hint: "the configured ceiling, not the current fill",
    },
    {
      label: "collisions",
      value: String(collisions),
      hint: "entries beyond the first in their bucket",
    },
    { label: "longest chain", value: String(longest) },
    { label: "occupied buckets", value: `${used} / ${table.capacity}` },
    {
      label: "last hash",
      value: hash === null ? "—" : `${hash} → bucket ${hash & (table.capacity - 1)}`,
      hint: "hash & (capacity − 1)",
    },
  ];
}

export const separateChaining = defineStructure<SeparateChaining<unknown, unknown>>({
  meta: {
    id: "separate-chaining",
    name: "SeparateChaining",
    module: "hash-tables",
    phase: 2,
    family: "Chained hash table",
    summary:
      "Hash table backed by an array of buckets, each a plain array of entries; colliding keys are appended to the same chain instead of probing for another slot.",
    useCases:
      "Use separate chaining when deletions dominate and the load factor must be allowed to drift upward: removing an entry splices it out of a short chain, leaving no tombstone to poison later lookups. It is also the right default when keys are large objects that are expensive to re-hash, because each entry caches its 32-bit hash and a lookup only calls equals after a hash match. The trade-off against LinearProbing and RobinHood is memory and locality: every bucket is its own array and every entry its own object, so a chained table touches more cache lines per miss than the packed parallel arrays of the open-addressing family. Conversely, chaining tolerates a load factor at or above 1 without failing, while the probe tables must stay strictly below it. In application code this is the safe general-purpose choice; move to open addressing when the table is small, hot, and keyed by primitives.",
    complexity: [
      { operation: "set", bound: "O(1) expected", note: "O(n) worst when every key shares one chain" },
      { operation: "get / has", bound: "O(1) expected", note: "scans one chain, comparing cached hashes first" },
      { operation: "delete", bound: "O(1) expected", note: "splices the entry out; no tombstone" },
      { operation: "reserve", bound: "O(n + capacity)", note: "entry count, not buckets; never shrinks" },
      { operation: "growth", bound: "O(n + capacity)", note: "doubles once size exceeds capacity × loadFactor" },
      { operation: "keys / values / entries", bound: "O(n + capacity)", note: "snapshot built up front" },
      { operation: "validate", bound: "O(n + capacity)", note: "re-hashes every key" },
    ],
    caveats: [
      "Worst case is O(n) per operation: a poor or adversarial hash that puts every key in one bucket degenerates the table into a linked list.",
      "One array per bucket plus one object per entry costs more memory and has worse locality than the open-addressing tables.",
      "Capacity never shrinks: delete() and clear() keep the bucket arrays, so a table that once grew stays large.",
      "Iteration is a snapshot and throws ConcurrentModificationError if the table is mutated before the iterator is drained.",
    ],
    tags: ["hash table", "chaining", "map", "expected O(1)", "buckets"],
  },

  factory: {
    create: () => {
      const table = new SeparateChaining<unknown, unknown>({
        capacity: DEMO_CAPACITY,
        loadFactor: MAX_LOAD,
        hash: demoHash,
      });
      seedChaining(table);
      return table;
    },
    initialState:
      "7 integer keys at capacity 8, max load 0.90. The demo hash keeps an integer key's low bits, so 3/11/19 all hash to bucket 3 and 6/14/22 to bucket 6 — the chains are the point.",
  },

  methods: mapMethods<unknown, unknown>(),

  statics: [
    deserializeStatic("static deserialize<K, V>(json): SeparateChaining<K, V>", (json) => SeparateChaining.deserialize(json, { hash: demoHash }),
    ),
  ],

  visualizer: {
    view: "Bucket array",
    note: "Reads the table's bucket array directly (read-only): each row is one bucket and its chain in insertion order.",
    render(host, table) {
      renderChainingView(host, table, table, { reconstruct: true });
    },
    dispose(host) {
      host.replaceChildren();
    },
  },

  deriveState: (table) => chainingMetrics(table),
});
