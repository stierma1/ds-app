/**
 * UniversalHashing — SeparateChaining whose bucket index comes from a *seeded* multiply-shift hash
 * drawn from a universal family: `(a · (h ^ mix32(seed))) >>> (32 − log2(capacity))`.
 *
 * The teaching point is that the seed picks the member of the family, so a key set that clusters
 * under one seed spreads under another. The drawing shows each stored key's base hash, the
 * multiply-shift result and the bucket it landed in.
 */
import { UniversalHashing, mix32 } from "@ds/hash-tables/index.ts";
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
  readField,
  shortLabel,
} from "./common.ts";
import type { MapSurface } from "./common.ts";
import { chainingBuckets, chainingMetrics, seedChaining } from "./separate-chaining.ts";

const MAX_LOAD = 0.9;

interface UniversalState {
  seed: number;
  multiplier: number;
}

function universalState(instance: object): UniversalState | null {
  const seed = readField(instance, "_seed");
  const multiplier = readField(instance, "_multiplier");
  if (typeof seed !== "number" || typeof multiplier !== "number") return null;
  return { seed, multiplier };
}

/** The class's own bucket index for any key (its hashKey override, re-derived from the seed). */
export function universalBucket(instance: object, key: unknown, capacity: number): number | null {
  const state = universalState(instance);
  if (state === null || capacity <= 0) return null;
  const base = hashOf(instance, key);
  if (base === null) return null;
  const bits = Math.log2(capacity);
  if (bits === 0) return 0;
  return (Math.imul(state.multiplier, base ^ mix32(state.seed)) >>> (32 - bits)) >>> 0;
}

export function renderUniversal(
  host: HTMLElement,
  map: MapSurface<unknown, unknown>,
  instance: object,
): void {
  const capacity = map.capacity;
  const state = universalState(instance);
  const buckets = chainingBuckets(instance, map.toArray(), capacity, false);
  const last = lastOp(instance);
  const lastBucket =
    last === undefined || last.key === undefined ? null : universalBucket(instance, last.key, capacity);

  const header = `${loadLine(map.size, capacity, map.loadFactor)} · seed ${state?.seed ?? "?"} · multiplier a = ${state?.multiplier ?? "?"} (odd, drawn from the seed)`;

  if (buckets === null) {
    compose(host, [
      {
        title: header,
        render: (parent) =>
          renderGrid(
            parent,
            map.toArray().map(([key, value]) => [shortLabel(key), shortLabel(value)]),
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

  const bucketRows = buckets.map((bucket, index) => [
    String(index),
    bucket.length === 0
      ? "—"
      : bucket.map((entry) => `${shortLabel(entry.key, 7)}:${shortLabel(entry.value, 7)}`).join(" → "),
    String(bucket.length),
    lastBucket === index ? `← ${last?.op}(${shortLabel(last?.key)})` : "",
  ]);

  const mappingRows = map.toArray().map(([key]) => {
    const base = hashOf(instance, key);
    const bucket = universalBucket(instance, key, capacity);
    return [
      shortLabel(key),
      base === null ? "—" : String(base),
      state === null ? "—" : String(state.multiplier),
      bucket === null ? "—" : String(bucket),
    ];
  });

  const caption =
    lastBucket === null
      ? "run get/set/has to mark the bucket the seeded hash sends that key to."
      : `${last?.op}(${shortLabel(last?.key)}) → bucket ${lastBucket}${last?.detail === undefined ? "" : ` · ${last.detail}`}`;

  compose(host, [
    {
      title: header,
      render: (parent) =>
        renderGrid(parent, bucketRows, {
          headers: ["bucket", "chain", "n", "last op"],
          caption,
          highlightRows: lastBucket === null ? [] : [lastBucket],
          maxRows: 64,
          emptyLabel: "no buckets",
        }),
    },
    {
      title: "the seeded hash, step by step",
      render: (parent) =>
        renderGrid(
          parent,
          mappingRows.length === 0 ? [["—", "—", "—", "—"]] : mappingRows,
          {
            headers: ["key", "base hash h", "a", "bucket"],
            caption:
              "bucket = (a · (h ^ mix32(seed))) >>> (32 − log2(capacity)). Change the seed and the same keys land in different buckets.",
          },
        ),
    },
    {
      title: "chain length per bucket",
      render: (parent) =>
        renderBars(
          parent,
          buckets.map((bucket, index) => ({
            value: bucket.length,
            label: String(index),
            tone: lastBucket === index ? ("hot" as const) : bucket.length > 1 ? ("good" as const) : ("normal" as const),
          })),
          { height: 120 },
        ),
    },
  ]);
}

export const universalHashing = defineStructure<UniversalHashing<unknown, unknown>>({
  meta: {
    id: "universal-hashing",
    name: "UniversalHashing",
    module: "hash-tables",
    phase: 2,
    family: "Chained hash table (seeded universal family)",
    summary:
      "Chained hash table whose bucket index is a seeded multiply-shift hash from a universal family: (a · (h ^ mix32(seed))) >>> (32 − log2(capacity)), with the odd multiplier a drawn from a PRNG seeded by `seed`.",
    useCases:
      "Universal hashing exists to defend against adversarial keys: instead of one fixed hash, the table picks a member of a universal family at construction, so an input crafted to collide under one multiplier is very unlikely to collide under another. Reach for it when keys may come from an untrusted source — request parameters, user-supplied ids, log fields — and a pathological collision set would turn O(1) lookups into O(n) work. The cost is that the stored hash depends on the capacity, so every rehash must recompute it, and it only keeps log2(capacity) bits, so every entry in a bucket reaches the equals comparison rather than being filtered by a 32-bit hash first. If keys are trusted and the table is hot, SeparateChaining (its base class) is faster per operation. If you need the layout to be reproducible, pin the seed: the demo does exactly that with the structure id's stable hash.",
    complexity: [
      { operation: "set", bound: "O(1) expected", note: "one imul on top of the base hash; worst O(n) on a degenerate chain" },
      { operation: "get / has", bound: "O(1) expected", note: "bucket index is already the low log2(capacity) bits" },
      { operation: "delete", bound: "O(1) expected" },
      { operation: "growth", bound: "O(n + capacity)", note: "doubles; every key is re-hashed because the index depends on capacity" },
      { operation: "reserve", bound: "O(n + capacity)", note: "entry count; never shrinks" },
      { operation: "iteration", bound: "O(n + capacity)", note: "snapshot in bucket order" },
    ],
    caveats: [
      "The multiplier is fixed at construction: a single seed is not a fresh random choice per operation, so an adversary who knows the seed can still target it.",
      "Stored hashes are capacity-dependent, so every rehash recomputes every key's hash — not just its bucket.",
      "Only log2(capacity) bits survive, so the 32-bit hash pre-check never rejects within a bucket: each chain scan calls equals once per entry.",
      "Same memory and locality costs as SeparateChaining: one array per bucket plus one entry object per key.",
    ],
    tags: ["hash table", "universal hashing", "randomized", "seeded", "adversarial keys"],
  },

  factory: {
    create: (ctx) => {
      const table = new UniversalHashing<unknown, unknown>({
        capacity: DEMO_CAPACITY,
        loadFactor: MAX_LOAD,
        hash: demoHash,
        seed: ctx.seed,
      });
      seedChaining(table);
      return table;
    },
    initialState:
      "7 integer keys at capacity 8, max load 0.90, seed = ctx.seed (the structure id's stable hash, shown in the State panel): the seeded multiplier decides every bucket, and the middle grid shows the base hash, multiplier and result for each stored key.",
  },

  methods: mapMethods<unknown, unknown>(),

  statics: [
    deserializeStatic("static deserialize<K, V>(json): UniversalHashing<K, V>", (json) => UniversalHashing.deserialize(json, { hash: demoHash }),
    ),
  ],

  visualizer: {
    view: "Bucket array + seeded hash",
    note: "Reads the bucket array directly (read-only) and re-derives each key's bucket from the stored seed and multiplier, so the hash table in the middle grid is the hash this instance actually uses.",
    render(host, table) {
      renderUniversal(host, table, table);
    },
    dispose(host) {
      host.replaceChildren();
    },
  },

  deriveState: (table) => {
    const state = universalState(table);
    const metrics = chainingMetrics(table);
    return [
      ...metrics,
      { label: "seed", value: state === null ? "—" : String(state.seed), hint: "selects the member of the universal family" },
      { label: "multiplier a", value: state === null ? "—" : String(state.multiplier), hint: "odd, so the multiply-shift keeps all bits" },
      { label: "hash bits", value: fmt(Math.log2(table.capacity)), hint: "log2(capacity) — the whole stored hash" },
    ];
  },
});
