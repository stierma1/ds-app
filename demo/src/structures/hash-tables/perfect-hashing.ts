/**
 * PerfectHashing — static two-level (FKS-style) table built once from a fixed key set.
 *
 * ⚠ The constructor is private: the factory must call `PerfectHashing.build(entries, options)`,
 * and the `build` entry point is exposed again as a static descriptor.
 *
 * The drawing reads the built buckets (read-only): first-level bucket, its second-level slot count
 * s², the multiplier that places its keys, and which slot each key occupies.
 */
import { PerfectHashing, defaultHash, hashString, mix32 } from "@ds/hash-tables/index.ts";
import { arg, defineStructure, optArg } from "../../registry/types.ts";
import type { MethodDescriptor } from "../../registry/types.ts";
import { renderGrid } from "../../viz/index.ts";
import {
  compose,
  deserializeStatic,
  fmt,
  lastOp,
  readField,
  readHashFn,
  recordOp,
  shortLabel,
} from "./common.ts";

const SEED_ENTRIES: ReadonlyArray<readonly [number, string]> = [
  [1, "uno"],
  [2, "dos"],
  [3, "tres"],
  [4, "cuatro"],
  [5, "cinco"],
  [6, "seis"],
];

/**
 * The class mixes the *user* hash with its structural default hash:
 * `mix32(userHash(key) ^ defaultHash(key))`. With no `hash` option both sides are defaultHash, the
 * XOR is always 0 and every key hashes to 0 — one first-level bucket, overflow for everything. So
 * the demo supplies an independent hash of the key.
 */
function perfectDemoHash(key: unknown): number {
  return hashString(String(key));
}

/** True when some bucket fell back to its linear overflow list. */
function hasOverflow(table: object): boolean {
  const view = readPerfect(table);
  return view === null || view.buckets.some((bucket) => bucket.overflow.length > 0);
}

/**
 * A perfect layout depends on the seed: with `firstSize` equal to the key count, a first-level
 * collision between two keys can be impossible to separate with any multiplier (their hashes agree
 * modulo s²). So the factory keeps ctx.seed when it resolves every bucket and otherwise pins the
 * first seed from a short verified list. Deterministic either way, and announced in the State
 * panel.
 */
const FALLBACK_SEEDS: readonly number[] = [2, 9, 5, 42];

function buildPerfect(seed: number): PerfectHashing<unknown, unknown> {
  const entries = SEED_ENTRIES.map(([key, value]) => [key, value] as const);
  for (const candidate of [seed, ...FALLBACK_SEEDS]) {
    const table = PerfectHashing.build<unknown, unknown>(entries, {
      seed: candidate,
      hash: perfectDemoHash,
    });
    if (!hasOverflow(table)) return table;
  }
  return PerfectHashing.build<unknown, unknown>(entries, { seed, hash: perfectDemoHash });
}

interface PerfectBucketView {
  index: number;
  size: number;
  slots: Array<{ key: unknown; value: unknown } | null>;
  overflow: Array<{ key: unknown; value: unknown }>;
  multiplier: number;
}

interface PerfectView {
  firstSize: number;
  firstMultiplier: number;
  buckets: PerfectBucketView[];
}

function readPerfect(instance: object): PerfectView | null {
  const raw = readField(instance, "_buckets");
  const firstSize = readField(instance, "_firstSize");
  const firstMultiplier = readField(instance, "_firstMultiplier");
  if (!Array.isArray(raw) || typeof firstSize !== "number") return null;
  const buckets: PerfectBucketView[] = [];
  raw.forEach((entry, index) => {
    if (typeof entry !== "object" || entry === null) return;
    const record = entry as Record<string, unknown>;
    const slots = record.slots;
    const overflow = record.overflow;
    if (!Array.isArray(slots) || !Array.isArray(overflow)) return;
    const slotViews: Array<{ key: unknown; value: unknown } | null> = slots.map((slot) =>
      typeof slot === "object" && slot !== null
        ? { key: (slot as Record<string, unknown>).key, value: (slot as Record<string, unknown>).value }
        : null,
    );
    buckets.push({
      index,
      size: typeof record.size === "number" ? record.size : 0,
      slots: slotViews,
      overflow: overflow.map((slot) => {
        const record2 = slot as Record<string, unknown>;
        return { key: record2.key, value: record2.value };
      }),
      multiplier: typeof record.multiplier === "number" ? record.multiplier : 1,
    });
  });
  return {
    firstSize,
    firstMultiplier: typeof firstMultiplier === "number" ? firstMultiplier : 1,
    buckets,
  };
}

/**
 * The class's own key hash: mix32(userHash ^ defaultHash(key)). `_hash` holds the user hash, so
 * this re-derives the exact value the instance stored.
 */
function perfectHash(instance: object, key: unknown): number | null {
  const user = readHashFn(instance);
  if (user === null) return null;
  try {
    return mix32((user(key) >>> 0) ^ defaultHash(key)) >>> 0;
  } catch {
    try {
      return user(key) >>> 0;
    } catch {
      return null;
    }
  }
}

function readSeed(instance: object): number | string {
  const seed = readField(instance, "_seed");
  return typeof seed === "number" ? seed : "—";
}

function perfectBucketOf(view: PerfectView, hash: number): number {
  return (Math.imul(view.firstMultiplier, hash) >>> 0) % view.firstSize;
}

function perfectSlotOf(bucket: PerfectBucketView, hash: number): number | null {
  if (bucket.slots.length === 0) return null;
  return (Math.imul(bucket.multiplier, hash) >>> 0) % bucket.slots.length;
}

export function renderPerfect(host: HTMLElement, instance: object): void {
  const view = readPerfect(instance);
  if (view === null) {
    compose(host, [
      {
        title: "two-level layout not readable · showing content",
        render: (parent) =>
          renderGrid(
            parent,
            (instance as { toArray(): Array<[unknown, unknown]> })
              .toArray()
              .map(([key, value]) => [shortLabel(key), shortLabel(value)]),
            {
              headers: ["key", "value"],
              caption: "The built slot layout is not exposed on this instance.",
              emptyLabel: "empty table",
            },
          ),
      },
    ]);
    return;
  }

  const last = lastOp(instance);
  const hash =
    last === undefined || last.key === undefined ? null : perfectHash(instance, last.key);
  const bucketIndex = hash === null ? null : perfectBucketOf(view, hash);
  const bucket = bucketIndex === null ? null : view.buckets[bucketIndex] ?? null;
  const slot = bucket === null || hash === null ? null : perfectSlotOf(bucket, hash);
  const hit =
    bucket === null || slot === null
      ? null
      : bucket.slots[slot] !== null && Object.is(bucket.slots[slot]?.key, last?.key)
        ? "slot"
        : bucket.overflow.some((entry) => Object.is(entry.key, last?.key))
          ? "overflow"
          : "miss";

  const rows = view.buckets.map((item) => [
    `#${item.index}`,
    String(item.size),
    String(item.slots.length),
    String(item.multiplier),
    item.slots
      .map((slotEntry, index) => (slotEntry === null ? null : `${index}:${shortLabel(slotEntry.key, 7)}`))
      .filter((text): text is string => text !== null)
      .join(" ") || "—",
    item.overflow.length === 0 ? "—" : item.overflow.map((entry) => shortLabel(entry.key)).join(" "),
  ]);

  const occupied = view.buckets.filter((item) => item.size > 0).length;
  const totalSlots = view.buckets.reduce((sum, item) => sum + item.slots.length, 0);
  const overflow = view.buckets.reduce((sum, item) => sum + item.overflow.length, 0);

  const caption =
    hash === null
      ? "run get/has to highlight the first-level bucket and the second-level slot a key resolves to."
      : `${last?.op}(${shortLabel(last?.key)}) · hash ${hash} · bucket #${bucketIndex} · slot ${slot ?? "—"} · ${hit} (one multiply-mod per level, no collision search)`;

  compose(host, [
    {
      title: `first level: ${view.firstSize} buckets (multiplier a1 = ${view.firstMultiplier}) · ${occupied} occupied · ${totalSlots} second-level slots · ${overflow} overflow entr${overflow === 1 ? "y" : "ies"}`,
      render: (parent) =>
        renderGrid(parent, rows, {
          headers: ["bucket", "size s", "slots s²", "multiplier", "key → slot", "overflow"],
          caption,
          highlightRows: bucketIndex === null ? [] : [bucketIndex],
          maxRows: 64,
          emptyLabel: "not built",
        }),
    },
    {
      title: "why lookups are O(1) worst case",
      render: (parent) =>
        renderGrid(
          parent,
          [
            ["level 1", "a1 · h mod n picks a bucket; the bucket has at most s keys"],
            ["level 2", "a2 · h mod s² picks a slot inside that bucket"],
            ["no probing", "the multiplier was searched for at build time until the s keys hit distinct slots — so a lookup is two multiply-mods and one equals"],
            ["fallback", "if no multiplier resolves a bucket (or s > 500) its keys live in a linear overflow list, and lookups there are O(s)"],
          ],
          { headers: ["stage", "guarantee"] },
        ),
    },
  ]);
}

const iteratorNote =
  "Snapshot iterator: it copies toArray() (which scans every second-level slot, empty ones included) before yielding.";

const perfectMethods: readonly MethodDescriptor<PerfectHashing<unknown, unknown>>[] = [
  {
    name: "get",
    signature: "get(key: K): V | undefined",
    doc: "Return the value for a key with two multiply-mod steps, or undefined when it is not in the built set.",
    params: [
      {
        name: "key",
        type: "K",
        required: true,
        kind: "value",
        placeholder: "3",
        description: "JSON is parsed, so 3 is a number and three is a string.",
      },
    ],
    invoke: (table, args) => {
      const key = arg(args, 0, "key");
      recordOp(table, { op: "get", key });
      return table.get(key);
    },
  },
  {
    name: "has",
    signature: "has(key: K): boolean",
    doc: "Membership test; the same perfect-hash lookup as get().",
    params: [
      {
        name: "key",
        type: "K",
        required: true,
        kind: "value",
        placeholder: "3",
        description: "Key to test.",
      },
    ],
    invoke: (table, args) => {
      const key = arg(args, 0, "key");
      recordOp(table, { op: "has", key });
      return table.has(key);
    },
    resultKind: "boolean",
  },
  {
    name: "clear",
    signature: "clear(): void",
    doc: "Drop every bucket; the table must be rebuilt with build() to be useful again.",
    invoke: (table) => {
      recordOp(table, { op: "clear" });
      return table.clear();
    },
    resultKind: "void",
    mutates: true,
    note: "There is no set/delete: a perfect hash is built once for a fixed key set.",
  },
  {
    name: "keys",
    signature: "keys(): IterableIterator<K>",
    doc: "Snapshot iterator over the keys in slot order.",
    invoke: (table) => table.keys(),
    resultKind: "iterator",
    note: iteratorNote,
  },
  {
    name: "values",
    signature: "values(): IterableIterator<V>",
    doc: "Snapshot iterator over the values in slot order.",
    invoke: (table) => table.values(),
    resultKind: "iterator",
    note: iteratorNote,
  },
  {
    name: "entries",
    signature: "entries(): IterableIterator<[K, V]>",
    doc: "Snapshot iterator over the stored pairs.",
    invoke: (table) => table.entries(),
    resultKind: "iterator",
    note: iteratorNote,
  },
  {
    name: "toArray",
    signature: "toArray(): Array<[K, V]>",
    doc: "Fresh array of every stored pair, scanned bucket by bucket.",
    invoke: (table) => table.toArray(),
    resultKind: "entries",
  },
  {
    name: "isEmpty",
    signature: "isEmpty(): boolean",
    doc: "Return true when no key is stored.",
    invoke: (table) => table.isEmpty(),
    resultKind: "boolean",
  },
  {
    name: "validate",
    signature: "validate(): true | string",
    doc: "Check size, slot counts and that every key sits in the slot its multiplier picks.",
    invoke: (table) => table.validate(),
  },
  {
    name: "serialize",
    signature: "serialize(): string",
    doc: "JSON record with the seed and entries; the layout is rebuilt on deserialize.",
    invoke: (table) => table.serialize(),
    resultKind: "string",
  },
  {
    name: "[Symbol.iterator]()",
    signature: "[Symbol.iterator](): IterableIterator<[K, V]>",
    doc: "Iterate the stored pairs; an alias for entries().",
    invoke: (table) => table[Symbol.iterator](),
    resultKind: "iterator",
    note: iteratorNote,
  },
];

export const perfectHashing = defineStructure<PerfectHashing<unknown, unknown>>({
  meta: {
    id: "perfect-hashing",
    name: "PerfectHashing",
    module: "hash-tables",
    phase: 2,
    family: "Static perfect hash (FKS two-level)",
    summary:
      "Static two-level perfect hash table built once from a fixed key set: a seeded first-level multiplier picks one of n buckets, and each bucket's own multiplier places its s keys collision-free in s² slots.",
    useCases:
      "Perfect hashing is the right tool when the key set is known up front and lookups must have a real worst-case guarantee rather than an expected one: two multiply-mod steps and a single equality check, with no probing, no chains and no cache-hostile scan. Typical uses are compiler and interpreter tables for keywords and opcodes, protocol field dictionaries, and read-only dictionaries shipped inside a binary or a serialized asset. The trade-off is that the build is the product: it must see every key, it pays O(n) expected time and space, and a bucket whose keys cannot be separated falls back to a linear overflow list. It is immutable apart from clear(), so anything that changes needs HashMap instead. Build it after the key set is frozen — the demo does exactly that — and prefer a plain map when inserts or deletes are part of the workload.",
    complexity: [
      { operation: "get / has", bound: "O(1) worst", note: "two multiply-mods plus one equals; O(s) for an overflow bucket" },
      { operation: "build", bound: "O(n) expected", note: "dedupe, then search a collision-free multiplier per bucket" },
      { operation: "space", bound: "O(n) expected", note: "sum of s² second-level slots; one skewed first-level bucket can take up to 250,000 slots" },
      { operation: "clear", bound: "O(1)", note: "drops every bucket; rebuild with build()" },
      { operation: "toArray / iteration", bound: "O(total slots)", note: "scans empty slots too, so it is ≥ O(n)" },
      { operation: "set / delete", bound: "unsupported", note: "a perfect hash is immutable after build()" },
    ],
    caveats: [
      "Needs the full key set up front: there is no set(), delete() or reserve(), only build() and clear().",
      "Build time and space are expected O(n) but a bad first-level split can allocate a very large second-level array for one bucket.",
      "A bucket that no multiplier can resolve (or that holds more than 500 keys) falls back to a linear overflow list, so its lookups are O(s). Two keys whose hashes agree modulo s² can never be separated by any multiplier, which is why a 2-key bucket overflows whenever their hashes agree mod 4.",
      "Sharp edge in the built-in hash: hashKey mixes the user hash with the structural default hash. With no `hash` option both sides are defaultHash, the XOR is always zero, and every key lands in first-level bucket 0 — always pass a hash function.",
      "The constructor is private: always create instances through PerfectHashing.build(entries, options).",
    ],
    tags: ["hash table", "perfect hashing", "FKS", "static", "worst-case O(1)"],
  },

  factory: {
    create: (ctx) => buildPerfect(ctx.seed),
    initialState:
      "Built once from 6 fixed integer keys (1…6) with hash = hashString(String(key)) and seed = ctx.seed (falling back to a short verified list if that seed would leave a bucket with an overflow list; the seed in use is shown in the State panel). The constructor is private: the factory calls PerfectHashing.build(entries, options).",
  },

  methods: perfectMethods,

  statics: [
    {
      name: "build",
      signature: "static build<K, V>(entries: Iterable<[K, V]>, options?): PerfectHashing<K, V>",
      doc: "The only way to construct a perfect hash: dedupe the pairs, then search a collision-free multiplier for every first-level bucket.",
      params: [
        {
          name: "entries",
          type: "Array<[K, V]>",
          required: true,
          kind: "json",
          placeholder: '[[1, "uno"], [2, "dos"], [3, "tres"]]',
          description: "JSON array of [key, value] pairs. Duplicate keys are deduplicated through a HashMap.",
        },
        {
          name: "seed",
          type: "number",
          required: false,
          kind: "integer",
          default: "undefined",
          placeholder: "(optional)",
          description: "Integer seed for the multiplier search; the same seed reproduces the same layout.",
        },
      ],
      invoke: (args) => {
        const pairs = arg<Array<[unknown, unknown]>>(args, 0, "entries");
        const seed = optArg<number>(args, 1);
        return PerfectHashing.build(pairs.map((pair) => [pair[0], pair[1]] as const), {
          ...(seed === undefined ? {} : { seed }),
        });
      },
      returnsInstance: true,
    },
    deserializeStatic(
      "static deserialize<K, V>(json, options?): PerfectHashing<K, V>",
      (json) => PerfectHashing.deserialize(json, { hash: perfectDemoHash }),
    ),
  ],

  visualizer: {
    view: "Two-level buckets",
    note: "Reads the built first-level buckets and their second-level slot arrays (read-only): every key is shown in the exact slot its bucket multiplier picks.",
    render(host, table) {
      renderPerfect(host, table);
    },
    dispose(host) {
      host.replaceChildren();
    },
  },

  deriveState: (table) => {
    const view = readPerfect(table);
    const last = lastOp(table);
    const hash =
      last === undefined || last.key === undefined ? null : perfectHash(table, last.key);
    const bucketIndex = view === null || hash === null ? null : perfectBucketOf(view, hash);
    const bucket = view === null || bucketIndex === null ? null : view.buckets[bucketIndex] ?? null;
    const totalSlots = view === null ? 0 : view.buckets.reduce((sum, item) => sum + item.slots.length, 0);
    const occupied = view === null ? 0 : view.buckets.filter((item) => item.size > 0).length;
    const overflow = view === null ? 0 : view.buckets.reduce((sum, item) => sum + item.overflow.length, 0);
    return [
      { label: "first-level buckets", value: view === null ? "—" : String(view.firstSize), hint: "one per distinct key" },
      {
        label: "first multiplier a1",
        value: view === null ? "—" : String(view.firstMultiplier),
        hint: "(a1 · h) mod n",
      },
      { label: "occupied buckets", value: String(occupied) },
      { label: "second-level slots", value: String(totalSlots), hint: "sum of s² over every bucket" },
      { label: "overflow entries", value: String(overflow), hint: "buckets that no multiplier could separate" },
      { label: "load in slots", value: fmt(totalSlots === 0 ? 0 : table.size / totalSlots, 3) },
      {
        label: "last key",
        value:
          hash === null
            ? "—"
            : `hash ${hash} → bucket #${bucketIndex} → slot ${bucket === null ? "—" : (perfectSlotOf(bucket, hash) ?? "—")}`,
      },
    ];
  },
});
