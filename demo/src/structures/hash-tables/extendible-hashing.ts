/**
 * ExtendibleHashing — a directory of 2^globalDepth pointers into buckets of bucketSize entries.
 *
 * The teaching point is the split: the directory doubles only when the bucket that overflowed
 * already uses every directory bit, and several directory slots can share one bucket. So the
 * drawing shows the directory (slot → binary prefix → bucket) and the bucket table side by side.
 */
import { ExtendibleHashing } from "@ds/hash-tables/index.ts";
import { defineStructure } from "../../registry/types.ts";
import { renderGrid } from "../../viz/index.ts";
import {
  compose,
  demoHash,
  deserializeStatic,
  fmt,
  hashOf,
  lastOp,
  mapMethods,
  MAX_DRAW_CAPACITY,
  readField,
  readLayoutRecord,
  shortLabel,
} from "./common.ts";
import type { MapSurface } from "./common.ts";

const SEED_KEYS: readonly number[] = [1, 2, 3, 4, 5, 6];
const INITIAL_CAPACITY = 2;
const BUCKET_SIZE = 2;
const MAX_LOAD = 0.75;

interface ExtendibleBucket {
  localDepth: number;
  entries: Array<{ key: unknown; value: unknown; hash: number }>;
}

interface ExtendibleView {
  globalDepth: number;
  directories: number[];
  buckets: ExtendibleBucket[];
  bucketSize: number;
}

function readExtendible(instance: object, capacity: number): ExtendibleView | null {
  const layout = readLayoutRecord(instance, capacity);
  if (layout === null) return null;
  const globalDepth = layout.globalDepth;
  const rawBuckets = layout.buckets;
  const directory = layout.directory;
  if (typeof globalDepth !== "number" || !Array.isArray(rawBuckets) || !Array.isArray(directory)) {
    return null;
  }
  const buckets: ExtendibleBucket[] = [];
  for (const raw of rawBuckets) {
    if (typeof raw !== "object" || raw === null) return null;
    const record = raw as Record<string, unknown>;
    const localDepth = record.localDepth;
    const rawEntries = record.entries;
    if (typeof localDepth !== "number" || !Array.isArray(rawEntries)) return null;
    const entries: ExtendibleBucket["entries"] = [];
    for (const entry of rawEntries) {
      if (!Array.isArray(entry) || entry.length !== 3) return null;
      entries.push({ key: entry[0], value: entry[1], hash: entry[2] as number });
    }
    buckets.push({ localDepth, entries });
  }
  const directories: number[] = [];
  for (const index of directory) {
    if (typeof index !== "number") return null;
    directories.push(index);
  }
  const configured = readField(instance, "_bucketSize");
  return {
    globalDepth,
    directories,
    buckets,
    bucketSize: typeof configured === "number" ? configured : BUCKET_SIZE,
  };
}

export function renderExtendible(
  host: HTMLElement,
  map: MapSurface<unknown, unknown>,
  instance: object,
): void {
  const capacity = map.capacity;
  const view = readExtendible(instance, capacity);
  if (view === null) {
    compose(host, [
      {
        title: `size ${map.size} · directory not drawn`,
        render: (parent) =>
          renderGrid(
            parent,
            map.toArray().map(([key, value]) => [shortLabel(key), shortLabel(value)]),
            {
              headers: ["key", "value"],
              caption:
                capacity > MAX_DRAW_CAPACITY
                  ? `directory length ${capacity} is too large to enumerate here.`
                  : "This instance does not expose a readable directory layout.",
              emptyLabel: "empty table",
            },
          ),
      },
    ]);
    return;
  }

  const last = lastOp(instance);
  const hash = last === undefined || last.key === undefined ? null : hashOf(instance, last.key);
  const directoryIndex =
    hash === null ? null : hash & (view.directories.length - 1);
  const bucketId = directoryIndex === null ? null : view.directories[directoryIndex] ?? null;
  const shares =
    view.directories.reduce((count, id) => count + (id === bucketId ? 1 : 0), 0);

  const directoryRows = view.directories.map((id, index) => [
    String(index),
    index.toString(2).padStart(Math.max(1, view.globalDepth), "0"),
    `#${id}`,
    directoryIndex === index ? `← ${last?.op}(${shortLabel(last?.key)})` : "",
  ]);

  const bucketRows = view.buckets.map((bucket, index) => [
    `#${index}`,
    String(bucket.localDepth),
    bucket.entries.length === 0
      ? "—"
      : bucket.entries.map((entry) => `${shortLabel(entry.key, 7)}:${shortLabel(entry.value, 7)}`).join(" · "),
    String(bucket.entries.length),
    index === bucketId ? "← last key" : "",
  ]);

  const caption =
    hash === null
      ? "run get/set/has to mark the directory slot a key hashes to and the bucket behind it."
      : `${last?.op}(${shortLabel(last?.key)}) · hash ${hash} · low ${view.globalDepth} bits ${hash & (view.directories.length - 1)} → directory[${directoryIndex}] → bucket #${bucketId} (${shares} directory slot${shares === 1 ? "" : "s"} share it)${last?.detail === undefined ? "" : ` · ${last.detail}`}`;

  compose(host, [
    {
      title: `global depth ${view.globalDepth} → ${view.directories.length} directory slots · ${view.buckets.length} distinct buckets · bucketSize ${view.bucketSize} · size ${map.size}`,
      render: (parent) =>
        renderGrid(parent, directoryRows, {
          headers: ["directory slot", "binary prefix", "bucket", "last key"],
          caption,
          highlightRows: directoryIndex === null ? [] : [directoryIndex],
          maxRows: 64,
          emptyLabel: "empty directory",
        }),
    },
    {
      title: "buckets (localDepth = how many hash bits this bucket really uses)",
      render: (parent) =>
        renderGrid(parent, bucketRows, {
          headers: ["bucket", "localDepth", "entries", "n", "last key"],
          highlightRows: bucketId === null ? [] : [bucketId],
          maxRows: 64,
          emptyLabel: "no buckets",
        }),
    },
    {
      title: "what a split does",
      render: (parent) =>
        renderGrid(
          parent,
          [
            ["full bucket", "if localDepth < globalDepth, split it into two and repoint only its directory slots"],
            ["directory grow", "if localDepth == globalDepth, double the directory first, then split"],
            ["no rehash", "the other buckets are untouched: that is the whole point — a split is O(2^globalDepth), not O(n)"],
            ["merge", "delete() tries to re-merge a bucket with its buddy when the union fits in bucketSize"],
          ],
          { headers: ["case", "behaviour"] },
        ),
    },
  ]);
}

export const extendibleHashing = defineStructure<ExtendibleHashing<unknown, unknown>>({
  meta: {
    id: "extendible-hashing",
    name: "ExtendibleHashing",
    module: "hash-tables",
    phase: 2,
    family: "Extendible hashing (directory + buckets)",
    summary:
      "Extendible hash table: a directory of 2^globalDepth pointers indexed by the low bits of the hash, pointing at buckets of bucketSize entries that split locally instead of triggering a full rehash.",
    useCases:
      "Extendible hashing is what you reach for when a single insert must never stall on a full-table rehash: a bucket that overflows splits into two, and the directory doubles only when that bucket was already using every directory bit, so the worst single insert is O(directory) instead of O(n). That is why it appears in disk-backed and memory-mapped stores, where latency spikes are more expensive than raw throughput, and in hash joins that grow unpredictably. The trade-off against LinearProbing or CuckooHashing is constant-factor overhead: a directory indirection on every lookup, an O(2^globalDepth) directory scan per split and per delete, and a directory that never shrinks. Because several directory slots can point at one bucket, the load factor stored on the instance is ignored — utilisation is a property of the buckets, not of the directory. Choose it when insert latency must be bounded and the directory fits comfortably in memory.",
    complexity: [
      { operation: "get / has", bound: "O(1)", note: "directory index plus a scan of one bucket" },
      { operation: "set", bound: "O(bucketSize) expected", note: "O(2^globalDepth) when the bucket splits" },
      { operation: "split", bound: "O(2^globalDepth)", note: "directory scan; plus a full directory copy if globalDepth grows" },
      { operation: "delete", bound: "O(2^globalDepth)", note: "scans the directory to find the buddy and try a merge" },
      { operation: "reserve", bound: "O(directory)", note: "doubles the directory until it has ceil(capacity / bucketSize) slots" },
      { operation: "iteration", bound: "O(2^globalDepth + n)", note: "walks distinct buckets" },
    ],
    caveats: [
      "Every lookup pays a directory indirection, and every split scans the whole directory — O(2^globalDepth) each time.",
      "The directory only grows: deletes can re-merge buckets but never halve the directory.",
      "loadFactor is stored but ignored; utilisation is per bucket, and a bucket whose keys share the next hash bit grows past bucketSize.",
      "A skewed hash can double the directory repeatedly, and the depth is capped at 30.",
    ],
    tags: ["hash table", "extendible hashing", "directory", "local split", "bounded latency"],
  },

  factory: {
    create: () => {
      const table = new ExtendibleHashing<unknown, unknown>({
        capacity: INITIAL_CAPACITY,
        loadFactor: MAX_LOAD,
        hash: demoHash,
        bucketSize: BUCKET_SIZE,
      });
      for (const key of SEED_KEYS) table.set(key, key * 10);
      return table;
    },
    initialState:
      "6 integer keys starting from a 2-slot directory and bucketSize 2. Directory slots are read as binary low bits; several slots share bucket #1 because its localDepth is 1 while the global depth is 2.",
  },

  methods: mapMethods<unknown, unknown>(),

  statics: [
    deserializeStatic("static deserialize<K, V>(json): ExtendibleHashing<K, V>", (json) => ExtendibleHashing.deserialize(json, { hash: demoHash }),
    ),
  ],

  visualizer: {
    view: "Directory → buckets",
    note: "Draws the real directory and bucket table from serialize(): directory[i] is the bucket id behind that prefix, and a bucket with localDepth < globalDepth is shared by several slots.",
    render(host, table) {
      renderExtendible(host, table, table);
    },
    dispose(host) {
      host.replaceChildren();
    },
  },

  deriveState: (table) => {
    const view = readExtendible(table, table.capacity);
    const last = lastOp(table);
    const hash = last === undefined || last.key === undefined ? null : hashOf(table, last.key);
    const directoryIndex =
      view === null || hash === null ? null : hash & (view.directories.length - 1);
    const bucketId = view === null || directoryIndex === null ? null : view.directories[directoryIndex];
    const occupied = view === null ? 0 : view.buckets.filter((bucket) => bucket.entries.length > 0).length;
    const deepest =
      view === null ? 0 : view.buckets.reduce((max, bucket) => Math.max(max, bucket.localDepth), 0);
    return [
      { label: "globalDepth", value: view === null ? "—" : String(view.globalDepth) },
      { label: "directory slots", value: String(table.capacity), hint: "2^globalDepth; grows by doubling" },
      { label: "distinct buckets", value: view === null ? "—" : String(view.buckets.length) },
      { label: "non-empty buckets", value: String(occupied) },
      { label: "deepest localDepth", value: String(deepest), hint: "a bucket at globalDepth cannot split without doubling the directory" },
      { label: "bucketSize", value: String(view?.bucketSize ?? BUCKET_SIZE) },
      { label: "loadFactor", value: `${fmt(table.loadFactor)} (ignored)`, hint: "stored but not used by extendible hashing" },
      {
        label: "last directory slot",
        value: directoryIndex === null ? "—" : `${directoryIndex} → bucket #${bucketId}`,
      },
    ];
  },
});
