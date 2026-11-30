/**
 * CuckooHashing — bucketized cuckoo hashing with two tables and a stash.
 *
 * Every key lives in one of exactly two buckets, so a lookup inspects at most 2 × bucketSize
 * entries. The drawing shows both bucket arrays, the stash, and the two candidate buckets of the
 * last key; a `set` reports how many existing entries had to move (the kick chain).
 */
import { CuckooHashing, mix32 } from "@ds/hash-tables/index.ts";
import { defineStructure, arg } from "../../registry/types.ts";
import { renderGrid } from "../../viz/index.ts";
import {
  compose,
  demoHash,
  deserializeStatic,
  fmt,
  hashOf,
  lastOp,
  loadLine,
  mapMethods,
  MAX_DRAW_CAPACITY,
  readField,
  readLayoutRecord,
  recordOp,
  shortLabel,
} from "./common.ts";
import type { MapSurface } from "./common.ts";

const SEED_KEYS: readonly number[] = [1, 5, 9, 13, 2, 6, 10, 14];
const BUCKET_CAPACITY = 4;
const BUCKET_SIZE = 2;
const MAX_KICKS = 500;
const MAX_LOAD = 0.75;

interface CuckooBucket {
  entries: Array<{ key: unknown; value: unknown; hash: number }>;
}

interface CuckooView {
  table1: CuckooBucket[];
  table2: CuckooBucket[];
  stash: Array<{ key: unknown; value: unknown; hash: number }>;
  bucketSize: number;
}

function readCuckoo(instance: object, capacity: number): CuckooView | null {
  const layout = readLayoutRecord(instance, capacity);
  if (layout === null) return null;
  const table1 = layout.table1;
  const table2 = layout.table2;
  const stash = layout.stash;
  if (!Array.isArray(table1) || !Array.isArray(table2) || !Array.isArray(stash)) return null;
  const parseBuckets = (raw: unknown[]): CuckooBucket[] | null => {
    const buckets: CuckooBucket[] = [];
    for (const bucket of raw) {
      if (!Array.isArray(bucket)) return null;
      const entries: CuckooBucket["entries"] = [];
      for (const entry of bucket) {
        if (!Array.isArray(entry) || entry.length !== 3) return null;
        entries.push({ key: entry[0], value: entry[1], hash: entry[2] as number });
      }
      buckets.push({ entries });
    }
    return buckets;
  };
  const first = parseBuckets(table1);
  const second = parseBuckets(table2);
  if (first === null || second === null) return null;
  const stashEntries: CuckooView["stash"] = [];
  for (const entry of stash) {
    if (!Array.isArray(entry) || entry.length !== 3) return null;
    stashEntries.push({ key: entry[0], value: entry[1], hash: entry[2] as number });
  }
  const configured = readField(instance, "_bucketSize");
  return {
    table1: first,
    table2: second,
    stash: stashEntries,
    bucketSize: typeof configured === "number" ? configured : BUCKET_SIZE,
  };
}

/** The two bucket indices the class derives from one hash. */
export function cuckooIndices(hash: number, capacity: number): { first: number; second: number } {
  const mask = capacity - 1;
  const first = hash & mask;
  let second = mix32(hash ^ 0x9e3779b9) & mask;
  if (second === first && capacity > 1) second = (first ^ 1) & mask;
  return { first, second };
}

/** `key:value` list for one bucket. */
function bucketText(bucket: CuckooBucket | undefined): string {
  if (bucket === undefined || bucket.entries.length === 0) return "—";
  return bucket.entries
    .map((entry) => `${shortLabel(entry.key, 7)}:${shortLabel(entry.value, 7)}`)
    .join(" · ");
}

function placementMap(instance: object, capacity: number): Map<unknown, string> {
  const view = readCuckoo(instance, capacity);
  const placement = new Map<unknown, string>();
  if (view === null) return placement;
  view.table1.forEach((bucket, index) => {
    for (const entry of bucket.entries) placement.set(entry.key, `T1/${index}`);
  });
  view.table2.forEach((bucket, index) => {
    for (const entry of bucket.entries) placement.set(entry.key, `T2/${index}`);
  });
  return placement;
}

export function renderCuckoo(
  host: HTMLElement,
  map: MapSurface<unknown, unknown>,
  instance: object,
): void {
  const capacity = map.capacity;
  const view = readCuckoo(instance, capacity);
  if (view === null) {
    compose(host, [
      {
        title: `${loadLine(map.size, capacity * 2 * BUCKET_SIZE, map.loadFactor)} · layout not drawn`,
        render: (parent) =>
          renderGrid(
            parent,
            map.toArray().map(([key, value]) => [shortLabel(key), shortLabel(value)]),
            {
              headers: ["key", "value"],
              caption:
                capacity > MAX_DRAW_CAPACITY
                  ? `capacity ${capacity} buckets is too large to enumerate here.`
                  : "This instance does not expose a readable bucket layout.",
              emptyLabel: "empty table",
            },
          ),
      },
    ]);
    return;
  }

  const last = lastOp(instance);
  const hash = last === undefined || last.key === undefined ? null : hashOf(instance, last.key);
  const indices = hash === null ? null : cuckooIndices(hash, capacity);
  const startTable = hash === null ? null : (hash & 1) === 1 ? 2 : 1;
  const located =
    hash === null || last?.key === undefined
      ? null
      : view.table1.some((bucket) => bucket.entries.some((entry) => entry.hash === hash && Object.is(entry.key, last.key)))
        ? "table 1"
        : view.table2.some((bucket) => bucket.entries.some((entry) => entry.hash === hash && Object.is(entry.key, last.key)))
          ? "table 2"
          : view.stash.some((entry) => entry.hash === hash && Object.is(entry.key, last.key))
            ? "stash"
            : "absent";

  const rowsFor = (buckets: CuckooBucket[], table: 1 | 2) =>
    buckets.map((bucket, index) => [
      String(index),
      bucketText(bucket),
      String(bucket.entries.length),
      indices !== null && (table === 1 ? indices.first : indices.second) === index
        ? `← candidate (${table === 1 ? "first" : "second"})`
        : "",
    ]);

  const totalSlots = capacity * 2 * BUCKET_SIZE;
  const caption =
    hash === null
      ? "run get/set/has to mark a key's two candidate buckets (first = hash & mask, second = mix32(hash ^ 0x9e3779b9) & mask)."
      : `${last?.op}(${shortLabel(last?.key)}) · hash ${hash} · candidates ${indices?.first} (T1) and ${indices?.second} (T2) · insert starts in table ${startTable} · found in ${located}${last?.detail === undefined ? "" : ` · ${last.detail}`}`;

  compose(host, [
    {
      title: `${loadLine(map.size, totalSlots, map.loadFactor)} · ${capacity} buckets per table × ${BUCKET_SIZE} slots · stash ${view.stash.length}`,
      render: (parent) =>
        renderGrid(parent, rowsFor(view.table1, 1), {
          headers: ["bucket", "table 1 entries", "n", "last key"],
          caption,
          highlightRows:
            indices === null ? [] : view.table1.map((_, index) => index).filter((index) => index === indices.first),
          maxRows: 64,
          emptyLabel: "no buckets",
        }),
    },
    {
      render: (parent) =>
        renderGrid(parent, rowsFor(view.table2, 2), {
          headers: ["bucket", "table 2 entries", "n", "last key"],
          highlightRows:
            indices === null ? [] : view.table2.map((_, index) => index).filter((index) => index === indices.second),
          maxRows: 64,
          emptyLabel: "no buckets",
        }),
    },
    {
      title: `stash (${view.stash.length} entr${view.stash.length === 1 ? "y" : "ies"}; scanned linearly by every lookup)`,
      render: (parent) =>
        renderGrid(
          parent,
          view.stash.length === 0
            ? [["—", "empty", "no insert ran out of kicks"]]
            : view.stash.map((entry, index) => [
                String(index),
                `${shortLabel(entry.key)}:${shortLabel(entry.value)}`,
                String(entry.hash & (capacity - 1)),
              ]),
          {
            headers: ["stash", "entry", "home"],
            caption:
              "an entry lands here only after maxKicks displacements failed; it then adds one linear comparison to every later lookup",
          },
        ),
    },
  ]);
}

/** mapMethods with a `set` that measures how many entries the kick loop moved. */
function cuckooMethods(): ReturnType<typeof mapMethods<unknown, unknown>> {
  return mapMethods<unknown, unknown>().map((method) => {
    if (method.name !== "set") return method;
    return {
      ...method,
      invoke: (map: MapSurface<unknown, unknown>, args: readonly unknown[]) => {
        const key = arg(args, 0, "key");
        const value = arg(args, 1, "value");
        const before = placementMap(map, map.capacity);
        const result = map.set(key, value);
        const after = placementMap(map, map.capacity);
        let moved = 0;
        for (const [entryKey, where] of after) {
          const previous = before.get(entryKey);
          if (previous !== undefined && previous !== where) moved += 1;
        }
        recordOp(map, {
          op: "set",
          key,
          value,
          detail:
            moved === 0
              ? "placed without displacing anything"
              : `${moved} existing entr${moved === 1 ? "y" : "ies"} kicked to another bucket`,
        });
        return result;
      },
    };
  });
}

export const cuckooHashing = defineStructure<CuckooHashing<unknown, unknown>>({
  meta: {
    id: "cuckoo-hashing",
    name: "CuckooHashing",
    module: "hash-tables",
    phase: 2,
    family: "Cuckoo hashing (two tables + stash)",
    summary:
      "Bucketized cuckoo hash table: two bucket arrays of bucketSize slots each, every key in one of exactly two candidate buckets, and an insert that displaces a victim into its other bucket until a free slot appears.",
    useCases:
      "Cuckoo hashing is the choice when worst-case lookup latency matters more than throughput: get/has/delete touch only two buckets of bucketSize entries plus a small stash, so a lookup is O(1) regardless of how many keys the table holds. That makes it a good fit for network forwarding tables, caches and any read-mostly index with a hard latency budget. Its insert is the interesting part — it kicks a victim into its alternate bucket, repeating up to maxKicks times, and if the chain never terminates it parks the entry in a linear stash rather than rehashing. The trade-offs against open addressing are a fixed load ceiling (about 0.95 with bucketSize 4) and a rebuild of every entry when growth is finally needed; against chaining, the stash is the weak point because every lookup scans it. Choose cuckoo hashing when lookups must be bounded and the key set is stable enough that expensive rebuilds are rare.",
    complexity: [
      { operation: "get / has", bound: "O(1) worst", note: "at most 2 × bucketSize comparisons plus the stash scan" },
      { operation: "set", bound: "O(1) expected", note: "up to maxKicks displacements; O(n) when the table doubles" },
      { operation: "delete", bound: "O(bucketSize + stash)", note: "indexOf + splice in one bucket" },
      { operation: "growth", bound: "O(n) expected", note: "O(n × maxKicks) worst; re-inserts every entry" },
      { operation: "reserve", bound: "O(n + capacity)", note: "sizes each table to capacity / loadFactor buckets" },
      { operation: "iteration", bound: "O(n + capacity)", note: "table 1, then table 2, then the stash" },
    ],
    caveats: [
      "Fixed load ceiling: with two buckets of four slots, inserts start returning false or stashing entries near 0.95 load.",
      "A failed kick chain parks an entry in the stash, and every later lookup then scans the stash linearly.",
      "Both bucket indices come from one 32-bit hash, so keys that collide before a rebuild keep colliding after it.",
      "There is no ordering at all, and iteration walks two tables plus the stash in storage order.",
    ],
    tags: ["hash table", "cuckoo hashing", "worst-case O(1)", "stash", "two tables"],
  },

  factory: {
    create: () => {
      const table = new CuckooHashing<unknown, unknown>({
        capacity: BUCKET_CAPACITY,
        loadFactor: MAX_LOAD,
        hash: demoHash,
        bucketSize: BUCKET_SIZE,
        maxKicks: MAX_KICKS,
      });
      for (const key of SEED_KEYS) table.set(key, key * 10);
      return table;
    },
    initialState:
      "8 integer keys, 4 buckets per table × 2 slots. Keys 1/5/9/13 and 2/6/10/14 collide on their first bucket, so they are spread by the kick loop — watch which table each one ended up in.",
  },

  methods: cuckooMethods(),

  statics: [
    deserializeStatic("static deserialize<K, V>(json): CuckooHashing<K, V>", (json) => CuckooHashing.deserialize(json, { hash: demoHash }),
    ),
  ],

  visualizer: {
    view: "Two bucket arrays + stash",
    note: "Draws both bucket arrays and the stash from serialize(); the highlighted bucket in each table is a candidate for the last key, not necessarily where it lives.",
    render(host, table) {
      renderCuckoo(host, table, table);
    },
    dispose(host) {
      host.replaceChildren();
    },
  },

  deriveState: (table) => {
    const capacity = table.capacity;
    const view = readCuckoo(table, capacity);
    const totalSlots = capacity * 2 * BUCKET_SIZE;
    const stash = view?.stash.length ?? 0;
    const last = lastOp(table);
    const hash = last === undefined || last.key === undefined ? null : hashOf(table, last.key);
    const indices = hash === null ? null : cuckooIndices(hash, capacity);
    const fullest =
      view === null
        ? 0
        : Math.max(
            0,
            ...view.table1.map((bucket) => bucket.entries.length),
            ...view.table2.map((bucket) => bucket.entries.length),
          );
    return [
      { label: "buckets per table", value: String(capacity), hint: "capacity; each holds up to bucketSize entries" },
      { label: "bucketSize", value: String(BUCKET_SIZE) },
      { label: "maxKicks", value: String(MAX_KICKS), hint: "displacements before an entry is stashed" },
      { label: "slots", value: String(totalSlots) },
      { label: "occupancy", value: fmt(totalSlots === 0 ? 0 : table.size / totalSlots, 3) },
      { label: "stash entries", value: String(stash), hint: "> 0 means lookups now scan it linearly" },
      { label: "fullest bucket", value: `${fullest} / ${BUCKET_SIZE}` },
      {
        label: "last candidates",
        value: indices === null ? "—" : `T1/${indices.first} or T2/${indices.second}`,
        hint: "the only two buckets a lookup of the last key would inspect",
      },
    ];
  },
});
