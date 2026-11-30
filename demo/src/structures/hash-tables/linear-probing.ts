/**
 * LinearProbing — open addressing with the probe rule `(hash + attempt) & mask`.
 *
 * The seeded demo deliberately lands four keys on home slot 3 (and three on slot 6) at capacity 8,
 * so the drawing shows a contiguous run: the picture that explains primary clustering.
 */
import { LinearProbing } from "@ds/hash-tables/index.ts";
import { defineStructure } from "../../registry/types.ts";
import { openAddressingMetrics, openVisualizer, probeFormula } from "./open-addressing.ts";
import { DEMO_CAPACITY, demoHash, deserializeStatic, mapMethods } from "./common.ts";

const SEED_KEYS: readonly number[] = [3, 11, 19, 6, 14, 2];
const MAX_LOAD = 0.75;

export const linearProbing = defineStructure<LinearProbing<unknown, unknown>>({
  meta: {
    id: "linear-probing",
    name: "LinearProbing",
    module: "hash-tables",
    phase: 2,
    family: "Open addressing (linear probe)",
    summary:
      "Open-addressing hash table that stores every entry in the slot array itself and resolves a collision by trying the next adjacent slot: (hash + attempt) & (capacity − 1).",
    useCases:
      "LinearProbing is the open-addressing table to pick when memory and cache behaviour matter most: keys, values, hashes and states live in four parallel arrays with no per-entry object, and every probe is the next cache line. It is the fastest of the three probe rules for small tables at a low load factor, which makes it a good backing store for a hot lookup table of primitive keys. The trade-off against SeparateChaining is clustering: contiguous runs of occupied slots merge into longer runs, so probe lengths grow sharply above roughly 0.7 load, and deletions leave tombstones that keep lengthening probes until a purge rehash. Prefer RobinHood when the workload mixes inserts and deletes at a high load factor; prefer chaining when the load factor must exceed 1. Choose LinearProbing for the simple, compact, read-mostly case.",
    complexity: [
      { operation: "get / has", bound: "O(1) expected", note: "O(capacity) worst: probes every slot" },
      { operation: "set", bound: "O(1) expected", note: "may scan past a run of tombstones" },
      { operation: "delete", bound: "O(1) expected", note: "writes a tombstone; a purge rehash may follow" },
      { operation: "purge / growth", bound: "O(n + capacity)", note: "same-capacity purge or a doubling" },
      { operation: "reserve", bound: "O(n + capacity)", note: "entry count; also purges tombstones" },
      { operation: "iteration", bound: "O(n + capacity)", note: "scans every slot, snapshot up front" },
    ],
    caveats: [
      "Primary clustering: once a run of occupied slots forms, new keys whose home falls inside it extend the run, and average probe length rises faster than the load factor suggests.",
      "Deletion writes a tombstone that stays in the probe path until a rehash; a delete-heavy workload degrades lookups even though size shrinks.",
      "loadFactor must be strictly below 1, and the table grows when size + tombstones + 1 would exceed capacity × loadFactor.",
      "Every probe is one array index, but the whole table is re-hashed on growth, including a fresh hash of every key.",
    ],
    tags: ["hash table", "open addressing", "linear probing", "cache friendly", "tombstone"],
  },

  factory: {
    create: () => {
      const table = new LinearProbing<unknown, unknown>({
        capacity: DEMO_CAPACITY,
        loadFactor: MAX_LOAD,
        hash: demoHash,
      });
      for (const key of SEED_KEYS) table.set(key, key * 10);
      // A seeded tombstone: 14 lived in slot 7 and now marks a hole in the probe path.
      table.delete(14);
      return table;
    },
    initialState:
      "6 keys inserted at capacity 8 (max load 0.75), then delete(14): its home bucket 6 probed to slot 7, which now holds a tombstone (×). 3/11/19 all start at slot 3 and formed the run 3→4→5.",
  },

  methods: mapMethods<unknown, unknown>(),

  statics: [
    deserializeStatic("static deserialize<K, V>(json): LinearProbing<K, V>", (json) => LinearProbing.deserialize(json, { hash: demoHash }),
    ),
  ],

  visualizer: openVisualizer<LinearProbing<unknown, unknown>>("linear"),

  deriveState: (table) => [
    ...openAddressingMetrics(table, table.capacity, table.size, table.loadFactor, "linear"),
    { label: "probe rule", value: probeFormula("linear", table.capacity, 3) },
  ],
});
