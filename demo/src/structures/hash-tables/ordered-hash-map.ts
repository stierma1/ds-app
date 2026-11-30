/**
 * OrderedHashMap — HashMap plus an insertion-order key array and a key → position map.
 *
 * Two views, because the class has two stories: the order strip (what keys()/entries() follow —
 * *insertion* order, not key order) and the bucket array that still does the hashing.
 */
import { OrderedHashMap } from "@ds/hash-tables/index.ts";
import { defineStructure } from "../../registry/types.ts";
import { renderSequence } from "../../viz/index.ts";
import type { SequenceCell } from "../../viz/index.ts";
import {
  compose,
  DEMO_CAPACITY,
  demoHash,
  deserializeStatic,
  lastOp,
  mapMethods,
  shortLabel,
} from "./common.ts";
import { chainingMetrics, renderChainingView } from "./separate-chaining.ts";

const MAX_LOAD = 0.9;
/** Deliberately not sorted and not in hash order, so insertion order is obvious. */
const SEED_ENTRIES: ReadonlyArray<readonly [number, string]> = [
  [5, "cinco"],
  [3, "tres"],
  [9, "nueve"],
  [1, "uno"],
  [7, "siete"],
  [2, "dos"],
];

export const orderedHashMap = defineStructure<OrderedHashMap<unknown, unknown>>({
  meta: {
    id: "ordered-hash-map",
    name: "OrderedHashMap",
    module: "hash-tables",
    phase: 2,
    family: "Chained hash table with insertion order",
    summary:
      "HashMap that also keeps an insertion-order array of keys plus a key → position map, so iteration follows the order keys were first inserted while get/set/delete keep hash-table costs.",
    useCases:
      "OrderedHashMap is the map to use when output order is part of the contract: JSON payloads, UI lists, audit logs and diffable config files all read better when keys come back in the order they were added, and re-setting a key must keep its original position. It gives that for two extra word-sized arrays plus one position-map insert, while get/has stay expected O(1) and delete stays amortized O(1) because the order array only compacts when holes outnumber live keys. The trade-off against a plain HashMap is memory (the position map roughly doubles per-entry overhead) and iteration cost: keys()/entries()/toArray() pay one extra hash lookup per key instead of walking buckets. If you need keys sorted rather than inserted, this is the wrong structure — use a tree map or sort the keys once. Choose OrderedHashMap when stable iteration order is worth the constant-factor overhead and the hash map's asymptotics must stay intact.",
    complexity: [
      { operation: "set (new key)", bound: "O(1) expected", note: "one append plus one position insert" },
      { operation: "set (existing key)", bound: "O(1) expected", note: "keeps the original position" },
      { operation: "get / has", bound: "O(1) expected", note: "stays a plain HashMap lookup" },
      { operation: "delete", bound: "O(1) amortized", note: "marks a hole; compaction is O(n) only when holes outnumber live keys" },
      { operation: "keys / values / entries / toArray", bound: "O(n) hashes", note: "walks the order array and re-fetches each value" },
      { operation: "growth", bound: "O(n + capacity)", note: "doubling the base table also rebuilds from the order array" },
    ],
    caveats: [
      "Iteration order is INSERTION order, not key order — the class name means ordered, not sorted.",
      "Iteration is O(n) hash lookups rather than a bucket walk, and the position map roughly doubles per-entry memory.",
      "delete() leaves a hole in the order array until compaction, so memory is not reclaimed immediately.",
      "Still one array per bucket plus entry objects: the same memory and locality cost as SeparateChaining.",
    ],
    tags: ["hash table", "ordered map", "insertion order", "chaining", "map"],
  },

  factory: {
    create: () => {
      const table = new OrderedHashMap<unknown, unknown>({
        capacity: DEMO_CAPACITY,
        loadFactor: MAX_LOAD,
        hash: demoHash,
      });
      for (const [key, value] of SEED_ENTRIES) table.set(key, value);
      return table;
    },
    initialState:
      "6 keys inserted in the order 5, 3, 9, 1, 7, 2 at capacity 8, max load 0.90. The strip shows insertion order; the grid below shows the same keys in bucket order.",
  },

  methods: mapMethods<unknown, unknown>(),

  statics: [
    deserializeStatic("static deserialize<K, V>(json): OrderedHashMap<K, V>", (json) => OrderedHashMap.deserialize(json, { hash: demoHash }),
    ),
  ],

  visualizer: {
    view: "Insertion-order strip + buckets",
    note: "The strip is the class's own order array as exposed by keys(); the bucket grid below it is the inherited chained layout, drawn in bucket order.",
    render(host, table) {
      const entries = table.toArray();
      const last = lastOp(table);
      const cells: SequenceCell[] = entries.map(([key, value], index) => ({
        label: shortLabel(key, 10),
        sub: shortLabel(value, 10),
        tone: last !== undefined && Object.is(last.key, key) ? "hot" : undefined,
        title: `position ${index}`,
      }));
      compose(host, [
        {
          title: "insertion order (what keys() / entries() follow)",
          render: (parent) =>
            renderSequence(parent, cells, {
              maxCells: 40,
              emptyLabel: "empty map",
              pointers: entries
                .map(([key], index) =>
                  last !== undefined && last.key !== undefined && Object.is(key, last.key)
                    ? [{ index, label: "last key", tone: "hot" as const }]
                    : [],
                )
                .flat(),
            }),
        },
        {
          title: "bucket array (inherited from HashMap)",
          render: (parent) => renderChainingView(parent, table, table, { reconstruct: true, hideBars: true }),
        },
      ]);
    },
    dispose(host) {
      host.replaceChildren();
    },
  },

  deriveState: (table) => [
    ...chainingMetrics(table),
    {
      label: "iteration order",
      value: "insertion order",
      hint: "an order array plus a key → position map; re-setting a key keeps its slot",
    },
  ],
});
