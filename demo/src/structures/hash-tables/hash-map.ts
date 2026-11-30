/**
 * HashMap — the module's default map. It is a `SeparateChaining` subclass whose only difference is
 * the serialization tag (`"HashMap"`), so it is registered separately while sharing the drawing.
 */
import { HashMap } from "@ds/hash-tables/index.ts";
import { defineStructure } from "../../registry/types.ts";
import { chainingMetrics, renderChainingView, seedChaining } from "./separate-chaining.ts";
import { DEMO_CAPACITY, demoHash, deserializeStatic, mapMethods } from "./common.ts";

export const hashMap = defineStructure<HashMap<unknown, unknown>>({
  meta: {
    id: "hash-map",
    name: "HashMap",
    module: "hash-tables",
    phase: 2,
    family: "Chained hash table (default map)",
    summary:
      "The module's default map: SeparateChaining under its own serialization tag, with the same bucket array, 0.75 default load factor and O(n + capacity) doubling.",
    useCases:
      "Reach for HashMap as the ordinary key/value store: it is the class the rest of the library uses internally (HashSet, OrderedHashMap and PerfectHashing's dedupe step all build on it), so it is the best-tested and least surprising map here. Expected O(1) get/set/delete with no tombstones and no probe clustering makes it a good fit for mixed insert/delete workloads and for keys that are objects or strings. The trade-off is the same one SeparateChaining has against the open-addressing family: one array per bucket and one entry object per key cost memory and cache locality, so LinearProbing or RobinHood wins for small hot tables of primitive keys. Choose HashMap when serialization must round-trip as a named map (the record type tag is HashMap) and when you want the default everything: capacity 16, load factor 0.75, Object.is equality. If insertion order becomes a requirement, switch to OrderedHashMap rather than sorting the output yourself.",
    complexity: [
      { operation: "set", bound: "O(1) expected", note: "O(n) worst on a degenerate chain" },
      { operation: "get / has", bound: "O(1) expected" },
      { operation: "delete", bound: "O(1) expected", note: "splice from the chain, no tombstone" },
      { operation: "growth", bound: "O(n + capacity)", note: "doubles at size > capacity × loadFactor (default 0.75)" },
      { operation: "reserve", bound: "O(n + capacity)", note: "interpreted as an entry count" },
      { operation: "iteration", bound: "O(n + capacity)", note: "snapshot, bucket order" },
    ],
    caveats: [
      "Identical performance to SeparateChaining: this is the same implementation with a different serialization tag, not a faster variant.",
      "deserialize() is tag-strict — a record written by SeparateChaining is rejected by HashMap.deserialize and vice versa.",
      "No ordering guarantee: keys()/entries() follow bucket order, which changes on every rehash.",
      "Capacity never shrinks, and a bad hash makes every operation O(n).",
    ],
    tags: ["hash table", "map", "default", "chaining", "expected O(1)"],
  },

  factory: {
    create: () => {
      const table = new HashMap<unknown, unknown>({
        capacity: DEMO_CAPACITY,
        loadFactor: 0.9,
        hash: demoHash,
      });
      seedChaining(table);
      return table;
    },
    initialState:
      "Same 7-key seed as SeparateChaining at capacity 8, max load 0.90 — identical bucket layout, distinct serialize() type tag. HashMap is a SeparateChaining subclass.",
  },

  methods: mapMethods<unknown, unknown>(),

  statics: [
    deserializeStatic("static deserialize<K, V>(json): HashMap<K, V>", (json) => HashMap.deserialize(json, { hash: demoHash }),
    ),
  ],

  visualizer: {
    view: "Bucket array",
    note: "HashMap is SeparateChaining under a different serialization tag, so the drawing is the shared chained-table view: one row per bucket, chains in insertion order.",
    render(host, table) {
      renderChainingView(host, table, table, { reconstruct: true });
    },
    dispose(host) {
      host.replaceChildren();
    },
  },

  deriveState: (table) => [
    ...chainingMetrics(table),
    { label: "backing class", value: "SeparateChaining subclass", hint: "only the serialization tag differs" },
  ],
});
