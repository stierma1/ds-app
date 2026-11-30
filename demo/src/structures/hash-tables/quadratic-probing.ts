/**
 * QuadraticProbing — open addressing with triangular probe offsets:
 * `(hash + attempt·(attempt+1)/2) & mask`.
 *
 * On a power-of-two table that visits every slot exactly once, so inserts cannot fail below load
 * factor 1, while the probes scatter instead of walking a contiguous run.
 */
import { QuadraticProbing } from "@ds/hash-tables/index.ts";
import { defineStructure } from "../../registry/types.ts";
import { openAddressingMetrics, openVisualizer, probeFormula } from "./open-addressing.ts";
import { DEMO_CAPACITY, demoHash, deserializeStatic, mapMethods } from "./common.ts";

const SEED_KEYS: readonly number[] = [3, 11, 19, 6, 14, 2];
const MAX_LOAD = 0.75;

export const quadraticProbing = defineStructure<QuadraticProbing<unknown, unknown>>({
  meta: {
    id: "quadratic-probing",
    name: "QuadraticProbing",
    module: "hash-tables",
    phase: 2,
    family: "Open addressing (quadratic probe)",
    summary:
      "Open-addressing hash table that resolves collisions with triangular offsets 0, 1, 3, 6, 10…; on a power-of-two table those offsets visit every slot exactly once, so a free slot always exists below load factor 1.",
    useCases:
      "QuadraticProbing exists to remove linear probing's primary clustering without giving up the compact slot array: keys that hash to the same home slot fan out along a triangular sequence instead of extending a contiguous run. That makes it a reasonable choice for a read-mostly table at a moderate load factor where insert collisions are common but deletion is rare. The price is locality: consecutive probes jump across the array, so each miss is a fresh cache line, and keys sharing a home slot still share the whole probe sequence (secondary clustering), which linear probing's neighbour pressure partly hides. RobinHood bounds probe-length variance better at a high load factor, and DoubleHashing scatters same-home keys further by deriving the step from the hash. Pick this when you want probe scatter with the simplest possible arithmetic and no extra state.",
    complexity: [
      { operation: "get / has", bound: "O(1) expected", note: "O(capacity) worst, scattered probes" },
      { operation: "set", bound: "O(1) expected", note: "at most capacity probes; a free slot always exists" },
      { operation: "delete", bound: "O(1) expected", note: "tombstone, purged on a later rehash" },
      { operation: "purge / growth", bound: "O(n + capacity)" },
      { operation: "reserve", bound: "O(n + capacity)", note: "entry count; never shrinks" },
      { operation: "iteration", bound: "O(n + capacity)" },
    ],
    caveats: [
      "Secondary clustering: every key with the same home slot follows the same sequence, so collisions still bunch up behind one another.",
      "Probes jump by growing offsets, so lookups are cache-unfriendly compared with linear probing.",
      "The full-permutation guarantee only holds on a power-of-two table, which is why capacity is always rounded up.",
      "Tombstones lengthen probes exactly as they do for linear probing; loadFactor must stay below 1.",
    ],
    tags: ["hash table", "open addressing", "quadratic probing", "clustering", "tombstone"],
  },

  factory: {
    create: () => {
      const table = new QuadraticProbing<unknown, unknown>({
        capacity: DEMO_CAPACITY,
        loadFactor: MAX_LOAD,
        hash: demoHash,
      });
      for (const key of SEED_KEYS) table.set(key, key * 10);
      return table;
    },
    initialState:
      "6 integer keys at capacity 8 with max load 0.75. 3/11/19 share home slot 3 but fan out to 3, 4 and 6 — compare with LinearProbing's contiguous run.",
  },

  methods: mapMethods<unknown, unknown>(),

  statics: [
    deserializeStatic("static deserialize<K, V>(json): QuadraticProbing<K, V>", (json) => QuadraticProbing.deserialize(json, { hash: demoHash }),
    ),
  ],

  visualizer: openVisualizer<QuadraticProbing<unknown, unknown>>("quadratic"),

  deriveState: (table) => [
    ...openAddressingMetrics(table, table.capacity, table.size, table.loadFactor, "quadratic"),
    { label: "probe rule", value: probeFormula("quadratic", table.capacity, 3) },
  ],
});
