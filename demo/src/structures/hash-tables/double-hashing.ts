/**
 * DoubleHashing — open addressing with a hash-derived step:
 * `(hash + attempt·step) & mask`, step = ((hash >>> 16) ^ hash) | 1.
 *
 * The odd step is coprime with the power-of-two capacity, so the sequence is a full permutation,
 * and two keys that merely share a home slot walk different sequences.
 */
import { DoubleHashing } from "@ds/hash-tables/index.ts";
import { defineStructure } from "../../registry/types.ts";
import { openAddressingMetrics, openVisualizer, probeFormula } from "./open-addressing.ts";
import { DEMO_CAPACITY, demoHash, deserializeStatic, mapMethods } from "./common.ts";

const SEED_KEYS: readonly number[] = [3, 11, 19, 6, 14, 2];
const MAX_LOAD = 0.75;

export const doubleHashing = defineStructure<DoubleHashing<unknown, unknown>>({
  meta: {
    id: "double-hashing",
    name: "DoubleHashing",
    module: "hash-tables",
    phase: 2,
    family: "Open addressing (double hashing)",
    summary:
      "Open-addressing hash table whose probe step is derived from the key's own hash, so colliding keys scatter along different sequences while a full permutation guarantees an empty slot is always found.",
    useCases:
      "DoubleHashing is the probe rule to choose when clustering is the thing you are trying to avoid: because the step is derived from the same 32-bit hash that picks the home slot, two keys that collide once almost never collide on the next attempt, so probe lengths stay close to the ideal at a high load factor. That makes it a strong default for a large, read-mostly table of primitive keys where the slot array's memory compactness matters. The cost is locality — every probe is a fresh cache line, whereas linear probing's neighbouring probes usually share one — and keys with identical 32-bit hashes still follow the same sequence and collide on every attempt. RobinHood gives you bounded probe-length variance with better locality for mixed insert/delete workloads; chaining avoids probing entirely. Choose this when uniform probe scatter matters more than cache behaviour.",
    complexity: [
      { operation: "get / has", bound: "O(1) expected", note: "O(capacity) worst; probes never repeat below capacity" },
      { operation: "set", bound: "O(1) expected", note: "step is coprime with the power-of-two capacity" },
      { operation: "delete", bound: "O(1) expected", note: "tombstone; purged by the next rehash" },
      { operation: "purge / growth", bound: "O(n + capacity)" },
      { operation: "reserve", bound: "O(n + capacity)", note: "entry count; never shrinks" },
      { operation: "iteration", bound: "O(n + capacity)" },
    ],
    caveats: [
      "Every probe is a random array index: excellent scatter, poor cache locality compared with linear probing.",
      "Keys with identical 32-bit hashes still share the whole probe sequence, so a deliberately colliding key set defeats it.",
      "The step is recomputed from the stored hash on every probe, so the sequence is not stored anywhere — the drawing re-derives it.",
      "Tombstones stay in the probe path until a purge, and loadFactor must remain below 1.",
    ],
    tags: ["hash table", "open addressing", "double hashing", "low clustering", "tombstone"],
  },

  factory: {
    create: () => {
      const table = new DoubleHashing<unknown, unknown>({
        capacity: DEMO_CAPACITY,
        loadFactor: MAX_LOAD,
        hash: demoHash,
      });
      for (const key of SEED_KEYS) table.set(key, key * 10);
      return table;
    },
    initialState:
      "6 integer keys at capacity 8 with max load 0.75. Home slot 3 is shared by 3/11/19, but the derived steps 3, 11 and 19 send them to slots 3, 6 and 1 — no contiguous run forms.",
  },

  methods: mapMethods<unknown, unknown>(),

  statics: [
    deserializeStatic("static deserialize<K, V>(json): DoubleHashing<K, V>", (json) => DoubleHashing.deserialize(json, { hash: demoHash }),
    ),
  ],

  visualizer: openVisualizer<DoubleHashing<unknown, unknown>>("double"),

  deriveState: (table) => [
    ...openAddressingMetrics(table, table.capacity, table.size, table.loadFactor, "double"),
    { label: "probe rule", value: probeFormula("double", table.capacity, 3) },
  ],
});
