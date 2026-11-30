/**
 * Treap adapter — a BST whose heap order is driven by random priorities.
 *
 * No node access: content, `height` (an O(n) walk, not cached), `compare`, `rng` and
 * `serialize()` (`{ type, version, entries }` — priorities are deliberately omitted). The
 * drawing is the honest logical layout; the seed that produced the real shape is shown in
 * the State panel so the demo is reproducible.
 */
import { Treap } from "@ds/randomized/index.ts";
import { arg, defineStructure } from "../../registry/types.ts";
import { inline } from "../../ui/format.ts";
import { renderEmpty } from "../../viz/index.ts";
import {
  formatKeyList,
  isConsumed,
  NO_NODE_ACCESS_NOTE,
  orderedMapMethods,
  renderLogicalTree,
} from "../balanced-trees/shared.ts";
import { FALLBACK_SEED, seedOf } from "./shared.ts";

const SEED_KEYS: readonly number[] = [50, 30, 70, 20, 40, 60, 80, 10, 25, 35, 45, 65];

const seedValue = (key: unknown): string => `v${String(key)}`;

function buildSeeded(seed: number): Treap<unknown, unknown> {
  const tree = new Treap<unknown, unknown>(undefined, { rng: seed });
  for (const key of SEED_KEYS) tree.set(key, seedValue(key));
  return tree;
}

export const treap = defineStructure<Treap<unknown, unknown>>({
  meta: {
    id: "treap",
    name: "Treap",
    module: "randomized",
    phase: 4,
    family: "Randomized BST (treap)",
    summary:
      "Ordered map implemented as a treap: every node stores a random priority and the tree is simultaneously a BST on keys and a min-heap on priorities, which keeps it balanced in expectation with no rotations on the search path and no stored balance metadata.",
    useCases:
      "The treap is the structure to reach for when you want a balanced ordered map with the least amount of bookkeeping: a random priority per node, then plain BST insertion followed by rotations up the heap order — no colours, no heights, no case analysis. That simplicity makes it a favourite for teaching and for quickly getting a correct ordered map into a codebase, and the expected height is about 2 ln n, close to a random BST. It also makes split and merge trivial when you need them: cut on a key and the priorities tell you how to rejoin. The trade-off against a red-black tree is that the O(log n) bound is expected, not worst-case — an unlucky priority stream can produce a path, and the seed becomes part of your configuration. Compared with a skip list it uses less memory per entry but does not support lock-free concurrent updates or easy level-parallel range scans. Choose a treap for simplicity and expected performance; choose red-black for a hard guarantee; choose a skip list when concurrency or level-wise scans matter.",
    complexity: [
      { operation: "search (get/has)", bound: "O(log n) expected", note: "O(n) worst case over the priority stream" },
      { operation: "insert (set)", bound: "O(log n) expected", note: "BST insert, then rotate up by priority" },
      { operation: "delete", bound: "O(log n) expected" },
      { operation: "height", bound: "O(n)", note: "not cached: the getter walks the whole tree" },
      { operation: "at / indexOf", bound: "O(log n) expected", note: "cached subtree sizes" },
      { operation: "min / max", bound: "O(log n) expected" },
      { operation: "predecessor / successor", bound: "O(log n) expected" },
      { operation: "range", bound: "O(log n + k)" },
      { operation: "iteration / toArray", bound: "O(n)" },
      { operation: "serialize", bound: "O(n)", note: "priorities are not serialized" },
      { operation: "seed + build", bound: "O(n log n) expected", note: "same seed + same inserts → same shape" },
    ],
    caveats: [
      "Balance is expected, not guaranteed: a single unlucky priority stream can produce an O(n) path. The height shown is measured, not bounded.",
      "The random seed is part of the demo state: factory uses the shell's per-id seed and the State panel shows it. Same seed + same operations → same shape.",
      "Priorities are internal and never serialized, so the visualization cannot draw the real shape — it is reconstructed from the sorted keys.",
      "deserialize() draws fresh priorities, so a round-trip can produce a different (still valid) shape than the one serialized.",
      "undefined is rejected as a key or value; iterators are snapshots and throw ConcurrentModificationError if the tree is mutated mid-iteration.",
    ],
    tags: ["tree", "bst", "randomized", "treap", "priority", "ordered map", "expected"],
  },

  factory: {
    create: (ctx) => buildSeeded(ctx.seed),
    initialState:
      "Seeded with keys 10, 20, 25, 30, 35, 40, 45, 50, 60, 65, 70, 80 (values \"v<key>\"), inserted as 50, 30, 70, 20, 40, 60, 80, 10, 25, 35, 45, 65 with the shell's per-id seed — see the State panel for the exact number.",
  },

  methods: [
    ...orderedMapMethods<Treap<unknown, unknown>>(),
    {
      name: "height",
      signature: "get height(): number",
      doc: "Height in edges, O(n) because randomized trees cache no height (-1 when empty).",
      invoke: (tree) => tree.height,
      resultKind: "number",
      note: "O(n) measured walk, not an O(1) cached value.",
    },
  ],

  statics: [
    {
      name: "deserialize",
      signature: "static deserialize<K, V>(json, compare?, options?): Treap<K, V>",
      doc: "Rebuild a treap from serialize() output; fresh priorities are drawn, so the shape can differ.",
      params: [
        {
          name: "json",
          type: "string | object",
          required: true,
          kind: "json",
          placeholder: '{"type":"Treap","version":1,"entries":[[1,"a"]]}',
          description: "Serialized Treap record; rebuilt with the fixed fallback seed so the result is reproducible.",
        },
      ],
      invoke: (args) => Treap.deserialize(arg(args, 0, "json"), undefined, { rng: FALLBACK_SEED }),
      returnsInstance: true,
    },
  ],

  visualizer: {
    view: "Logical tree view",
    note: `${NO_NODE_ACCESS_NOTE} Priorities (the data that actually determines this treap's shape) are internal and not serialized.`,
    render(host, tree) {
      if (isConsumed(tree)) {
        renderEmpty(host, "instance unavailable — press Reset state");
        return;
      }
      renderLogicalTree(
        host,
        tree,
        `${tree.size} keys · real height ${tree.height} · seed ${seedOf(tree)} · logical layout, priorities hidden`,
      );
    },
    dispose(host) {
      host.replaceChildren();
    },
  },

  deriveState: (tree) => {
    if (isConsumed(tree)) {
      return [{ label: "state", value: "unavailable — press Reset state" }];
    }
    const entries = tree.toArray();
    const keys = entries.map(([key]) => key);
    return [
      { label: "height", value: String(tree.height), hint: "measured O(n); expected ≈ 2 ln n, worst O(n)" },
      { label: "size", value: String(tree.size) },
      { label: "rng seed", value: seedOf(tree), hint: "same seed + same operations reproduces this shape" },
      { label: "root key", value: "not exposed", hint: "no public node accessor; priorities are internal" },
      { label: "key range", value: entries.length === 0 ? "—" : `${inline(keys[0])} … ${inline(keys[keys.length - 1])}` },
      { label: "keys (in order)", value: formatKeyList(keys, 16) },
    ];
  },
});
