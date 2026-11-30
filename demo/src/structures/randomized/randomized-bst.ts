/**
 * RandomizedBST adapter — Martínez–Roura style randomized insertion.
 *
 * No node access: content, `height` (O(n) walk), `compare`, `rng` and `serialize()`
 * (`{ type, version, entries }`). Nodes store no priority at all; randomness is consumed
 * per insertion decision, so the shape is distributed like a BST built from a random
 * insertion order. The view is the honest logical layout.
 */
import { RandomizedBST } from "@ds/randomized/index.ts";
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

function buildSeeded(seed: number): RandomizedBST<unknown, unknown> {
  const tree = new RandomizedBST<unknown, unknown>(undefined, { rng: seed });
  for (const key of SEED_KEYS) tree.set(key, seedValue(key));
  return tree;
}

export const randomizedBst = defineStructure<RandomizedBST<unknown, unknown>>({
  meta: {
    id: "randomized-bst",
    name: "RandomizedBST",
    module: "randomized",
    phase: 4,
    family: "Randomized BST (Martínez–Roura)",
    summary:
      "Ordered map that stays balanced in expectation by making every insertion a coin flip: the new key becomes the root of its subtree with probability 1/(n+1), so the result is distributed like a BST built from a uniformly random insertion order.",
    useCases:
      "This is the randomized ordered map to pick when you want a treap's expected bounds without storing a priority on every node: insertion draws one random number per level to decide whether the new key takes over the subtree root, and deletion joins the two leftover subtrees with a size-weighted coin, which preserves the random-BST distribution. That makes it attractive when node size matters or when the structure must be serialized and rebuilt often, because there is no auxiliary priority field to keep consistent. The trade-off against a treap is subtle: both are expected O(log n), but the treap's shape is a function of stored priorities (so two equal key sets with the same seed produce the same shape) whereas here the shape depends on the insertion order as well as the coin flips, which is why the demo pins the seed and states the insert order. Against a red-black tree, both randomized options give up the worst-case guarantee. Choose this for a compact randomized BST; choose a treap when you want the priority to be visible and inspectable.",
    complexity: [
      { operation: "search (get/has)", bound: "O(log n) expected", note: "O(n) worst case over the coin flips" },
      { operation: "insert (set)", bound: "O(log n) expected", note: "one coin flip per subtree visited" },
      { operation: "delete", bound: "O(log n) expected", note: "joins the two subtrees with a size-weighted choice" },
      { operation: "height", bound: "O(n)", note: "not cached: the getter walks the whole tree" },
      { operation: "at / indexOf", bound: "O(log n) expected", note: "cached subtree sizes" },
      { operation: "min / max", bound: "O(log n) expected" },
      { operation: "predecessor / successor", bound: "O(log n) expected" },
      { operation: "range", bound: "O(log n + k)" },
      { operation: "iteration / toArray", bound: "O(n)" },
      { operation: "serialize", bound: "O(n)" },
    ],
    caveats: [
      "The O(log n) bound is expected, not worst-case; the height shown is measured and can exceed the expectation for an unlucky stream.",
      "The shape depends on the insertion order as well as the seed — the demo states its insert order in the initial state so runs are comparable.",
      "deserialize() redraws its coin flips, so a round-trip may produce a different (still valid) shape.",
      "No node accessors: the visualization is reconstructed from the sorted keys, not the real pointer layout.",
      "undefined is rejected as a key or value; iterators are snapshots and throw ConcurrentModificationError if the tree is mutated mid-iteration.",
    ],
    tags: ["tree", "bst", "randomized", "martinez-roura", "ordered map", "expected"],
  },

  factory: {
    create: (ctx) => buildSeeded(ctx.seed),
    initialState:
      "Seeded with keys 10, 20, 25, 30, 35, 40, 45, 50, 60, 65, 70, 80 (values \"v<key>\"), inserted as 50, 30, 70, 20, 40, 60, 80, 10, 25, 35, 45, 65 with the shell's per-id seed (shown in the State panel).",
  },

  methods: [
    ...orderedMapMethods<RandomizedBST<unknown, unknown>>(),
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
      signature: "static deserialize<K, V>(json, compare?, options?): RandomizedBST<K, V>",
      doc: "Rebuild from serialize() output, redrawing the coin flips with a fixed fallback seed.",
      params: [
        {
          name: "json",
          type: "string | object",
          required: true,
          kind: "json",
          placeholder: '{"type":"RandomizedBST","version":1,"entries":[[1,"a"]]}',
          description: "Serialized RandomizedBST record; rebuilt with the fixed fallback seed so the result is reproducible.",
        },
      ],
      invoke: (args) => RandomizedBST.deserialize(arg(args, 0, "json"), undefined, { rng: FALLBACK_SEED }),
      returnsInstance: true,
    },
  ],

  visualizer: {
    view: "Logical tree view",
    note: `${NO_NODE_ACCESS_NOTE} This implementation stores no per-node priority at all — the randomness is only in the insertion decisions.`,
    render(host, tree) {
      if (isConsumed(tree)) {
        renderEmpty(host, "instance unavailable — press Reset state");
        return;
      }
      renderLogicalTree(
        host,
        tree,
        `${tree.size} keys · real height ${tree.height} · seed ${seedOf(tree)} · logical layout, real shape is internal`,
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
      { label: "height", value: String(tree.height), hint: "measured O(n); expected ≈ 2 ln n" },
      { label: "size", value: String(tree.size) },
      { label: "rng seed", value: seedOf(tree), hint: "same seed + same insert order reproduces this shape" },
      { label: "root key", value: "not exposed", hint: "no public node accessor" },
      { label: "key range", value: entries.length === 0 ? "—" : `${inline(keys[0])} … ${inline(keys[keys.length - 1])}` },
      { label: "keys (in order)", value: formatKeyList(keys, 16) },
    ];
  },
});
