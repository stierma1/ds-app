/**
 * WeightedUnionFind — union by size, no path compression.
 *
 * Runs the exact union sequence QuickUnion uses and stays flat, which is the whole point: attach the
 * smaller tree under the larger and the height is bounded by log2(n) deterministically.
 */
import { WeightedUnionFind } from "@ds/sets/index.ts";
import { defineStructure } from "../../registry/types.ts";
import {
  compose,
  disjointMethods,
  findPath,
  gridBlock,
  readForest,
  renderForest,
  shortLabel,
} from "./common.ts";
import { lastOp, tracked } from "./last-op.ts";

const VALUES: readonly string[] = ["ana", "bea", "cid", "dan", "eve", "fay", "gil"];

/** Identical to QuickUnion's sequence — only the union rule differs. */
function seed(): WeightedUnionFind<unknown> {
  const forest = new WeightedUnionFind<unknown>();
  for (const value of VALUES) forest.makeSet(value);
  forest.union("bea", "ana");
  forest.union("cid", "bea");
  forest.union("dan", "cid");
  forest.union("eve", "dan");
  forest.union("fay", "eve");
  return forest;
}

export const weightedUnionFind = defineStructure<WeightedUnionFind<unknown>>({
  meta: {
    id: "weighted-union-find",
    name: "WeightedUnionFind",
    module: "sets",
    phase: 2,
    family: "Disjoint-set forest (union by size)",
    summary:
      "Disjoint-set forest with union by size: the smaller tree is attached under the larger, so tree height stays at most log2(n) and find/union are O(log n) worst case without any path compression.",
    useCases:
      "WeightedUnionFind is the variant to pick when find must stay cheap but must also be read-only: because it never compresses, find does not mutate the forest, which makes it safe inside an iterator, in a render pass, or in a concurrent read path. Union by size alone already bounds the height at log2(n), so the asymptotic loss against full UnionFind is tiny in practice while the behaviour is deterministic and easier to reason about. That combination suits connectivity checks that are recomputed often over a slowly growing forest, and teaching situations where you want to see the pointer structure stay still. The cost is one size map and one comparison per union; UnionFind adds compression for O(α(n)) at the price of mutating finds. Choose this when find purity matters, or when you want reproducible tree shapes.",
    complexity: [
      { operation: "find / connected / sizeOf", bound: "O(log n)", note: "height is bounded by union by size; find never mutates" },
      { operation: "union", bound: "O(log n)", note: "two finds plus a size comparison and one relink" },
      { operation: "makeSet", bound: "O(1)" },
      { operation: "groups", bound: "O(n log n)", note: "walks every chain" },
      { operation: "delete an element", bound: "unsupported" },
    ],
    caveats: [
      "Slower asymptotically than UnionFind's O(α(n)) because it never compresses.",
      "find is read-only, which is a feature — but repeated finds on a deep tree stay just as expensive.",
      "Ties favour a's root, so the shape depends on argument order.",
      "There is no element removal.",
    ],
    tags: ["disjoint set", "weighted union", "union by size", "O(log n)", "read-only find"],
  },

  factory: {
    create: () => seed(),
    initialState:
      "The SAME union sequence as QuickUnion (bea,ana → cid,bea → dan,cid → eve,dan → fay,eve), but union by size attaches the singleton under the growing root, so the forest stays one level deep: height 1 instead of 5.",
  },

  methods: tracked(disjointMethods<unknown>()),

  statics: [
    {
      name: "deserialize",
      signature: "static deserialize<E>(json): WeightedUnionFind<E>",
      doc: "Rebuild the groups recorded by serialize().",
      params: [
        {
          name: "json",
          type: "string | object",
          required: true,
          kind: "json",
          placeholder: '{"type":"WeightedUnionFind","version":1,"groups":[["ana","bea"]]}',
          description: "Serialized WeightedUnionFind record.",
        },
      ],
      invoke: (args) => {
        const json = args[0];
        if (json === undefined) throw new TypeError("json is required");
        return WeightedUnionFind.deserialize(json);
      },
      returnsInstance: true,
    },
  ],

  visualizer: {
    view: "Parent-pointer forest (union by size)",
    note: "Reads the parent and size maps directly (read-only, unlike UnionFind.find). Root badges show the set size that drove the last union decision.",
    render(host, forest) {
      const view = readForest(forest);
      const op = lastOp(forest);
      if (view === null) {
        compose(host, [
          gridBlock(
            "forest not readable · showing groups",
            forest.groups().map((group) => [group.map((value) => shortLabel(value)).join(" ")]),
            ["members"],
          ),
        ]);
        return;
      }
      const highlight = op !== undefined && op.value !== undefined ? findPath(view, String(op.value)) : [];
      renderForest(host, view, {
        caption: `${view.nodes.length} node(s) · ${view.roots.length} root(s) · height ${view.height} ≤ log2(${view.nodes.length}) — union by size, no compression${highlight.length > 0 ? ` · highlighted: find(${shortLabel(op?.value)})` : ""}`,
        highlight,
        rootBadge: "size",
      });
    },
    dispose(host) {
      host.replaceChildren();
    },
  },

  deriveState: (forest) => {
    const view = readForest(forest);
    const op = lastOp(forest);
    const sizes = view === null ? [] : view.roots.map((root) => root.size ?? 1);
    return [
      { label: "setCount", value: String(forest.setCount) },
      { label: "size", value: String(forest.size) },
      { label: "height", value: view === null ? "—" : String(view.height), hint: "bounded by log2(n)" },
      { label: "largest set", value: sizes.length === 0 ? "—" : String(Math.max(...sizes)) },
      {
        label: "last find path",
        value:
          view === null || op?.value === undefined
            ? "—"
            : findPath(view, String(op.value)).join(" → ") || "—",
      },
      { label: "find mutates", value: "no", hint: "no path compression — safe to call while iterating" },
    ];
  },
});
