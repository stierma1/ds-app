/**
 * UnionFind — disjoint-set forest with union by rank and full path compression.
 *
 * The drawing is the forest itself: nodes, parent-pointer arrows, rank at each root, and the path
 * the last find() walked highlighted. Unlike calling find() from the adapter, reading the parent
 * map does not compress anything, so the picture stays honest.
 */
import { UnionFind } from "@ds/sets/index.ts";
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

const VALUES: readonly string[] = ["ana", "bea", "cid", "dan", "eve", "fay", "gil", "hal"];

function seed(): UnionFind<unknown> {
  const forest = new UnionFind<unknown>();
  for (const value of VALUES) forest.makeSet(value);
  // ana–bea–cid  (rank 2 after the second union)
  forest.union("ana", "bea");
  forest.union("bea", "cid");
  // dan–eve, then merge into ana's tree: eve ends up two pointers from the root
  forest.union("dan", "eve");
  forest.union("ana", "dan");
  // fay–gil–hal stays a separate tree of height 1
  forest.union("fay", "gil");
  forest.union("gil", "hal");
  return forest;
}

export const unionFind = defineStructure<UnionFind<unknown>>({
  meta: {
    id: "union-find",
    name: "UnionFind",
    module: "sets",
    phase: 2,
    family: "Disjoint-set forest (rank + path compression)",
    summary:
      "Disjoint-set forest over arbitrary values with union by rank and full two-pass path compression, so find/union/connected/sizeOf run in O(α(n)) amortized — effectively constant.",
    useCases:
      "UnionFind is the structure for connectivity questions that arrive incrementally: Kruskal's minimum spanning tree, percolation, image segmentation, account de-duplication, and the 'are these two nodes in the same component yet?' check inside a dynamic graph algorithm. It is dramatically cheaper than re-running a traversal because union only relinks one root under another, and path compression makes every later find on the same path a single hop. The trade-off against a graph traversal or a hash set of component ids is that it only answers equivalence: there is no way to enumerate a component cheaply, no deletion, and no order. `groups()` costs O(n α(n)) because it pays one find per value, which is fine occasionally but not per query. Choose UnionFind whenever you need incremental connectivity and never need to remove an element.",
    complexity: [
      { operation: "find", bound: "O(α(n)) amortized", note: "O(log n) worst for one uncompressed call" },
      { operation: "union / connected", bound: "O(α(n)) amortized", note: "two finds plus one relink" },
      { operation: "makeSet", bound: "O(1)", note: "no-op if the value is already present" },
      { operation: "sizeOf", bound: "O(α(n))", note: "one find plus a map lookup" },
      { operation: "groups", bound: "O(n α(n))", note: "one find per value, and it compresses every path" },
      { operation: "delete an element", bound: "unsupported", note: "a disjoint-set forest cannot remove values" },
    ],
    caveats: [
      "There is no element removal: once a value is unioned into a set it can never leave it.",
      "find() MUTATES the forest by compressing paths, even though it reads like a query — the drawing reads parent pointers instead of calling it.",
      "values() is a live Map iterator, not a snapshot; mutating while iterating is visible and unsupported.",
      "A single uncompressed find is O(log n) worst case; the α(n) bound is amortized over the compression work.",
    ],
    tags: ["disjoint set", "union find", "connectivity", "kruskal", "path compression"],
  },

  factory: {
    create: () => seed(),
    initialState:
      "8 names in 3 sets: {ana, bea, cid, dan, eve} with dan hanging under ana (height 2), {fay, gil, hal} of height 1. Run find(eve) and watch the path compress.",
  },

  methods: tracked(disjointMethods<unknown>()),

  statics: [
    {
      name: "deserialize",
      signature: "static deserialize<E>(json): UnionFind<E>",
      doc: "Rebuild the forest from the groups recorded by serialize().",
      params: [
        {
          name: "json",
          type: "string | object",
          required: true,
          kind: "json",
          placeholder: '{"type":"UnionFind","version":1,"groups":[["ana","bea"]]}',
          description: "Serialized UnionFind record (string or already-parsed object).",
        },
      ],
      invoke: (args) => {
        const json = args[0];
        if (json === undefined) throw new TypeError("json is required");
        return UnionFind.deserialize(json);
      },
      returnsInstance: true,
    },
  ],

  visualizer: {
    view: "Disjoint-set forest (parent pointers)",
    note: "Reads the parent/rank map directly (read-only) so drawing does not trigger path compression. Arrows point from a node to its parent; ranks are shown under the roots.",
    render(host, forest) {
      const view = readForest(forest);
      const op = lastOp(forest);
      if (view === null) {
        compose(host, [
          gridBlock(
            "forest not readable · showing groups",
            forest.groups().map((group) => [group.map((value) => shortLabel(value)).join(" ")]),
            ["members"],
            { caption: "This instance does not expose parent pointers; groups are the honest fallback." },
          ),
        ]);
        return;
      }
      const highlight =
        op !== undefined && op.value !== undefined ? findPath(view, String(op.value)) : [];
      renderForest(host, view, {
        caption: `${view.roots.length} set(s) · ${view.nodes.length} node(s) · height ${view.height} · union by rank${highlight.length > 0 ? ` · highlighted: the path find(${shortLabel(op?.value)}) walked` : ""}`,
        highlight,
        rootBadge: "rank",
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
      { label: "size", value: String(forest.size), hint: "number of values, not of sets" },
      { label: "groups", value: String(forest.setCount) },
      { label: "forest height", value: view === null ? "—" : String(view.height) },
      {
        label: "largest set",
        value: sizes.length === 0 ? "—" : String(Math.max(...sizes)),
      },
      {
        label: "last find path",
        value:
          view === null || op === undefined || op.value === undefined
            ? "—"
            : findPath(view, String(op.value)).join(" → ") || "—",
        hint: "every node on this path is re-pointed at the root",
      },
    ];
  },
});
