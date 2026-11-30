/**
 * QuickUnion — the minimal disjoint-set forest: one parent pointer per value, no balancing and no
 * path compression.
 *
 * The seeded sequence attaches each new root under the previous one, producing a genuine chain of
 * height 5 — the picture that explains why this variant is O(n) worst case. Compare with
 * WeightedUnionFind, which runs the same union sequence and stays flat.
 */
import { QuickUnion } from "@ds/sets/index.ts";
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

/** Each union makes the existing root a child of the new singleton, so the tree becomes a chain. */
function seed(): QuickUnion<unknown> {
  const forest = new QuickUnion<unknown>();
  for (const value of VALUES) forest.makeSet(value);
  forest.union("bea", "ana");
  forest.union("cid", "bea");
  forest.union("dan", "cid");
  forest.union("eve", "dan");
  forest.union("fay", "eve");
  return forest;
}

export const quickUnion = defineStructure<QuickUnion<unknown>>({
  meta: {
    id: "quick-union",
    name: "QuickUnion",
    module: "sets",
    phase: 2,
    family: "Disjoint-set forest (no balancing)",
    summary:
      "Minimal disjoint-set forest: each value holds a parent pointer, union writes one of them, and nothing balances or compresses — so find/union are O(h) in the tree height, O(n) worst case.",
    useCases:
      "QuickUnion is the teaching baseline and the smallest possible implementation: two maps, one pointer write per union, no rank array and no compression pass. It is genuinely useful when the union sequence is known to be benign — for example when unions always attach a freshly created value to an existing component, which keeps trees shallow without any balancing. Its weakness is any sequence that grows a chain, because every later find walks the whole chain. WeightedUnionFind fixes that with one size check per union and no compression, and UnionFind adds compression on top. Choose QuickUnion for a small, short-lived forest where constant factors matter and the union order is controlled; otherwise take one of the two balanced variants.",
    complexity: [
      { operation: "find / connected / sizeOf", bound: "O(h)", note: "h = tree height; O(n) worst case" },
      { operation: "union", bound: "O(h)", note: "two finds plus one pointer write" },
      { operation: "makeSet", bound: "O(1)" },
      { operation: "groups", bound: "O(n h)", note: "walks every parent chain without compressing" },
      { operation: "delete an element", bound: "unsupported" },
    ],
    caveats: [
      "No balancing: a union sequence can build a chain of height n, and every find then costs O(n).",
      "No path compression, so repeated finds never get cheaper.",
      "The cheapest union in the family but the worst asymptotics — a deliberate trade, not an oversight.",
      "There is no element removal.",
    ],
    tags: ["disjoint set", "quick union", "forest", "O(n) worst case", "teaching baseline"],
  },

  factory: {
    create: () => seed(),
    initialState:
      "The same 6 names are unioned new-root-under-old-root, building the chain ana → bea → cid → dan → eve → fay (height 5). gil is a second, singleton set. find(ana) walks all five pointers.",
  },

  methods: tracked(disjointMethods<unknown>()),

  statics: [
    {
      name: "deserialize",
      signature: "static deserialize<E>(json): QuickUnion<E>",
      doc: "Rebuild the groups recorded by serialize() (each union attaches a singleton, so the rebuilt trees are flat).",
      params: [
        {
          name: "json",
          type: "string | object",
          required: true,
          kind: "json",
          placeholder: '{"type":"QuickUnion","version":1,"groups":[["ana","bea"]]}',
          description: "Serialized QuickUnion record.",
        },
      ],
      invoke: (args) => {
        const json = args[0];
        if (json === undefined) throw new TypeError("json is required");
        return QuickUnion.deserialize(json);
      },
      returnsInstance: true,
    },
  ],

  visualizer: {
    view: "Parent-pointer forest",
    note: "Reads the parent map directly (read-only): arrows point from each value to its parent, and the height shown is the real worst-case find cost.",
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
        caption: `${view.nodes.length} node(s) · ${view.roots.length} root(s) · height ${view.height} — every find walks its whole chain${highlight.length > 0 ? ` · highlighted: find(${shortLabel(op?.value)}) walked ${highlight.length} node(s)` : ""}`,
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
    return [
      { label: "setCount", value: String(forest.setCount) },
      { label: "size", value: String(forest.size) },
      { label: "height", value: view === null ? "—" : String(view.height), hint: "worst-case find cost is O(height)" },
      {
        label: "last find path",
        value:
          view === null || op?.value === undefined
            ? "—"
            : findPath(view, String(op.value)).join(" → ") || "—",
      },
      { label: "compression", value: "none", hint: "finds never shorten the chain" },
    ];
  },
});
