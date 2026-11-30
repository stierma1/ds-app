/**
 * QuickFind — the eager disjoint set: every value stores its root label directly, so find is one
 * map lookup and union relabels every member of the absorbed set.
 *
 * The drawing is the id array, because that array is the whole algorithm: find reads one cell,
 * union rewrites a whole group.
 */
import { QuickFind } from "@ds/sets/index.ts";
import { defineStructure } from "../../registry/types.ts";
import {
  compose,
  disjointMethods,
  fmt,
  gridBlock,
  readForest,
  shortLabel,
} from "./common.ts";
import { lastOp, tracked } from "./last-op.ts";

const VALUES: readonly string[] = ["ana", "bea", "cid", "dan", "eve", "fay", "gil"];

function seed(): QuickFind<unknown> {
  const forest = new QuickFind<unknown>();
  for (const value of VALUES) forest.makeSet(value);
  forest.union("ana", "bea");
  forest.union("ana", "cid");
  forest.union("dan", "eve");
  forest.union("fay", "gil");
  return forest;
}

export const quickFind = defineStructure<QuickFind<unknown>>({
  meta: {
    id: "quick-find",
    name: "QuickFind",
    module: "sets",
    phase: 2,
    family: "Disjoint set (eager labels)",
    summary:
      "Eager disjoint set: every value stores its set's root label directly, so find/connected/sizeOf are O(1) but union relabels every member of the set it absorbs.",
    useCases:
      "QuickFind is the right variant when reads absolutely dominate writes: find and connected are a single map lookup with no pointer walking and no path compression, which makes it the cheapest possible membership query and safe to call from anywhere (it never mutates). That suits static equivalence checks over a graph built once, or a filter that asks 'same component?' millions of times after a short setup. The cost is union: it rewrites the label of every member of the absorbed set, so a sequence of n unions can cost O(n²) and the labels of a big group are touched repeatedly. WeightedUnionFind and UnionFind trade that away for O(log n)/O(α(n)) finds that walk parent pointers. Choose QuickFind only when the union count is small and known up front.",
    complexity: [
      { operation: "find / connected / sizeOf", bound: "O(1)", note: "one map lookup; find never mutates" },
      { operation: "makeSet", bound: "O(1)" },
      { operation: "union", bound: "O(|set of b|)", note: "relabels every member of b's set, O(n) worst" },
      { operation: "n unions", bound: "O(n²) worst", note: "the classic reason to prefer UnionFind" },
      { operation: "groups", bound: "O(n)", note: "copies every member set" },
      { operation: "delete an element", bound: "unsupported" },
    ],
    caveats: [
      "union always relabels b's set into a's, regardless of which is smaller, so the O(n) cost is easy to trigger accidentally.",
      "A long sequence of unions is O(n²): this is the textbook counter-example, not a general-purpose workhorse.",
      "Stores a member Set per root as well as the id map, so memory is higher than QuickUnion's two maps.",
      "There is no element removal and no balancing to soften a bad union order.",
    ],
    tags: ["disjoint set", "quick find", "eager", "connectivity", "O(1) find"],
  },

  factory: {
    create: () => seed(),
    initialState:
      "7 names in 3 groups: {ana, bea, cid}, {dan, eve}, {fay, gil}. Every value's label is its group root, so find is one lookup — and union(ana, dan) rewrites two labels.",
  },

  methods: tracked(disjointMethods<unknown>()),

  statics: [
    {
      name: "deserialize",
      signature: "static deserialize<E>(json): QuickFind<E>",
      doc: "Rebuild the groups recorded by serialize().",
      params: [
        {
          name: "json",
          type: "string | object",
          required: true,
          kind: "json",
          placeholder: '{"type":"QuickFind","version":1,"groups":[["ana","bea"]]}',
          description: "Serialized QuickFind record.",
        },
      ],
      invoke: (args) => {
        const json = args[0];
        if (json === undefined) throw new TypeError("json is required");
        return QuickFind.deserialize(json);
      },
      returnsInstance: true,
    },
  ],

  visualizer: {
    view: "Id array (value → root label)",
    note: "Every value's label is read with find(), which QuickFind guarantees is O(1) and side-effect free — the table is exactly the internal id array.",
    render(host, forest) {
      const op = lastOp(forest);
      const values = [...forest.values()];
      const rows = values.map((value) => {
        const root = forest.find(value);
        return [shortLabel(value), shortLabel(root), String(forest.sizeOf(value)), Object.is(value, op?.value) ? "← last op" : ""];
      });
      // A clear()/delete leaves op.value pointing at a value that no longer exists.
      const lastRoot = values.some((value) => Object.is(value, op?.value))
        ? forest.find(op?.value as never)
        : undefined;
      const view = readForest(forest);
      compose(host, [
        gridBlock(
          `${forest.setCount} set(s) · ${forest.size} value(s)`,
          rows.length === 0 ? [["—", "—", "—", ""]] : rows,
          ["value", "id[] = root", "set size", "last op"],
          {
            caption:
              op === undefined
                ? "find(v) is a single read of id[v]: that is why lookups are O(1). union(a, b) rewrites every member of b's set."
                : `${op.op}(${shortLabel(op.value)}) → root ${lastRoot === undefined ? "—" : shortLabel(lastRoot)} · union relabels the whole absorbed group, so its cost is the group's size (not a pointer write).`,
            highlightRows: rows
              .map((row, index) => (row[3] === "← last op" ? index : -1))
              .filter((index) => index >= 0),
            emptyLabel: "empty set",
          },
        ),
        gridBlock(
          "why find is O(1) and union is O(n)",
          [
            ["find", "read id[v] and return it: one map lookup, no pointer chasing"],
            ["union(a, b)", "every member of b's group is relabelled to a's root and copied into a's Set"],
            ["worst case", "n unions over n values relabel O(n) members each → O(n²)"],
            ["no compression", "nothing to compress: the label IS the root"],
          ],
          ["operation", "cost"],
          {
            caption: view === null ? undefined : `current height is at most 1 (${view.roots.length} roots)`,
          },
        ),
        gridBlock(
          "group sizes",
          forest.groups().map((group, index) => [
            `g${index}`,
            shortLabel(group[0]),
            String(group.length),
            `${fmt((group.length / Math.max(forest.size, 1)) * 100, 0)}%`,
          ]),
          ["group", "root label", "members", "share"],
        ),
      ]);
    },
    dispose(host) {
      host.replaceChildren();
    },
  },

  deriveState: (forest) => {
    const op = lastOp(forest);
    return [
      { label: "setCount", value: String(forest.setCount) },
      { label: "size", value: String(forest.size) },
      { label: "roots", value: String(forest.setCount), hint: "one label per group" },
      {
        label: "largest group",
        value: forest.size === 0 ? "—" : String(Math.max(...forest.groups().map((group) => group.length))),
      },
      { label: "last op", value: op === undefined ? "—" : `${op.op}(${shortLabel(op.value)})` },
      { label: "find cost", value: "O(1)", hint: "one map lookup, never mutates" },
      { label: "union cost", value: "O(members of b's set)", hint: "relabels the absorbed group" },
    ];
  },
});
