/**
 * TwoThreeFourTree — the B-tree whose order is pinned at 4.
 *
 * Visualization: the real 2-3-4 page tree, with each page badged by its node shape, plus a
 * shape census. The fixed order is called out in caveats and in the constructor static.
 */
import { TwoThreeFourTree } from "@ds/b-trees/index.ts";
import { defineStructure } from "../../registry/types.ts";
import type { SnapshotField } from "../../registry/types.ts";
import { renderGrid, renderTree } from "../../viz/index.ts";
import {
  averageFill,
  pageEntries,
  pageLabel,
  pageTreeSpec,
  probeOf,
  readRoot,
} from "./pages.ts";
import { renderSections } from "./sections.ts";
import { bTreeMethods, bTreeState, bTreeStatics } from "./shared.ts";

const SEED: readonly (readonly [number, string])[] = [
  [10, "ten"],
  [20, "twenty"],
  [30, "thirty"],
  [40, "forty"],
  [50, "fifty"],
  [60, "sixty"],
  [70, "seventy"],
];

const NOTE =
  "Each circle is one 2-3-4 page read from the instance's internal `_root` field: 2-node, 3-node or 4-node, labelled with its keys and badged with the shape. The private field is read defensively: `readRoot` type-checks it and returns null when it is missing or not page-shaped, and the view then shows a “page tree was not readable” notice instead of an invented shape. Every leaf is at the same depth, and a 4-node is split on the way down, which is exactly the red-black colour flip you see in a 2-3-4-as-red-black isomorphism. The order is fixed at 4 — this class rejects any other order.";

function compareOf(tree: TwoThreeFourTree<number, string>): ((a: unknown, b: unknown) => number) | undefined {
  const compare = (tree as unknown as { compare?: unknown }).compare;
  return typeof compare === "function"
    ? (compare as (a: unknown, b: unknown) => number)
    : undefined;
}

function shapeName(keys: number): string {
  return keys === 1 ? "2-node" : keys === 2 ? "3-node" : keys === 3 ? "4-node" : `${keys + 1}-node`;
}

export const twoThreeFourTree = defineStructure<TwoThreeFourTree<number, string>>({
  meta: {
    id: "two-three-four-tree",
    name: "TwoThreeFourTree",
    module: "b-trees",
    phase: 4,
    family: "Fixed-order B-tree (order 4)",
    summary:
      "B-tree with the order pinned at 4: every page is a 2-, 3- or 4-node and splits top-down, which makes it the pedagogical isomorph of the red-black tree.",
    useCases:
      "Use this structure to understand red-black trees without rotations: a 2-3-4 tree with split-on-the-way-down performs exactly the node transformations that a red-black insert performs as colour flips, so the two have a one-to-one correspondence between shapes and operations. As a working container it is a perfectly good order-4 B-tree, and it is what many textbook B-tree exercises, in-memory ordered maps with small records, and interview explanations actually describe. The catch is that the order is a language-level constant: this class rejects anything but 4, so you cannot tune the page width for a bigger record or a real disk block. If you need a tunable fan-out, use BTree; if you need a scan-friendly fan-out, use BPlusTree. Reach for it when clarity of the shape matters more than tuning.",
    complexity: [
      { operation: "search / get / has", bound: "O(log n)", note: "at most log_4 n pages; each page has 1–3 keys" },
      { operation: "set (insert)", bound: "O(log n)", note: "4-nodes are split on the way DOWN, so one pass suffices" },
      { operation: "delete", bound: "O(log n)", note: "borrow / merge with 2-node repair" },
      { operation: "range", bound: "O(log n + k)" },
      { operation: "min / max", bound: "O(log n)" },
      { operation: "at / indexOf", bound: "O(log n)" },
      { operation: "bulkLoad", bound: "O(n)" },
      { operation: "order", bound: "fixed at 4", note: "not configurable; other orders throw RangeError" },
    ],
    caveats: [
      "The order is FIXED at 4: new TwoThreeFourTree({ order: 6 }) throws RangeError, and this adapter exposes no order parameter.",
      "Nodes hold only 1–3 keys, so the tree is deeper than a tuneable B-tree with a larger order.",
      "serialize() records entries only — the 2/3/4-node shapes are not serialized.",
      "undefined keys/values are rejected by the library.",
      "The async/Promise mirror exists but is documented, not runnable, in this demo.",
      "A 4-node split promotes the lower median, leaving a 1-key left page — the classic top-down 2-3-4 split. Sequential ascending inserts therefore keep many 1-key pages; insert a shuffled order to see the shapes fill out.",
    ],
    tags: ["2-3-4 tree", "b-tree", "red-black isomorph", "pedagogical", "ordered map"],
  },

  factory: {
    create: () => {
      const tree = new TwoThreeFourTree<number, string>();
      for (const [key, value] of SEED) tree.set(key, value);
      return tree;
    },
    initialState:
      "An order-4 (fixed) 2-3-4 tree seeded with 10…70. Insert 80 to watch a 4-node split as the insertion descends; compare the shapes with the red-black tree's colour flips.",
  },

  methods: bTreeMethods<TwoThreeFourTree<number, string>>(),

  statics: bTreeStatics<TwoThreeFourTree<number, string>>({
    label: "TwoThreeFourTree",
    orderFixed: true,
    create: (options) =>
      new TwoThreeFourTree<number, string>({
        compare: options.compare as ((a: number, b: number) => number) | undefined,
      }),
    deserialize: (json) => TwoThreeFourTree.deserialize<number, string>(json),
  }),

  visualizer: {
    view: "2-3-4 node tree",
    note: NOTE,
    render(host, tree) {
      const root = readRoot(tree);
      if (!root) {
        renderGrid(host, [], { emptyLabel: "the live page tree was not readable" });
        return;
      }
      const view = pageTreeSpec(root, {
        entriesInInternal: true,
        compare: compareOf(tree),
        probe: probeOf(tree),
        maxPages: 160,
        badge: (page) => (page.keys.length === 1 ? "2" : page.keys.length === 2 ? "3" : page.keys.length === 3 ? "4" : `${page.keys.length + 1}`),
      });
      const pages = pageEntries(root);
      const counts = new Map<string, number>();
      for (const page of pages) {
        const name = shapeName(page.keys);
        counts.set(name, (counts.get(name) ?? 0) + 1);
      }
      const rows = (["2-node", "3-node", "4-node"] as const).map((name) => [
        name,
        counts.get(name) ?? 0,
        name === "2-node" ? "1 key, 2 children" : name === "3-node" ? "2 keys, 3 children" : "3 keys, 4 children",
      ]);
      const fill = averageFill(root, tree.order);
      renderSections(host, [
        {
          id: "nodes",
          title: `order fixed at 4 · minFill ${tree.minFill} · height ${tree.height} · ${pages.length} page(s)${fill === null ? "" : ` · ${fill}% full`}`,
          render: (section) =>
            renderTree(section, view.spec, {
              maxNodes: 160,
              caption: view.highlighted.length
                ? `highlight: the node holding ${view.highlighted.join(", ")}; green = descent path`
                : "run get / set / delete to light up the node a lookup touches",
            }),
        },
        {
          id: "shapes",
          title: "Node-shape census — this is the whole tree, no other shapes are possible",
          render: (section) =>
            renderGrid(section, rows, {
              headers: ["shape", "count", "meaning"],
              caption:
                "2-3-4 trees contain only these three node shapes; a red-black tree encodes them as black nodes with 0/1/2 red children.",
              emptyLabel: "empty tree",
            }),
        },
      ]);
    },
    dispose(host) {
      host.replaceChildren();
    },
  },

  deriveState: (tree): readonly SnapshotField[] => {
    const root = readRoot(tree);
    const pages = pageEntries(root);
    const counts = new Map<string, number>();
    for (const page of pages) {
      const name = shapeName(page.keys);
      counts.set(name, (counts.get(name) ?? 0) + 1);
    }
    return bTreeState(tree, {
      fill: averageFill(root, tree.order),
      extra: [
        {
          label: "node shapes",
          value: pages.length === 0 ? "—" : [...counts.entries()].map(([name, count]) => `${name}×${count}`).join(" · "),
          hint: "only 2-, 3- and 4-nodes exist",
        },
        {
          label: "shape rule",
          value: "2 / 3 / 4 nodes only",
          hint: "the order is fixed at 4, so no other node shape can occur",
        },
      ],
    });
  },
});
