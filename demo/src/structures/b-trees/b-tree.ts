/**
 * BTree — the general, configurable-order member of the family.
 *
 * Visualization: the real page tree read from the live instance (see `pages.ts` for why
 * `serialize()` cannot supply it), with an honest fallback when that field is unavailable.
 */
import { BTree } from "@ds/b-trees/index.ts";
import { defineStructure } from "../../registry/types.ts";
import type { SnapshotField } from "../../registry/types.ts";
import { renderTree, treeFromOrdered } from "../../viz/index.ts";
import {
  averageFill,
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
  "Each circle is one page of the live tree, read from the instance's internal `_root` field (private, read defensively): the label is that page's sorted keys and the badge is how many keys it stores. A lookup is highlighted as the real root-to-leaf path — that is the page-I/O story. If the field were unavailable the view falls back to a balanced logical tree over the ordered entries, which is not the real page shape.";

function compareOf(tree: BTree<number, string>): ((a: unknown, b: unknown) => number) | undefined {
  const compare = (tree as unknown as { compare?: unknown }).compare;
  return typeof compare === "function"
    ? (compare as (a: unknown, b: unknown) => number)
    : undefined;
}

export const bTree = defineStructure<BTree<number, string>>({
  meta: {
    id: "b-tree",
    name: "BTree",
    module: "b-trees",
    phase: 4,
    family: "Block-oriented ordered map",
    summary:
      "Self-balancing multi-way search tree built for page-oriented storage: each node is one page holding up to order - 1 sorted keys, and every leaf sits at the same depth.",
    useCases:
      "Reach for a B-tree when the data does not fit in memory and the cost that matters is the number of pages touched, not the number of comparisons. Its branching factor is chosen from the device's block size — with 4 KiB pages and 16-byte entries an order in the hundreds keeps a billion keys three levels deep, so a lookup is three I/Os instead of the ~30 pointer chases a binary search tree would need. Compared with a hash table it keeps order, so ranges, predecessors and successor queries stay cheap; compared with a B+ tree its internal pages also carry entries, which makes short point lookups slightly cheaper but range scans slightly less streaming-friendly. Order is a construction-time decision because every page's shape, split threshold and occupancy bound derive from it — this demo shows order 4, where each page is a 2-, 3- or 4-node, the same shapes as a 2-3-4 tree. This is the structure behind database indexes, file systems and on-disk key-value stores.",
    complexity: [
      { operation: "search / get / has", bound: "O(log_order n)", note: "one page read per level ≈ log_order n I/Os" },
      { operation: "set (insert)", bound: "O(log_order n)", note: "split the overflowing page on the way back up" },
      { operation: "delete", bound: "O(log_order n)", note: "borrow from a sibling or merge under-full pages" },
      { operation: "min / max", bound: "O(log_order n)", note: "walk to the leftmost / rightmost leaf" },
      { operation: "predecessor / successor", bound: "O(log_order n)" },
      { operation: "at / indexOf", bound: "O(log_order n)", note: "cached subtree counts keep rank logarithmic" },
      { operation: "range", bound: "O(log_order n + k)", note: "k = returned entries" },
      { operation: "bulkLoad", bound: "O(n)", note: "builds full pages bottom-up from sorted entries" },
      { operation: "height", bound: "O(1)", note: "cached; -1 when empty" },
      { operation: "space", bound: "O(n)", note: "each page is between minFill - 1 and order - 1 keys full" },
    ],
    caveats: [
      "order must be an integer >= 3; the root is the only page allowed below minFill.",
      "undefined is reserved by the library: set(key, undefined) and undefined keys are rejected.",
      "serialize() records the entries only — the page layout is not part of the public record.",
      "bulkLoad replaces the contents and throws RangeError when the input is not sorted ascending.",
      "Page counters are simulated: every node counts as one page, they are not real disk I/O.",
      "Splits promote the lower median, so SEQUENTIAL ascending inserts leave each split's left page holding a single key: 500 ascending keys at order 4 need ~400 pages. That is the real shape (a 2-3-4 top-down split behaves the same), not a drawing artifact — random order or bulkLoad packs pages far denser.",
    ],
    tags: ["b-tree", "ordered map", "disk", "pages", "range scan", "index"],
  },

  factory: {
    create: () => {
      const tree = new BTree<number, string>({ order: 4 });
      for (const [key, value] of SEED) tree.set(key, value);
      return tree;
    },
    initialState:
      "An order-4 B-tree seeded with 10…70. Order 4 means every page is a 2-, 3- or 4-node, exactly the shapes of a 2-3-4 tree; 7 ascending inserts already produced one split.",
  },

  methods: bTreeMethods<BTree<number, string>>(),

  statics: bTreeStatics<BTree<number, string>>({
    label: "BTree",
    create: (options) =>
      new BTree<number, string>({
        order: options.order,
        compare: options.compare as ((a: number, b: number) => number) | undefined,
      }),
    deserialize: (json) => BTree.deserialize<number, string>(json),
  }),

  visualizer: {
    view: "Page tree (real pages)",
    note: NOTE,
    render(host, tree) {
      const root = readRoot(tree);
      if (!root) {
        const entries = tree.toArray();
        const fallback = treeFromOrdered(entries.map(([key]) => key));
        renderSections(host, [
          {
            id: "fallback",
            title: "Logical ordered view — the live page tree was not readable, so this is NOT the real shape",
            render: (section) =>
              renderTree(section, fallback.spec, { caption: "balanced layout over the sorted keys" }),
          },
        ]);
        return;
      }
      const view = pageTreeSpec(root, {
        entriesInInternal: true,
        compare: compareOf(tree),
        probe: probeOf(tree),
        maxPages: 160,
      });
      const fill = averageFill(root, tree.order);
      renderSections(host, [
        {
          id: "pages",
          title: `order ${tree.order} · minFill ${tree.minFill} · height ${tree.height} · ${view.pages} page(s) drawn${view.truncated ? " (capped)" : ""}${fill === null ? "" : ` · ${fill}% full`}`,
          render: (section) =>
            renderTree(section, view.spec, {
              maxNodes: 160,
              caption: view.highlighted.length
                ? `highlight: the page holding ${view.highlighted.join(", ")}; green pages are on the lookup path`
                : "run get / set / delete to light up the page a lookup touches",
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
    return bTreeState(tree, {
      fill: averageFill(root, tree.order),
      extra: [
        {
          label: "page shapes",
          value:
            tree.order === 4
              ? "order 4 ⇒ 2-node / 3-node / 4-node pages"
              : `each page holds ${tree.minFill - 1}…${tree.order - 1} keys`,
        },
      ],
    });
  },
});
