/**
 * BStarTree — redistribution before splitting, targeting two-thirds occupancy.
 *
 * Visualization: the real page tree plus an occupancy table, because redistribution vs split is
 * an occupancy story, not a shape story.
 */
import { BStarTree } from "@ds/b-trees/index.ts";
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
  "Top: the real page tree from the instance's internal `_root` field (label = page keys, badge = key count). The private field is read defensively: `readRoot` type-checks it and returns null when it is missing or not page-shaped, and the view then shows a “page tree was not readable” notice instead of an invented shape. Bottom: occupancy per page. A B* tree first tries to push keys into a sibling with spare room (redistribution) and only splits when both siblings are full, splitting two pages into three — which is why it can hold its pages at roughly two-thirds full instead of half. `minFill` here is the nominal two-thirds target; the enforced minimum is the ordinary half-full bound.";

function compareOf(tree: BStarTree<number, string>): ((a: unknown, b: unknown) => number) | undefined {
  const compare = (tree as unknown as { compare?: unknown }).compare;
  return typeof compare === "function"
    ? (compare as (a: unknown, b: unknown) => number)
    : undefined;
}

export const bStarTree = defineStructure<BStarTree<number, string>>({
  meta: {
    id: "b-star-tree",
    name: "BStarTree",
    module: "b-trees",
    phase: 4,
    family: "Occupancy-optimised ordered map",
    summary:
      "B-tree variant that redistributes keys with a sibling before splitting, splitting two full pages into three and keeping pages around two-thirds full.",
    useCases:
      "Use a B* tree when page count is the scarce resource — embedded storage, flash with limited erase cycles, or an index that must stay as shallow as possible. Because it borrows room from siblings before splitting, typical occupancy rises from about 50% to about 66%, so the same entries need fewer pages and the tree is often one level shorter; that also means fewer page splits over the life of the index. The trade-off is update cost: a single insert can rewrite a sibling and its parent instead of just one page, so pageWrites per mutation is higher than in a plain B-tree. It is also more intricate to implement correctly, which is why production databases usually ship a B+ tree instead. Reach for it when reads dominate and space or tree height is the binding constraint.",
    complexity: [
      { operation: "search / get / has", bound: "O(log_order n)", note: "same descent as a B-tree" },
      {
        operation: "set (insert)",
        bound: "O(log_order n)",
        note: "may rewrite a sibling + parent to redistribute before splitting",
      },
      { operation: "delete", bound: "O(log_order n)", note: "borrow or merge, then restore occupancy" },
      { operation: "range", bound: "O(log_order n + k)" },
      { operation: "at / indexOf", bound: "O(log_order n)" },
      { operation: "bulkLoad", bound: "O(n)", note: "packs pages to the two-thirds target" },
      { operation: "occupancy", bound: "O(n / order) pages", note: "pages target ≈ 2/3 full vs ≈ 1/2 for a plain B-tree — also a constant-factor win, not a different asymptote" },
      { operation: "pageWrites per update", bound: "O(log_order n)", note: "a redistribution rewrites a sibling and its parent, so a higher constant than a plain B-tree insert" },
    ],
    caveats: [
      "`minFill` is a nominal two-thirds target; the enforced minimum is still the half-full bound.",
      "Redistribution can write a sibling and its parent, so a single insert may cost more pageWrites than a plain B-tree insert.",
      "The two-to-three split only triggers when both siblings are full, so worst-case insert work is higher.",
      "serialize() records entries only — page occupancy is not serialized.",
      "order must be an integer >= 3; undefined keys/values are rejected.",
      "Redistribution only helps when a sibling has spare room; a run of ascending inserts that always hits the rightmost page still ends in 2-to-3 splits, so track the occupancy table rather than assuming two-thirds everywhere.",
    ],
    tags: ["b* tree", "ordered map", "occupancy", "redistribution", "two-to-three split"],
  },

  factory: {
    create: () => {
      const tree = new BStarTree<number, string>({ order: 4 });
      for (const [key, value] of SEED) tree.set(key, value);
      return tree;
    },
    initialState:
      "An order-4 B* tree seeded with 10…70. Insert 80 and 90: the pages stay fuller for longer because a full page first pushes keys into a sibling.",
  },

  methods: bTreeMethods<BStarTree<number, string>>(),

  statics: bTreeStatics<BStarTree<number, string>>({
    label: "BStarTree",
    create: (options) =>
      new BStarTree<number, string>({
        order: options.order,
        compare: options.compare as ((a: number, b: number) => number) | undefined,
      }),
    deserialize: (json) => BStarTree.deserialize<number, string>(json),
  }),

  visualizer: {
    view: "Page tree + occupancy",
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
        badge: (page) => `${page.keys.length}k`,
      });
      const pages = pageEntries(root);
      const capacity = tree.order - 1;
      const target = Math.ceil((2 * capacity) / 3);
      const rows = pages.map((page, index) => [
        index,
        page.depth,
        pageLabel(page.node),
        page.keys,
        capacity,
        page.isLeaf ? "leaf" : "internal",
      ]);
      const belowTarget = pages
        .map((page, index) => (page.depth > 0 && page.keys < target ? index : -1))
        .filter((index) => index >= 0);
      const fill = averageFill(root, tree.order);
      renderSections(host, [
        {
          id: "pages",
          title: `order ${tree.order} · nominal minFill ${tree.minFill}/${tree.order} · height ${tree.height} · ${view.pages} page(s)${fill === null ? "" : ` · ${fill}% full`}`,
          render: (section) =>
            renderTree(section, view.spec, {
              maxNodes: 160,
              caption: view.highlighted.length
                ? `highlight: the page holding ${view.highlighted.join(", ")}; green = lookup path`
                : "run get / set / delete to light up a page",
            }),
        },
        {
          id: "occupancy",
          title: `Occupancy per page (two-thirds target = ${target} of ${capacity} keys); highlighted rows are below target`,
          render: (section) =>
            renderGrid(section, rows, {
              headers: ["#", "depth", "keys", "stored", "capacity", "kind"],
              highlightRows: belowTarget,
              caption:
                "B* redistributes keys into a sibling before splitting; a split turns two full pages into three, which is where the higher occupancy comes from.",
              maxRows: 40,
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
    const fill = averageFill(root, tree.order);
    return bTreeState(tree, {
      fill,
      extra: [
        {
          label: "occupancy target",
          value: `${Math.ceil((2 * (tree.order - 1)) / 3)} / ${tree.order - 1} keys (two-thirds)`,
          hint: "B* redistribution aims here; the enforced minimum stays at half-full",
        },
      ],
    });
  },
});
