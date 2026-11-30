/**
 * BPlusTree — every entry lives in a leaf and the leaves form a doubly-linked chain.
 *
 * Visualization: the real page tree plus the leaf chain, which is the whole point of the variant.
 */
import { BPlusTree } from "@ds/b-trees/index.ts";
import { defineStructure } from "../../registry/types.ts";
import type { SnapshotField } from "../../registry/types.ts";
import { renderEmpty, renderLinked, renderTree } from "../../viz/index.ts";
import type { LinkedNodeSpec } from "../../viz/linked.ts";
import {
  averageFill,
  descend,
  leafChain,
  pageLabel,
  pageTreeSpec,
  probeOf,
  readRoot,
} from "./pages.ts";
import type { PageNode } from "./pages.ts";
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
  "Top row: the real page tree read from the instance's internal `_root` field — separators live in internal pages, entries only in leaves (green). Bottom row: the doubly-linked leaf chain (`next` solid, `prev` dashed) that makes a range scan one descent plus a linear walk. Both come from the live instance; if `_root` were unavailable the tree row falls back to a logical ordered view and says so.";

function compareOf(tree: BPlusTree<number, string>): ((a: unknown, b: unknown) => number) | undefined {
  const compare = (tree as unknown as { compare?: unknown }).compare;
  return typeof compare === "function"
    ? (compare as (a: unknown, b: unknown) => number)
    : undefined;
}

function hotLeaf(tree: BPlusTree<number, string>, root: PageNode): PageNode | null {
  const probe = probeOf(tree);
  if (probe.kind !== "key") return null;
  const path = descend(root, probe.key, compareOf(tree), false);
  return path ? (path[path.length - 1] ?? null) : null;
}

export const bPlusTree = defineStructure<BPlusTree<number, string>>({
  meta: {
    id: "b-plus-tree",
    name: "BPlusTree",
    module: "b-trees",
    phase: 4,
    family: "Leaf-linked ordered map",
    summary:
      "B-tree variant that stores every entry in a leaf and links the leaves into a doubly-linked chain, so range scans descend once and then stream across the chain.",
    useCases:
      "Choose a B+ tree when the workload is scan-heavy: reporting, time-series windows, pagination and `WHERE key BETWEEN …` all become one root-to-leaf descent followed by a pointer walk over leaves that sit next to each other on disk. Because internal pages hold only separators, they fan out further than a plain B-tree's pages of the same size, which usually shaves a level off the tree and makes the common case of a full scan cheaper still. The price is that a point lookup must always reach a leaf — a plain B-tree can answer from an internal page — and every separator is duplicated storage. Compared with an LSM tree it offers predictable read latency and in-place updates instead of compaction, at the cost of random writes. This is the layout used by most relational database indexes and by file-system directory indexes.",
    complexity: [
      { operation: "search / get / has", bound: "O(log_order n)", note: "always descends to a leaf, then scans that leaf" },
      { operation: "set (insert)", bound: "O(log_order n)", note: "splits a leaf and promotes its first key" },
      { operation: "delete", bound: "O(log_order n)", note: "repairs underflow and keeps next/prev intact" },
      { operation: "range", bound: "O(log_order n + k)", note: "one descent, then follow the leaf chain" },
      { operation: "min / max", bound: "O(log_order n)", note: "leftmost / rightmost leaf" },
      { operation: "at / indexOf", bound: "O(log_order n)", note: "cached subtree counts" },
      { operation: "bulkLoad", bound: "O(n)", note: "builds leaves, links them, then builds separator levels" },
      { operation: "space", bound: "O(n)", note: "separators are duplicated in internal pages" },
    ],
    caveats: [
      "Separator keys in internal pages are lower bounds: after a delete one can be stale, so containment is only decided at a leaf.",
      "A point lookup always pays a full root-to-leaf path; a plain B-tree can stop at an internal page.",
      "The leaf chain is not part of the public API surface (no accessor); this view reads it from the private `_root`.",
      "serialize() records entries only — leaf links and page shape are not serialized.",
      "order must be an integer >= 3; undefined keys/values are rejected.",
    ],
    tags: ["b+ tree", "ordered map", "leaf chain", "range scan", "database index"],
  },

  factory: {
    create: () => {
      const tree = new BPlusTree<number, string>({ order: 4 });
      for (const [key, value] of SEED) tree.set(key, value);
      return tree;
    },
    initialState:
      "An order-4 B+ tree seeded with 10…70: two internal separators over three linked leaves. Run range(20, 60) and watch the leaf chain carry the scan.",
  },

  methods: bTreeMethods<BPlusTree<number, string>>(),

  statics: bTreeStatics<BPlusTree<number, string>>({
    label: "BPlusTree",
    create: (options) =>
      new BPlusTree<number, string>({
        order: options.order,
        compare: options.compare as ((a: number, b: number) => number) | undefined,
      }),
    deserialize: (json) => BPlusTree.deserialize<number, string>(json),
  }),

  visualizer: {
    view: "Page tree + leaf chain",
    note: NOTE,
    render(host, tree) {
      const root = readRoot(tree);
      if (!root) {
        renderSections(host, [
          {
            id: "empty",
            title: "The live page tree was not readable, so only the ordered entries can be shown",
            render: (section) => renderEmpty(section, "page tree unavailable"),
          },
        ]);
        return;
      }
      const view = pageTreeSpec(root, {
        entriesInInternal: false,
        compare: compareOf(tree),
        probe: probeOf(tree),
        maxPages: 160,
        leafTone: "good",
        badge: (page, isLeaf) => (isLeaf ? `${page.keys.length}e` : "sep"),
      });
      const leaves = leafChain(root);
      const hot = hotLeaf(tree, root);
      const chain: LinkedNodeSpec[] = leaves.map((leaf) => ({
        label: pageLabel(leaf),
        sub: `${leaf.keys.length} entr${leaf.keys.length === 1 ? "y" : "ies"}`,
        tone: leaf === hot ? "hot" : "normal",
        title: leaf.keys.join(", "),
      }));
      const fill = averageFill(root, tree.order);
      renderSections(host, [
        {
          id: "pages",
          title: `order ${tree.order} · height ${tree.height} · ${view.pages} page(s)${fill === null ? "" : ` · ${fill}% full`} · green = leaf pages`,
          render: (section) =>
            renderTree(section, view.spec, {
              maxNodes: 160,
              caption: view.highlighted.length
                ? `highlight: lookup path to the leaf holding ${view.highlighted.join(", ")}`
                : "run get / range to light up the descent path",
            }),
        },
        {
          id: "chain",
          title: `Leaf chain · ${leaves.length} leaf/leaves in key order (next →, prev ← dashed)`,
          render: (section) =>
            leaves.length === 0
              ? renderEmpty(section, "empty tree — no leaf chain")
              : renderLinked(section, chain, {
                  prev: true,
                  head: "head",
                  tail: "tail",
                  maxNodes: 24,
                  caption: "range scans enter at one leaf and follow next; that is why the chain exists",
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
    const leaves = leafChain(root);
    return bTreeState(tree, {
      fill: averageFill(root, tree.order),
      extra: [
        { label: "leaves", value: root ? String(leaves.length) : "—", hint: "linked leaf pages" },
        {
          label: "leaf entries",
          value: root ? String(leaves.reduce((total, leaf) => total + leaf.keys.length, 0)) : "—",
          hint: "every entry lives in a leaf",
        },
      ],
    });
  },
});
