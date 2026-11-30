/**
 * BalancedTreeDepq — an AVL tree used as a multiset.
 *
 * The AVL root is private and comparator-equal values share a node, so the node shape cannot be
 * observed. The page draws a logical balanced BST over the ascending contents (labelled as
 * reconstructed) and the exact ascending strip, while `height` still reports the real AVL height.
 */
import { BalancedTreeDepq } from "@ds/depq/index.ts";
import { defineStructure } from "../../registry/types.ts";
import { renderEmpty, renderSequence } from "../../viz/index.ts";
import type { LegendItem } from "../../viz/index.ts";
import {
  SEED_SUMMARY,
  SEED_VALUES,
  TONE_LEGEND,
  ascendingCells,
  clearParts,
  drawTree,
  depqMethods,
  depqStatics,
  legendInto,
  orderedTreeSpec,
  setCaption,
  show,
  vizParts,
} from "./shared.ts";
import type { DepqInstance } from "./shared.ts";

export const balancedTreeDepq = defineStructure<DepqInstance>({
  meta: {
    id: "balanced-tree-depq",
    name: "BalancedTreeDepq",
    module: "depq",
    phase: 3,
    family: "Balanced-tree DEPQ",
    summary:
      "A DEPQ backed by an AVL tree used as a multiset: push, popMin and popMax are worst-case O(log n), iteration is ascending, and comparator-equal values are kept in insertion order.",
    useCases:
      "Choose the balanced-tree DEPQ when you need a DEPQ that also supports ordered iteration, stable duplicate handling, or persistence: it is an AVL tree used as a multiset, so toArray() is ascending, comparator-equal values are kept in insertion order, and every operation is worst-case O(log n) with no amortization or laziness. Because the tree maintains subtree heights, peekMin and peekMax cost O(log n) rather than O(1) — the price of a structure that keeps the whole order rather than only the ends. That makes it the easiest DEPQ to make persistent: a path-copying AVL insert or delete touches O(log n) nodes and leaves the previous version valid, which none of the array-backed DEPQs can offer. It fits a scheduler that must both pop by priority and iterate or range-scan pending jobs, or a bounded-size cache keyed by priority where tie order matters. The trade-off is the highest constant factor and per-element memory in this module, plus recursive rebalancing; prefer a min-max heap or deap for pure end access and a two-heap for a simple array-based reference.",
    complexity: [
      { operation: "push", bound: "O(log n)", note: "AVL insert, appending to the node of an equal value" },
      { operation: "popMin / popMax", bound: "O(log n)", note: "remove the leftmost/rightmost value, then rebalance" },
      { operation: "peekMin / peekMax", bound: "O(log n)", note: "walk to the leftmost/rightmost node — not O(1)" },
      { operation: "getMin / getMax", bound: "O(log n)" },
      { operation: "build", bound: "O(n log n)", note: "reset and reinsert every value" },
      { operation: "height", bound: "O(1)", note: "the real AVL height, maintained per node" },
      { operation: "toArray / iteration", bound: "O(n)", note: "ascending, ties in insertion order" },
      { operation: "validate", bound: "O(n)", note: "ordering, multiplicities, heights and balance factors" },
    ],
    caveats: [
      "peekMin/peekMax are O(log n), not O(1): the AVL tree keeps the whole order, not just the ends.",
      "The AVL root is private and comparator-equal values share one node, so the real node shape and the per-node buckets cannot be observed.",
      "Duplicates that compare equal are all retained and returned in insertion order; popMin takes the oldest of equal minima and popMax the newest of equal maxima.",
      "undefined is rejected, and the default comparator refuses null and plain objects; there is no merge()/meld.",
      "build(values) reinserts every value (O(n log n)) rather than building bottom-up.",
    ],
    tags: ["depq", "avl", "balanced tree", "multiset", "double-ended", "persistent", "sorted iteration"],
  },

  factory: {
    create: () => {
      const queue = new BalancedTreeDepq<unknown>();
      for (const value of SEED_VALUES) queue.push(value);
      return queue;
    },
    initialState: SEED_SUMMARY,
  },

  methods: depqMethods(),
  statics: depqStatics({
    typeName: "BalancedTreeDepq",
    label: "balanced-tree DEPQ",
    deserialize: (json) => BalancedTreeDepq.deserialize(json),
  }),

  visualizer: {
    view: "Logical AVL view + exact ascending strip",
    note:
      "Reconstructed, not exact: the AVL root and its per-node duplicate buckets are private, so the tree is a balanced BST drawn from the ascending contents (its shape may differ from the stored AVL). The strip below is the real iteration order. height in the state panel is the structure's real AVL height.",
    render(host, queue) {
      if (queue.size === 0) {
        clearParts(host);
        renderEmpty(host, "empty AVL-backed DEPQ — push a value to grow the tree");
        return;
      }
      const values = queue.toArray();
      const parts = vizParts(host, ["tree", "legend", "strip"]);

      const spec = orderedTreeSpec(values);
      setCaption(
        parts.tree,
        `Logical balanced BST over ${values.length} ascending element(s) — reconstructed; the real AVL shape is private, its height is ${queue.height}${
          spec.truncated ? ` · drawing the first ${spec.count} nodes` : ""
        }`,
      );
      drawTree(parts.tree, host, spec.spec, {
        levelGap: 76,
        siblingGap: 56,
        nodeRadius: 19,
      });

      const legend: LegendItem[] = [
        { label: "leftmost = peekMin", color: TONE_LEGEND.min },
        { label: "rightmost = peekMax", color: TONE_LEGEND.max },
        { label: "shape is reconstructed", color: TONE_LEGEND.dim, shape: "dashed" },
      ];
      legendInto(parts.legend, legend);

      renderSequence(parts.strip, ascendingCells(values), {
        caption:
          "toArray() — exact ascending order (the only sorted iteration in the module besides SortedArrayDepq); ties in insertion order",
        maxCells: 40,
        pointers: [
          { index: 0, label: "peekMin", tone: "good" },
          { index: values.length - 1, label: "peekMax", tone: "hot" },
        ],
      });
    },
    dispose(host) {
      host.replaceChildren();
    },
  },

  deriveState: (queue) => [
    { label: "height", value: String(queue.height), hint: "the real AVL height (edges), maintained per node" },
    { label: "peekMin()", value: show(queue.peekMin()), hint: "leftmost value; O(log n), not O(1)" },
    { label: "peekMax()", value: show(queue.peekMax()), hint: "rightmost value; O(log n), not O(1)" },
    { label: "iteration order", value: "ascending, ties in insertion order", hint: "a stable sort order" },
    {
      label: "duplicate handling",
      value: "one AVL node per comparator-equal class",
      hint: "all equal values are retained; the per-node buckets are private",
    },
    { label: "node shape", value: "private — drawing is reconstructed", hint: "the root is not exposed" },
  ],
});
