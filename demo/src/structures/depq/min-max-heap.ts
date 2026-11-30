/**
 * MinMaxHeap — array-backed alternating min/max-level heap.
 *
 * Honest visualization: `toArray()` is the backing array in level order, so index arithmetic
 * (children 2i+1 / 2i+2) recovers the real tree. Even depths are min levels, odd depths are max
 * levels; that parity is the whole invariant, so the drawing colours it explicitly.
 */
import { MinMaxHeap } from "@ds/depq/index.ts";
import { defineStructure } from "../../registry/types.ts";
import { renderEmpty } from "../../viz/index.ts";
import type { LegendItem } from "../../viz/index.ts";
import {
  SEED_SUMMARY,
  SEED_VALUES,
  TONE_LEGEND,
  clearParts,
  drawTree,
  depthOf,
  depqMethods,
  depqStatics,
  heapArraySpec,
  legendInto,
  renderValueBars,
  setCaption,
  show,
  toneByLevel,
  vizParts,
} from "./shared.ts";
import type { DepqInstance } from "./shared.ts";

/** The larger of the two max-level roots; mirrors `peekMax()`. */
function maxIndexOf(queue: DepqInstance, values: readonly unknown[]): number {
  if (values.length <= 1) return 0;
  if (values.length === 2) return 1;
  return queue.compare(values[1], values[2]) >= 0 ? 1 : 2;
}

export const minMaxHeap = defineStructure<DepqInstance>({
  meta: {
    id: "min-max-heap",
    name: "MinMaxHeap",
    module: "depq",
    phase: 3,
    family: "Array-backed DEPQ (alternating levels)",
    summary:
      "A single array shaped as a complete binary tree whose even levels are min levels and odd levels are max levels, giving O(1) access to both extremes and O(log n) updates.",
    useCases:
      "Reach for a min-max heap when you need both ends of a priority queue and want one array with no extra indirection: peekMin and peekMax are O(1) and every update is O(log n) with good cache behaviour. Compared with a deap it stores one array instead of a reserved root plus mirrored halves, and its deletion path inspects children and grandchildren rather than walking a mirror correspondence, which usually makes it both faster and easier to get right. It is a strong default for a scheduler that must run the highest-priority job next while also being able to expire the least urgent one, and for a bandwidth shaper that polices the largest and smallest flows at the same time. The trade-offs are that min versus max level must be tracked by depth parity, trickle-down has more cases than a plain binary heap, and there is no destructive merge. Because the state is one compact array it snapshots and persists trivially, which is why it is often the first DEPQ a system makes durable; choose a two-heap when obvious correctness matters more than constants, or an interval heap when each node should carry explicit bounds.",
    complexity: [
      { operation: "push", bound: "O(log n)", note: "append, then bubble up min or max levels" },
      { operation: "popMin / popMax", bound: "O(log n)", note: "trickle down through children and grandchildren" },
      { operation: "peekMin / peekMax", bound: "O(1)", note: "array slot 0 and the larger of slots 1 and 2" },
      { operation: "getMin / getMax", bound: "O(1)", note: "aliases for the peeks" },
      { operation: "build", bound: "O(n)", note: "Floyd bottom-up trickle-down" },
      { operation: "height", bound: "O(1)", note: "31 - clz32(size), edges of the complete tree" },
      { operation: "toArray / iteration", bound: "O(n)", note: "level order, not sorted order" },
      { operation: "validate", bound: "O(n)", note: "checks parent and grandparent orderings" },
      { operation: "clear", bound: "O(1)" },
    ],
    caveats: [
      "toArray() is the backing array in level order, not sorted order; iteration inherits that order.",
      "Even depths must be min levels and odd depths max levels — hand-editing the array would destroy the invariant that peekMax() relies on.",
      "undefined is rejected as a value, and the default comparator refuses null and plain objects.",
      "There is no merge()/meld: the DEPQs in this module have no destructive merge, unlike the meldable heaps.",
      "build(values) replaces the contents instead of appending to them.",
    ],
    tags: ["depq", "heap", "min-max", "array", "priority queue", "double-ended"],
  },

  factory: {
    create: () => {
      const queue = new MinMaxHeap<unknown>();
      for (const value of SEED_VALUES) queue.push(value);
      return queue;
    },
    initialState: SEED_SUMMARY,
  },

  methods: depqMethods(),
  statics: depqStatics({
    typeName: "MinMaxHeap",
    label: "min-max heap",
    deserialize: (json) => MinMaxHeap.deserialize(json),
  }),

  visualizer: {
    view: "Exact level-order tree",
    note:
      "Exact shape: MinMaxHeap stores one array in level order, so node i's children are 2i+1 and 2i+2. Green nodes sit on even-depth min levels, amber nodes on odd-depth max levels; the two highlighted roots are peekMin() and peekMax(). The strip below is the same backing array.",
    render(host, queue) {
      if (queue.size === 0) {
        clearParts(host);
        renderEmpty(host, "empty min-max heap — push a value to rebuild the levels");
        return;
      }
      const values = queue.toArray();
      const maxIndex = maxIndexOf(queue, values);
      const parts = vizParts(host, ["tree", "legend", "bars"]);

      const spec = heapArraySpec({
        values,
        tone: (index) => toneByLevel(index),
        badge: (index) =>
          index === 0 ? "min" : index === maxIndex ? "max" : undefined,
        highlight: (index) => index === 0 || index === maxIndex,
        maxNodes: 96,
      });
      setCaption(
        parts.tree,
        `Backing array as a complete tree · ${values.length} elements · ${queue.height} edge-level(s) · node i → children 2i+1, 2i+2${
          spec.truncated ? ` · drawing the first ${spec.count} nodes` : ""
        }`,
      );
      drawTree(parts.tree, host, spec.spec, {
        levelGap: 76,
        siblingGap: 54,
        nodeRadius: 19,
      });

      const legend: LegendItem[] = [
        { label: "min level (even depth)", color: TONE_LEGEND.min },
        { label: "max level (odd depth)", color: TONE_LEGEND.max },
        { label: "peekMin / peekMax", color: TONE_LEGEND.accent, shape: "square" },
      ];
      legendInto(parts.legend, legend);

      renderValueBars(parts.bars, values, {
        caption:
          "Backing array in level order — index 0 is peekMin(); the larger of index 1 and 2 is peekMax()",
        tone: (index) => (depthOf(index) % 2 === 0 ? "good" : "hot"),
        label: (index) => `i${index}`,
        height: 150,
      });
    },
    dispose(host) {
      host.replaceChildren();
    },
  },

  deriveState: (queue) => {
    const size = queue.size;
    const height = queue.height;
    const levels = size === 0 ? 0 : height + 1;
    return [
      { label: "height", value: String(height), hint: "edges in the complete tree over `size` nodes" },
      { label: "levels", value: String(levels), hint: "even depths are min levels, odd depths max levels" },
      { label: "peekMin()", value: show(queue.peekMin()) },
      { label: "peekMax()", value: show(queue.peekMax()) },
      {
        label: "min / max levels",
        value:
          levels === 0
            ? "—"
            : `${Math.ceil(levels / 2)} min · ${Math.floor(levels / 2)} max`,
      },
      {
        label: "iteration order",
        value: "array order (level order)",
        hint: "the only sorted iteration in this module belongs to SortedArrayDepq and BalancedTreeDepq",
      },
    ];
  },
});
