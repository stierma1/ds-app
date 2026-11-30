/**
 * SortedArrayDepq — ascending array, O(1) ends, O(n) insertion.
 *
 * The backing array is the whole story, so the page shows it as bars (monotone by construction) and
 * draws the *implied* balanced search tree that `height` refers to. The array itself is the truth;
 * the tree is labelled as implied, never as stored nodes.
 */
import { SortedArrayDepq } from "@ds/depq/index.ts";
import { defineStructure } from "../../registry/types.ts";
import { renderEmpty } from "../../viz/index.ts";
import type { LegendItem } from "../../viz/index.ts";
import {
  SEED_SUMMARY,
  SEED_VALUES,
  TONE_LEGEND,
  clearParts,
  drawTree,
  depqMethods,
  depqStatics,
  legendInto,
  orderedTreeSpec,
  renderValueBars,
  setCaption,
  show,
  vizParts,
} from "./shared.ts";
import type { DepqInstance } from "./shared.ts";

export const sortedArrayDepq = defineStructure<DepqInstance>({
  meta: {
    id: "sorted-array-depq",
    name: "SortedArrayDepq",
    module: "depq",
    phase: 3,
    family: "Sorted-array DEPQ",
    summary:
      "A DEPQ backed by an array kept in ascending order: both ends are O(1) to inspect and remove, while insertion binary-searches and shifts the tail in O(n).",
    useCases:
      "The sorted-array DEPQ is the right choice when the queue is small, reads dominate writes, or you need the contents in order anyway: both ends are O(1) to inspect and remove, iteration is ascending, and the whole thing is one array with no heap invariant to debug. Insertion is O(n) because it binary-searches the position and shifts the tail, so it is a poor fit for a hot scheduler with thousands of pushes per second, but excellent for small work queues, n-best lists, and reference models in tests where you want an obviously correct answer to compare a heap against. A moving head index makes popMin O(1) amortized, so a workload that only ever drains from the low end never pays the compaction cost. Compared with a min-max heap it trades O(log n) push for O(n) push, and it uses less memory per element and far less code. If you need to snapshot or persist the queue, a sorted array is the simplest possible format; if pushes dominate, move to one of the heap-shaped DEPQs.",
    complexity: [
      { operation: "push", bound: "O(n)", note: "binary search for the position, then shift the tail" },
      { operation: "popMin", bound: "O(1) amortized", note: "advances a head index; occasional compaction" },
      { operation: "popMax", bound: "O(1)", note: "removes the final element" },
      { operation: "peekMin / peekMax", bound: "O(1)", note: "first live element / last element" },
      { operation: "getMin / getMax", bound: "O(1)" },
      { operation: "build", bound: "O(n log n)", note: "copy and sort once" },
      { operation: "height", bound: "O(1)", note: "height of the implied perfectly balanced search tree over the contents" },
      { operation: "toArray / iteration", bound: "O(n)", note: "ascending — the only sorted iteration besides BalancedTreeDepq" },
      { operation: "validate", bound: "O(n)", note: "checks the head index and ascending order" },
    ],
    caveats: [
      "push() is O(n): it shifts every later element, so this is not a DEPQ for write-heavy queues.",
      "The discarded prefix of the array is not exposed; toArray() returns the live window from the internal head index.",
      "height is the height of a hypothetical perfectly balanced search tree over the contents — there are no nodes, and the drawing says so.",
      "undefined is rejected, and the default comparator refuses null and plain objects; there is no merge()/meld.",
      "Duplicates are kept and popMin returns the oldest of equal minima.",
    ],
    tags: ["depq", "sorted array", "double-ended", "small queue", "reference model", "sorted iteration"],
  },

  factory: {
    create: () => {
      const queue = new SortedArrayDepq<unknown>();
      for (const value of SEED_VALUES) queue.push(value);
      return queue;
    },
    initialState: SEED_SUMMARY,
  },

  methods: depqMethods(),
  statics: depqStatics({
    typeName: "SortedArrayDepq",
    label: "sorted-array DEPQ",
    deserialize: (json) => SortedArrayDepq.deserialize(json),
  }),

  visualizer: {
    view: "Backing array + implied balanced tree",
    note:
      "The array is the real storage: toArray() is ascending (the discarded head prefix is not exposed), so the bar chart is the actual live window. The tree is the perfectly balanced search tree that this class's height is defined over — it is labelled implied, because no nodes are stored.",
    render(host, queue) {
      if (queue.size === 0) {
        clearParts(host);
        renderEmpty(host, "empty sorted array — push a value to insert it in order");
        return;
      }
      const values = queue.toArray();
      const parts = vizParts(host, ["tree", "legend", "bars"]);

      const spec = orderedTreeSpec(values);
      setCaption(
        parts.tree,
        `Implied balanced search tree over the ${values.length} sorted contents — this is what height (${queue.height}) measures; it is not stored${
          spec.truncated ? ` · drawing the first ${spec.count} nodes` : ""
        }`,
      );
      drawTree(parts.tree, host, spec.spec, {
        levelGap: 74,
        siblingGap: 56,
        nodeRadius: 19,
      });

      const legend: LegendItem[] = [
        { label: "peekMin (first live element)", color: TONE_LEGEND.min },
        { label: "peekMax (last element)", color: TONE_LEGEND.max },
        { label: "middle — pushed in O(n)", color: TONE_LEGEND.accent },
      ];
      legendInto(parts.legend, legend);

      renderValueBars(parts.bars, values, {
        caption: `Ascending backing array · popMin and popMax are O(1); push is O(n) because it shifts the tail · first bar = peekMin (${show(queue.peekMin())}), last = peekMax (${show(queue.peekMax())})`,
        tone: (index) => (index === 0 ? "good" : index === values.length - 1 ? "hot" : "normal"),
        label: (index) => `i${index}`,
        height: 160,
      });
    },
    dispose(host) {
      host.replaceChildren();
    },
  },

  deriveState: (queue) => [
    {
      label: "height",
      value: String(queue.height),
      hint: "hypothetical balanced search tree over the sorted contents — no nodes are stored",
    },
    { label: "peekMin()", value: show(queue.peekMin()), hint: "first live element" },
    { label: "peekMax()", value: show(queue.peekMax()), hint: "last element" },
    { label: "ends", value: "O(1) inspect and remove", hint: "popMin advances a head index" },
    { label: "insertion", value: "O(n) — binary search + shift", hint: "the price of a fully sorted array" },
    { label: "iteration order", value: "ascending", hint: "sorted order, unlike the heap-shaped DEPQs" },
  ],
});
