/**
 * IntervalHeap — every node holds a `[lo, hi]` pair.
 *
 * `toArray()` interleaves each node's endpoints in node order, so node i is `values[2i]` and
 * `values[2i+1]` (the last node may hold a single endpoint when the size is odd). The node tree is
 * the same complete layout as the other array-backed DEPQs, so the shape is exact, not inferred.
 */
import { IntervalHeap } from "@ds/depq/index.ts";
import { defineStructure } from "../../registry/types.ts";
import { renderEmpty, renderGrid } from "../../viz/index.ts";
import type { GridValue, LegendItem } from "../../viz/index.ts";
import {
  SEED_SUMMARY,
  SEED_VALUES,
  TONE_LEGEND,
  clearParts,
  drawTree,
  completeTreeSpec,
  depqMethods,
  depqStatics,
  legendInto,
  setCaption,
  show,
  vizParts,
} from "./shared.ts";
import type { DepqInstance } from "./shared.ts";

interface IntervalView {
  lo: unknown;
  hi: unknown;
}

function intervalsOf(values: readonly unknown[]): IntervalView[] {
  const nodes: IntervalView[] = [];
  for (let index = 0; index * 2 < values.length; index++) {
    nodes.push({
      lo: values[index * 2],
      hi: index * 2 + 1 < values.length ? values[index * 2 + 1] : undefined,
    });
  }
  return nodes;
}

export const intervalHeap = defineStructure<DepqInstance>({
  meta: {
    id: "interval-heap",
    name: "IntervalHeap",
    module: "depq",
    phase: 3,
    family: "Array-backed DEPQ (interval nodes)",
    summary:
      "A complete binary tree whose nodes each hold a [lo, hi] interval: lo endpoints form a min heap, hi endpoints form a max heap, and every child interval sits inside its parent's.",
    useCases:
      "An interval heap is the DEPQ to reach for when you want each node to state its own bounds: every node holds a [lo, hi] interval, the lo endpoints form a min heap, the hi endpoints a max heap, and every child's interval is contained in its parent's. That containment makes peekMin and peekMax O(1) and gives range-oriented code an obvious place to prune — if the root interval misses a query window, nothing beneath it can intersect the window, which is exactly the check a scheduler wants when it asks for jobs inside a deadline range. It keeps the cache behaviour and easy serialization of an array-backed structure while matching a min-max heap's O(log n) updates, and it stores both extremes in the root node rather than in different slots. The trade-offs are a higher insertion constant than a deap, because a value may have to travel up both the lo chain and the hi chain, and a special case when the last node holds a single endpoint, which makes the code harder to audit. Choose a min-max heap for raw speed, a two-heap for the simplest correct reference implementation, and an interval heap when the interval invariant itself is the thing you want to expose or exploit.",
    complexity: [
      { operation: "push", bound: "O(log n)", note: "fill or split the last node, then float the endpoints" },
      { operation: "popMin / popMax", bound: "O(log n)", note: "move the last endpoint to the root and float down" },
      { operation: "peekMin / peekMax", bound: "O(1)", note: "the low and high endpoint of the root node" },
      { operation: "getMin / getMax", bound: "O(1)" },
      { operation: "build", bound: "O(n log n)", note: "inherited repeated insertion" },
      { operation: "height", bound: "O(1)", note: "edges of the node tree — about half the element count per level" },
      { operation: "toArray / iteration", bound: "O(n)", note: "node order, lo then hi" },
      { operation: "validate", bound: "O(n)", note: "both heap orderings plus interval containment" },
    ],
    caveats: [
      "An odd element count leaves the last node holding a single endpoint that belongs only to the min heap.",
      "toArray() flattens nodes as lo, hi — it is node order, not sorted order, and the pairing is implicit in the indices.",
      "height counts nodes, not elements: an 11-element heap has 6 nodes and height 2, while a min-max heap of the same size has height 3.",
      "undefined is rejected, and the default comparator refuses null and plain objects.",
      "No merge()/meld, and build(values) replaces the contents rather than appending.",
    ],
    tags: ["depq", "heap", "interval", "double-ended", "array", "priority queue", "ranges"],
  },

  factory: {
    create: () => {
      const queue = new IntervalHeap<unknown>();
      for (const value of SEED_VALUES) queue.push(value);
      return queue;
    },
    initialState: SEED_SUMMARY,
  },

  methods: depqMethods(),
  statics: depqStatics({
    typeName: "IntervalHeap",
    label: "interval heap",
    deserialize: (json) => IntervalHeap.deserialize(json),
  }),

  visualizer: {
    view: "Exact interval-node tree + table",
    note:
      "Exact shape: IntervalHeap stores node i at 2i+1 / 2i+2 and `toArray()` flattens nodes as lo, hi, so the interval tree below is the stored one and the table's node/lo/hi pairing is recovered exactly. The root node carries peekMin() as its lo endpoint and peekMax() as its hi endpoint.",
    render(host, queue) {
      if (queue.size === 0) {
        clearParts(host);
        renderEmpty(host, "empty interval heap — push a value to create the first node");
        return;
      }
      const values = queue.toArray();
      const nodes = intervalsOf(values);
      const parts = vizParts(host, ["tree", "legend", "table"]);

      const labels = nodes.map((node) =>
        node.hi === undefined ? `[${show(node.lo)}, –]` : `[${show(node.lo)}, ${show(node.hi)}]`,
      );
      const spec = completeTreeSpec({
        labels,
        badge: (index) => `#${index}`,
        highlight: (index) => index === 0,
        maxNodes: 96,
      });
      setCaption(
        parts.tree,
        `Each node is one interval · ${nodes.length} node(s) for ${values.length} elements · node i → children 2i+1, 2i+2${
          spec.truncated ? ` · drawing the first ${spec.count} nodes` : ""
        }`,
      );
      drawTree(parts.tree, host, spec.spec, {
        levelGap: 78,
        siblingGap: 76,
        nodeRadius: 24,
      });

      const legend: LegendItem[] = [
        { label: "lo endpoints — min heap", color: TONE_LEGEND.min },
        { label: "hi endpoints — max heap", color: TONE_LEGEND.max },
        { label: "root = peekMin + peekMax", color: TONE_LEGEND.accent, shape: "square" },
        { label: "last node may hold one endpoint", color: TONE_LEGEND.dim },
      ];
      legendInto(parts.legend, legend);

      const rows: GridValue[][] = nodes.map((node, index) => {
        const parent = index === 0 ? undefined : nodes[(index - 1) >> 1];
        return [
          `#${index}`,
          show(node.lo),
          node.hi === undefined ? "— (single)" : show(node.hi),
          parent === undefined
            ? "— (root)"
            : parent.hi === undefined
              ? `[${show(parent.lo)}, –]`
              : `[${show(parent.lo)}, ${show(parent.hi)}]`,
          index === 0 ? "min & max" : "",
        ];
      });
      renderGrid(parts.table, rows, {
        headers: ["node", "lo endpoint", "hi endpoint", "parent interval", "ends"],
        caption: "lo endpoints form a min heap, hi endpoints a max heap, and every child interval is contained in its parent",
        highlightRows: [0],
        maxRows: 24,
      });
    },
    dispose(host) {
      host.replaceChildren();
    },
  },

  deriveState: (queue) => {
    const size = queue.size;
    const nodes = Math.ceil(size / 2);
    return [
      { label: "height", value: String(queue.height), hint: "edges of the node tree, not of an element tree" },
      { label: "peekMin()", value: show(queue.peekMin()), hint: "root node's lo endpoint" },
      { label: "peekMax()", value: show(queue.peekMax()), hint: "root node's hi endpoint" },
      { label: "interval nodes", value: String(nodes), hint: "one node per two elements" },
      {
        label: "single-endpoint node",
        value: size === 0 ? "—" : size % 2 === 1 ? "last node (min heap only)" : "none",
      },
      { label: "iteration order", value: "node order (lo, hi)", hint: "not sorted order" },
    ];
  },
});
