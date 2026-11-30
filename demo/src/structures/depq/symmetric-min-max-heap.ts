/**
 * SymmetricMinMaxHeap — a complete tree under an empty root whose left children are always the
 * smaller sibling, so node 2 is the minimum and node 3 the maximum.
 *
 * `toArray()` is positions 2..n+1 in level order; prefixing the empty root recovers the exact tree.
 */
import { SymmetricMinMaxHeap } from "@ds/depq/index.ts";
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
  heapArraySpec,
  legendInto,
  renderValueBars,
  setCaption,
  show,
  vizParts,
} from "./shared.ts";
import type { DepqInstance } from "./shared.ts";

export const symmetricMinMaxHeap = defineStructure<DepqInstance>({
  meta: {
    id: "symmetric-min-max-heap",
    name: "SymmetricMinMaxHeap",
    module: "depq",
    phase: 3,
    family: "Array-backed DEPQ (symmetric order)",
    summary:
      "A symmetric min-max heap: an empty root with a min at node 2 and a max at node 3, maintained by three symmetric invariants over left/right siblings and grandparent children.",
    useCases:
      "The symmetric min-max heap is the variant to choose when you want the minimum and maximum to sit in fixed, obvious positions — node 2 is the minimum and node 3 the maximum, always — rather than being recomputed across the root's children. Its three invariants (a left child is no larger than its right sibling; the grandparent's left child is no larger than the node; the grandparent's right child is no smaller) are symmetric, so insertion and deletion are a short, closely mirrored pair of routines that are easy to teach and to verify. That symmetry means an update never compares four grandchildren at once, and the empty root plus even/odd child roles makes the array layout straightforward to print and inspect. It costs one reserved slot and an O(n log n) build instead of Floyd's O(n) heapify, and the grandparent-chain walk has a longer dependency chain than a min-max heap's, so it is usually slower in tight loops. Use it when clarity and a canonical min/max location matter, such as a double-ended scheduler with strict latency bounds, and prefer a min-max heap or deap when you need the fastest possible array-backed DEPQ.",
    complexity: [
      { operation: "push", bound: "O(log n)", note: "move a hole up the grandparent chain" },
      { operation: "popMin / popMax", bound: "O(log n)", note: "move a hole down one side, trading with the sibling when P1 would break" },
      { operation: "peekMin / peekMax", bound: "O(1)", note: "node 2 and node 3 (node 2 when one element remains)" },
      { operation: "getMin / getMax", bound: "O(1)" },
      { operation: "build", bound: "O(n log n)", note: "validates the values, then reinserts one at a time" },
      { operation: "height", bound: "O(1)", note: "edges below the empty root" },
      { operation: "toArray / iteration", bound: "O(n)", note: "positions 2..n+1, level order" },
      { operation: "validate", bound: "O(n)", note: "checks P1, P2 and P3 at every node" },
    ],
    caveats: [
      "Storage is 1-based with a reserved slot: toArray() returns positions 2..n+1, so node 2 is toArray()[0] and node 3 is toArray()[1].",
      "Even positions are left children (the smaller sibling) and odd positions are right children; the invariants depend on those roles.",
      "build() reinserts values one at a time, so it is O(n log n) rather than the O(n) Floyd heapify a min-max heap gets.",
      "Iteration is array order, not sorted order.",
      "undefined is rejected, and the default comparator refuses null and plain objects; there is no merge()/meld.",
    ],
    tags: ["depq", "heap", "symmetric", "min-max", "double-ended", "array"],
  },

  factory: {
    create: () => {
      const queue = new SymmetricMinMaxHeap<unknown>();
      for (const value of SEED_VALUES) queue.push(value);
      return queue;
    },
    initialState: SEED_SUMMARY,
  },

  methods: depqMethods(),
  statics: depqStatics({
    typeName: "SymmetricMinMaxHeap",
    label: "symmetric min-max heap",
    deserialize: (json) => SymmetricMinMaxHeap.deserialize(json),
  }),

  visualizer: {
    view: "Exact symmetric tree + level strip",
    note:
      "Exact shape: the class stores positions 2..n+1 of a 1-based array in level order, so `∅` plus toArray() recovers the stored tree. Green nodes are left children (the smaller sibling, P1) and amber nodes are right children; node 2 holds peekMin() and node 3 holds peekMax().",
    render(host, queue) {
      if (queue.size === 0) {
        clearParts(host);
        renderEmpty(host, "empty symmetric min-max heap — push a value to create node 2");
        return;
      }
      const values = queue.toArray();
      const parts = vizParts(host, ["tree", "legend", "bars"]);
      const treeValues: unknown[] = [undefined, ...values];

      const spec = heapArraySpec({
        values: treeValues,
        virtualRootLabel: "∅",
        tone: (index) => (index % 2 === 1 ? "good" : "hot"),
        badge: (index) => `#${index + 1}`,
        highlight: (index) => index === 1 || index === 2,
        maxNodes: 96,
      });
      setCaption(
        parts.tree,
        `Empty root + nodes 2..${values.length + 1} · #2 = peekMin(), #3 = peekMax() · left children green, right children amber (P1–P3)${
          spec.truncated ? ` · drawing the first ${spec.count} nodes` : ""
        }`,
      );
      drawTree(parts.tree, host, spec.spec, {
        levelGap: 78,
        siblingGap: 58,
        nodeRadius: 20,
      });

      const legend: LegendItem[] = [
        { label: "left child (≤ right sibling)", color: TONE_LEGEND.min },
        { label: "right child (≥ left sibling)", color: TONE_LEGEND.max },
        { label: "empty root (slot 1)", color: TONE_LEGEND.dim },
        { label: "node 2 / node 3 = min / max", color: TONE_LEGEND.accent, shape: "square" },
      ];
      legendInto(parts.legend, legend);

      renderValueBars(parts.bars, values, {
        caption: "Positions 2..n+1 in level order — bar 0 is node 2 (peekMin), bar 1 is node 3 (peekMax)",
        tone: (index) => (index % 2 === 0 ? "good" : "hot"),
        label: (index) => `#${index + 2}`,
        height: 150,
      });
    },
    dispose(host) {
      host.replaceChildren();
    },
  },

  deriveState: (queue) => {
    const size = queue.size;
    return [
      { label: "height", value: String(queue.height), hint: "edges below the empty root" },
      { label: "peekMin()", value: show(queue.peekMin()), hint: "node 2, always the left child of the empty root" },
      {
        label: "peekMax()",
        value: show(queue.peekMax()),
        hint: size <= 1 ? "the only element lives at node 2" : "node 3, always the right child of the empty root",
      },
      {
        label: "min / max node",
        value: size === 0 ? "—" : size === 1 ? "#2 (both)" : "#2 / #3",
      },
      { label: "invariants", value: "P1 sibling · P2 grandparent-left · P3 grandparent-right", hint: "checked by validate()" },
      { label: "iteration order", value: "array order (level order)", hint: "not sorted order" },
    ];
  },
});
