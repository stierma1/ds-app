/**
 * Deap — a double-ended heap laid out as a mirror image of a min heap.
 *
 * The teaching point is the *correspondence*: the left subtree under the empty root is a min heap,
 * the right subtree is a max heap, and every min-side node is paired with the max-side node at its
 * mirror position. `toArray()` is positions 2..n+1 in level order, so prefixing the virtual root
 * recovers the exact tree; the pair table spells the mirror rule out numerically.
 */
import { Deap } from "@ds/depq/index.ts";
import { defineStructure } from "../../registry/types.ts";
import { renderEmpty, renderGrid } from "../../viz/index.ts";
import type { GridValue, LegendItem } from "../../viz/index.ts";
import {
  SEED_SUMMARY,
  SEED_VALUES,
  TONE_LEGEND,
  clearParts,
  drawTree,
  depqMethods,
  depqStatics,
  heapArraySpec,
  isMinSidePosition,
  legendInto,
  mirrorPosition,
  setCaption,
  show,
  vizParts,
} from "./shared.ts";
import type { DepqInstance } from "./shared.ts";

interface MirrorRow {
  position: number;
  mirror: number;
  relation: string;
}

/** Every min-side node paired with its corresponding max-side node, exactly as the class compares them. */
function mirrorRows(queue: DepqInstance, values: readonly unknown[]): MirrorRow[] {
  const last = values.length + 1;
  const rows: MirrorRow[] = [];
  for (let position = 2; position <= last; position++) {
    if (!isMinSidePosition(position)) continue;
    const mirror = mirrorPosition(position);
    let relation: string;
    if (mirror <= last) {
      relation =
        queue.compare(values[position - 2], values[mirror - 2]) <= 0
          ? "min ≤ max ✓"
          : "invariant violated";
    } else if (mirror >> 1 >= 2) {
      const parent = mirror >> 1;
      relation =
        queue.compare(values[position - 2], values[parent - 2]) <= 0
          ? "compared with mirror's parent ✓"
          : "invariant violated";
    } else {
      relation = "sole element";
    }
    rows.push({ position, mirror, relation });
  }
  return rows;
}

export const deap = defineStructure<DepqInstance>({
  meta: {
    id: "deap",
    name: "Deap",
    module: "depq",
    phase: 3,
    family: "Array-backed DEPQ (mirrored halves)",
    summary:
      "A double-ended heap stored 1-based under an empty root: the left subtree is a min heap, the right subtree a max heap, and each min-side node is paired with the max-side node at its mirror position.",
    useCases:
      "Choose a deap when you want both extremes in O(1) from one array and you find the mirrored-subtree idea easier to reason about than min/max levels: the min lives at position 2, the max at position 3, and the two halves are heaps of opposite orientation. The mirror invariant means an insertion compares against exactly one corresponding node and then sifts a single side, and a deletion crosses the mirror at most once, so the constant factor is typically lower than a min-max heap's four-grandchild scan even though both are O(log n). It suits a scheduler that pops the most urgent job but must also revoke the least urgent one, and a rate limiter that needs the oldest and newest deadline from the same set. The trade-offs are that the correspondence rule (flip the bit below the leading one, fall back to the mirror's parent when the mirror is past the end) is fiddly to get right and to debug, and the 1-based array with a reserved slot wastes one cell and surprises 0-based callers. Being array-backed, it serializes and snapshots as easily as a min-max heap; prefer a two-heap when implementation clarity matters more than storage, or a symmetric min-max heap when you want a simpler, more symmetric sibling invariant.",
    complexity: [
      { operation: "push", bound: "O(log n)", note: "compare with the corresponding node, then sift one side" },
      { operation: "popMin / popMax", bound: "O(log n)", note: "hole descends one side, crosses the mirror at most once" },
      { operation: "peekMin / peekMax", bound: "O(1)", note: "positions 2 and 3 (position 2 when one element remains)" },
      { operation: "getMin / getMax", bound: "O(1)" },
      { operation: "build", bound: "O(n log n)", note: "inherited repeated insertion" },
      { operation: "height", bound: "O(1)", note: "edges below the empty root" },
      { operation: "toArray / iteration", bound: "O(n)", note: "positions 2..n+1 in array order" },
      { operation: "validate", bound: "O(n)", note: "checks both heaps and the corresponding-node order" },
    ],
    caveats: [
      "The storage is 1-based with a reserved slot 1: toArray() returns positions 2..n+1 and the empty root never appears in it.",
      "Iteration is array order, not sorted order.",
      "The mirror rule is p XOR (the highest bit below p's leading 1); when the mirror lies past the last position the class compares against the mirror's parent instead.",
      "undefined is rejected, and the default comparator refuses null and plain objects.",
      "No merge()/meld, and build(values) replaces the contents rather than appending.",
    ],
    tags: ["depq", "heap", "deap", "double-ended", "mirror", "array", "priority queue"],
  },

  factory: {
    create: () => {
      const queue = new Deap<unknown>();
      for (const value of SEED_VALUES) queue.push(value);
      return queue;
    },
    initialState: SEED_SUMMARY,
  },

  methods: depqMethods(),
  statics: depqStatics({
    typeName: "Deap",
    label: "deap",
    deserialize: (json) => Deap.deserialize(json),
  }),

  visualizer: {
    view: "Exact mirrored tree + pair table",
    note:
      "Exact shape: the deap is a 1-based array whose slot 1 is an empty root, so `∅` plus toArray() in level order recovers the stored tree. Green is the min side, amber the max side, and the badges are array positions. The table below applies the class's own mirror rule (p XOR the highest bit below p's leading 1) to show which max-side node each min-side node is checked against.",
    render(host, queue) {
      if (queue.size === 0) {
        clearParts(host);
        renderEmpty(host, "empty deap — push a value to grow the mirrored halves");
        return;
      }
      const values = queue.toArray();
      const parts = vizParts(host, ["tree", "legend", "pairs"]);
      const treeValues: unknown[] = [undefined, ...values];

      const spec = heapArraySpec({
        values: treeValues,
        virtualRootLabel: "∅",
        tone: (index) => (isMinSidePosition(index + 1) ? "good" : "hot"),
        badge: (index) => `#${index + 1}`,
        highlight: (index) => index === 1 || index === 2,
        maxNodes: 96,
      });
      setCaption(
        parts.tree,
        `Empty root + positions 2..${values.length + 1} in level order · #2 = peekMin(), #3 = peekMax()${
          spec.truncated ? ` · drawing the first ${spec.count} nodes` : ""
        }`,
      );
      drawTree(parts.tree, host, spec.spec, {
        levelGap: 78,
        siblingGap: 58,
        nodeRadius: 20,
      });

      const legend: LegendItem[] = [
        { label: "min side (left subtree)", color: TONE_LEGEND.min },
        { label: "max side (right subtree)", color: TONE_LEGEND.max },
        { label: "empty root (slot 1)", color: TONE_LEGEND.dim },
        { label: "peekMin / peekMax", color: TONE_LEGEND.accent, shape: "square" },
      ];
      legendInto(parts.legend, legend);

      const pairs = mirrorRows(queue, values);
      const rows: GridValue[][] = pairs.map((pair) => [
        `#${pair.position}`,
        show(values[pair.position - 2]),
        pair.mirror <= values.length + 1 ? `#${pair.mirror}` : `#${pair.mirror} (absent)`,
        pair.mirror <= values.length + 1
          ? show(values[pair.mirror - 2])
          : pair.mirror >> 1 >= 2
            ? `${show(values[(pair.mirror >> 1) - 2])} (parent)`
            : "—",
        pair.relation,
      ]);
      renderGrid(parts.pairs, rows, {
        headers: ["min side", "value", "corresponding", "value", "relation"],
        caption: `Mirror pairs · ${pairs.length} min-side node(s) · every min-side value is ≤ its corresponding max-side node`,
        highlightRows: [0],
        maxRows: 24,
        emptyLabel: "no mirror pairs",
      });
    },
    dispose(host) {
      host.replaceChildren();
    },
  },

  deriveState: (queue) => {
    const values = queue.toArray();
    return [
      { label: "height", value: String(queue.height), hint: "edges below the empty root" },
      { label: "peekMin()", value: show(queue.peekMin()), hint: "position 2" },
      { label: "peekMax()", value: show(queue.peekMax()), hint: "position 3, or position 2 when one element remains" },
      {
        label: "min / max node",
        value: values.length <= 1 ? "#2 (both)" : "#2 / #3",
      },
      {
        label: "mirror pairs",
        value: String(mirrorRows(queue, values).length),
        hint: "one per min-side node, the correspondence the deap is built around",
      },
      { label: "storage", value: "1-based array, slot 1 reserved", hint: "toArray() skips the empty root" },
    ];
  },
});
