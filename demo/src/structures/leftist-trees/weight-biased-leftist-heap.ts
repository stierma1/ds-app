/**
 * WeightBiasedLeftistHeap — the same meldable shape as LeftistHeap, but the balance key is the
 * subtree WEIGHT (node count), not the null-path length: weight(left) >= weight(right) bounds the
 * right subtree to half the nodes. rank is still maintained, but only for the accessor. The page
 * tabulates both numbers so the difference is visible.
 */
import { WeightBiasedLeftistHeap } from "@ds/leftist-trees/index.ts";
import { arg, defineStructure } from "../../registry/types.ts";
import type { TreeNodeSpec } from "../../viz/index.ts";
import { cellsFromValues, labelOf, renderGrid, renderSequence, renderTree } from "../../viz/index.ts";
import type { GridValue } from "../../viz/index.ts";
import type { VizSection } from "./common.ts";
import {
  SEED_VALUES,
  compareParam,
  mergeValuesParam,
  peekField,
  readInternal,
  renderSections,
  rightSpine,
  treeHeight,
  valueParam,
} from "./common.ts";

interface WeightNodeLike {
  value: unknown;
  left: WeightNodeLike | null;
  right: WeightNodeLike | null;
  weight: number;
  rank: number;
}

function rootOf(heap: WeightBiasedLeftistHeap<unknown>): WeightNodeLike | null {
  return readInternal<WeightNodeLike>(heap, "_root");
}

function weightOf(node: WeightNodeLike | null): number {
  return node === null ? 0 : node.weight;
}

function specOf(node: WeightNodeLike, path: string, spine: ReadonlySet<WeightNodeLike>): TreeNodeSpec {
  const children: TreeNodeSpec[] = [];
  if (node.left) children.push(specOf(node.left, `${path}.L`, spine));
  if (node.right) children.push(specOf(node.right, `${path}.R`, spine));
  return {
    key: path,
    label: labelOf(node.value),
    badge: `w${node.weight}`,
    children,
    highlight: path === "root",
    tone: path === "root" ? "hot" : spine.has(node) ? "good" : "normal",
  };
}

function invariantRows(root: WeightNodeLike): GridValue[][] {
  const rows: GridValue[][] = [];
  const stack: Array<{ node: WeightNodeLike; depth: number; side: string }> = [
    { node: root, depth: 0, side: "root" },
  ];
  while (stack.length > 0 && rows.length < 48) {
    const { node, depth, side } = stack.pop() as { node: WeightNodeLike; depth: number; side: string };
    const leftWeight = weightOf(node.left);
    const rightWeight = weightOf(node.right);
    const leftRank = node.left?.rank ?? 0;
    const rightRank = node.right?.rank ?? 0;
    const weightOk = leftWeight >= rightWeight && node.weight === leftWeight + rightWeight + 1;
    const rankOk = node.rank === Math.min(leftRank, rightRank) + 1;
    rows.push([
      labelOf(node.value),
      depth,
      side,
      node.weight,
      leftWeight,
      rightWeight,
      node.rank,
      weightOk && rankOk ? "ok" : weightOk ? "rank !" : "weight !",
    ]);
    if (node.right) stack.push({ node: node.right, depth: depth + 1, side: "R" });
    if (node.left) stack.push({ node: node.left, depth: depth + 1, side: "L" });
  }
  return rows;
}

export const weightBiasedLeftistHeap = defineStructure<WeightBiasedLeftistHeap<unknown>>({
  meta: {
    id: "weight-biased-leftist-heap",
    name: "WeightBiasedLeftistHeap",
    module: "leftist-trees",
    phase: 3,
    family: "Weight-biased leftist heap",
    summary:
      "Meldable min-heap balanced by subtree weight (node count) instead of null-path length: weight(left) >= weight(right) keeps the right subtree at most half the nodes, so push, pop and merge are O(log n) worst case.",
    useCases:
      "Choose the weight-biased variant when you want the leftist heap's worst-case O(log n) meld but the balance signal should be a subtree SIZE, not a null-path length — for example when the same nodes also answer order-statistic questions, or when a meld-heavy workload combines trees of very different sizes and you want the heavy side pinned to the left by construction. The invariant weight(left) >= weight(right) bounds the right subtree by half of the nodes, which keeps the meld path logarithmic, and the maintained weight doubles as a cheap subtree-size query without an extra field or a walk. The trade against the height-biased LeftistHeap is a slightly different shape for the same input and an extra maintained counter; both are O(log n) worst case, and both lose to a skew heap on memory because the skew heap stores nothing but two child links. rank is still kept here, but only so the `rank` accessor can answer; it does not drive the balancing decision, which is a useful thing to see side by side. Neither leftist variant supports decreaseKey, so use Fibonacci, pairing or an indexed heap for Dijkstra-style key updates.",
    complexity: [
      { operation: "push", bound: "O(log n) worst case", note: "meld a singleton; rebalance by weight along the path" },
      { operation: "pop", bound: "O(log n) worst case", note: "meld the root's two subtrees" },
      { operation: "peek / peekMin", bound: "O(1)" },
      { operation: "merge(other)", bound: "O(log n) worst case", note: "`other` is consumed" },
      { operation: "decreaseKey", bound: "not supported" },
      { operation: "build(values)", bound: "O(n)", note: "pairwise bottom-up meld" },
      { operation: "weight", bound: "O(1)", note: "subtree node count at the root" },
      { operation: "rank", bound: "O(1)", note: "maintained for the accessor only; it does not drive balancing" },
    ],
    caveats: [
      "merge(other) consumes its operand and only accepts another WeightBiasedLeftistHeap; mixing with LeftistHeap throws UnsupportedError.",
      "The balance key is weight, not rank: do not read `rank` as the invariant here — the table shows both so the difference is explicit.",
      "There is no decreaseKey and no element handle.",
      "Iteration is a pre-order walk, not sorted order.",
      "build(values) replaces the contents rather than adding to them.",
    ],
    tags: ["heap", "priority queue", "meldable", "leftist", "weight", "worst case"],
  },

  factory: {
    create: () => {
      const heap = new WeightBiasedLeftistHeap<unknown>();
      for (const value of SEED_VALUES) heap.push(value);
      return heap;
    },
    initialState:
      "Ten values pushed (55, 11, 42, 3, 29, 63, 8, 17, 71, 24). Badges show subtree weight; the table also lists rank, which is maintained but not used for balancing here.",
  },

  methods: [
    {
      name: "push",
      signature: "push(value: T): void",
      doc: "Meld a singleton and rebalance by weight along the meld path.",
      params: [valueParam],
      invoke: (heap, args) => heap.push(arg(args, 0, "value")),
      resultKind: "void",
      mutates: true,
    },
    {
      name: "pop",
      signature: "pop(): T | undefined",
      doc: "Remove the root and meld its two subtrees in O(log n) worst case.",
      invoke: (heap) => heap.pop(),
      mutates: true,
    },
    {
      name: "popMin",
      signature: "popMin(): T | undefined",
      doc: "Alias for pop() on this single-ended heap.",
      invoke: (heap) => heap.popMin(),
      mutates: true,
    },
    {
      name: "peek",
      signature: "peek(): T | undefined",
      doc: "Read the root value without removing it.",
      invoke: (heap) => heap.peek(),
    },
    {
      name: "peekMin",
      signature: "peekMin(): T | undefined",
      doc: "Alias for peek().",
      invoke: (heap) => heap.peekMin(),
    },
    {
      name: "merge",
      signature: "merge(other: WeightBiasedLeftistHeap<T>): WeightBiasedLeftistHeap<T>",
      doc: "Meld two weight-biased heaps in O(log n) worst case; the argument is consumed.",
      params: [mergeValuesParam],
      invoke: (heap, args) => {
        const values = arg<unknown[]>(args, 0, "values");
        const other = new WeightBiasedLeftistHeap<unknown>(heap.compare);
        for (const value of values) other.push(value);
        return heap.merge(other);
      },
      resultKind: "this",
      mutates: true,
      note: "A disposable WeightBiasedLeftistHeap supplies the operand and is consumed by the meld.",
    },
    {
      name: "build",
      signature: "build(values: Iterable<T>): void",
      doc: "Replace the contents with a pairwise bottom-up meld in O(n).",
      params: [mergeValuesParam],
      invoke: (heap, args) => heap.build(arg<unknown[]>(args, 0, "values")),
      resultKind: "void",
      mutates: true,
    },
    {
      name: "weight",
      signature: "get weight(): number",
      doc: "Return the subtree node count at the root (0 when empty).",
      invoke: (heap) => heap.weight,
      resultKind: "number",
    },
    {
      name: "rank",
      signature: "get rank(): number",
      doc: "Return the null-path length of the root (maintained for this accessor only).",
      invoke: (heap) => heap.rank,
      resultKind: "number",
    },
    {
      name: "clear",
      signature: "clear(): void",
      doc: "Drop every node.",
      invoke: (heap) => heap.clear(),
      resultKind: "void",
      mutates: true,
    },
    {
      name: "isEmpty",
      signature: "isEmpty(): boolean",
      doc: "Return true when the heap holds no elements.",
      invoke: (heap) => heap.isEmpty(),
      resultKind: "boolean",
    },
    {
      name: "toArray",
      signature: "toArray(): T[]",
      doc: "Return a fresh array in pre-order.",
      invoke: (heap) => heap.toArray(),
      resultKind: "list",
    },
    {
      name: "serialize",
      signature: "serialize(): string",
      doc: "Return the versioned JSON record that deserialize() reads back.",
      invoke: (heap) => heap.serialize(),
      resultKind: "string",
    },
    {
      name: "validate",
      signature: "validate(): true | string",
      doc: "Check heap order, weights, the weight invariant, ranks, and size.",
      invoke: (heap) => heap.validate(),
    },
    {
      name: "[Symbol.iterator]()",
      signature: "[Symbol.iterator](): IterableIterator<T>",
      doc: "Return a snapshot iterator in pre-order.",
      invoke: (heap) => heap[Symbol.iterator](),
      resultKind: "iterator",
      note: "Snapshot iterator: mutating the heap mid-iteration throws ConcurrentModificationError.",
    },
  ],

  statics: [
    {
      name: "deserialize",
      signature: "static deserialize<T>(json, compare?): WeightBiasedLeftistHeap<T>",
      doc: "Rebuild a heap from a serialize() record through the bottom-up build.",
      params: [
        {
          name: "json",
          type: "string | object",
          required: true,
          kind: "json",
          placeholder: '{"type":"WeightBiasedLeftistHeap","version":1,"values":[3,8,11]}',
          description: "Serialized WeightBiasedLeftistHeap record (string or already-parsed object).",
        },
        compareParam,
      ],
      invoke: (args) =>
        WeightBiasedLeftistHeap.deserialize(arg(args, 0, "json"), args[1] as ((a: unknown, b: unknown) => number) | undefined),
      returnsInstance: true,
    },
  ],

  visualizer: {
    view: "Weighted leftist tree + invariants",
    note: "No public node accessor: the shape and the weight/rank fields are read from the heap's internal root through a guarded read-only cast, so nothing is reconstructed. Fallback if unavailable: ordered listing only, explicitly labelled.",
    render(host, heap) {
      const root = rootOf(heap);
      const sections: VizSection[] = [];
      if (root) {
        const spine = new Set(rightSpine(root));
        sections.push({
          title: "Weight-biased tree (real shape)",
          hint: "badge w[k] = subtree node count; green = right spine",
          draw: (into) => {
            renderTree(into, specOf(root, "root", spine), { levelGap: 76, siblingGap: 50, maxNodes: 160 });
          },
        });
        sections.push({
          title: "Weight vs rank per node",
          hint: "balance condition here is L weight >= R weight; rank is maintained but unused for balancing",
          draw: (into) => {
            renderGrid(into, invariantRows(root), {
              headers: ["value", "depth", "side", "weight", "L w", "R w", "rank", "check"],
              maxRows: 40,
            });
          },
        });
      } else if (heap.size > 0) {
        sections.push({
          title: "Internal nodes unavailable",
          hint: "the demo could not read the heap's root, so no shape is invented — pre-order content only",
          draw: (into) => renderSequence(into, cellsFromValues(heap.toArray()), { maxCells: 48 }),
        });
      } else {
        sections.push({ title: "Weight-biased tree", draw: (into) => renderTree(into, null) });
      }
      renderSections(host, sections);
    },
    dispose(host) {
      host.replaceChildren();
    },
  },

  deriveState: (heap) => {
    const root = rootOf(heap);
    return [
      { label: "weight", value: String(heap.weight), hint: "subtree node count at the root" },
      { label: "rank", value: String(heap.rank), hint: "null-path length; accessor only" },
      { label: "root L/R weight", value: root ? `${weightOf(root.left)} / ${weightOf(root.right)}` : "0 / 0", hint: "L must be >= R" },
      { label: "height", value: String(treeHeight(root)), hint: "computed from the drawn tree" },
      { label: "size", value: String(heap.size) },
      peekField("peek()", heap.peek()),
    ];
  },
});
