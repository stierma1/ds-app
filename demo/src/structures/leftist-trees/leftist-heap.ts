/**
 * LeftistHeap (a.k.a. HeightBiasedLeftistHeap) — a meldable heap where every node stores the
 * null-path length (rank) of its subtree and the invariant rank(left) >= rank(right) keeps the
 * right spine O(log n). The page draws the real tree with rank badges, highlights the right
 * spine, and tabulates the rank invariant per node.
 */
import { LeftistHeap } from "@ds/leftist-trees/index.ts";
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

interface LeftistNodeLike {
  value: unknown;
  left: LeftistNodeLike | null;
  right: LeftistNodeLike | null;
  rank: number;
}

function rootOf(heap: LeftistHeap<unknown>): LeftistNodeLike | null {
  return readInternal<LeftistNodeLike>(heap, "_root");
}

function rankOf(node: LeftistNodeLike | null): number {
  return node === null ? 0 : node.rank;
}

/** Real tree shape with rank badges; nodes on the right spine are toned good. */
function specOf(node: LeftistNodeLike, path: string, spine: ReadonlySet<LeftistNodeLike>): TreeNodeSpec {
  const children: TreeNodeSpec[] = [];
  if (node.left) children.push(specOf(node.left, `${path}.L`, spine));
  if (node.right) children.push(specOf(node.right, `${path}.R`, spine));
  const onSpine = spine.has(node);
  return {
    key: path,
    label: labelOf(node.value),
    badge: `r${node.rank}`,
    children,
    highlight: path === "root",
    tone: path === "root" ? "hot" : onSpine ? "good" : "normal",
  };
}

/** Walk every node into rows for the invariant table. */
function invariantRows(root: LeftistNodeLike): GridValue[][] {
  const rows: GridValue[][] = [];
  const stack: Array<{ node: LeftistNodeLike; depth: number; side: string }> = [
    { node: root, depth: 0, side: "root" },
  ];
  while (stack.length > 0 && rows.length < 48) {
    const { node, depth, side } = stack.pop() as { node: LeftistNodeLike; depth: number; side: string };
    const leftRank = rankOf(node.left);
    const rightRank = rankOf(node.right);
    rows.push([
      labelOf(node.value),
      depth,
      side,
      node.rank,
      leftRank,
      rightRank,
      leftRank >= rightRank && node.rank === rightRank + 1 ? "ok" : "violated",
    ]);
    if (node.right) stack.push({ node: node.right, depth: depth + 1, side: "R" });
    if (node.left) stack.push({ node: node.left, depth: depth + 1, side: "L" });
  }
  return rows;
}

export const leftistHeap = defineStructure<LeftistHeap<unknown>>({
  meta: {
    id: "leftist-heap",
    name: "LeftistHeap",
    module: "leftist-trees",
    phase: 3,
    family: "Height-biased leftist heap",
    summary:
      "Meldable min-heap where each node stores its null-path length (rank) and rank(left) >= rank(right), so push, pop and merge are O(log n) worst case and peek is O(1).",
    useCases:
      "Reach for a leftist heap when you need a meldable priority queue with worst-case guarantees rather than amortized ones: merging two heaps is a single descent down the right spines in O(log n) worst case, which makes it a good fit for k-way merges, meldable schedulers and divide-and-conquer algorithms that combine sub-heaps. The rank field is the whole trick — it is the null-path length of a subtree, and forcing the larger rank to be the left child keeps the right spine logarithmic, so the meld never has to explore more than O(log n) nodes. Compared with a skew heap it carries one integer per node but upgrades the bound from amortized to worst case; compared with a binary heap it gives up the cache-friendly array for cheap melds. It cannot decreaseKey, and it will only merge another leftist heap of the same class, so an indexed or Fibonacci heap is the right choice for Dijkstra-style updates. The classic use is as the priority queue inside a functional or persistent setting, where the O(log n) meld is the operation that matters.",
    complexity: [
      { operation: "push", bound: "O(log n) worst case", note: "meld a singleton with the root" },
      { operation: "pop", bound: "O(log n) worst case", note: "meld the two subtrees of the root" },
      { operation: "peek / peekMin", bound: "O(1)", note: "root value" },
      { operation: "merge(other)", bound: "O(log n) worst case", note: "descend the right spines; `other` is consumed" },
      { operation: "decreaseKey", bound: "not supported" },
      { operation: "build(values)", bound: "O(n)", note: "pairwise bottom-up meld, not n pushes" },
      { operation: "rank", bound: "O(1)", note: "null-path length of the root = length of the right spine" },
      { operation: "height", bound: "not exposed", note: "the demo computes it from the drawn tree" },
    ],
    caveats: [
      "merge(other) consumes its operand and only accepts another LeftistHeap; a WeightBiasedLeftistHeap or a plain heap throws UnsupportedError.",
      "There is no decreaseKey and no element handle, so an element can only leave through pop() of the minimum.",
      "Iteration is a pre-order walk of the tree, not sorted order.",
      "rank is the null-path length of the root (0 when empty, 1 for a leaf) — it is a height-like measure, not the node count.",
      "build(values) replaces the contents; it does not add to them.",
    ],
    tags: ["heap", "priority queue", "meldable", "leftist", "rank", "worst case"],
  },

  factory: {
    create: () => {
      const heap = new LeftistHeap<unknown>();
      for (const value of SEED_VALUES) heap.push(value);
      return heap;
    },
    initialState:
      "Ten values pushed (55, 11, 42, 3, 29, 63, 8, 17, 71, 24). The badges are each node's rank (null-path length); the green path is the right spine, whose length is the root's rank.",
  },

  methods: [
    {
      name: "push",
      signature: "push(value: T): void",
      doc: "Meld a singleton with the root, swapping children wherever the rank invariant would break.",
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
      note: "Convenience alias so the double-ended tree's surface is uniform.",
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
      doc: "Alias for peek(): the minimum at the root.",
      invoke: (heap) => heap.peekMin(),
    },
    {
      name: "merge",
      signature: "merge(other: LeftistHeap<T>): LeftistHeap<T>",
      doc: "Meld two leftist heaps down their right spines in O(log n) worst case; the argument is consumed.",
      params: [mergeValuesParam],
      invoke: (heap, args) => {
        const values = arg<unknown[]>(args, 0, "values");
        const other = new LeftistHeap<unknown>(heap.compare);
        for (const value of values) other.push(value);
        return heap.merge(other);
      },
      resultKind: "this",
      mutates: true,
      note: "A disposable LeftistHeap is built from the JSON values and consumed by the meld.",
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
      name: "rank",
      signature: "get rank(): number",
      doc: "Return the null-path length of the root (the right spine's length; 0 when empty).",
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
      doc: "Return a fresh array in pre-order (root, left subtree, right subtree).",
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
      doc: "Check heap order, rank values, the leftist invariant, and size.",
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
      signature: "static deserialize<T>(json, compare?): LeftistHeap<T>",
      doc: "Rebuild a heap from a serialize() record through the bottom-up build.",
      params: [
        {
          name: "json",
          type: "string | object",
          required: true,
          kind: "json",
          placeholder: '{"type":"LeftistHeap","version":1,"values":[3,8,11]}',
          description: "Serialized LeftistHeap record (string or already-parsed object).",
        },
        compareParam,
      ],
      invoke: (args) => LeftistHeap.deserialize(arg(args, 0, "json"), args[1] as ((a: unknown, b: unknown) => number) | undefined),
      returnsInstance: true,
    },
  ],

  visualizer: {
    view: "Leftist tree + rank invariant",
    note: "The public API exposes no nodes, so this view reads the heap's internal root through a guarded read-only cast — the drawn shape and ranks are the real ones. If that field is ever unavailable the page falls back to a labelled pre-order listing with no invented shape.",
    render(host, heap) {
      const root = rootOf(heap);
      const sections: VizSection[] = [];
      if (root) {
        const spine = new Set(rightSpine(root));
        sections.push({
          title: "Leftist tree (real shape)",
          hint: "badge r[k] = null-path length; green = right spine, whose length is the root's rank",
          draw: (into) => {
            renderTree(into, specOf(root, "root", spine), { levelGap: 76, siblingGap: 48, maxNodes: 160 });
          },
        });
        sections.push({
          title: "Rank invariant per node",
          hint: "rank = min-path length; every node must satisfy left rank >= right rank and rank = right rank + 1",
          draw: (into) => {
            renderGrid(into, invariantRows(root), {
              headers: ["value", "depth", "side", "rank", "L rank", "R rank", "check"],
              maxRows: 40,
            });
          },
        });
      } else if (heap.size > 0) {
        sections.push({
          title: "Internal nodes unavailable",
          hint: "the demo could not read the heap's root, so no shape is invented — this is the pre-order content only",
          draw: (into) => renderSequence(into, cellsFromValues(heap.toArray()), { maxCells: 48 }),
        });
      } else {
        sections.push({ title: "Leftist tree", draw: (into) => renderTree(into, null) });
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
      { label: "rank", value: String(heap.rank), hint: "null-path length of the root = right-spine length" },
      { label: "height", value: String(treeHeight(root)), hint: "computed from the drawn tree; not exposed by the API" },
      { label: "right spine", value: root ? String(rightSpine(root).length) : "0", hint: "the O(log n) path every meld walks" },
      { label: "size", value: String(heap.size) },
      peekField("peek()", heap.peek()),
    ];
  },
});
