/**
 * BinomialHeap — a forest with at most one binomial tree of each order, stored in a
 * degree-indexed array. The teaching visual is the forest itself: the trees are added like
 * carries in a binary counter, which is what makes push O(1) amortized and merge O(log n).
 */
import { BinomialHeap } from "@ds/heaps/index.ts";
import { arg, defineStructure } from "../../registry/types.ts";
import type { TreeNodeSpec } from "../../viz/index.ts";
import type { VizSection } from "./common.ts";
import { labelOf, renderGrid, renderTree, treeFromOrdered } from "../../viz/index.ts";
import {
  SEED_VALUES,
  compareParam,
  forestSpec,
  mergeValuesParam,
  peekField,
  readInternal,
  renderSections,
  valueParam,
} from "./common.ts";

interface BinomialNodeLike {
  value: unknown;
  degree: number;
  children: BinomialNodeLike[];
}

function forestOf(heap: BinomialHeap<unknown>): Array<BinomialNodeLike | null> | null {
  const trees = readInternal<Array<BinomialNodeLike | null>>(heap, "_trees");
  return Array.isArray(trees) ? trees : null;
}

/** Convert one binomial tree. `path` keeps keys stable across renders. */
function treeSpec(node: BinomialNodeLike, path: string): TreeNodeSpec {
  return {
    key: path,
    label: labelOf(node.value),
    badge: `B${node.degree}`,
    children: node.children.map((child, index) => treeSpec(child, `${path}.${index}`)),
  };
}

export const binomialHeap = defineStructure<BinomialHeap<unknown>>({
  meta: {
    id: "binomial-heap",
    name: "BinomialHeap",
    module: "heaps",
    phase: 3,
    family: "Forest of binomial trees",
    summary:
      "Binomial heap: a forest holding at most one binomial tree per order, with O(1) amortized push, O(1) peek and O(log n) pop and merge — merging two heaps is binary addition over the forest.",
    useCases:
      "Choose a binomial heap when both merging and worst-case bounds matter: unlike a binary heap, two binomial heaps meld in O(log n) by adding their degree arrays like binary numbers, and unlike a pairing or Fibonacci heap, every operation has a worst-case bound with no amortization debt — pop is O(log n) in the worst case, not just on average. Push is O(1) amortized because a new singleton behaves like incrementing a binary counter, so building a heap by n pushes costs O(n) and never reorders the whole forest. The cost is bookkeeping: each node carries a degree and a child list, nodes are scattered across the heap, and pop must rescan the roots, so the constant factors are worse than a plain array heap for push/pop-only work. If you need decreaseKey, binomial heaps cannot do it in O(1); Fibonacci and pairing heaps cut a node to the root instead, and indexed binary heaps keep a key→slot map. This heap only merges with another BinomialHeap — copying a foreign heap could not meet the O(log n) merge bound, so the library refuses instead of silently degrading.",
    complexity: [
      { operation: "push", bound: "O(1) amortized", note: "adds a B0 and carries, like incrementing a binary counter; O(log n) worst case" },
      { operation: "pop", bound: "O(log n)", note: "remove the min root, re-add its children (B0…B(k-1)), rescan roots" },
      { operation: "peek", bound: "O(1)", note: "cached minimum pointer" },
      { operation: "merge(other)", bound: "O(log n)", note: "degree-array addition; only another BinomialHeap" },
      { operation: "build(values)", bound: "O(n) amortized", note: "n pushes; carries can add O(log n) each, so O(n log n) worst case" },
      { operation: "decreaseKey", bound: "not supported" },
      { operation: "height", bound: "O(log n)", note: "tallest tree's order = its height" },
    ],
    caveats: [
      "merge(other) consumes its operand and only accepts another BinomialHeap; any other heap throws UnsupportedError because copying m values cannot meet the O(log n) bound.",
      "push is O(1) amortized but O(log n) in the worst case — one push can carry through every order.",
      "There is no decreaseKey and no handle to identify an element; pop only removes the minimum.",
      "Iteration walks the forest in pre-order, starting from the highest order, so it is neither sorted nor stable across a push.",
    ],
    tags: ["heap", "priority queue", "meldable", "binomial", "forest", "amortized"],
  },

  factory: {
    create: () => {
      const heap = new BinomialHeap<unknown>();
      for (const value of SEED_VALUES) heap.push(value);
      return heap;
    },
    initialState:
      "Ten values pushed one at a time (55, 11, 42, 3, 29, 63, 8, 17, 71, 24). Ten is 1010 in binary, so the forest holds exactly two trees: B3 (eight nodes) and B1 (two nodes).",
  },

  methods: [
    {
      name: "push",
      signature: "push(value: T): void",
      doc: "Add a singleton B0 tree and carry it into higher orders while the slot is occupied.",
      params: [valueParam],
      invoke: (heap, args) => heap.push(arg(args, 0, "value")),
      resultKind: "void",
      mutates: true,
      note: "Watch the forest: each push is one increment of a binary counter over the orders.",
    },
    {
      name: "pop",
      signature: "pop(): T | undefined",
      doc: "Remove the minimum root, re-add its children as trees B0…B(k-1), and rescan the roots.",
      invoke: (heap) => heap.pop(),
      mutates: true,
    },
    {
      name: "peek",
      signature: "peek(): T | undefined",
      doc: "Read the cached minimum root without removing it.",
      invoke: (heap) => heap.peek(),
    },
    {
      name: "build",
      signature: "build(values: Iterable<T>): void",
      doc: "Replace the contents by pushing every value (the base class rebuild, O(n) amortized).",
      params: [mergeValuesParam],
      invoke: (heap, args) => heap.build(arg<unknown[]>(args, 0, "values")),
      resultKind: "void",
      mutates: true,
    },
    {
      name: "merge",
      signature: "merge(other: Heap<T>): BinomialHeap<T>",
      doc: "Add two forests in one O(log n) pass over the degree arrays; the argument is consumed.",
      params: [mergeValuesParam],
      invoke: (heap, args) => {
        const values = arg<unknown[]>(args, 0, "values");
        const other = new BinomialHeap<unknown>(heap.compare);
        for (const value of values) other.push(value);
        return heap.merge(other);
      },
      resultKind: "this",
      mutates: true,
      note: "The demo builds a disposable BinomialHeap from the JSON values and consumes it — a foreign heap would throw UnsupportedError.",
    },
    {
      name: "height",
      signature: "get height(): number",
      doc: "Return the order (and therefore the height) of the tallest tree in the forest.",
      invoke: (heap) => heap.height,
      resultKind: "number",
    },
    {
      name: "clear",
      signature: "clear(): void",
      doc: "Drop the forest and the minimum pointer.",
      invoke: (heap) => heap.clear(),
      resultKind: "void",
      mutates: true,
    },
    {
      name: "isEmpty",
      signature: "isEmpty(): boolean",
      doc: "Return true when the forest is empty.",
      invoke: (heap) => heap.isEmpty(),
      resultKind: "boolean",
    },
    {
      name: "toArray",
      signature: "toArray(): T[]",
      doc: "Return a fresh array in forest pre-order (highest order tree first).",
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
      doc: "Check tree shape, degrees, heap order, size, and the cached minimum.",
      invoke: (heap) => heap.validate(),
    },
    {
      name: "[Symbol.iterator]()",
      signature: "[Symbol.iterator](): IterableIterator<T>",
      doc: "Return a snapshot iterator over the forest in pre-order.",
      invoke: (heap) => heap[Symbol.iterator](),
      resultKind: "iterator",
      note: "Snapshot iterator: mutating the heap mid-iteration throws ConcurrentModificationError.",
    },
  ],

  statics: [
    {
      name: "deserialize",
      signature: "static deserialize<T>(json, compare?): BinomialHeap<T>",
      doc: "Rebuild a heap from a serialize() record; the forest shape is rebuilt by pushing.",
      params: [
        {
          name: "json",
          type: "string | object",
          required: true,
          kind: "json",
          placeholder: '{"type":"BinomialHeap","version":1,"values":[3,8,11]}',
          description: "Serialized BinomialHeap record (string or already-parsed object).",
        },
        compareParam,
      ],
      invoke: (args) => BinomialHeap.deserialize(arg(args, 0, "json"), args[1] as ((a: unknown, b: unknown) => number) | undefined),
      returnsInstance: true,
    },
  ],

  visualizer: {
    view: "Binomial forest by order",
    note: "The public API exposes no node accessor, so this view reads the heap's internal degree-indexed forest through a guarded read-only cast — it is the real forest, not a reconstruction. If that field is ever unavailable the page falls back to a labelled ordered reconstruction.",
    render(host, heap) {
      const values = heap.toArray();
      const forest = forestOf(heap);
      const sections: VizSection[] = [];

      if (forest) {
        const present = forest
          .map((tree, degree) => ({ tree, degree }))
          .filter((entry): entry is { tree: BinomialNodeLike; degree: number } => entry.tree !== null);
        sections.push({
          title: "Forest (one tree per order present)",
          hint: "badge = order Bk; size 2^k. Carries during push merge two Bk into one B(k+1).",
          draw: (into) => {
            const spec = forestSpec(
              "roots",
              present.map(({ tree, degree }) => treeSpec(tree, `t${degree}`)),
            );
            renderTree(into, spec, { levelGap: 74, siblingGap: 48, maxNodes: 160 });
          },
        });
        sections.push({
          title: "Order map",
          hint: "the degree array is the binary representation of size",
          draw: (into) => {
            const rows = forest.map((tree, degree) => [
              degree,
              tree ? labelOf(tree.value) : "—",
              tree ? tree.children.length : 0,
              tree ? "occupied" : "empty",
            ]);
            renderGrid(
              into,
              rows,
              {
                headers: ["order k", "root", "children", "slot"],
                maxRows: 32,
                highlightRows: present.map((entry) => entry.degree),
              },
            );
          },
        });
      } else {
        sections.push({
          title: "Forest — reconstructed fallback",
          hint: "internal forest unavailable; layout rebuilt from sorted content and labelled as such",
          draw: (into) => {
            const sorted = [...values].sort((a, b) => heap.compare(a, b));
            const tree = treeFromOrdered(sorted, {
              badge: () => "reconstructed",
            });
            renderTree(into, tree.spec, { maxNodes: 160 });
          },
        });
      }

      renderSections(host, sections);
    },
    dispose(host) {
      host.replaceChildren();
    },
  },

  deriveState: (heap) => {
    const forest = forestOf(heap);
    const present = forest ? forest.filter((tree): tree is BinomialNodeLike => tree !== null) : [];
    return [
      { label: "trees in forest", value: forest ? String(present.length) : "unknown", hint: "one per 1 bit of size" },
      { label: "orders present", value: forest ? (present.length === 0 ? "—" : present.map((tree) => `B${tree.degree}`).join(" + ")) : "unknown", hint: "degree array slots that are occupied" },
      { label: "height", value: `${heap.height}`, hint: "order of the tallest binomial tree" },
      { label: "size", value: String(heap.size) },
      peekField("peek()", heap.peek()),
    ];
  },
});
