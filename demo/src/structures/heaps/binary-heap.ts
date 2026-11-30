/**
 * BinaryHeap — array-backed binary min-heap. The reference heap of the module: `toArray()` is
 * level order, so the implied tree is reconstructed exactly by `treeFromHeapArray` and the
 * array/tree comparison is the teaching point of this page.
 */
import { BinaryHeap } from "@ds/heaps/index.ts";
import { arg, defineStructure } from "../../registry/types.ts";
import {
  cellsFromValues,
  renderSequence,
  renderTree,
  treeFromHeapArray,
  renderBars,
} from "../../viz/index.ts";
import {
  SEED_VALUES,
  allNumeric,
  barsFor,
  compareParam,
  mergeValuesParam,
  peekField,
  renderSections,
  valueParam,
} from "./common.ts";

export const binaryHeap = defineStructure<BinaryHeap<unknown>>({
  meta: {
    id: "binary-heap",
    name: "BinaryHeap",
    module: "heaps",
    phase: 3,
    family: "Array-backed binary heap",
    summary:
      "Binary min-heap stored in one level-order array: O(1) peek, O(log n) push/pop, Floyd's O(n) build, and an O(n + m) destructive merge.",
    useCases:
      "This is the default priority queue: reach for it when you only need push, peek and pop and you want the smallest constant factor and the friendliest memory layout. Because the tree lives in a contiguous array, sifting touches adjacent cache lines, which in practice beats the pointer-chasing heaps (pairing, Fibonacci, leftist) on pure push/pop workloads even though their asymptotics are the same or better. Choose a d-ary heap instead when you want a shallower tree and cheaper pushes at the cost of a longer sift-down; choose a binomial or Fibonacci heap when you need to meld two queues often, since merging here copies and re-heapifies in O(n + m) while those meld in O(log n) or O(1). If the workload needs decreaseKey — Dijkstra on an adjacency list, A* with reopening — the array heap cannot do it and you want IndexedBinaryHeap, which adds a key→slot map for O(log n) decreaseKey. Merge is destructive here: the argument is consumed and must never be reused.",
    complexity: [
      { operation: "push", bound: "O(log n)", note: "append + sift up, about 2 comparisons per level" },
      { operation: "pop", bound: "O(log n)", note: "last slot to root + sift down" },
      { operation: "peek", bound: "O(1)", note: "slot 0" },
      { operation: "merge(other)", bound: "O(n + m)", note: "concatenate + re-heapify; `other` is consumed" },
      { operation: "build(values)", bound: "O(n)", note: "Floyd bottom-up, not n pushes" },
      { operation: "decreaseKey", bound: "not supported", note: "use IndexedBinaryHeap" },
      { operation: "height", bound: "O(1)", note: "computed from size, no traversal" },
      { operation: "toArray / iterate", bound: "O(n)", note: "level order, not sorted order" },
      { operation: "clear", bound: "O(1)" },
    ],
    caveats: [
      "merge(other) consumes its operand: `other` throws ConsumedError afterwards. The demo builds a disposable heap from the JSON values you supply.",
      "merge requires the same comparator; a different comparator throws TypeError before anything is mutated.",
      "There is no decreaseKey — this heap has no key→slot index. Use IndexedBinaryHeap for that.",
      "Iteration and toArray() follow heap order (level order), not sorted order; pop repeatedly for sorted output.",
    ],
    tags: ["heap", "priority queue", "array", "binary", "meldable"],
  },

  factory: {
    create: () => {
      const heap = new BinaryHeap<unknown>();
      for (const value of SEED_VALUES) heap.push(value);
      return heap;
    },
    initialState:
      "Ten values pushed one at a time (55, 11, 42, 3, 29, 63, 8, 17, 71, 24). The array below is level order; the tree is that same array read with parent i → children 2i+1, 2i+2.",
  },

  methods: [
    {
      name: "push",
      signature: "push(value: T): void",
      doc: "Append a value at the end of the array and sift it up, comparing twice per level.",
      params: [valueParam],
      invoke: (heap, args) => heap.push(arg(args, 0, "value")),
      resultKind: "void",
      mutates: true,
    },
    {
      name: "pop",
      signature: "pop(): T | undefined",
      doc: "Return slot 0, move the last slot into the root position, and sift it down.",
      invoke: (heap) => heap.pop(),
      mutates: true,
    },
    {
      name: "peek",
      signature: "peek(): T | undefined",
      doc: "Read the minimum at slot 0 without removing it.",
      invoke: (heap) => heap.peek(),
    },
    {
      name: "build",
      signature: "build(values: Iterable<T>): void",
      doc: "Replace the contents using Floyd's bottom-up heapification in O(n).",
      params: [mergeValuesParam],
      invoke: (heap, args) => heap.build(arg<unknown[]>(args, 0, "values")),
      resultKind: "void",
      mutates: true,
      note: "build() replaces the contents; it does not add to them.",
    },
    {
      name: "merge",
      signature: "merge(other: Heap<T>): BinaryHeap<T>",
      doc: "Concatenate another binary heap and re-heapify in O(n + m); the argument is consumed.",
      params: [mergeValuesParam],
      invoke: (heap, args) => {
        const values = arg<unknown[]>(args, 0, "values");
        const other = new BinaryHeap<unknown>(heap.compare);
        for (const value of values) other.push(value);
        return heap.merge(other);
      },
      resultKind: "this",
      mutates: true,
      note: "The demo builds a disposable BinaryHeap from the JSON values, then merges it — merge consumes its operand, so no live instance is ever passed.",
    },
    {
      name: "height",
      signature: "get height(): number",
      doc: "Return the height in edges of the implied complete binary tree, computed from size alone.",
      invoke: (heap) => heap.height,
      resultKind: "number",
    },
    {
      name: "clear",
      signature: "clear(): void",
      doc: "Drop every element (O(1) — the backing array is released).",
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
      doc: "Return a fresh array in heap order (level order), not sorted order.",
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
      doc: "Check size, defined slots, and the parent <= child invariant.",
      invoke: (heap) => heap.validate(),
    },
    {
      name: "[Symbol.iterator]()",
      signature: "[Symbol.iterator](): IterableIterator<T>",
      doc: "Return a snapshot iterator in heap order.",
      invoke: (heap) => heap[Symbol.iterator](),
      resultKind: "iterator",
      note: "Snapshot iterator: mutating the heap mid-iteration throws ConcurrentModificationError.",
    },
  ],

  statics: [
    {
      name: "deserialize",
      signature: "static deserialize<T>(json, compare?): BinaryHeap<T>",
      doc: "Rebuild a heap from a serialize() record, optionally under a different comparator.",
      params: [
        {
          name: "json",
          type: "string | object",
          required: true,
          kind: "json",
          placeholder: '{"type":"BinaryHeap","version":1,"values":[1,2,3]}',
          description: "Serialized BinaryHeap record (string or already-parsed object).",
        },
        compareParam,
      ],
      invoke: (args) => BinaryHeap.deserialize(arg(args, 0, "json"), args[1] as ((a: unknown, b: unknown) => number) | undefined),
      returnsInstance: true,
    },
  ],

  visualizer: {
    view: "Level-order array + implied tree",
    note: "A binary heap exposes no node objects, but its array IS level order, so the tree on the left is the real shape read with parent i → 2i+1 / 2i+2 — not an approximation.",
    render(host, heap) {
      const values = heap.toArray();
      renderSections(host, [
        {
          title: "Implied binary tree",
          hint: "badge = array slot; the root (slot 0) is always the minimum",
          draw: (into) => {
            const tree = treeFromHeapArray(values, {
              badge: (_value, path) => `#${path.slice(1)}`,
              highlight: (_value, path) => path === "h0",
            });
            renderTree(into, tree.spec, { maxNodes: 160, caption: tree.truncated ? "truncated" : undefined });
          },
        },
        {
          title: "Backing array (level order)",
          hint: "the same data, contiguous in memory",
          draw: (into) => {
            if (allNumeric(values)) {
              renderBars(into, barsFor(values, { highlight: 0 }), {
                height: 150,
                maxBars: 64,
                caption: "slot 0 = minimum",
              });
            } else {
              renderSequence(into, cellsFromValues(values), { maxCells: 48, indices: true });
            }
          },
        },
      ]);
    },
    dispose(host) {
      host.replaceChildren();
    },
  },

  deriveState: (heap) => [
    { label: "height", value: `${heap.height} edges`, hint: "computed from size; no traversal" },
    { label: "size", value: String(heap.size) },
    peekField("peek()", heap.peek()),
    { label: "layout", value: "level order, slot 0 = root", hint: "push/pop sift inside the array" },
  ],
});
