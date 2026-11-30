/**
 * SortedArrayHeap — the deliberately simple baseline: one ascending sorted array plus a head
 * index. The page exists to make the cost trade visible: peek/pop are O(1) reads at the head,
 * while push splices the array and shifts every later element (O(n)).
 */
import { SortedArrayHeap } from "@ds/heaps/index.ts";
import { arg, defineStructure } from "../../registry/types.ts";
import {
  cellsFromValues,
  renderSequence,
  renderText,
} from "../../viz/index.ts";
import {
  SEED_VALUES,
  compareParam,
  mergeValuesParam,
  peekField,
  readInternal,
  renderSections,
  valueParam,
} from "./common.ts";

function headIndex(heap: SortedArrayHeap<unknown>): number | null {
  return readInternal<number>(heap, "_head");
}

export const sortedArrayHeap = defineStructure<SortedArrayHeap<unknown>>({
  meta: {
    id: "sorted-array-heap",
    name: "SortedArrayHeap",
    module: "heaps",
    phase: 3,
    family: "Sorted array with head cursor",
    summary:
      "A priority queue kept as one ascending sorted array with a head index: O(1) peek and O(1) amortized pop at the head, O(n) push because inserting splices the array.",
    useCases:
      "Reach for this shape when the workload is build-once-then-drain: if you can sort up front and only ever pop the minimum, a sorted array gives the cheapest possible pop — a single array read at a moving head, with no sifting and no pointer chasing. It is also the clearest reference implementation of the priority-queue contract, which is why the library keeps it as the model the other heaps are tested against. The trade is insertion: push binary-searches for the position and then splices, so every later element shifts one slot and a single push is O(n), which loses badly to BinaryHeap's O(log n) as soon as the queue is refilled while being drained. Merging is a linear two-pointer pass, so it beats a binary heap's re-heapify only when both sides are already sorted. Sorted iteration is the other perk: `toArray()` is ascending by comparator, unlike every other heap in this module, which makes this structure handy for small event lists that are rebuilt in batches. For anything with interleaved pushes and pops at scale, use BinaryHeap.",
    complexity: [
      { operation: "push", bound: "O(n)", note: "O(log n) binary search + O(n) splice; the shift is the cost" },
      { operation: "pop", bound: "O(1) amortized", note: "read the head slot and advance it; occasional compaction" },
      { operation: "peek", bound: "O(1)", note: "one array read at the head index" },
      { operation: "merge(other)", bound: "O(n + m)", note: "two-pointer merge of sorted runs; `other` is consumed" },
      { operation: "build(values)", bound: "O(n log n)", note: "sort a copy, then adopt it" },
      { operation: "decreaseKey", bound: "not supported" },
      { operation: "height", bound: "O(1)", note: "defined as 0: the logical structure is flat" },
      { operation: "iterate / toArray", bound: "O(n)", note: "ascending order, unlike the tree heaps" },
    ],
    caveats: [
      "push is O(n): the sorted array is spliced, so all later elements move. That is the whole point of the page — compare it with BinaryHeap.",
      "height is defined as 0 because there is no tree; do not read it as a real depth.",
      "merge(other) consumes its operand.",
      "toArray() and iteration are ascending by comparator (the other heaps here iterate in heap order), so this implementation is also the only one whose iteration is sorted.",
      "After many pops the backing array keeps consumed slots until an amortized compaction pass; `toArray()` never shows them.",
    ],
    tags: ["heap", "priority queue", "sorted array", "baseline", "reference"],
  },

  factory: {
    create: () => {
      const heap = new SortedArrayHeap<unknown>();
      for (const value of SEED_VALUES) heap.push(value);
      return heap;
    },
    initialState:
      "Ten values pushed into a sorted array (55, 11, 42, 3, 29, 63, 8, 17, 71, 24). The strip below is the real backing store: ascending, with the head cursor on the minimum.",
  },

  methods: [
    {
      name: "push",
      signature: "push(value: T): void",
      doc: "Binary-search the insertion point and splice the value in — every later element shifts one slot.",
      params: [valueParam],
      invoke: (heap, args) => heap.push(arg(args, 0, "value")),
      resultKind: "void",
      mutates: true,
      note: "O(n): the splice moves the tail. Compare with BinaryHeap.push, which is O(log n).",
    },
    {
      name: "pop",
      signature: "pop(): T | undefined",
      doc: "Read the head slot, advance the cursor, and compact occasionally in amortized O(1).",
      invoke: (heap) => heap.pop(),
      mutates: true,
    },
    {
      name: "peek",
      signature: "peek(): T | undefined",
      doc: "Read the minimum at the head index without moving it.",
      invoke: (heap) => heap.peek(),
    },
    {
      name: "build",
      signature: "build(values: Iterable<T>): void",
      doc: "Sort a copy of the values in O(n log n) and adopt it as the backing array.",
      params: [mergeValuesParam],
      invoke: (heap, args) => heap.build(arg<unknown[]>(args, 0, "values")),
      resultKind: "void",
      mutates: true,
    },
    {
      name: "merge",
      signature: "merge(other: Heap<T>): SortedArrayHeap<T>",
      doc: "Merge two sorted runs with a linear two-pointer pass; the argument is consumed.",
      params: [mergeValuesParam],
      invoke: (heap, args) => {
        const values = arg<unknown[]>(args, 0, "values");
        const other = new SortedArrayHeap<unknown>(heap.compare);
        for (const value of values) other.push(value);
        return heap.merge(other);
      },
      resultKind: "this",
      mutates: true,
      note: "A disposable SortedArrayHeap supplies the second sorted run; merge consumes it.",
    },
    {
      name: "height",
      signature: "get height(): number",
      doc: "Return 0: a sorted array has no tree, so the height is defined as flat.",
      invoke: (heap) => heap.height,
      resultKind: "number",
    },
    {
      name: "clear",
      signature: "clear(): void",
      doc: "Drop every element and reset the head cursor.",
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
      doc: "Return a fresh array of the live elements in ascending comparator order.",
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
      doc: "Check size, defined slots, and non-decreasing order from the head on.",
      invoke: (heap) => heap.validate(),
    },
    {
      name: "[Symbol.iterator]()",
      signature: "[Symbol.iterator](): IterableIterator<T>",
      doc: "Return a snapshot iterator in ascending order.",
      invoke: (heap) => heap[Symbol.iterator](),
      resultKind: "iterator",
      note: "Snapshot iterator: mutating the heap mid-iteration throws ConcurrentModificationError.",
    },
  ],

  statics: [
    {
      name: "deserialize",
      signature: "static deserialize<T>(json, compare?): SortedArrayHeap<T>",
      doc: "Rebuild the heap from a serialize() record (values are re-sorted on build).",
      params: [
        {
          name: "json",
          type: "string | object",
          required: true,
          kind: "json",
          placeholder: '{"type":"SortedArrayHeap","version":1,"values":[1,2,3]}',
          description: "Serialized SortedArrayHeap record (string or already-parsed object).",
        },
        compareParam,
      ],
      invoke: (args) => SortedArrayHeap.deserialize(arg(args, 0, "json"), args[1] as ((a: unknown, b: unknown) => number) | undefined),
      returnsInstance: true,
    },
  ],

  visualizer: {
    view: "Sorted array + head cursor",
    note: "No tree exists, and none is drawn: the strip is the actual backing array (head index highlighted), which is why peek is a single read and push is a splice.",
    render(host, heap) {
      const values = heap.toArray();
      const head = headIndex(heap);
      const size = heap.size;
      renderSections(host, [
        {
          title: "Live elements (ascending)",
          hint:
            head === null
              ? "head cursor unavailable; showing the live slice"
              : `backing array head index ${head}; slots before it are consumed`,
          draw: (into) => {
            renderSequence(into, cellsFromValues(values), {
              maxCells: 48,
              pointers: values.length === 0 ? [] : [{ index: 0, label: "head = min", tone: "accent" }],
              emptyLabel: "empty heap",
            });
          },
        },
        {
          title: "Why the bounds differ",
          draw: (into) => {
            renderText(
              into,
              [
                `peek()   O(1)      read slot ${head ?? "head"} → ${heap.peek() === undefined ? "empty" : String(heap.peek())}`,
                "pop()    O(1) am.  advance the head cursor; compact when wasted space dominates",
                "push()   O(n)      binary search O(log n), then splice: all later elements move one slot",
                "build()  O(n log n) sort once, then the array is already in pop order",
                "",
                `size ${size} · height ${heap.height} (flat by definition) · iteration is ascending`,
              ].join("\n"),
              { caption: "cost model of a sorted-array priority queue" },
            );
          },
        },
      ]);
    },
    dispose(host) {
      host.replaceChildren();
    },
  },

  deriveState: (heap) => {
    const head = headIndex(heap);
    return [
      { label: "height", value: "0 (flat)", hint: "no tree; height is defined as 0" },
      { label: "size", value: String(heap.size) },
      { label: "head index", value: head === null ? "unknown" : String(head), hint: "internal cursor into the backing array" },
      peekField("peek()", heap.peek()),
      { label: "iteration order", value: "ascending", hint: "the only heap here whose toArray() is sorted" },
    ];
  },
});
