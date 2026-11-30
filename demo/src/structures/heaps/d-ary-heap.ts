/**
 * DaryHeap — array-backed d-ary min-heap. Same layout as BinaryHeap with
 * parent i → children i·d+1 … i·d+d, so the tree height drops while each sift-down
 * scans more children. The page shows both the d-ary tree and the flat array.
 */
import { DaryHeap } from "@ds/heaps/index.ts";
import { arg, defineStructure, optArg } from "../../registry/types.ts";
import { renderBars, renderSequence, renderTree, cellsFromValues } from "../../viz/index.ts";
import {
  SEED_VALUES,
  allNumeric,
  barsFor,
  compareParam,
  mergeValuesParam,
  peekField,
  renderSections,
  treeFromDaryArray,
  valueParam,
} from "./common.ts";

const ARITY = 4;

export const daryHeap = defineStructure<DaryHeap<unknown>>({
  meta: {
    id: "d-ary-heap",
    name: "DaryHeap",
    module: "heaps",
    phase: 3,
    family: "Array-backed d-ary heap",
    summary:
      "d-ary min-heap over one array: height log_d n, so pushes are cheaper than binary but each pop scans up to d children.",
    useCases:
      "Use a d-ary heap when you want a shallower tree than a binary heap: with d = 4 the height roughly halves for the same n, so push (sift-up) does fewer swaps, and a 4-ary layout maps very well onto a cache line. The price is paid on pop, where sift-down must compare all d children per level, so pop grows to O(d log_d n); workloads that push far more often than they pop — event simulation, streaming top-k, and Dijkstra with a decreaseKey-free variant — usually come out ahead. The classic practical result is that a 4-ary heap beats a binary heap for Dijkstra on large graphs even with the extra child comparisons, which is why this implementation defaults to arity 4. It is still an array heap: merging copies and re-heapifies in O(n + m), and there is no decreaseKey, so a workload that needs indexed updates wants IndexedBinaryHeap instead. Prefer a plain BinaryHeap when n is small and the constant-factor difference is noise.",
    complexity: [
      { operation: "push", bound: "O(log_d n)", note: "fewer levels than binary; one comparison per level" },
      { operation: "pop", bound: "O(d · log_d n)", note: "sift-down scans up to d children per level" },
      { operation: "peek", bound: "O(1)" },
      { operation: "merge(other)", bound: "O(n + m)", note: "re-heapified under the receiver's arity; `other` is consumed" },
      { operation: "build(values)", bound: "O(n)", note: "Floyd bottom-up over the d-ary layout" },
      { operation: "decreaseKey", bound: "not supported", note: "no key→slot index" },
      { operation: "height", bound: "O(1)", note: "computed from size and arity" },
    ],
    caveats: [
      "merge(other) consumes its operand and re-heapifies under the receiver's arity — an incoming DaryHeap's own arity is discarded.",
      "arity must be an integer of at least 2; the constructor throws RangeError otherwise.",
      "Increasing arity lowers the height but raises the per-level work of pop, so there is no universally best d.",
      "deserialize() keeps the serialized arity unless you override it with the options argument.",
      "Like every heap here, iteration is heap order, not sorted order.",
    ],
    tags: ["heap", "priority queue", "d-ary", "array", "cache"],
  },

  factory: {
    create: () => {
      const heap = new DaryHeap<unknown>(undefined, { arity: ARITY });
      for (const value of SEED_VALUES) heap.push(value);
      return heap;
    },
    initialState: `Ten values pushed into a 4-ary heap (arity ${ARITY}). Slot i owns slots ${ARITY}i+1…${ARITY}i+${ARITY}; compare the height with the binary heap's 3.`,
  },

  methods: [
    {
      name: "push",
      signature: "push(value: T): void",
      doc: "Append a value and sift it up through the d-ary layout — one parent comparison per level.",
      params: [valueParam],
      invoke: (heap, args) => heap.push(arg(args, 0, "value")),
      resultKind: "void",
      mutates: true,
    },
    {
      name: "pop",
      signature: "pop(): T | undefined",
      doc: "Return the root, move the last slot up, and sift down across up to d children per level.",
      invoke: (heap) => heap.pop(),
      mutates: true,
    },
    {
      name: "peek",
      signature: "peek(): T | undefined",
      doc: "Read the root (slot 0) without removing it.",
      invoke: (heap) => heap.peek(),
    },
    {
      name: "build",
      signature: "build(values: Iterable<T>): void",
      doc: "Replace the contents with Floyd's bottom-up construction over the d-ary layout.",
      params: [mergeValuesParam],
      invoke: (heap, args) => heap.build(arg<unknown[]>(args, 0, "values")),
      resultKind: "void",
      mutates: true,
    },
    {
      name: "merge",
      signature: "merge(other: Heap<T>): DaryHeap<T>",
      doc: "Concatenate another d-ary heap and re-heapify under this heap's arity; the argument is consumed.",
      params: [mergeValuesParam],
      invoke: (heap, args) => {
        const values = arg<unknown[]>(args, 0, "values");
        const other = new DaryHeap<unknown>(heap.compare, { arity: heap.arity });
        for (const value of values) other.push(value);
        return heap.merge(other);
      },
      resultKind: "this",
      mutates: true,
      note: "A disposable DaryHeap is built from the JSON values and then consumed by merge; the live instance is never the operand.",
    },
    {
      name: "arity",
      signature: "get arity(): number",
      doc: "Return the fixed number of children per node.",
      invoke: (heap) => heap.arity,
      resultKind: "number",
    },
    {
      name: "height",
      signature: "get height(): number",
      doc: "Return the height in edges of the implied complete d-ary tree.",
      invoke: (heap) => heap.height,
      resultKind: "number",
    },
    {
      name: "clear",
      signature: "clear(): void",
      doc: "Drop every element.",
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
      doc: "Return a fresh array in heap order (level order).",
      invoke: (heap) => heap.toArray(),
      resultKind: "list",
    },
    {
      name: "serialize",
      signature: "serialize(): string",
      doc: "Return the versioned JSON record, including the arity.",
      invoke: (heap) => heap.serialize(),
      resultKind: "string",
    },
    {
      name: "validate",
      signature: "validate(): true | string",
      doc: "Check size, defined slots, and parent <= child for every non-root slot.",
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
      signature: "static deserialize<T>(json, compare?, options?): DaryHeap<T>",
      doc: "Rebuild a heap from a serialize() record; the serialized arity wins unless overridden.",
      params: [
        {
          name: "json",
          type: "string | object",
          required: true,
          kind: "json",
          placeholder: '{"type":"DaryHeap","version":1,"arity":4,"values":[3,8,11]}',
          description: "Serialized DaryHeap record (string or already-parsed object).",
        },
        compareParam,
        {
          name: "arity",
          type: "number",
          required: false,
          kind: "integer",
          default: "from payload",
          placeholder: "(optional)",
          description: "Override the arity stored in the payload; must be an integer >= 2.",
        },
      ],
      invoke: (args) => {
        const arity = optArg<number>(args, 2);
        return DaryHeap.deserialize(
          arg(args, 0, "json"),
          args[1] as ((a: unknown, b: unknown) => number) | undefined,
          arity === undefined ? {} : { arity },
        );
      },
      returnsInstance: true,
    },
  ],

  visualizer: {
    view: "d-ary tree + array",
    note: "toArray() is level order, so both drawings are exact: slot i owns slots i·d+1 … i·d+d. No node access is needed or used.",
    render(host, heap) {
      const values = heap.toArray();
      const arity = heap.arity;
      renderSections(host, [
        {
          title: `${arity}-ary tree`,
          hint: `badge = array slot; every node has up to ${arity} children`,
          draw: (into) => {
            const spec = treeFromDaryArray(values, arity, { highlight: 0 });
            renderTree(into, spec, { siblingGap: 46, levelGap: 76, maxNodes: 160 });
          },
        },
        {
          title: "Backing array (level order)",
          hint: `slot i → parent floor((i-1)/${arity})`,
          draw: (into) => {
            if (allNumeric(values)) {
              renderBars(into, barsFor(values, { highlight: 0 }), { height: 150, maxBars: 64 });
            } else {
              renderSequence(into, cellsFromValues(values), { maxCells: 48 });
            }
          },
        },
      ]);
    },
    dispose(host) {
      host.replaceChildren();
    },
  },

  deriveState: (heap) => {
    const size = heap.size;
    return [
      { label: "arity", value: String(heap.arity), hint: "children per node" },
      { label: "height", value: `${heap.height} edges`, hint: `log_${heap.arity}(${size + 1}) rounded up, minus 1` },
      { label: "size", value: String(size) },
      peekField("peek()", heap.peek()),
      {
        label: "pop cost",
        value: `≤ ${heap.arity} comparisons per level`,
        hint: "sift-down scans every child; sift-up scans one parent",
      },
    ];
  },
});
