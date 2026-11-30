/**
 * RecursiveSkewHeap — the textbook skew heap: the meld recurses down the right spine and swaps
 * the root's children on the way back up. It is the reference implementation next to the
 * iterative SkewHeap; the page shows the same real tree and calls out the recursion depth,
 * because that depth is the only practical difference between the two.
 */
import { RecursiveSkewHeap } from "@ds/skew-heaps/index.ts";
import { arg, defineStructure } from "../../registry/types.ts";
import { cellsFromValues, renderGrid, renderSequence, renderTree } from "../../viz/index.ts";
import type { GridValue } from "../../viz/index.ts";
import type { VizSection } from "./common.ts";
import {
  SEED_VALUES,
  compareParam,
  mergeValuesParam,
  peekField,
  renderSections,
  rightSpine,
  skewRoot,
  skewSpec,
  treeStats,
  valueParam,
} from "./common.ts";

export const recursiveSkewHeap = defineStructure<RecursiveSkewHeap<unknown>>({
  meta: {
    id: "recursive-skew-heap",
    name: "RecursiveSkewHeap",
    module: "skew-heaps",
    phase: 3,
    family: "Self-adjusting skew heap (recursive meld)",
    summary:
      "The textbook recursive skew heap: meld recurses down the right spine and swaps children on the way back up, with the same amortized O(log n) bounds as the iterative version but recursion depth proportional to the meld path.",
    useCases:
      "Reach for this variant when you want the canonical two-line skew-heap meld to read or teach: the recursion mirrors the definition exactly, and every node still carries only a value and two child links, so the memory profile is identical to the iterative SkewHeap. The operational trade is the call stack. Recursion depth equals the length of the meld path, which is Θ(n) in the worst case, so degenerate insertion sequences overflow Node's default stack somewhere around twenty thousand elements; the iterative implementation exists precisely because real workloads can hit that. If you are choosing for production, take SkewHeap (the iterative one) and treat this as the reference model — the two agree on the amortized bound, and the recursive meld only relinks nodes after its recursive call returns, so an overflow leaves the heap unchanged rather than corrupt. Neither variant supports decreaseKey, and both only merge another skew heap. Use a leftist heap instead when you need a worst-case rather than amortized bound.",
    complexity: [
      { operation: "push", bound: "O(log n) amortized", note: "O(n) worst case; recursion depth = meld path" },
      { operation: "pop", bound: "O(log n) amortized", note: "O(n) worst case" },
      { operation: "peek", bound: "O(1)" },
      { operation: "merge(other)", bound: "O(log n) amortized", note: "O(n) worst case; `other` is consumed" },
      { operation: "decreaseKey", bound: "not supported" },
      { operation: "build(values)", bound: "O(n)", note: "pairwise bottom-up meld" },
      { operation: "call stack", bound: "O(meld path)", note: "Θ(n) worst case: overflow from roughly 2×10⁴ elements" },
      { operation: "space per node", bound: "value + 2 links", note: "no rank, weight, mark or parent" },
    ],
    caveats: [
      "Recursion depth equals the meld path. Alternating-sign inserts followed by a larger push overflow Node's default stack from roughly 20,000 elements (RangeError); the heap is left unchanged, but the operation fails.",
      "For production use the iterative SkewHeap — same bounds, no stack risk. This class is the reference/teaching implementation.",
      "merge(other) consumes its operand; skew heaps may merge each other (iterative ↔ recursive) but no foreign heap.",
      "Bounds are amortized, not worst case: one operation can be O(n).",
      "No decreaseKey, no handle, and iteration is pre-order rather than sorted.",
      "build(values) replaces the contents.",
    ],
    tags: ["heap", "priority queue", "meldable", "skew", "recursive", "reference"],
  },

  factory: {
    create: () => {
      const heap = new RecursiveSkewHeap<unknown>();
      for (const value of SEED_VALUES) heap.push(value);
      return heap;
    },
    initialState:
      "Ten values pushed (55, 11, 42, 3, 29, 63, 8, 17, 71, 24). Same values and same swap-on-meld rule as the iterative SkewHeap page — compare the two shapes and the recursion depth with a larger build().",
  },

  methods: [
    {
      name: "push",
      signature: "push(value: T): void",
      doc: "Meld a singleton recursively; the child swap happens as the recursion unwinds.",
      params: [valueParam],
      invoke: (heap, args) => heap.push(arg(args, 0, "value")),
      resultKind: "void",
      mutates: true,
      note: "Each push recurses once per node on the meld path — the depth stat below tracks that path.",
    },
    {
      name: "pop",
      signature: "pop(): T | undefined",
      doc: "Remove the root and recursively meld its two subtrees.",
      invoke: (heap) => heap.pop(),
      mutates: true,
    },
    {
      name: "peek",
      signature: "peek(): T | undefined",
      doc: "Read the root value without removing it.",
      invoke: (heap) => heap.peek(),
    },
    {
      name: "merge",
      signature: "merge(other: SkewHeap<T>): SkewHeap<T>",
      doc: "Recursively meld two skew heaps; the argument is consumed.",
      params: [mergeValuesParam],
      invoke: (heap, args) => {
        const values = arg<unknown[]>(args, 0, "values");
        const other = new RecursiveSkewHeap<unknown>(heap.compare);
        for (const value of values) other.push(value);
        return heap.merge(other);
      },
      resultKind: "this",
      mutates: true,
      note: "A disposable RecursiveSkewHeap is built from the JSON values and consumed by the meld.",
    },
    {
      name: "build",
      signature: "build(values: Iterable<T>): void",
      doc: "Replace the contents with a pairwise bottom-up recursive meld in O(n).",
      params: [mergeValuesParam],
      invoke: (heap, args) => heap.build(arg<unknown[]>(args, 0, "values")),
      resultKind: "void",
      mutates: true,
      note: "A large build also recurses per pairwise meld; try a few hundred values to see the depth grow.",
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
      doc: "Check heap order, cycles or shared nodes, and size.",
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
      signature: "static deserialize<T>(json, compare?): RecursiveSkewHeap<T>",
      doc: "Rebuild a heap from a serialize() record through the bottom-up build.",
      params: [
        {
          name: "json",
          type: "string | object",
          required: true,
          kind: "json",
          placeholder: '{"type":"RecursiveSkewHeap","version":1,"values":[3,8,11]}',
          description: "Serialized RecursiveSkewHeap record (string or already-parsed object).",
        },
        compareParam,
      ],
      invoke: (args) =>
        RecursiveSkewHeap.deserialize(arg(args, 0, "json"), args[1] as ((a: unknown, b: unknown) => number) | undefined),
      returnsInstance: true,
    },
  ],

  visualizer: {
    view: "Recursive skew tree + meld depth",
    note: "No public node accessor: the shape is read from the heap's internal root through a guarded read-only cast, so it is the real tree (pre-order listing if unavailable). No rank/weight badges are drawn because a skew heap stores none.",
    render(host, heap) {
      const root = skewRoot(heap);
      const spine = new Set(rightSpine(root));
      const stats = treeStats(root);
      const sections: VizSection[] = [
        {
          title: "Skew tree (real shape)",
          hint: "green = right spine = recursion path of the next meld",
          draw: (into) => {
            if (!root && heap.size > 0) {
              renderSequence(into, cellsFromValues(heap.toArray()), { maxCells: 48 });
              return;
            }
            const spec = root ? skewSpec(root, "root", spine) : null;
            renderTree(into, spec, { levelGap: 76, siblingGap: 48, maxNodes: 160 });
          },
        },
      ];
      const rows: GridValue[][] = [
        ["nodes", stats.nodes],
        ["height", stats.height],
        ["meld depth (right spine)", spine.size],
        ["leaves", stats.leaves],
        ["recursion risk", spine.size > 512 ? "high — consider SkewHeap" : "low at this size"],
        ["rank / weight fields", "none"],
      ];
      sections.push({
        title: "Recursion depth",
        hint: "depth equals the right spine: that is the stack the recursive meld consumes",
        draw: (into) => {
          renderGrid(into, rows, { headers: ["metric", "value"], maxRows: 12 });
        },
      });
      renderSections(host, sections);
    },
    dispose(host) {
      host.replaceChildren();
    },
  },

  deriveState: (heap) => {
    const root = skewRoot(heap);
    const spine = rightSpine(root);
    const stats = treeStats(root);
    return [
      { label: "height", value: String(stats.height), hint: "computed from the drawn tree; not stored" },
      { label: "meld depth", value: String(spine.length), hint: "recursion depth of the next meld" },
      { label: "size", value: String(heap.size) },
      peekField("peek()", heap.peek()),
      { label: "per-node metadata", value: "none (value + 2 links)" },
      { label: "vs SkewHeap", value: "same bounds, recursion instead of a path array" },
    ];
  },
});
