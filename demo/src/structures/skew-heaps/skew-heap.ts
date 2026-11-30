/**
 * SkewHeap (a.k.a. IterativeSkewHeap) — a self-adjusting meldable heap with no balance metadata.
 * Every meld walks the two right spines and unconditionally swaps children on the path, which is
 * what produces the amortized O(log n) bound. The page draws the real tree and calls out the two
 * things it does NOT store: rank and weight.
 */
import { SkewHeap } from "@ds/skew-heaps/index.ts";
import { arg, defineStructure } from "../../registry/types.ts";
import { cellsFromValues, renderGrid, renderSequence, renderTree } from "../../viz/index.ts";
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
  skewRoot,
  skewSpec,
  treeStats,
  valueParam,
} from "./common.ts";

const ITERATIVE_NOTE =
  "The meld is iterative: it records the nodes on the path and swaps their children afterwards, so a degenerate tree cannot overflow the call stack.";

export const skewHeap = defineStructure<SkewHeap<unknown>>({
  meta: {
    id: "skew-heap",
    name: "SkewHeap",
    module: "skew-heaps",
    phase: 3,
    family: "Self-adjusting skew heap",
    summary:
      "Skew heap with an iterative meld: no rank or weight per node, an unconditional child swap on every meld, and O(log n) amortized push/pop/merge (O(n) worst case).",
    useCases:
      "Choose a skew heap when you want a meldable priority queue with the smallest possible node — two child links and a value, nothing else — and you can live with amortized instead of worst-case bounds. Melding two skew heaps is a single walk down both right spines with an unconditional swap at every node, so push, pop and merge are O(log n) amortized and never allocate; that makes it the cheapest meldable heap to implement and often the fastest in practice for mixed push/merge workloads. The price is the worst case: a single operation can be O(n), because the structure deliberately keeps no rank to rebalance with, and the amortized argument relies on the child swaps paying for future work. Compared with a leftist heap it saves one integer per node and the rank maintenance, at the cost of the worst-case guarantee; compared with a pairing heap it has a simpler multiway-free shape and a cleaner meld. If latency tail matters, use LeftistHeap or a binomial heap instead. A skew heap does not support decreaseKey and only merges with another skew heap.",
    complexity: [
      { operation: "push", bound: "O(log n) amortized", note: "O(n) worst case; meld a singleton" },
      { operation: "pop", bound: "O(log n) amortized", note: "O(n) worst case; meld the root's two subtrees" },
      { operation: "peek", bound: "O(1)", note: "root value" },
      { operation: "merge(other)", bound: "O(log n) amortized", note: "O(n) worst case; `other` is consumed" },
      { operation: "decreaseKey", bound: "not supported", note: "no handle and no node index" },
      { operation: "build(values)", bound: "O(n)", note: "pairwise bottom-up meld" },
      { operation: "height", bound: "not exposed", note: "computed from the drawn tree by the demo" },
      { operation: "space per node", bound: "value + 2 links", note: "no rank, weight, mark or parent" },
    ],
    caveats: [
      "Bounds are amortized: one push or pop can walk the whole tree in the worst case. Use a leftist or binomial heap when a single operation's latency matters.",
      "merge(other) consumes its operand; the library's skew heaps can merge each other (iterative ↔ recursive), but no foreign heap.",
      "There is no rank or weight field, so nothing in the tree tells you how balanced it is — the height is whatever the swaps produced.",
      "No decreaseKey and no element handle; pop only removes the minimum.",
      "Iteration is pre-order, not sorted order.",
      "build(values) replaces the contents rather than adding to them.",
    ],
    tags: ["heap", "priority queue", "meldable", "skew", "self-adjusting", "amortized"],
  },

  factory: {
    create: () => {
      const heap = new SkewHeap<unknown>();
      for (const value of SEED_VALUES) heap.push(value);
      return heap;
    },
    initialState:
      "Ten values pushed (55, 11, 42, 3, 29, 63, 8, 17, 71, 24). The shape is produced purely by meld-time swaps — there are no rank or weight badges to show, because the structure stores neither.",
  },

  methods: [
    {
      name: "push",
      signature: "push(value: T): void",
      doc: "Meld a singleton with the root and swap children along the meld path.",
      params: [valueParam],
      invoke: (heap, args) => heap.push(arg(args, 0, "value")),
      resultKind: "void",
      mutates: true,
      note: "Watch the shape change: push is not an append, it re-links the whole right spine.",
    },
    {
      name: "pop",
      signature: "pop(): T | undefined",
      doc: "Remove the root and meld its two subtrees in O(log n) amortized time.",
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
      doc: "Meld two skew heaps down their right spines in O(log n) amortized time; the argument is consumed.",
      params: [mergeValuesParam],
      invoke: (heap, args) => {
        const values = arg<unknown[]>(args, 0, "values");
        const other = new SkewHeap<unknown>(heap.compare);
        for (const value of values) other.push(value);
        return heap.merge(other);
      },
      resultKind: "this",
      mutates: true,
      note: "A disposable SkewHeap is built from the JSON values and consumed by the meld.",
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
      doc: "Check heap order, cycles or shared nodes, and size (there is no balance invariant to check).",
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
      signature: "static deserialize<T>(json, compare?): SkewHeap<T>",
      doc: "Rebuild a heap from a serialize() record through the bottom-up build.",
      params: [
        {
          name: "json",
          type: "string | object",
          required: true,
          kind: "json",
          placeholder: '{"type":"SkewHeap","version":1,"values":[3,8,11]}',
          description: "Serialized SkewHeap record (string or already-parsed object).",
        },
        compareParam,
      ],
      invoke: (args) => SkewHeap.deserialize(arg(args, 0, "json"), args[1] as ((a: unknown, b: unknown) => number) | undefined),
      returnsInstance: true,
    },
  ],

  visualizer: {
    view: "Skew tree (no metadata) + spine stats",
    note: "The public API exposes no nodes; this view reads the heap's internal root through a guarded read-only cast, so the shape is real, and falls back to a pre-order listing if that root is unavailable. There are deliberately NO rank/weight badges — a skew heap stores none, and the unlabelled nodes are the point.",
    render(host, heap) {
      const root = skewRoot(heap);
      const spine = new Set(rightSpine(root));
      const stats = treeStats(root);
      const sections: VizSection[] = [
        {
          title: "Skew tree (real shape)",
          hint: "green = right spine, the path every meld walks; nodes carry no balance metadata",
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
        ["right spine", spine.size],
        ["leaves", stats.leaves],
        ["rank fields", "none"],
        ["weight fields", "none"],
      ];
      sections.push({
        title: "Shape statistics",
        hint: "a degenerate spine here is legal — the amortized argument, not the shape, is the guarantee",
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
      { label: "right spine", value: String(spine.length), hint: "meld length; the amortized argument's subject" },
      { label: "size", value: String(heap.size) },
      peekField("peek()", heap.peek()),
      { label: "per-node metadata", value: "none (value + 2 links)", hint: "no rank, weight, mark or parent" },
      { label: "meld", value: "iterative (stack-safe)", hint: ITERATIVE_NOTE },
    ];
  },
});

/** Exported for the recursive variant's page: the note that distinguishes the two melds. */
export const iterativeMeldNote = ITERATIVE_NOTE;
