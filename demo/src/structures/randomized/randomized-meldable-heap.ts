/**
 * RandomizedMeldableHeap adapter — a meldable priority queue balanced by coin flips.
 *
 * The class exposes `push`/`pop`/`peek`/`merge`/`height`/`build` but no public node accessor.
 * It does keep the real meld tree in a private `_root`, and reading it is the only way to
 * show heap order (toArray() is a pre-order walk, not sorted order). The view uses it when
 * present and falls back to an empty state otherwise — it never invents a shape.
 */
import { RandomizedMeldableHeap } from "@ds/randomized/index.ts";
import { arg, defineStructure } from "../../registry/types.ts";
import { labelOf, renderEmpty } from "../../viz/index.ts";
import { formatKeyList, isConsumed } from "../balanced-trees/shared.ts";
import { FALLBACK_SEED, heapHeight, heapRoot, renderHeapTree, seedOf } from "./shared.ts";

/** Small, legible seeded heap; 3 appears twice to show that duplicates are allowed. */
const SEED_VALUES: readonly number[] = [5, 3, 9, 1, 7, 2, 8, 4, 6, 3];

function buildSeeded(seed: number): RandomizedMeldableHeap<unknown> {
  const heap = new RandomizedMeldableHeap<unknown>(undefined, { rng: seed });
  for (const value of SEED_VALUES) heap.push(value);
  return heap;
}

const valuesParam = (name: string, description: string, placeholder: string) => ({
  name,
  type: "T[]",
  required: true as const,
  kind: "json" as const,
  placeholder,
  description,
});

export const randomizedMeldableHeap = defineStructure<RandomizedMeldableHeap<unknown>>({
  meta: {
    id: "randomized-meldable-heap",
    name: "RandomizedMeldableHeap",
    module: "randomized",
    phase: 4,
    family: "Meldable heap (randomized)",
    summary:
      "Meldable min-heap built from two-node melds: merging two heaps calls itself on the left or right subtree by a fair coin, so push, pop and merge are O(log n) expected without any stored rank, size or balance metadata.",
    useCases:
      "Reach for a randomized meldable heap when you need a priority queue that merges cheaply and you do not want to maintain structural metadata: push is just a meld with a singleton, pop is a meld of the two children, and merge is a coin flip deciding which subtree to recurse into. That makes the code remarkably short next to a leftist or binomial heap, and the expected bound is O(log n) for every operation with no case analysis to audit. The trade-off is the same one every randomized structure makes: the bound is expected, not worst-case, and the seed becomes part of reproducible behaviour. Against a leftist heap the win is simplicity and a slightly better constant on meld; against a binary heap the win is that meld is O(log n) instead of O(n), at the cost of pointer-chasing and no contiguous layout. Iteration here is pre-order, not sorted order — this is a priority queue, not an ordered map. Choose it for a simple meldable queue; choose a leftist or skew heap when you want deterministic bounds.",
    complexity: [
      { operation: "push", bound: "O(log n) expected", note: "meld a singleton into the root" },
      { operation: "pop", bound: "O(log n) expected", note: "meld the two children" },
      { operation: "peek", bound: "O(1)", note: "the root holds the minimum" },
      { operation: "merge", bound: "O(log n) expected", note: "destructive: consumes the argument" },
      { operation: "build", bound: "O(n log n) expected", note: "clears, then pushes each value" },
      { operation: "height", bound: "O(n)", note: "not cached; measured by walking the meld tree" },
      { operation: "iteration / toArray", bound: "O(n)", note: "pre-order walk, NOT sorted order" },
      { operation: "serialize", bound: "O(n)", note: "values in iteration order; no shape" },
    ],
    caveats: [
      "merge(other) is destructive and consumes its argument: the demo builds a disposable heap from the JSON array, merges that, and every later call on it throws ConsumedError. The live heap keeps the union.",
      "Randomized balance means the O(log n) bound is expected, not worst-case; the height shown is measured and can be O(n) in principle.",
      "toArray()/iteration is a pre-order walk of the meld tree — it is not sorted, unlike an ordered map.",
      "The heap tree is read from the instance's internal `_root` (there is no public node accessor); if that internal layout is unavailable the view drops to an empty state rather than inventing a shape.",
      "build(values) clears the heap first and re-pushes every value, so it is not an append.",
      "The seed is part of the demo state (shown in the State panel); same seed + same pushes → same meld tree.",
    ],
    tags: ["heap", "priority queue", "meldable", "randomized", "expected", "merge"],
  },

  factory: {
    create: (ctx) => buildSeeded(ctx.seed),
    initialState:
      "Seeded by pushing 5, 3, 9, 1, 7, 2, 8, 4, 6, 3 with the shell's per-id seed — 3 appears twice on purpose. The meld tree is drawn from the real internal root; the badge-free nodes are heap-ordered, only left-to-right placement is arbitrary.",
  },

  methods: [
    {
      name: "push",
      signature: "push(value: T): void",
      doc: "Meld a new singleton value into the heap in O(log n) expected.",
      params: [
        {
          name: "value",
          type: "T",
          required: true,
          kind: "value",
          placeholder: "42",
          description:
            "Value to insert; JSON is parsed, so 42 becomes a number and plain text stays a string. It must be comparable with the numeric values the heap was seeded with — mixing text into a numeric heap throws from the default comparator.",
        },
      ],
      invoke: (heap, args) => heap.push(arg(args, 0, "value")),
      resultKind: "void",
      mutates: true,
    },
    {
      name: "pop",
      signature: "pop(): T | undefined",
      doc: "Remove and return the minimum by melding the root's two children.",
      invoke: (heap) => heap.pop(),
      mutates: true,
    },
    {
      name: "peek",
      signature: "peek(): T | undefined",
      doc: "Return the minimum without removing it.",
      invoke: (heap) => heap.peek(),
    },
    {
      name: "merge",
      signature: "merge(other: Heap<T>): RandomizedMeldableHeap<T>",
      doc: "Destructively meld another heap into this one and return this same instance.",
      params: [
        valuesParam(
          "otherValues",
          "JSON array for a disposable heap that is built and then consumed by merge(); the demo never merges your live instance, so the result stays inspectable. Values must be comparable with this heap's numeric seed values.",
          "[10, 12]",
        ),
      ],
      invoke: (heap, args) => {
        const values = arg<unknown[]>(args, 0, "otherValues");
        const other = new RandomizedMeldableHeap<unknown>(undefined, { rng: FALLBACK_SEED });
        for (const value of values) other.push(value);
        return heap.merge(other);
      },
      resultKind: "this",
      mutates: true,
      note:
        "merge() consumes its argument, so the demo constructs a throwaway heap from your JSON array and merges that — the live heap keeps the union.",
    },
    {
      name: "height",
      signature: "get height(): number",
      doc: "Height in edges, O(n) because the meld tree caches no height (0 when empty).",
      invoke: (heap) => heap.height,
      resultKind: "number",
      note: "O(n) measured walk, not an O(1) cached value.",
    },
    {
      name: "build",
      signature: "build(values: Iterable<T>): void",
      doc: "Clear the heap and push every value from an iterable, leaving a freshly melded heap.",
      params: [valuesParam("values", "Replacement contents as a JSON array; the heap is cleared first.", "[4, 2, 8, 1]")],
      invoke: (heap, args) => heap.build(arg<unknown[]>(args, 0, "values")),
      resultKind: "void",
      mutates: true,
    },
    {
      name: "toArray",
      signature: "toArray(): T[]",
      doc: "Snapshot in pre-order iteration order — heap order, not sorted order.",
      invoke: (heap) => heap.toArray(),
      resultKind: "list",
    },
    {
      name: "clear",
      signature: "clear(): void",
      doc: "Drop every value.",
      invoke: (heap) => heap.clear(),
      resultKind: "void",
      mutates: true,
    },
    {
      name: "isEmpty",
      signature: "isEmpty(): boolean",
      doc: "True when the heap holds no values.",
      invoke: (heap) => heap.isEmpty(),
      resultKind: "boolean",
    },
    {
      name: "validate",
      signature: "validate(): true | string",
      doc: "Check heap order, links, cached sizes and the node count.",
      invoke: (heap) => heap.validate(),
    },
    {
      name: "serialize",
      signature: "serialize(): string",
      doc: "Versioned JSON record of the values in pre-order; the meld shape and seed are not serialized.",
      invoke: (heap) => heap.serialize(),
      resultKind: "string",
    },
    {
      name: "[Symbol.iterator]()",
      signature: "[Symbol.iterator](): IterableIterator<T>",
      doc: "Snapshot iterator in pre-order (heap order, not sorted).",
      invoke: (heap) => heap[Symbol.iterator](),
      resultKind: "iterator",
      note: "Mutating the heap before consuming the iterator throws ConcurrentModificationError.",
    },
  ],

  statics: [
    {
      name: "deserialize",
      signature: "static deserialize<T>(json, compare?, options?): RandomizedMeldableHeap<T>",
      doc: "Rebuild the heap from serialize() output by pushing every value with a fixed fallback seed.",
      params: [
        {
          name: "json",
          type: "string | object",
          required: true,
          kind: "json",
          placeholder: '{"type":"RandomizedMeldableHeap","version":1,"values":[3,1,2]}',
          description: "Serialized heap record; rebuilt with the fixed fallback seed.",
        },
      ],
      invoke: (args) =>
        RandomizedMeldableHeap.deserialize(arg(args, 0, "json"), undefined, { rng: FALLBACK_SEED }),
      returnsInstance: true,
    },
  ],

  visualizer: {
    view: "Meld tree (real heap order)",
    note:
      "RandomizedMeldableHeap has no public node accessor, but it keeps the real meld tree in a private `_root`; this view reads it so you can see the heap order that pop()/merge() operate on. toArray() would be misleading here — it is a pre-order walk, not sorted. If the internal layout is unavailable the view shows an empty state instead of a guessed shape.",
    render(host, heap) {
      if (isConsumed(heap)) {
        renderEmpty(host, "instance unavailable — press Reset state");
        return;
      }
      const root = heapRoot(heap);
      if (root === null) {
        renderEmpty(host, "meld tree is not in the expected internal layout");
        return;
      }
      const drawn = renderHeapTree(
        host,
        heap,
        `${heap.size} values · real height ${heap.height} · seed ${seedOf(heap)} · min ${labelOf(root.value)} at the root`,
      );
      if (!drawn) renderEmpty(host, "meld tree is not in the expected internal layout");
    },
    dispose(host) {
      host.replaceChildren();
    },
  },

  deriveState: (heap) => {
    if (isConsumed(heap)) {
      return [{ label: "state", value: "unavailable — press Reset state" }];
    }
    const values = heap.toArray();
    const root = heapRoot(heap);
    return [
      { label: "height (measured)", value: String(heap.height), hint: "O(n) walk; expected O(log n), worst O(n)" },
      { label: "measured from root", value: String(heapHeight(root)), hint: "cross-check against the getter" },
      { label: "size", value: String(heap.size) },
      { label: "min (peek)", value: values.length === 0 ? "—" : labelOf(heap.peek()) },
      { label: "rng seed", value: seedOf(heap), hint: "same seed + same pushes reproduces this meld tree" },
      { label: "pre-order (not sorted)", value: formatKeyList(values, 16) },
    ];
  },
});
