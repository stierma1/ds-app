/**
 * RadixHeap — monotone integer priority queue bucketed by the highest bit where a key differs
 * from the last popped key. The page shows the buckets, their current key ranges and the
 * monotone base, because the ranges are the algorithm: every pop only redistributes one bucket,
 * which gives O(log C) amortized pops over a huge key range.
 *
 * The constructor takes a key FUNCTION; the live demo restricts payloads to integers and uses
 * identity, with the other extractors available on deserialize().
 */
import { RadixHeap } from "@ds/heaps/index.ts";
import { arg, defineStructure } from "../../registry/types.ts";
import type { ParamDescriptor } from "../../registry/types.ts";
import { labelOf, renderGrid, renderSequence, renderText, cellsFromValues } from "../../viz/index.ts";
import type { GridValue } from "../../viz/index.ts";
import type { VizSection } from "./common.ts";
import {
  numberParam,
  peekField,
  readInternal,
  renderSections,
  valueParam,
} from "./common.ts";

const MAX_KEY = 63;

/** Ten integer keys inside [0, 63]; min 3, max 63, duplicates none so the shape is clear. */
const SEED_KEYS: readonly number[] = [55, 11, 42, 3, 29, 63, 8, 17, 24, 50];

const KEY_EXTRACTORS = {
  identity: { label: "identity (key = value)", fn: (value: unknown) => Number(value) },
  mod16: { label: "value % 16 (keys 0…15)", fn: (value: unknown) => ((Number(value) % 16) + 16) % 16 },
  halved: { label: "value >> 1 (coarser keys)", fn: (value: unknown) => Math.floor(Number(value) / 2) },
} as const;

const keyParam: ParamDescriptor = {
  name: "key",
  type: "(value: T) => number",
  required: false,
  kind: "enum",
  default: "identity",
  choices: (Object.keys(KEY_EXTRACTORS) as Array<keyof typeof KEY_EXTRACTORS>).map((name) => ({
    label: KEY_EXTRACTORS[name].label,
    value: name,
  })),
  description:
    "Key extractor used when rebuilding from a payload. Functions cannot be sent through a form, so the demo offers a fixed set and builds the closure itself.",
};

interface RadixEntryLike {
  value: unknown;
  key: number;
  bucket: number;
  index: number;
}

function bucketArrays(heap: RadixHeap<unknown>): RadixEntryLike[][] | null {
  const buckets = readInternal<RadixEntryLike[][]>(heap, "_buckets");
  return Array.isArray(buckets) ? buckets : null;
}

function extractorName(heap: RadixHeap<unknown>): string {
  if (heap.key === KEY_EXTRACTORS.identity.fn) return "identity (key = value)";
  if (heap.key === KEY_EXTRACTORS.mod16.fn) return "value % 16";
  if (heap.key === KEY_EXTRACTORS.halved.fn) return "value >> 1";
  return "custom function";
}

function rangeLabel(bucket: number, base: number): string {
  if (bucket === 0) return `= ${base}`;
  const low = base + 2 ** (bucket - 1);
  const high = base + 2 ** bucket - 1;
  return `${low} … ${high}`;
}

export const radixHeap = defineStructure<RadixHeap<unknown>>({
  meta: {
    id: "radix-heap",
    name: "RadixHeap",
    module: "heaps",
    phase: 3,
    family: "Monotone radix heap",
    summary:
      "Radix heap for monotone integer keys: buckets keyed by the highest differing bit from the last popped key, giving O(1) push and decreaseKey and O(log C) amortized pop over a key range C.",
    useCases:
      "Reach for a radix heap when the keys are integers, the pops are monotone, and the key range is far too large for one bucket per key — the case Dijkstra hits with 64-bit distances or large weights. Buckets are indexed by the highest bit where a key differs from the last popped key, so bucket ranges double: a pop only redistributes the first non-empty bucket around its own minimum, and each element can move down only O(log C) times over its lifetime. That makes push O(1), decreaseKey O(1), and the amortized pop O(log C) while using O(log C) buckets instead of O(C) — the direct answer to BucketQueue's maxKey+1 space. It still requires the monotone invariant (never push a key below the last popped key) and integer keys, so it cannot replace a comparison heap in general. Against a binary heap it trades a strict log n pop for an amortized log C pop plus O(1) operations, which wins on large Dijkstra instances; against a Fibonacci heap it has smaller constants and simpler code while keeping O(1) decreaseKey.",
    complexity: [
      { operation: "push", bound: "O(1)", note: "bucket by bit length of key XOR base" },
      { operation: "pop", bound: "O(log C) amortized", note: "redistribute one bucket, then scan the bucket minima" },
      { operation: "peek", bound: "O(1)", note: "tracked minimum entry" },
      { operation: "decreaseKey(value, key)", bound: "O(1)", note: "swap-removal + re-insert at the smaller key" },
      { operation: "merge", bound: "not supported", note: "the bucket geometry is per instance" },
      { operation: "build(values)", bound: "O(n log C)", note: "n pushes" },
      { operation: "toArray / iterate", bound: "O(n + log C)", note: "bucket order, not sorted order" },
    ],
    caveats: [
      "The constructor takes a key FUNCTION. The live demo uses identity and only accepts integer payloads; the other extractors are exposed on deserialize().",
      "Keys must be integers in [0, maxKey] and must never go below the last popped key — that is the monotone invariant, and violating it throws RangeError.",
      "peek() is O(1) but pop() is only amortized O(log C): one pop can redistribute a whole bucket.",
      "Iteration is bucket order, which is not sorted order even though every key in a lower bucket is smaller than every key in a higher one.",
      "There is no merge on this class.",
      "C is maxKey: the number of buckets is bitLength(maxKey) + 1, so a huge maxKey is fine but a non-integer maxKey is not.",
    ],
    tags: ["heap", "priority queue", "radix", "monotone", "dijkstra", "integer keys"],
  },

  factory: {
    create: () => {
      const heap = new RadixHeap<unknown>(KEY_EXTRACTORS.identity.fn, MAX_KEY);
      for (const key of SEED_KEYS) heap.push(key);
      return heap;
    },
    initialState: `Ten integer keys pushed with maxKey ${MAX_KEY} (55, 11, 42, 3, 29, 63, 8, 17, 24, 50). base is 0, so bucket i holds keys whose highest set bit is i: ${Math.floor(Math.log2(MAX_KEY)) + 2} buckets cover all ${MAX_KEY + 1} possible keys.`,
  },

  methods: [
    {
      name: "push",
      signature: "push(value: T): void",
      doc: "Insert into the bucket selected by the highest bit where key(value) differs from base.",
      params: [valueParam],
      invoke: (heap, args) => heap.push(arg(args, 0, "value")),
      resultKind: "void",
      mutates: true,
      note: "With the identity extractor the value must be an integer in [0, maxKey] and not below the last popped key.",
    },
    {
      name: "pop",
      signature: "pop(): T | undefined",
      doc: "Remove the tracked minimum, redistributing its bucket around the new base first.",
      invoke: (heap) => heap.pop(),
      mutates: true,
      note: "Watch base move and the bucket ranges re-label: that redistribution is the amortized cost.",
    },
    {
      name: "peek",
      signature: "peek(): T | undefined",
      doc: "Read the tracked minimum in O(1) (maintained per bucket and globally).",
      invoke: (heap) => heap.peek(),
    },
    {
      name: "decreaseKey",
      signature: "decreaseKey(value: T, newKey: number): boolean",
      doc: "Remove the value's entry and re-insert it at a smaller key in O(1).",
      params: [
        valueParam,
        numberParam("newKey", "Smaller integer key in [0, maxKey], not below the last popped key."),
      ],
      invoke: (heap, args) => heap.decreaseKey(arg(args, 0, "value"), arg<number>(args, 1, "newKey")),
      resultKind: "boolean",
      mutates: true,
      note: "false when the value is absent or the key would increase. This is the Dijkstra relaxation step.",
    },
    {
      name: "build",
      signature: "build(values: Iterable<T>): void",
      doc: "Replace the contents by pushing every value (each value's key comes from key(value)).",
      params: [
        {
          name: "values",
          type: "T[]",
          required: true,
          kind: "json",
          placeholder: "[3, 8, 11]",
          description: "JSON array of integer values inside [0, maxKey].",
        },
      ],
      invoke: (heap, args) => heap.build(arg<unknown[]>(args, 0, "values")),
      resultKind: "void",
      mutates: true,
    },
    {
      name: "maxKey",
      signature: "get maxKey(): number",
      doc: "Return the largest key the heap can hold (fixed at construction).",
      invoke: (heap) => heap.maxKey,
      resultKind: "number",
    },
    {
      name: "clear",
      signature: "clear(): void",
      doc: "Drop every entry, reset base and the monotone counter.",
      invoke: (heap) => heap.clear(),
      resultKind: "void",
      mutates: true,
    },
    {
      name: "isEmpty",
      signature: "isEmpty(): boolean",
      doc: "Return true when no values are pending.",
      invoke: (heap) => heap.isEmpty(),
      resultKind: "boolean",
    },
    {
      name: "toArray",
      signature: "toArray(): T[]",
      doc: "Return the live values in bucket order (not sorted order).",
      invoke: (heap) => heap.toArray(),
      resultKind: "list",
    },
    {
      name: "serialize",
      signature: "serialize(): string",
      doc: "Return [key, value] pairs plus maxKey, base and lastPopped as a versioned JSON record.",
      invoke: (heap) => heap.serialize(),
      resultKind: "string",
    },
    {
      name: "validate",
      signature: "validate(): true | string",
      doc: "Check bucket indices, key ranges, counts, bucket minima, and the monotone bounds.",
      invoke: (heap) => heap.validate(),
    },
    {
      name: "[Symbol.iterator]()",
      signature: "[Symbol.iterator](): IterableIterator<T>",
      doc: "Return a snapshot iterator in bucket order.",
      invoke: (heap) => heap[Symbol.iterator](),
      resultKind: "iterator",
      note: "Snapshot iterator: mutating the heap mid-iteration throws ConcurrentModificationError.",
    },
  ],

  statics: [
    {
      name: "deserialize",
      signature: "static deserialize<T>(json, key: (v: T) => number): RadixHeap<T>",
      doc: "Rebuild a heap from a serialize() record, supplying the key extractor (functions are not serialized).",
      params: [
        {
          name: "json",
          type: "string | object",
          required: true,
          kind: "json",
          placeholder: '{"type":"RadixHeap","version":1,"entries":[[3,3]],"maxKey":63,"base":0,"lastPopped":-1}',
          description: "Serialized RadixHeap record (string or already-parsed object).",
        },
        keyParam,
      ],
      invoke: (args) => {
        const name = (args[1] as keyof typeof KEY_EXTRACTORS | undefined) ?? "identity";
        const extractor = KEY_EXTRACTORS[name] ?? KEY_EXTRACTORS.identity;
        return RadixHeap.deserialize(arg(args, 0, "json"), extractor.fn);
      },
      returnsInstance: true,
    },
  ],

  visualizer: {
    view: "Radix buckets + monotone base",
    note: "Bucket contents and the base are read from the heap's internals through a guarded read-only cast (the class exposes no bucket accessor), so the ranges and counts are real. If unavailable the page falls back to toArray() ordering.",
    render(host, heap) {
      const buckets = bucketArrays(heap);
      const base = readInternal<number>(heap, "_base") ?? 0;
      const lastPopped = readInternal<number>(heap, "_lastPopped");
      const values = heap.toArray();
      const sections: VizSection[] = [
        {
          title: `Buckets (bit length of key XOR base = ${base})`,
          hint: "bucket 0 holds keys equal to base; bucket i holds keys whose highest differing bit is i",
          draw: (into) => {
            if (!buckets) {
              renderSequence(into, cellsFromValues(values), { maxCells: 48, emptyLabel: "no bucket access; showing values" });
              return;
            }
            const rows: GridValue[][] = buckets.map((bucket, index) => [
              index,
              rangeLabel(index, base),
              bucket.length,
              bucket.length === 0
                ? "—"
                : bucket
                    .map((entry) => `${labelOf(entry.value)}@${entry.key}`)
                    .slice(0, 12)
                    .join(", ") + (bucket.length > 12 ? ", …" : ""),
            ]);
            renderGrid(into, rows, {
              headers: ["bucket", "key range", "entries", "values @ key"],
              maxRows: 32,
            });
          },
        },
        {
          title: "Monotone invariant",
          hint: "base only moves forward; every element moves down O(log C) buckets in its lifetime",
          draw: (into) => {
            renderText(
              into,
              [
                `maxKey        ${heap.maxKey}  (C)`,
                `buckets       ${buckets?.length ?? "unknown"} = bitLength(C) + 1`,
                `base          ${base}  (last popped key)`,
                `lastPopped    ${lastPopped === null ? "unknown" : lastPopped < 0 ? "—" : String(lastPopped)}`,
                `peek()        ${heap.peek() === undefined ? "— (empty)" : labelOf(heap.peek())}  (tracked minimum)`,
                `extractor     ${extractorName(heap)}`,
                "",
                "push(x) with key(x) < lastPopped throws RangeError.",
                "pop() redistributes only the first non-empty bucket around its minimum.",
                "",
                `pending: ${values.length === 0 ? "—" : values.map((value) => labelOf(value)).join(", ")}`,
              ].join("\n"),
              { caption: "radix heap state" },
            );
          },
        },
      ];
      renderSections(host, sections);
    },
    dispose(host) {
      host.replaceChildren();
    },
  },

  deriveState: (heap) => {
    const base = readInternal<number>(heap, "_base");
    const lastPopped = readInternal<number>(heap, "_lastPopped");
    const buckets = bucketArrays(heap);
    return [
      { label: "maxKey (C)", value: String(heap.maxKey) },
      { label: "key range", value: `0 … ${heap.maxKey}`, hint: "a key outside the range throws RangeError" },
      { label: "buckets", value: buckets ? String(buckets.length) : "unknown", hint: "bitLength(C) + 1" },
      { label: "base", value: base === null ? "unknown" : String(base), hint: "the last popped key; all keys are >= base" },
      { label: "lastPopped", value: lastPopped === null ? "unknown" : lastPopped < 0 ? "—" : String(lastPopped) },
      { label: "key extractor", value: extractorName(heap) },
      peekField("peek()", heap.peek()),
    ];
  },
});
