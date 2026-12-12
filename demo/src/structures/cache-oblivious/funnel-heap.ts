/**
 * FunnelHeap — the library's portable funnel heap.
 *
 * The reference implementation keeps a binary heap in `_funnel` (the funnel is not materialised in
 * memory), so this page draws that REAL array in two shapes: level by level, where each parent is
 * the merger of its two children and a level is the buffer it owns, and as the flat physical array
 * grouped into cache blocks of B. The `funnelSort` static runs the real funnel sort and reports the
 * transfers its own block model counted.
 */
import { FunnelHeap, SimulatedBlockModel, funnelSort } from "@ds/cache-oblivious/index.ts";
import { defineStructure, arg, optArg } from "../../registry/types.ts";
import type { SnapshotField } from "../../registry/types.ts";
import { labelOf, renderGrid, renderSequence } from "../../viz/index.ts";
import type { SequenceCell } from "../../viz/index.ts";
import { blockLabel, renderSections, seededOrder, setProbe, getProbe, slotCell } from "./kit.ts";

const B = 4;
const CACHE = B * 4;
const SEED_POOL = [42, 17, 88, 5, 63, 29, 71, 96, 11, 54, 36, 79];

interface Probe {
  op: string;
  changed: number[];
}

function valuesOf(heap: FunnelHeap<number>): number[] {
  return heap.toArray();
}

/** Indices whose slot changed between two heap arrays — the real sift path of the last op. */
function diff(before: readonly number[], after: readonly number[]): number[] {
  const changed: number[] = [];
  const length = Math.max(before.length, after.length);
  for (let index = 0; index < length; index += 1) {
    if (before[index] !== after[index]) changed.push(index);
  }
  return changed;
}

/**
 * Model the block loads of one sift: replay the changed positions through a fresh B=4/M=16 model.
 * The heap owns no counter, so this number is explicitly modelled rather than measured.
 */
function modelledTransfers(changed: readonly number[]): number {
  if (changed.length === 0) return 0;
  const model = new SimulatedBlockModel({ blockSize: B, cacheSize: CACHE });
  for (const index of [...changed].sort((a, b) => a - b)) model.access(index);
  return model.transfers;
}

/** One row per heap level, i.e. one row per buffer of the equivalent funnel. */
function levels(values: readonly number[]): number[][] {
  const rows: number[][] = [];
  let start = 0;
  let width = 1;
  while (start < values.length) {
    rows.push(values.slice(start, start + width));
    start += width;
    width *= 2;
  }
  return rows;
}

function buildHeap(seed: number): { heap: FunnelHeap<number>; keys: number[] } {
  const heap = new FunnelHeap<number>();
  const keys = seededOrder(seed, SEED_POOL, 12);
  for (const key of keys) heap.push(key);
  return { heap, keys };
}

function staticSort(values: unknown, blockSize: number): { sorted: number[]; transfers: number; blockSize: number } {
  if (!Array.isArray(values) || values.some((value) => typeof value !== "number")) {
    throw new TypeError("values must be a JSON array of numbers");
  }
  const model = new SimulatedBlockModel({ blockSize, cacheSize: blockSize * 4 });
  const sorted = funnelSort(values as number[], (a, b) => a - b, { blockModel: model });
  return { sorted, transfers: model.transfers, blockSize };
}

export const funnelHeap = defineStructure<FunnelHeap<number>>({
  meta: {
    id: "funnel-heap",
    name: "FunnelHeap",
    module: "cache-oblivious",
    phase: 7,
    family: "Cache-oblivious priority queue",
    summary:
      "A meldable priority queue whose ideal form is a sequence of k-way funnels with block-sized merge buffers, giving O((1/B) log_{M/B} n) amortized transfers per operation without knowing B or M.",
    useCases:
      "Funnel heaps are the priority queue of choice when the queue is a merge frontier — external sorting, multiway merge joins, event simulation and best-first search over graphs too large for memory. Each level is a k-way merger whose edges carry buffers, and the classic analysis shows an extract-min costs O((1/B) log_{M/B} n) transfers for any B and M, which is why the structure appears as the heap inside cache-oblivious sorting and in I/O-efficient graph algorithms such as breadth-first search and minimum spanning tree. Against a binary heap it trades a much larger constant and a complicated layout for I/O optimality; against a B-ary heap it wins by not needing B at construction, which matters when the same code must run on machines with different page sizes. In memory the simpler heap usually wins outright — this reference implementation is exactly that binary heap, so its value here is the API and the transfer accounting of `funnelSort`, not its constant factors.",
    complexity: [
      { operation: "push", bound: "O(log n) comparisons", note: "O((1/B) log_{M/B} n) amortized transfers in the ideal funnel layout" },
      { operation: "pop (extract-min)", bound: "O(log n) comparisons", note: "same amortized I/O bound; k-way mergers refill a buffer at a time" },
      { operation: "peek", bound: "O(1)" },
      { operation: "build(values)", bound: "O(n)", note: "bottom-up heapify; O(n/B) transfers to lay the buffers out" },
      { operation: "space", bound: "O(n)", note: "one element plus per-funnel buffers" },
      { operation: "funnelSort(values)", bound: "O(n log n) comparisons", note: "O((n/B) log_{M/B}(n/B)) transfers — sort with no B in the code" },
    ],
    caveats: [
      "This reference keeps a plain binary heap in `_funnel`; the funnel buffers are not materialised, so the drawn levels are the real heap levels, not real funnel buffers (the page says so).",
      "The heap itself exposes no transfer counter, so per-operation I/O on this page is modelled with a fresh SimulatedBlockModel, not measured from the structure.",
      "A real funnel heap has larger constants than a binary heap: optimal I/O does not mean fast at small n.",
      "Iteration is heap order, not sorted order; `toArray()` is not a sorted result.",
      "Duplicate values are allowed and popped in non-decreasing order — there is no stable tie-break.",
    ],
    tags: ["funnel heap", "cache-oblivious", "priority queue", "merge", "I/O", "funnel sort"],
  },

  factory: {
    create: (ctx) => {
      const { heap } = buildHeap(ctx.seed);
      setProbe<Probe>(heap, { op: "build", changed: [] });
      return heap;
    },
    initialState:
      "Twelve values pushed in seeded order into a binary-heap-backed funnel: the array is in heap order (root is the minimum), and the level rows show the merge tree the funnel would use. The transfer figures are modelled at B=4, M=16.",
  },

  methods: [
    { name: "size", signature: "get size(): number", doc: "Number of queued values.", invoke: (heap) => heap.size, resultKind: "number" },
    { name: "isEmpty", signature: "get isEmpty(): boolean", doc: "True when the queue is empty.", invoke: (heap) => heap.isEmpty, resultKind: "boolean" },
    {
      name: "push",
      signature: "push(value: T): void",
      doc: "Inserts a value (sift-up).",
      mutates: true,
      params: [{ name: "value", type: "T", required: true, kind: "value" }],
      invoke: (heap, args) => {
        const before = valuesOf(heap);
        heap.push(arg<number>(args, 0, "value"));
        const changed = diff(before, valuesOf(heap));
        setProbe<Probe>(heap, { op: `push(${String(args[0])})`, changed });
      },
      resultKind: "void",
      formatResult: (_value, heap) => `pushed — size ${heap.size}, root ${labelOf(heap.peek())}`,
    },
    {
      name: "pop",
      signature: "pop(): T | undefined",
      doc: "Removes and returns the minimum, or undefined.",
      mutates: true,
      invoke: (heap) => {
        const before = valuesOf(heap);
        const value = heap.pop();
        const changed = diff(before, valuesOf(heap));
        setProbe<Probe>(heap, { op: `pop() → ${labelOf(value)}`, changed });
        return value;
      },
      resultKind: "auto",
    },
    {
      name: "peek",
      signature: "peek(): T | undefined",
      doc: "The minimum without removing it.",
      invoke: (heap) => {
        const value = heap.peek();
        setProbe<Probe>(heap, { op: "peek()", changed: [] });
        return value;
      },
      resultKind: "auto",
    },
    {
      name: "build",
      signature: "build(values: Iterable<T>): void",
      doc: "Replaces the contents, heapifying bottom-up.",
      mutates: true,
      params: [{ name: "values", type: "Iterable<T>", required: true, kind: "json", placeholder: "[9, 4, 7, 1]" }],
      invoke: (heap, args) => {
        heap.build(arg<number[]>(args, 0, "values"));
        setProbe<Probe>(heap, { op: "build()", changed: [] });
      },
      resultKind: "void",
      formatResult: (_value, heap) => `rebuilt — size ${heap.size}, root ${labelOf(heap.peek())}`,
    },
    { name: "toArray", signature: "toArray(): T[]", doc: "Values in heap order (not sorted).", invoke: (heap) => heap.toArray(), resultKind: "list" },
    {
      name: "clear",
      signature: "clear(): void",
      doc: "Drops every value.",
      mutates: true,
      invoke: (heap) => {
        heap.clear();
        setProbe<Probe>(heap, { op: "clear()", changed: [] });
      },
      resultKind: "void",
    },
    { name: "validate", signature: "validate(): true | string", doc: "Checks size and parent-before-child order.", invoke: (heap) => heap.validate(), resultKind: "auto" },
    { name: "serialize", signature: "serialize(): string", doc: "Stable JSON payload in heap order.", invoke: (heap) => heap.serialize(), resultKind: "string" },
  ],

  statics: [
    {
      name: "funnelSort",
      signature: "funnelSort(values, compare?, options?): T[]",
      doc: "Sorts an array with the real funnel sort and reports the block transfers its model counted.",
      params: [
        {
          name: "values",
          type: "Array<T>",
          required: true,
          kind: "json",
          placeholder: '[42, 7, 19, 3, 88, 21, 5, 60, 12, 33, 78, 1, 90, 44, 27, 8]',
        },
        { name: "blockSize", type: "number", required: false, kind: "integer", default: "4", description: "B in elements; the model uses M = 4B." },
      ],
      invoke: (args) =>
        staticSort(arg<unknown>(args, 0, "values"), optArg<number>(args, 1) ?? B),
      resultKind: "custom",
      formatResult: (value) => {
        const result = value as { sorted: number[]; transfers: number; blockSize: number };
        return `[${result.sorted.join(", ")}] — ${result.transfers} block transfer(s) (real funnel sort, B=${result.blockSize})`;
      },
    },
    {
      name: "deserialize",
      signature: "deserialize(json, compare?): FunnelHeap",
      doc: "Rebuilds a funnel heap from a serialized payload.",
      params: [{ name: "json", type: "string", required: true, kind: "string" }],
      returnsInstance: true,
      invoke: (args) => FunnelHeap.deserialize<number>(arg<string>(args, 0, "json"), (a, b) => a - b),
      resultKind: "custom",
      formatResult: (value) => `FunnelHeap — size ${(value as FunnelHeap<number>).size}`,
    },
  ],

  visualizer: {
    view: "Funnel levels (real heap array) + I/O",
    note:
      "The values and every row come from the live `_funnel` array, which is a binary heap — the reference implements the funnel's semantics with a heap and does not materialise the k-way buffers. Per-operation transfers are therefore MODELLED by replaying the real sift positions through a SimulatedBlockModel (B=4, M=16); only `funnelSort` reports transfers measured from its own funnel model.",
    render(host, heap) {
      const values = valuesOf(heap);
      const probe = getProbe<Probe>(heap);
      const changed = new Set(probe?.changed ?? []);
      const rows = levels(values);
      const cells: SequenceCell[] = values.map((value, index) =>
        slotCell(labelOf(value), {
          sub: index === 0 ? "root" : blockLabel(index, B),
          tone: changed.has(index) ? "hot" : index === 0 ? "good" : "normal",
        }),
      );
      const highlight: Array<[number, number]> = [];
      let slot = 0;
      for (let level = 0; level < rows.length; level += 1) {
        for (let offset = 0; offset < rows[level].length; offset += 1) {
          if (changed.has(slot + offset)) highlight.push([level, offset]);
        }
        slot += rows[level].length;
      }
      const levelRows = rows.map((row) => row.map((value) => String(value)));
      const transfers = modelledTransfers([...changed]);
      const height = rows.length;
      renderSections(host, [
        {
          id: "levels",
          title: `Merge levels — ${height} level(s), each parent merges its two children · last op ${probe?.op ?? "—"}`,
          render: (body) =>
            renderGrid(body, levelRows, {
              headers: Array.from({ length: Math.max(...rows.map((row) => row.length)) }, (_, index) => `slot ${index}`),
              rowHeaders: rows.map((row, level) => `L${level} (${row.length})`),
              highlightCells: highlight,
              alignNumbers: false,
            }),
        },
        {
          id: "heap",
          title: `Heap array — ${heap.size} value(s) · root ${labelOf(heap.peek())} · modelled B=${B}`,
          render: (body) =>
            renderSequence(body, cells, {
              caption: probe
                ? `${probe.op}: ${changed.size} slot(s) moved, ${transfers} modelled block transfer(s)`
                : "run push / pop to highlight the sift path",
              maxCells: 48,
              indices: true,
            }),
        },
        {
          id: "io",
          title: "I/O (modelled for the heap; measured for funnelSort)",
          render: (body) =>
            renderGrid(
              body,
              [
                ["block size B", String(B)],
                ["cache size M", String(CACHE)],
                ["levels touched by a sift", String(height)],
                ["modelled transfers (last op)", String(transfers)],
                ["heap array length", String(values.length)],
                ["sift path", probe?.changed.length ? `${probe.changed.length} slot(s): ${probe.changed.join(", ")}` : "—"],
              ],
              { headers: ["metric", "value"], alignNumbers: false },
            ),
        },
      ]);
    },
  },

  deriveState: (heap): readonly SnapshotField[] => {
    const probe = getProbe<Probe>(heap);
    const values = valuesOf(heap);
    return [
      { label: "size", value: String(heap.size) },
      { label: "levels", value: String(levels(values).length), hint: "log2(n + 1)" },
      { label: "root (peek)", value: labelOf(heap.peek()) },
      { label: "heap order", value: heap.validate() === true ? "valid" : String(heap.validate()) },
      { label: "last op", value: probe?.op ?? "—" },
      { label: "modelled transfers", value: String(modelledTransfers(probe?.changed ?? [])), hint: "replayed at B=4, M=16" },
    ];
  },
});
