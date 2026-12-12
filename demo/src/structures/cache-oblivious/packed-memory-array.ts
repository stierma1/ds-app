/**
 * PackedMemoryArray — sorted elements in a gapped array of Θ(log n)-sized segments.
 *
 * The drawing is the real slot array: `_counts` says how many entries each segment holds (they are
 * packed to the segment's left end), so the gap cells and the per-segment density are the live
 * invariant, not a reconstruction. The last operation's changed slots are diffed from the real
 * `_data` before and after the call, which is how a rebalance's shifting becomes visible.
 */
import { PackedMemoryArray, SimulatedBlockModel } from "@ds/cache-oblivious/index.ts";
import { defineStructure, arg, optArg } from "../../registry/types.ts";
import type { SnapshotField } from "../../registry/types.ts";
import { labelOf, renderGrid, renderSequence } from "../../viz/index.ts";
import type { SequenceCell } from "../../viz/index.ts";
import {
  blockLabel,
  gapCell,
  getProbe,
  instrument,
  mark,
  renderSections,
  seededOrder,
  setProbe,
  since,
  slotCell,
} from "./kit.ts";
import type { AccessEvent } from "./kit.ts";

const B = 4;
const CAPACITY = 32;
const SEED_POOL = [42, 17, 88, 5, 63, 29, 71, 96, 11, 54, 36, 79];
const LEAF_LOWER = 0.125;
const LEAF_UPPER = 1;
const ROOT_LOWER = 0.25;
const ROOT_UPPER = 0.75;

interface PmaInternals {
  _data: Array<unknown> | Float64Array;
  _counts: Int32Array;
  _segments: number;
  _segmentSize: number;
  _capacity: number;
  _size: number;
  _blockModel?: SimulatedBlockModel;
}

interface Probe {
  label: string;
  changed: number[];
  events: AccessEvent[];
  transfers: number;
}

function internals(array: PackedMemoryArray<number>): PmaInternals | undefined {
  const view = array as unknown as PmaInternals;
  return view && view._data && view._counts ? view : undefined;
}

/** Occupied labels per slot; gaps are undefined. Used to diff layouts before/after an operation. */
function signature(view: PmaInternals): Array<string | undefined> {
  const out: Array<string | undefined> = new Array(view._capacity);
  for (let segment = 0; segment < view._segments; segment += 1) {
    const base = segment * view._segmentSize;
    const count = view._counts[segment] ?? 0;
    for (let offset = 0; offset < count; offset += 1) {
      out[base + offset] = labelOf(view._data[base + offset]);
    }
  }
  return out;
}

function changedSlots(before: readonly (string | undefined)[], after: readonly (string | undefined)[]): number[] {
  const changed: number[] = [];
  for (let index = 0; index < Math.max(before.length, after.length); index += 1) {
    if (before[index] !== after[index]) changed.push(index);
  }
  return changed;
}

function probeMutation(array: PackedMemoryArray<number>, label: string, run: () => void): void {
  const view = internals(array);
  const model = view?._blockModel;
  const from = mark(model);
  const before = model?.transfers ?? 0;
  const beforeLayout = view ? signature(view) : [];
  run();
  setProbe<Probe>(array, {
    label,
    changed: view ? changedSlots(beforeLayout, signature(view)) : [],
    events: since(model, from),
    transfers: (model?.transfers ?? 0) - before,
  });
}

function probeRead<T>(array: PackedMemoryArray<number>, label: string, run: () => T): T {
  const model = internals(array)?._blockModel;
  const from = mark(model);
  const before = model?.transfers ?? 0;
  const value = run();
  setProbe<Probe>(array, {
    label,
    changed: [],
    events: since(model, from),
    transfers: (model?.transfers ?? 0) - before,
  });
  return value;
}

function densityRow(label: string, used: number, slots: number, lower: number, upper: number): string[] {
  const density = slots > 0 ? used / slots : 0;
  const within = slots === 0 ? used === 0 : density >= lower && density <= upper;
  return [
    label,
    `${used}/${slots}`,
    `${(density * 100).toFixed(1)}%`,
    `${(lower * 100).toFixed(1)}–${(upper * 100).toFixed(0)}%`,
    within ? "ok" : used === 0 ? "empty" : "outside",
  ];
}

export const packedMemoryArray = defineStructure<PackedMemoryArray<number>>({
  meta: {
    id: "packed-memory-array",
    name: "PackedMemoryArray",
    module: "cache-oblivious",
    phase: 7,
    family: "Cache-oblivious ordered array",
    summary:
      "A sorted array with gaps: elements stay in order while a binary hierarchy of windows enforces density thresholds, so an insert pays O(log² n) element moves that are contiguous and therefore O(log² n / B) block transfers.",
    useCases:
      "Packed memory arrays are the storage layer behind cache-oblivious search trees, and they are also used directly as a sorted list that must support fast rank and range scans without per-element nodes. A search engine's posting list, an analytics engine's sorted column, or a firmware table that must stay ordered under inserts all fit: elements live contiguously, so a scan reads whole cache lines, and the density windows stop the array from becoming either a sparse hole field or a fully packed block that splits on every insert. Compared with a balanced BST or a B-tree, it trades pointer-chasing for occasional bulk shifts: an insert may move a window of elements, but the moves are a contiguous memmove, which hardware does far faster than the same number of node updates. Compared with a plain sorted array it avoids O(n) shifts per insert. The trade-off is that the amortization hides occasional large moves and that all data must fit in one address space — there is no paging, so it is not a disk index on its own.",
    complexity: [
      { operation: "insert(value)", bound: "O(log n) comparisons", note: "O(log² n) amortized element moves ⇒ O(log² n / B) amortized transfers" },
      { operation: "delete(value) / deleteAt(index)", bound: "O(log n)", note: "same rebalance path; may shrink the array" },
      { operation: "at(index) / indexOf(value)", bound: "O(log n)", note: "Fenwick tree over segment counts gives rank" },
      { operation: "lowerBound(value)", bound: "O(log n)", note: "O(log_B n) transfers — binary search over segment heads" },
      { operation: "scan(lo, hi)", bound: "O(log n + k)", note: "O(log_B n + k/B) transfers; k elements leave in blocks" },
      { operation: "build(values)", bound: "O(n log n) comparisons (O(n) when sorted)", note: "O(n/B) layout transfers" },
      { operation: "space", bound: "O(n)", note: "capacity is a power of two, density kept near [1/4, 3/4] at the root" },
    ],
    caveats: [
      "Inserts are amortized, not worst case: one insert can shift a whole window, and when the root density crosses 3/4 the whole array doubles and is rewritten.",
      "Density bounds are on windows, not per segment: an individual segment may be empty or completely full as long as its enclosing window is in range, so a snapshot can look unbalanced.",
      "The capacity is always a power of two of at least four, so small instances waste slots and the first insert re-sizes the array to the thresholds.",
      "Elements must be mutually comparable and `undefined` is rejected; numeric content is stored in a Float64Array, and the first non-number silently switches to object storage.",
      "The transfer counter exists only when a SimulatedBlockModel is supplied; it counts element slots touched, not real memory traffic.",
    ],
    tags: ["packed memory array", "cache-oblivious", "gapped array", "density", "rebalance", "I/O"],
  },

  factory: {
    create: (ctx) => {
      const model = new SimulatedBlockModel({ blockSize: B, cacheSize: B * 4 });
      instrument(model);
      const array = new PackedMemoryArray<number>(undefined, { capacity: CAPACITY, blockModel: model });
      for (const value of seededOrder(ctx.seed, SEED_POOL, 12)) array.insert(value);
      setProbe<Probe>(array, { label: "seeded", changed: [], events: [], transfers: 0 });
      return array;
    },
    initialState:
      "32 slots in four segments of eight, holding 12 seeded values. Segments pack to their left end, so the gaps cluster after each segment's entries; the density table shows which windows are inside their thresholds. Insert near a full segment to watch a whole window spread out.",
  },

  methods: [
    { name: "size", signature: "get size(): number", doc: "Number of stored elements.", invoke: (array) => array.size, resultKind: "number" },
    { name: "isEmpty", signature: "get isEmpty(): boolean", doc: "True when no element is stored.", invoke: (array) => array.isEmpty, resultKind: "boolean" },
    { name: "capacity", signature: "get capacity(): number", doc: "Slot count, a power of two.", invoke: (array) => array.capacity, resultKind: "number" },
    {
      name: "transfers",
      signature: "get transfers(): number",
      doc: "Simulated transfers (0 without a block model).",
      invoke: (array) => array.transfers,
      resultKind: "number",
    },
    {
      name: "insert",
      signature: "insert(value: T): void",
      doc: "Inserts in sorted position, after equal elements.",
      mutates: true,
      params: [{ name: "value", type: "T", required: true, kind: "value" }],
      invoke: (array, args) =>
        probeMutation(array, `insert(${String(args[0])})`, () => array.insert(arg<number>(args, 0, "value"))),
      resultKind: "void",
      formatResult: (_value, array) => `inserted — size ${array.size}/${array.capacity}`,
    },
    {
      name: "delete",
      signature: "delete(value: T): boolean",
      doc: "Removes the first element equal to `value`.",
      mutates: true,
      params: [{ name: "value", type: "T", required: true, kind: "value" }],
      invoke: (array, args) =>
        probeMutation(array, `delete(${String(args[0])})`, () => {
          void array.delete(arg<number>(args, 0, "value"));
        }),
      resultKind: "void",
      formatResult: (_value, array) => `deleted — size ${array.size}/${array.capacity}`,
    },
    {
      name: "deleteAt",
      signature: "deleteAt(index: number): boolean",
      doc: "Removes the element at logical rank `index`.",
      mutates: true,
      params: [{ name: "index", type: "number", required: true, kind: "integer" }],
      invoke: (array, args) => {
        let removed = false;
        probeMutation(array, `deleteAt(${String(args[0])})`, () => {
          removed = array.deleteAt(arg<number>(args, 0, "index"));
        });
        return removed;
      },
      resultKind: "boolean",
    },
    {
      name: "at",
      signature: "at(index: number): T | undefined",
      doc: "The element at rank `index`.",
      params: [{ name: "index", type: "number", required: true, kind: "integer" }],
      invoke: (array, args) =>
        probeRead(array, `at(${String(args[0])})`, () => array.at(arg<number>(args, 0, "index"))),
      resultKind: "auto",
    },
    {
      name: "setAt",
      signature: "setAt(index: number, value: T): boolean",
      doc: "Replaces rank `index`; the caller must keep the surrounding order.",
      mutates: true,
      params: [
        { name: "index", type: "number", required: true, kind: "integer" },
        { name: "value", type: "T", required: true, kind: "value" },
      ],
      invoke: (array, args) =>
        probeMutation(array, `setAt(${String(args[0])})`, () => {
          void array.setAt(arg<number>(args, 0, "index"), arg<number>(args, 1, "value"));
        }),
      resultKind: "void",
      formatResult: (_value, array) => `written — validate() says ${String(array.validate())}`,
    },
    {
      name: "lowerBound",
      signature: "lowerBound(value: T): number",
      doc: "Rank of the first element >= value.",
      params: [{ name: "value", type: "T", required: true, kind: "value" }],
      invoke: (array, args) =>
        probeRead(array, `lowerBound(${String(args[0])})`, () => array.lowerBound(arg<number>(args, 0, "value"))),
      resultKind: "number",
    },
    {
      name: "indexOf",
      signature: "indexOf(value: T): number",
      doc: "Rank of `value`, or -1.",
      params: [{ name: "value", type: "T", required: true, kind: "value" }],
      invoke: (array, args) =>
        probeRead(array, `indexOf(${String(args[0])})`, () => array.indexOf(arg<number>(args, 0, "value"))),
      resultKind: "number",
    },
    {
      name: "scan",
      signature: "scan(lo?: T, hi?: T): IterableIterator<T>",
      doc: "Elements in the inclusive interval [lo, hi]; either endpoint may be omitted.",
      params: [
        { name: "lo", type: "T | undefined", required: false, kind: "number" },
        { name: "hi", type: "T | undefined", required: false, kind: "number" },
      ],
      invoke: (array, args) => {
        const lo = optArg<number>(args, 0);
        const hi = optArg<number>(args, 1);
        return probeRead(array, `scan(${lo ?? "−∞"}, ${hi ?? "∞"})`, () => [...array.scan(lo, hi)]);
      },
      resultKind: "list",
    },
    {
      name: "build",
      signature: "build(values: Iterable<T>): void",
      doc: "Replaces the contents with a sorted copy of `values`.",
      mutates: true,
      params: [{ name: "values", type: "Iterable<T>", required: true, kind: "json", placeholder: "[9, 4, 7, 1]" }],
      invoke: (array, args) =>
        probeMutation(array, "build()", () => array.build(arg<number[]>(args, 0, "values"))),
      resultKind: "void",
      formatResult: (_value, array) => `built — size ${array.size}/${array.capacity}`,
    },
    { name: "toArray", signature: "toArray(): T[]", doc: "Elements in ascending order (gaps skipped).", invoke: (array) => array.toArray(), resultKind: "list" },
    {
      name: "clear",
      signature: "clear(): void",
      doc: "Removes every element, keeping the capacity.",
      mutates: true,
      invoke: (array) => {
        probeMutation(array, "clear()", () => array.clear());
      },
      resultKind: "void",
    },
    { name: "validate", signature: "validate(): true | string", doc: "Checks ordering, segment packing and window density.", invoke: (array) => array.validate(), resultKind: "auto" },
    { name: "serialize", signature: "serialize(): string", doc: "Stable JSON payload of the element sequence.", invoke: (array) => array.serialize(), resultKind: "string" },
  ],

  statics: [
    {
      name: "from",
      signature: "from(values, compare?, options?): PackedMemoryArray",
      doc: "Builds a packed array from values, with its own block model.",
      params: [{ name: "values", type: "Iterable<T>", required: true, kind: "json", placeholder: "[9, 4, 7, 1]" }],
      returnsInstance: true,
      invoke: (args) => {
        const model = new SimulatedBlockModel({ blockSize: B, cacheSize: B * 4 });
        instrument(model);
        return PackedMemoryArray.from<number>(arg<number[]>(args, 0, "values"), undefined, {
          capacity: CAPACITY,
          blockModel: model,
        });
      },
      resultKind: "custom",
      formatResult: (value) => `PackedMemoryArray — size ${(value as PackedMemoryArray<number>).size}`,
    },
    {
      name: "deserialize",
      signature: "deserialize(json): PackedMemoryArray",
      doc: "Rebuilds a packed array from a payload (no block model).",
      params: [{ name: "json", type: "string", required: true, kind: "string" }],
      returnsInstance: true,
      invoke: (args) => PackedMemoryArray.deserialize<number>(arg<string>(args, 0, "json")),
      resultKind: "custom",
      formatResult: (value) => `PackedMemoryArray — size ${(value as PackedMemoryArray<number>).size}`,
    },
  ],

  visualizer: {
    view: "Physical slots with gaps + density windows",
    note:
      "Real internals: each segment's live count (`_counts`) says where its entries end, and the slots come from `_data`; the highlighted cells are a diff of that real layout before and after the last call, so a rebalance's shifts are shown, not simulated. Density rows compare the live counts against the library's own thresholds (leaf 12.5–100%, root 25–75%).",
    render(host, array) {
      const view = internals(array);
      const probe = getProbe<Probe>(array);
      if (!view) {
        renderSections(host, [
          {
            id: "fallback",
            title: "Layout not readable — sorted order only (NOT the real slots)",
            render: (body) =>
              renderSequence(body, array.toArray().map((value) => ({ label: labelOf(value) })), {
                caption: "reconstructed from toArray()",
                maxCells: 48,
              }),
          },
        ]);
        return;
      }
      const changed = new Set(probe?.changed ?? []);
      const touched = new Set(probe?.events.map((event) => event.index));
      const labels = signature(view);
      const cells: SequenceCell[] = [];
      let used = 0;
      for (let segment = 0; segment < view._segments; segment += 1) {
        const base = segment * view._segmentSize;
        const count = view._counts[segment] ?? 0;
        for (let offset = 0; offset < view._segmentSize; offset += 1) {
          const slot = base + offset;
          if (slot >= view._capacity) break;
          if (offset < count) {
            const isChanged = changed.has(slot);
            cells.push(
              slotCell(labels[slot] ?? "?", {
                sub: isChanged ? "moved" : blockLabel(slot, B),
                tone: isChanged ? "hot" : touched.has(slot) ? "hot" : "normal",
                title: `segment ${segment}, slot ${offset}`,
              }),
            );
            used += 1;
          } else {
            cells.push(gapCell(blockLabel(slot, B)));
          }
        }
      }
      const densityRows = [densityRow("root", view._size, view._capacity, ROOT_LOWER, ROOT_UPPER)];
      for (let segment = 0; segment < view._segments; segment += 1) {
        densityRows.push(
          densityRow(
            `segment ${segment}`,
            view._counts[segment] ?? 0,
            view._segmentSize,
            LEAF_LOWER,
            LEAF_UPPER,
          ),
        );
      }
      const rootOk =
        view._size / Math.max(1, view._capacity) >= ROOT_LOWER &&
        view._size / Math.max(1, view._capacity) <= ROOT_UPPER;
      renderSections(host, [
        {
          id: "slots",
          title: `Physical slots — ${used}/${view._capacity} filled · ${view._segments} segments × ${view._segmentSize} · B=${view._blockModel?.blockSize ?? B}`,
          render: (body) =>
            renderSequence(body, cells, {
              caption: probe
                ? `${probe.label}: ${probe.changed.length} slot(s) moved, ${probe.transfers} transfer(s)`
                : "gaps (·) are empty slots; each segment packs its entries to the left",
              maxCells: 64,
              indices: true,
            }),
        },
        {
          id: "density",
          title: `Density windows — root ${rootOk ? "inside" : "OUTSIDE"} [25%, 75%]`,
          render: (body) =>
            renderGrid(body, densityRows, {
              headers: ["window", "used", "density", "threshold", "status"],
              alignNumbers: false,
            }),
        },
        {
          id: "io",
          title: "I/O",
          render: (body) =>
            renderGrid(
              body,
              [
                ["block size B", String(view._blockModel?.blockSize ?? B)],
                ["transfers (cumulative)", String(array.transfers)],
                ["transfers (last op)", probe ? String(probe.transfers) : "—"],
                ["slots touched (last op)", String(touched.size)],
                ["slots moved (last op)", String((probe?.changed ?? []).length)],
                ["last op", probe?.label ?? "—"],
              ],
              { headers: ["metric", "value"], alignNumbers: false },
            ),
        },
      ]);
    },
  },

  deriveState: (array): readonly SnapshotField[] => {
    const view = internals(array);
    const probe = getProbe<Probe>(array);
    const fill = view ? (view._size / Math.max(1, view._capacity)) * 100 : 0;
    const within = fill >= ROOT_LOWER * 100 && fill <= ROOT_UPPER * 100;
    return [
      { label: "size", value: String(array.size) },
      { label: "capacity", value: String(array.capacity) },
      { label: "segments", value: view ? `${view._segments} × ${view._segmentSize}` : "—" },
      { label: "fill", value: `${fill.toFixed(1)}%`, hint: "root thresholds 25–75%" },
      { label: "root density", value: within ? "within bounds" : "outside bounds" },
      { label: "transfers", value: String(array.transfers) },
      { label: "last op", value: probe ? `${probe.label} · ${probe.changed.length} moved` : "—" },
    ];
  },
});
