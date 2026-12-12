/**
 * CacheObliviousBTree — a packed-memory array of entries plus a van Emde Boas router index.
 *
 * What is drawn is the real packed array: the per-segment element counts (`_counts`) decide which
 * slots hold entries, and the block grid groups those slots into cache blocks of B. The last
 * lookup's transfers come from the structure's own `transfers` counter (the factory supplies the
 * `SimulatedBlockModel`), and the highlighted blocks are the positions that lookup actually
 * reported to it.
 */
import { CacheObliviousBTree, SimulatedBlockModel } from "@ds/cache-oblivious/index.ts";
import { defineStructure, arg, optArg } from "../../registry/types.ts";
import type { SnapshotField } from "../../registry/types.ts";
import { labelOf, renderGrid, renderSequence } from "../../viz/index.ts";
import { renderCells } from "../interval-trees/one-d.ts";
import type { CellRowSpec } from "../interval-trees/one-d.ts";
import type { SequenceCell } from "../../viz/index.ts";
import {
  blockLabel,
  blocksOf,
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

interface Entry {
  key: unknown;
  value: unknown;
}

interface ArrayInternals {
  _data: Array<Entry | undefined>;
  _counts: Int32Array;
  _segments: number;
  _segmentSize: number;
  _capacity: number;
  _size: number;
  _routers: Array<unknown>;
}

interface TreeInternals {
  _array: ArrayInternals;
  _blockModel?: SimulatedBlockModel;
}

interface Probe {
  label: string;
  transfers: number;
  events: AccessEvent[];
}

function internals(tree: CacheObliviousBTree<number, string>): TreeInternals | undefined {
  const view = tree as unknown as TreeInternals;
  return view && view._array ? view : undefined;
}

/** Run a read, then attach the blocks it touched to the instance for the next render. */
function read<T>(tree: CacheObliviousBTree<number, string>, label: string, run: () => T): T {
  const model = internals(tree)?._blockModel;
  const from = mark(model);
  const before = model?.transfers ?? 0;
  const value = run();
  setProbe<Probe>(tree, {
    label,
    transfers: (model?.transfers ?? 0) - before,
    events: since(model, from),
  });
  return value;
}

/** Mutations clear the highlight (the previous lookup no longer describes the state). */
function mutate<T>(tree: CacheObliviousBTree<number, string>, label: string, run: () => T): T {
  const model = internals(tree)?._blockModel;
  const from = mark(model);
  const before = model?.transfers ?? 0;
  const value = run();
  setProbe<Probe>(tree, {
    label,
    transfers: (model?.transfers ?? 0) - before,
    events: since(model, from),
  });
  void from;
  return value;
}

/** Packed-array slots as cells: entries per segment's count, gaps after it. */
function layout(arr: ArrayInternals): { cells: SequenceCell[]; occupied: number } {
  const cells: SequenceCell[] = [];
  let occupied = 0;
  for (let slot = 0; slot < arr._capacity; slot += 1) {
    const segment = Math.floor(slot / arr._segmentSize);
    const offset = slot - segment * arr._segmentSize;
    const count = arr._counts?.[segment] ?? 0;
    if (offset < count) {
      const entry = arr._data?.[slot];
      cells.push(slotCell(entry ? labelOf(entry.key) : "?", { sub: blockLabel(slot, B) }));
      occupied += 1;
    } else {
      cells.push(gapCell(blockLabel(slot, B)));
    }
  }
  return { cells, occupied };
}

export const cacheObliviousBTree = defineStructure<CacheObliviousBTree<number, string>>({
  meta: {
    id: "cache-oblivious-b-tree",
    name: "CacheObliviousBTree",
    module: "cache-oblivious",
    phase: 7,
    family: "Cache-oblivious ordered map",
    summary:
      "An ordered map stored as a packed-memory array of entries with a recursive van Emde Boas index over the segment routers, so a lookup costs O(log_B n) block transfers for every block size B without knowing B.",
    useCases:
      "This is the structure to reach for when an ordered index must run well on hardware whose cache size you cannot know at compile time — firmware, a library shipped across several CPUs, or a store whose page size is a runtime option. The packed array keeps entries in sorted order inside gapped segments, so range scans walk memory sequentially, and the vEB router index makes the binary search over segment heads block-aware; a B-tree with the same guarantees needs B at construction time and re-tunes (or is rebuilt) when the page size changes. The trade-off is constant factors and mutation cost: this array moves O(log² n) elements per insert while a B-tree splits one page, so for a fixed, known B a tuned B-tree is usually faster even though both are O(log_B n) I/O. It also keeps everything in one address space — no real device, no durability — so it is an in-memory index, not a replacement for a buffer pool. Use it when portability across the memory hierarchy matters more than the last 2× on a known machine.",
    complexity: [
      { operation: "get / has", bound: "O(log n) comparisons", note: "O(log_B n + log n / B) transfers via the vEB router index" },
      { operation: "set (insert)", bound: "O(log n) comparisons", note: "O(log² n) amortized element moves, contiguous ⇒ O(log² n / B) amortized transfers" },
      { operation: "delete", bound: "O(log n)", note: "same rebalance path; a segment that empties may shrink the array" },
      { operation: "predecessor / successor", bound: "O(log n)", note: "O(log_B n) transfers" },
      { operation: "at(index) / indexOf(key)", bound: "O(log n)", note: "Fenwick tree over segment counts for rank" },
      { operation: "range(lo, hi)", bound: "O(log n + k)", note: "O(log_B n + k/B) transfers — k entries leave in block-sized chunks" },
      { operation: "capacity", bound: "O(1)", note: "a power of two of at least four; the array doubles or halves as density leaves [1/4, 3/4]" },
      { operation: "space", bound: "O(n)", note: "density is kept between 1/4 and 3/4 of capacity" },
    ],
    caveats: [
      "Optimal I/O does not mean small constants: each lookup does a binary search inside the index and another inside a segment, so at tiny n a sorted array or a plain B-tree wins.",
      "The tree holds element slots in one JavaScript array; the transfer counter is simulated by the supplied SimulatedBlockModel, not real disk I/O.",
      "Insertions are amortized: one insert can rewrite a whole window, and the array doubles (copying everything) when the root density exceeds 3/4.",
      "The index is rebuilt in O(n / log n) when capacity doubles or halves, so a burst of inserts pays an occasional large transfer bill.",
      "Ordering uses the natural comparator unless one is passed; mixed key types are rejected at comparison time, not at insert time.",
    ],
    tags: ["cache-oblivious", "ordered map", "packed memory array", "van Emde Boas", "I/O", "block transfers"],
  },

  factory: {
    create: (ctx) => {
      const model = new SimulatedBlockModel({ blockSize: B, cacheSize: B * 4 });
      instrument(model);
      const tree = new CacheObliviousBTree<number, string>(undefined, {
        capacity: CAPACITY,
        blockModel: model,
      });
      for (const key of seededOrder(ctx.seed, SEED_POOL, 12)) tree.set(key, `v${key}`);
      return tree;
    },
    initialState:
      "Capacity 32 slots cut into four segments of eight, holding 12 keys inserted in a seeded (not sorted) order, so most gaps sit in the early segments. B=4 means eight cache blocks; the counter starts at the transfers the seeded inserts caused.",
  },

  methods: [
    { name: "size", signature: "get size(): number", doc: "Number of stored entries.", invoke: (tree) => tree.size, resultKind: "number" },
    { name: "isEmpty", signature: "get isEmpty(): boolean", doc: "True when no entry is stored.", invoke: (tree) => tree.isEmpty, resultKind: "boolean" },
    { name: "capacity", signature: "get capacity(): number", doc: "Total element slots; a power of two.", invoke: (tree) => tree.capacity, resultKind: "number" },
    {
      name: "transfers",
      signature: "get transfers(): number",
      doc: "Simulated block transfers since the tree was built (0 without a block model).",
      invoke: (tree) => tree.transfers,
      resultKind: "number",
    },
    {
      name: "set",
      signature: "set(key: K, value: V): this",
      doc: "Inserts or replaces the value under `key`.",
      mutates: true,
      params: [
        { name: "key", type: "number", required: true, kind: "number" },
        { name: "value", type: "V", required: true, kind: "value" },
      ],
      invoke: (tree, args) =>
        mutate(tree, `set(${String(args[0])})`, () =>
          tree.set(arg<number>(args, 0, "key"), arg<unknown>(args, 1, "value") as string),
        ),
      resultKind: "this",
      formatResult: (_value, tree) => `tree — size ${tree.size}, transfers ${tree.transfers}`,
    },
    {
      name: "get",
      signature: "get(key: K): V | undefined",
      doc: "The value stored under `key`, or undefined.",
      params: [{ name: "key", type: "number", required: true, kind: "number" }],
      invoke: (tree, args) => read(tree, `get(${String(args[0])})`, () => tree.get(arg<number>(args, 0, "key"))),
      resultKind: "auto",
    },
    {
      name: "has",
      signature: "has(key: K): boolean",
      doc: "Whether `key` is present.",
      params: [{ name: "key", type: "number", required: true, kind: "number" }],
      invoke: (tree, args) => read(tree, `has(${String(args[0])})`, () => tree.has(arg<number>(args, 0, "key"))),
      resultKind: "boolean",
    },
    {
      name: "delete",
      signature: "delete(key: K): boolean",
      doc: "Removes `key`; true when it was present.",
      mutates: true,
      params: [{ name: "key", type: "number", required: true, kind: "number" }],
      invoke: (tree, args) =>
        mutate(tree, `delete(${String(args[0])})`, () => tree.delete(arg<number>(args, 0, "key"))),
      resultKind: "boolean",
    },
    { name: "min", signature: "min(): [K, V] | undefined", doc: "Smallest entry.", invoke: (tree) => read(tree, "min()", () => tree.min()), resultKind: "json" },
    { name: "max", signature: "max(): [K, V] | undefined", doc: "Largest entry.", invoke: (tree) => read(tree, "max()", () => tree.max()), resultKind: "json" },
    {
      name: "predecessor",
      signature: "predecessor(key: K): [K, V] | undefined",
      doc: "Largest entry strictly below `key`.",
      params: [{ name: "key", type: "number", required: true, kind: "number" }],
      invoke: (tree, args) =>
        read(tree, `predecessor(${String(args[0])})`, () => tree.predecessor(arg<number>(args, 0, "key"))),
      resultKind: "json",
    },
    {
      name: "successor",
      signature: "successor(key: K): [K, V] | undefined",
      doc: "Smallest entry strictly above `key`.",
      params: [{ name: "key", type: "number", required: true, kind: "number" }],
      invoke: (tree, args) =>
        read(tree, `successor(${String(args[0])})`, () => tree.successor(arg<number>(args, 0, "key"))),
      resultKind: "json",
    },
    {
      name: "at",
      signature: "at(index: number): [K, V] | undefined",
      doc: "The entry at rank `index` (0-based).",
      params: [{ name: "index", type: "number", required: true, kind: "integer" }],
      invoke: (tree, args) => read(tree, `at(${String(args[0])})`, () => tree.at(arg<number>(args, 0, "index"))),
      resultKind: "json",
    },
    {
      name: "indexOf",
      signature: "indexOf(key: K): number",
      doc: "Rank of `key`, or -1.",
      params: [{ name: "key", type: "number", required: true, kind: "number" }],
      invoke: (tree, args) =>
        read(tree, `indexOf(${String(args[0])})`, () => tree.indexOf(arg<number>(args, 0, "key"))),
      resultKind: "number",
    },
    {
      name: "range",
      signature: "range(lo?: K, hi?: K): IterableIterator<[K, V]>",
      doc: "Entries with keys in the inclusive interval; either endpoint may be omitted.",
      params: [
        { name: "lo", type: "K | undefined", required: false, kind: "number" },
        { name: "hi", type: "K | undefined", required: false, kind: "number" },
      ],
      invoke: (tree, args) => {
        const lo = optArg<number>(args, 0);
        const hi = optArg<number>(args, 1);
        return read(tree, `range(${lo ?? "−∞"}, ${hi ?? "∞"})`, () => [...tree.range(lo, hi)]);
      },
      resultKind: "entries",
    },
    { name: "keys", signature: "keys(): IterableIterator<K>", doc: "Keys in ascending order.", invoke: (tree) => read(tree, "keys()", () => [...tree.keys()]), resultKind: "list" },
    { name: "values", signature: "values(): IterableIterator<V>", doc: "Values in ascending key order.", invoke: (tree) => read(tree, "values()", () => [...tree.values()]), resultKind: "list" },
    { name: "entries", signature: "entries(): IterableIterator<[K, V]>", doc: "Entries in ascending key order.", invoke: (tree) => read(tree, "entries()", () => [...tree.entries()]), resultKind: "entries" },
    { name: "toArray", signature: "toArray(): Array<[K, V]>", doc: "All entries in ascending key order.", invoke: (tree) => tree.toArray(), resultKind: "entries" },
    {
      name: "clear",
      signature: "clear(): void",
      doc: "Removes every entry (capacity is kept).",
      mutates: true,
      invoke: (tree) => mutate(tree, "clear()", () => tree.clear()),
      resultKind: "void",
    },
    { name: "validate", signature: "validate(): true | string", doc: "Checks ordering, segment packing and density bounds.", invoke: (tree) => tree.validate(), resultKind: "auto" },
    { name: "serialize", signature: "serialize(): string", doc: "Stable JSON payload of the entries.", invoke: (tree) => tree.serialize(), resultKind: "string" },
  ],

  statics: [
    {
      name: "fromEntries",
      signature: "fromEntries(entries, compare?, options?): CacheObliviousBTree",
      doc: "Builds a tree from [key, value] pairs with its own block model.",
      params: [{ name: "entries", type: "Array<[K, V]>", required: true, kind: "json", placeholder: '[[10, "a"], [20, "b"]]' }],
      returnsInstance: true,
      invoke: (args) => {
        const entries = arg<Array<[number, string]>>(args, 0, "entries");
        const model = new SimulatedBlockModel({ blockSize: B, cacheSize: B * 4 });
        instrument(model);
        return CacheObliviousBTree.fromEntries<number, string>(entries, undefined, {
          capacity: CAPACITY,
          blockModel: model,
        });
      },
      resultKind: "custom",
      formatResult: (value) => `CacheObliviousBTree — size ${(value as CacheObliviousBTree<number, string>).size}`,
    },
    {
      name: "deserialize",
      signature: "deserialize(json): CacheObliviousBTree",
      doc: "Rebuilds a tree from a serialized payload (no block model, so transfers read 0).",
      params: [{ name: "json", type: "string", required: true, kind: "string" }],
      returnsInstance: true,
      invoke: (args) => CacheObliviousBTree.deserialize<number, string>(arg<string>(args, 0, "json")),
      resultKind: "custom",
      formatResult: (value) => `CacheObliviousBTree — size ${(value as CacheObliviousBTree<number, string>).size}`,
    },
  ],

  visualizer: {
    view: "Packed array in cache blocks + vEB router index",
    note:
      "Real internals: the slots come from the live packed array's `_data`/`_counts` (a segment stores `count` entries at its left end, the rest are gaps) and the router strip from `_routers`. Each block row is B adjacent slots, so a node is exactly one cache block. Transfers and the highlighted rows are the structure's own SimulatedBlockModel via a pass-through recorder — no layout is reconstructed.",
    render(host, tree) {
      const view = internals(tree);
      const model = view?._blockModel;
      const probe = getProbe<Probe>(tree);
      if (!view) {
        renderSections(host, [
          {
            id: "fallback",
            title: "Packed array not readable — logical order only (NOT the real layout)",
            render: (body) =>
              renderSequence(body, tree.toArray().map(([key]) => ({ label: labelOf(key) })), {
                caption: "reconstructed from toArray()",
                maxCells: 48,
              }),
          },
        ]);
        return;
      }
      const arr = view._array;
      const { cells, occupied } = layout(arr);
      const touched = new Set(probe?.events.filter((event) => event.region === 0).map((event) => event.index));
      const touchedBlocks = blocksOf(probe?.events ?? [], 0);
      const blockRows: SequenceCell[][] = [];
      for (let block = 0; block < Math.ceil(arr._capacity / B); block += 1) {
        const row: SequenceCell[] = [];
        for (let offset = 0; offset < B; offset += 1) {
          const slot = block * B + offset;
          const cell = cells[slot];
          row.push(
            cell
              ? { ...cell, sub: undefined, tone: touched.has(slot) && cell.tone !== "dim" ? "hot" : cell.tone }
              : { label: "", tone: "dim" },
          );
        }
        blockRows.push(row);
      }
      const routers = (arr._routers ?? []).map((key, index) =>
        slotCell(key === undefined ? "∅" : labelOf(key), {
          sub: `seg ${index}`,
          tone: key === undefined ? "dim" : "normal",
        }),
      );
      const indexBlocks = blocksOf(probe?.events ?? [], 1);
      const cellRows: CellRowSpec[] = blockRows.map((row, block) => ({
        label: `block ${block}`,
        cells: row.map((cell) => ({
          text: cell.label === "" ? "·" : cell.label,
          tone: cell.tone === "hot" ? "hot" : cell.tone === "dim" ? "dim" : touchedBlocks.includes(block) ? "good" : "normal",
        })),
      }));
      renderSections(host, [
        {
          id: "blocks",
          title: `${tree.size} entries in ${arr._capacity} slots · ${arr._segments} segments × ${arr._segmentSize} · B=${model?.blockSize ?? B} · ${model?.transfers ?? 0} transfer(s)`,
          render: (body) =>
            renderCells(body, {
              rows: cellRows,
              colLabels: Array.from({ length: B }, (_, offset) => `+${offset}`),
              caption: touchedBlocks.length
                ? `green rows are the cache blocks the last operation touched (block ${touchedBlocks.join(", ")})`
                : "each row is one cache block of B adjacent slots",
            }),
        },
        {
          id: "array",
          title: `Physical slots — ${occupied}/${arr._capacity} filled (${((occupied / Math.max(1, arr._capacity)) * 100).toFixed(1)}%)`,
          render: (body) =>
            renderSequence(body, cells, {
              caption: probe
                ? `last op ${probe.label}: ${probe.transfers} transfer(s), ${touched.size} slot read(s)`
                : "run get / set / delete to light up the slots and blocks a lookup touches",
              maxCells: 64,
            }),
        },
        {
          id: "routers",
          title: `van Emde Boas router index — one key per segment, laid out alongside the array${indexBlocks.length ? ` (block ${indexBlocks.join(", ")} touched)` : ""}`,
          render: (body) =>
            renderSequence(body, routers, {
              caption: "a lookup binary-searches these routers (region 1), then searches the chosen segment (region 0)",
              maxCells: 32,
            }),
        },
        {
          id: "io",
          title: "I/O",
          render: (body) =>
            renderGrid(
              body,
              [
                ["block size B", String(model?.blockSize ?? B)],
                ["cache blocks M/B", String(model?.cacheBlocks ?? "—")],
                ["transfers (cumulative)", String(model?.transfers ?? 0)],
                ["transfers (last op)", probe ? String(probe.transfers) : "—"],
                ["blocks touched (last op)", String(touchedBlocks.length)],
                ["last op", probe?.label ?? "—"],
              ],
              { headers: ["metric", "value"], alignNumbers: false },
            ),
        },
      ]);
    },
  },

  deriveState: (tree): readonly SnapshotField[] => {
    const view = internals(tree);
    const arr = view?._array;
    const model = view?._blockModel;
    const fill = arr ? (arr._size / Math.max(1, arr._capacity)) * 100 : 0;
    const probe = getProbe<Probe>(tree);
    return [
      { label: "size", value: String(tree.size) },
      { label: "capacity", value: arr ? `${arr._capacity} slots` : String(tree.capacity) },
      { label: "segments", value: arr ? `${arr._segments} × ${arr._segmentSize}` : "—" },
      { label: "fill", value: `${fill.toFixed(1)}%`, hint: "kept between 25% and 75%" },
      { label: "block size B", value: String(model?.blockSize ?? B) },
      { label: "transfers", value: String(tree.transfers), hint: "cumulative; reset by Reset state" },
      { label: "last op", value: probe ? `${probe.label} · ${probe.transfers} transfer(s)` : "—" },
    ];
  },
});
