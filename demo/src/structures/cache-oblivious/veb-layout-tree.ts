/**
 * VebLayoutTree — a static search tree stored in van Emde Boas layout.
 *
 * The point of the page is the comparison: the same nodes, once in the recursive vEB order and once
 * in plain heap order, with the LAST query's root-to-leaf path highlighted. The vEB path occupies
 * few blocks for every B; the heap-order path scatters across many. Both strips are built from the
 * tree's real layout-position arrays (`_keys`, `_present`, `_left`, `_right`) and the library's own
 * `vebPositions()` mapping between layout slots and heap indices.
 */
import { SimulatedBlockModel, VebLayoutTree } from "@ds/cache-oblivious/index.ts";
import { vebPositions } from "@ds/cache-oblivious/veb-layout.ts";
import { defineStructure, arg } from "../../registry/types.ts";
import type { SnapshotField } from "../../registry/types.ts";
import { labelOf, renderGrid, renderSequence } from "../../viz/index.ts";
import type { SequenceCell } from "../../viz/index.ts";
import {
  blockLabel,
  getProbe,
  instrument,
  renderSections,
  seededOrder,
  setProbe,
  slotCell,
} from "./kit.ts";

const B = 4;
const SEED_POOL = [10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120, 130, 140, 150];

interface VebInternals {
  compare: (a: number, b: number) => number;
  _keys: Array<number | undefined> | Float64Array;
  _present: Uint8Array;
  _left: Int32Array;
  _right: Int32Array;
  _height: number;
  _slotCount: number;
  _size: number;
  _blockModel?: SimulatedBlockModel;
}

interface Probe {
  label: string;
  key: number | undefined;
}

function internals(tree: VebLayoutTree<number, number>): VebInternals | undefined {
  const view = tree as unknown as VebInternals;
  return view && view._left && view._keys ? view : undefined;
}

function keyAt(view: VebInternals, position: number): number | undefined {
  if (position < 0 || position >= view._slotCount) return undefined;
  return view._present[position] ? (view._keys[position] as number) : undefined;
}

/** The real search path: read a node, compare, follow `_left`/`_right` — the same walk `_find` does. */
function pathTo(view: VebInternals, key: number): number[] {
  const path: number[] = [];
  let position = 0;
  while (position >= 0 && path.length < 64) {
    path.push(position);
    const nodeKey = keyAt(view, position);
    if (nodeKey === undefined) break;
    const order = view.compare(key, nodeKey);
    if (order === 0) break;
    position = order < 0 ? view._left[position] : view._right[position];
  }
  return path;
}

function record<T>(tree: VebLayoutTree<number, number>, label: string, key: number | undefined, run: () => T): T {
  const value = run();
  setProbe<Probe>(tree, { label, key });
  return value;
}

function distinctBlocks(positions: readonly number[], blockSize: number): number[] {
  const seen = new Set<number>();
  for (const position of positions) seen.add(Math.floor(position / blockSize));
  return [...seen].sort((a, b) => a - b);
}

export const vebLayoutTree = defineStructure<VebLayoutTree<number, number>>({
  meta: {
    id: "veb-layout-tree",
    name: "VebLayoutTree",
    module: "cache-oblivious",
    phase: 7,
    family: "Cache-oblivious static search tree",
    summary:
      "A static ordered dictionary whose nodes are written in recursive van Emde Boas order, which puts every root-to-leaf path in O(log_B n) blocks for every block size B at once.",
    useCases:
      "Use it for read-mostly ordered data whose access pattern is a search, not a scan: a static index shipped with a library, an immutable lookup table in a game or embedded device, or a read-only catalog that must be fast on any machine without tuning B. The recursive top-half/bottom-half split is the original cache-oblivious layout: it has no B in its code, yet a root-to-leaf path crosses a block boundary only O(log_B n) times, matching a B-tree's search I/O while a naive heap-ordered binary search tree pays O(log n) transfers. Against that B-tree it wins on portability and loses on updates — the layout is built once and `set`/`delete` throw, so any change means rebuilding in O(n/B) transfers, while a B-tree absorbs inserts in place. Against a plain sorted array plus binary search it uses more space but avoids the array's O(log n) block touches spread over the whole range; the array's transfers are already optimal for a *static* set, so choose this tree only when the recursive layout's path locality or its range-scan behaviour actually matters.",
    complexity: [
      { operation: "get(key)", bound: "O(log n) comparisons", note: "O(log_B n) transfers — one block per recursion level of the layout" },
      { operation: "predecessor / successor", bound: "O(log n)", note: "O(log_B n) transfers" },
      { operation: "range(lo, hi)", bound: "O(log n + k)", note: "O(log_B n + k/B) transfers" },
      { operation: "build / fromSortedEntries", bound: "O(n) from sorted input", note: "O(n/B) transfers to write the layout" },
      { operation: "set / delete / clear", bound: "throws UnsupportedError", note: "the tree is immutable; rebuild instead" },
      { operation: "space", bound: "O(n)", note: "a complete tree, so up to 2n - 1 slots for n keys" },
    ],
    caveats: [
      "The tree is immutable: `set`, `delete` and `clear` always throw UnsupportedError, so any update means a full rebuild.",
      "It stores a complete tree, so a size that is not 2^h - 1 leaves slot holes; the drawing marks them as gaps.",
      "The vEB layout only pays off once n is large enough for a path to span more than one block; on a seven-node tree the two layouts look the same.",
      "Transfers are counted only when a SimulatedBlockModel is supplied to the factory; without one `transfers` reads 0.",
      "`fromEntries` sorts and deduplicates (last value wins), so it is O(n log n), not O(n).",
    ],
    tags: ["van Emde Boas layout", "cache-oblivious", "static search tree", "memory layout", "I/O", "block transfers"],
  },

  factory: {
    create: (ctx) => {
      const model = new SimulatedBlockModel({ blockSize: B, cacheSize: B * 4 });
      instrument(model);
      const keys = seededOrder(ctx.seed, SEED_POOL, 15);
      const tree = VebLayoutTree.fromKeys(keys, { blockModel: model });
      setProbe<Probe>(tree, { label: "build", key: undefined });
      return tree;
    },
    initialState:
      "Fifteen keys (a perfect tree, height 4) in recursive vEB order. Run get() from the root to the leaf: watch how the highlighted slots stay in a couple of blocks, then compare the heap-order strip underneath, where the same path scatters.",
  },

  methods: [
    { name: "size", signature: "get size(): number", doc: "Number of stored keys.", invoke: (tree) => tree.size, resultKind: "number" },
    { name: "height", signature: "get height(): number", doc: "Height in levels of the complete tree.", invoke: (tree) => tree.height, resultKind: "number" },
    { name: "transfers", signature: "get transfers(): number", doc: "Simulated transfers (0 without a block model).", invoke: (tree) => tree.transfers, resultKind: "number" },
    {
      name: "get",
      signature: "get(key: K): V | undefined",
      doc: "The value under `key`, or undefined.",
      params: [{ name: "key", type: "number", required: true, kind: "number" }],
      invoke: (tree, args) => record(tree, `get(${String(args[0])})`, arg<number>(args, 0, "key"), () => tree.get(arg<number>(args, 0, "key"))),
      resultKind: "auto",
    },
    {
      name: "predecessor",
      signature: "predecessor(key: K): [K, V] | undefined",
      doc: "Largest entry strictly below `key`.",
      params: [{ name: "key", type: "number", required: true, kind: "number" }],
      invoke: (tree, args) =>
        record(tree, `predecessor(${String(args[0])})`, arg<number>(args, 0, "key"), () =>
          tree.predecessor(arg<number>(args, 0, "key")),
        ),
      resultKind: "json",
    },
    {
      name: "successor",
      signature: "successor(key: K): [K, V] | undefined",
      doc: "Smallest entry strictly above `key`.",
      params: [{ name: "key", type: "number", required: true, kind: "number" }],
      invoke: (tree, args) =>
        record(tree, `successor(${String(args[0])})`, arg<number>(args, 0, "key"), () =>
          tree.successor(arg<number>(args, 0, "key")),
        ),
      resultKind: "json",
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
        const lo = args[0] as number | undefined;
        const hi = args[1] as number | undefined;
        return record(tree, `range(${lo ?? "−∞"}, ${hi ?? "∞"})`, lo, () => [...tree.range(lo, hi)]);
      },
      resultKind: "entries",
    },
    { name: "toArray", signature: "toArray(): Array<[K, V]>", doc: "Every entry in ascending key order.", invoke: (tree) => tree.toArray(), resultKind: "entries" },
    {
      name: "set",
      signature: "set(key: K, value: V): never",
      doc: "Always throws UnsupportedError — the tree is immutable.",
      params: [
        { name: "key", type: "number", required: true, kind: "number" },
        { name: "value", type: "V", required: true, kind: "value" },
      ],
      invoke: (tree, args) => tree.set(arg<number>(args, 0, "key"), arg<number>(args, 1, "value") as number),
      resultKind: "void",
      note: "Documented but always throws: rebuild with fromKeys() instead.",
    },
    {
      name: "delete",
      signature: "delete(key: K): never",
      doc: "Always throws UnsupportedError — the tree is immutable.",
      params: [{ name: "key", type: "number", required: true, kind: "number" }],
      invoke: (tree, args) => tree.delete(arg<number>(args, 0, "key")),
      resultKind: "void",
      note: "Documented but always throws.",
    },
    {
      name: "clear",
      signature: "clear(): never",
      doc: "Always throws UnsupportedError — the tree is immutable.",
      invoke: (tree) => tree.clear(),
      resultKind: "void",
      note: "Documented but always throws.",
    },
    { name: "validate", signature: "validate(): true | string", doc: "Checks ordering, layout links and slot occupancy.", invoke: (tree) => tree.validate(), resultKind: "auto" },
    { name: "serialize", signature: "serialize(): string", doc: "Stable JSON payload of the structure.", invoke: (tree) => tree.serialize(), resultKind: "string" },
  ],

  statics: [
    {
      name: "fromKeys",
      signature: "fromKeys(keys, options?): VebLayoutTree",
      doc: "Builds a tree from keys (each key is its own value) with its own block model.",
      params: [{ name: "keys", type: "Iterable<K>", required: true, kind: "json", placeholder: "[5, 3, 9, 1, 7]" }],
      returnsInstance: true,
      invoke: (args) => {
        const model = new SimulatedBlockModel({ blockSize: B, cacheSize: B * 4 });
        instrument(model);
        return VebLayoutTree.fromKeys<number>(arg<number[]>(args, 0, "keys"), { blockModel: model });
      },
      resultKind: "custom",
      formatResult: (value) => `VebLayoutTree — size ${(value as VebLayoutTree<number, number>).size}`,
    },
    {
      name: "fromEntries",
      signature: "fromEntries(entries, options?): VebLayoutTree",
      doc: "Builds from [key, value] pairs, sorted and deduplicated (last value wins).",
      params: [{ name: "entries", type: "Iterable<[K, V]>", required: true, kind: "json", placeholder: '[[1, "a"], [2, "b"]]' }],
      returnsInstance: true,
      invoke: (args) => {
        const model = new SimulatedBlockModel({ blockSize: B, cacheSize: B * 4 });
        instrument(model);
        return VebLayoutTree.fromEntries<number, number>(
          arg<Array<[number, number]>>(args, 0, "entries"),
          { blockModel: model },
        );
      },
      resultKind: "custom",
      formatResult: (value) => `VebLayoutTree — size ${(value as VebLayoutTree<number, number>).size}`,
    },
    {
      name: "deserialize",
      signature: "deserialize(json, options?): VebLayoutTree",
      doc: "Rebuilds a tree from a serialized payload.",
      params: [{ name: "json", type: "string", required: true, kind: "string" }],
      returnsInstance: true,
      invoke: (args) => VebLayoutTree.deserialize<number, number>(arg<string>(args, 0, "json")),
      resultKind: "custom",
      formatResult: (value) => `VebLayoutTree — size ${(value as VebLayoutTree<number, number>).size}`,
    },
  ],

  visualizer: {
    view: "vEB layout vs heap-order layout, both in cache blocks",
    note:
      "The nodes, keys and child links are the live tree's `_keys`/`_present`/`_left`/`_right`; the heap-order strip maps each vEB slot back to its complete-tree index using the library's own `vebPositions()`. Both strips are cut into blocks of the same B, so the block counts in the table are computed from the real path, not estimated. Transfers are the instance's own counter.",
    render(host, tree) {
      const view = internals(tree);
      const probe = getProbe<Probe>(tree);
      if (!view) {
        renderSections(host, [
          {
            id: "fallback",
            title: "Layout not readable — ordered entries only (NOT the real layout)",
            render: (body) =>
              renderSequence(body, tree.toArray().map(([key]) => ({ label: labelOf(key) })), {
                caption: "reconstructed from toArray()",
                maxCells: 48,
              }),
          },
        ]);
        return;
      }
      const height = view._height;
      const slots = view._slotCount;
      const positions = height > 0 ? vebPositions(height) : new Int32Array(0);
      const heapOfSlot = new Int32Array(slots).fill(-1);
      for (let heap = 0; heap < positions.length; heap += 1) heapOfSlot[positions[heap]] = heap;

      const path = probe?.key !== undefined ? pathTo(view, probe.key) : [];
      const pathSet = new Set(path);
      const pathHeap = new Set(path.map((position) => heapOfSlot[position]).filter((heap) => heap >= 0));
      const blockSize = view._blockModel?.blockSize ?? B;
      const vebBlocks = distinctBlocks(path, blockSize);
      const naiveBlocks = distinctBlocks(
        path.map((position) => (heapOfSlot[position] >= 0 ? heapOfSlot[position] : position)),
        blockSize,
      );

      const vebCells: SequenceCell[] = [];
      const naiveCells: SequenceCell[] = [];
      for (let slot = 0; slot < slots; slot += 1) {
        const key = keyAt(view, slot);
        vebCells.push(
          key === undefined
            ? { label: "·", sub: blockLabel(slot, blockSize), tone: "dim", title: "empty slot" }
            : slotCell(labelOf(key), {
                sub: blockLabel(slot, blockSize),
                tone: pathSet.has(slot) ? "hot" : "normal",
                title: `layout slot ${slot}`,
              }),
        );
      }
      for (let heap = 0; heap < slots; heap += 1) {
        const slot = positions[heap] ?? -1;
        const key = slot >= 0 ? keyAt(view, slot) : undefined;
        naiveCells.push(
          key === undefined
            ? { label: "·", sub: blockLabel(heap, blockSize), tone: "dim", title: "empty heap slot" }
            : slotCell(labelOf(key), {
                sub: blockLabel(heap, blockSize),
                tone: pathHeap.has(heap) ? "hot" : "normal",
                title: `heap index ${heap} (layout slot ${slot})`,
              }),
        );
      }

      renderSections(host, [
        {
          id: "veb",
          title: `van Emde Boas layout — ${slots} slots, B=${blockSize}; the path sits in ${vebBlocks.length} block(s)`,
          render: (body) =>
            renderSequence(body, vebCells, {
              caption: probe?.key !== undefined
                ? `last query ${probe.label}: ${path.length} nodes on the path, blocks ${vebBlocks.join(", ") || "—"}`
                : "run get / predecessor / successor to highlight a root-to-leaf path",
              maxCells: 48,
            }),
        },
        {
          id: "naive",
          title: `Heap-order layout of the same tree — the same path sits in ${naiveBlocks.length} block(s)`,
          render: (body) =>
            renderSequence(body, naiveCells, {
              caption: "plain level order: children of slot i are 2i+1 and 2i+2, which is what a heap-ordered BST stores",
              maxCells: 48,
            }),
        },
        {
          id: "compare",
          title: "Block cost of the last root-to-leaf path",
          render: (body) =>
            renderGrid(
              body,
              [
                ["vEB layout", `${vebBlocks.length} block(s)`, vebBlocks.join(", ") || "—"],
                ["heap order", `${naiveBlocks.length} block(s)`, naiveBlocks.join(", ") || "—"],
                ["path length", `${path.length} nodes`, path.join(" → ") || "—"],
                ["blocks saved", String(Math.max(0, naiveBlocks.length - vebBlocks.length)), `B=${blockSize}`],
              ],
              { headers: ["layout", "blocks", "detail"], alignNumbers: false },
            ),
        },
        {
          id: "io",
          title: "I/O and shape",
          render: (body) =>
            renderGrid(
              body,
              [
                ["size", String(tree.size)],
                ["height", String(height)],
                ["complete-tree slots", String(slots)],
                ["transfers (cumulative)", String(tree.transfers)],
                ["last query", probe?.label ?? "—"],
              ],
              { headers: ["metric", "value"], alignNumbers: false },
            ),
        },
      ]);
    },
  },

  deriveState: (tree): readonly SnapshotField[] => {
    const view = internals(tree);
    const probe = getProbe<Probe>(tree);
    const blockSize = view?._blockModel?.blockSize ?? B;
    let vebCount = 0;
    let naiveCount = 0;
    if (view && probe?.key !== undefined && view._height > 0) {
      const path = pathTo(view, probe.key);
      const positions = vebPositions(view._height);
      const heapOfSlot = new Int32Array(view._slotCount).fill(-1);
      for (let heap = 0; heap < positions.length; heap += 1) heapOfSlot[positions[heap]] = heap;
      vebCount = distinctBlocks(path, blockSize).length;
      naiveCount = distinctBlocks(path.map((position) => (heapOfSlot[position] >= 0 ? heapOfSlot[position] : position)), blockSize).length;
    }
    return [
      { label: "size", value: String(tree.size) },
      { label: "height", value: String(tree.height) },
      { label: "slots", value: view ? String(view._slotCount) : "—", hint: "a complete tree (2^h − 1)" },
      { label: "block size B", value: String(blockSize) },
      { label: "transfers", value: String(tree.transfers) },
      { label: "last query", value: probe?.label ?? "—" },
      { label: "path blocks", value: probe?.key === undefined ? "—" : `vEB ${vebCount} · heap ${naiveCount}`, hint: "lower is better" },
    ];
  },
});
