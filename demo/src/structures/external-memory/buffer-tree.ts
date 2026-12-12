/**
 * BufferTree — a B-tree whose nodes carry FIFO buffers of pending updates.
 *
 * The page shows the live root buffer (`_rootBuffer` + the staged ops in `_staging`), the root
 * record's child descriptors with each child's buffered-op count (`_loadNode(..., true)` uses the
 * store's non-counting peek), and the device counters. Inserts are buffered; `flush()` cascades the
 * buffers down and the page reports the page writes that flush caused.
 */
import { BufferTree, MemoryBlockStore, externalSort } from "@ds/external-memory/index.ts";
import { defineStructure, arg, optArg } from "../../registry/types.ts";
import type { SnapshotField } from "../../registry/types.ts";
import { labelOf, renderGrid, renderSequence } from "../../viz/index.ts";
import type { SequenceCell } from "../../viz/index.ts";
import {
  countersOf,
  deltaCounters,
  getProbe,
  renderSections,
  seededOrder,
  setProbe,
} from "./kit.ts";
import type { Counters, StoreLike } from "./kit.ts";

const B = 4;
const M = 32;
const SEED_POOL = [42, 17, 88, 5, 63, 29, 71, 96, 11, 54, 36, 79];

interface BufferInfo {
  head: number;
  tail: number;
  count: number;
  fill: number;
}

interface KidInfo {
  id: number;
  leaf: boolean;
  count: number;
  fill: number;
  below: boolean;
  hasSep?: boolean;
  sep?: unknown;
}

interface NodeRecord {
  id: number;
  chain: number[];
  level: number;
  kids: KidInfo[];
}

interface BtInternals {
  _io: { store: StoreLike };
  _rootId: number;
  _rootBuffer: BufferInfo;
  _staging: Array<{ kind: number; key: unknown; value?: unknown }>;
  _size: number;
  _leafCount: number;
  _blocks: number;
  _bufferBlocks: number;
  _buffered: number;
  _fanout: number;
  _blockSize: number;
  _capacity: number;
  _loadNode: (id: number, peek?: boolean) => NodeRecord;
  _readLeaf: (id: number, peek?: boolean) => Array<[unknown, unknown]>;
}

interface Probe {
  label: string;
  delta: Counters;
}

const OPS = ["insert", "delete", "query", "range"];

function internals(tree: BufferTree<number, string>): BtInternals | undefined {
  const view = tree as unknown as BtInternals;
  return view && view._rootBuffer && view._io ? view : undefined;
}

function storeOf(tree: BufferTree<number, string>): StoreLike | undefined {
  return internals(tree)?._io?.store;
}

function probeRun<T>(tree: BufferTree<number, string>, label: string, run: () => T): T {
  const store = storeOf(tree);
  const before = countersOf(store);
  const value = run();
  setProbe<Probe>(tree, { label, delta: deltaCounters(before, countersOf(store)) });
  return value;
}

function opLabel(op: { kind: number; key: unknown; value?: unknown }): string {
  const sign = op.kind === 0 ? "+" : op.kind === 1 ? "−" : op.kind === 2 ? "?" : "…";
  return `${sign}${labelOf(op.key)}`;
}

export const bufferTree = defineStructure<BufferTree<number, string>>({
  meta: {
    id: "buffer-tree",
    name: "BufferTree",
    module: "external-memory",
    phase: 7,
    family: "Buffered external ordered map",
    summary:
      "A B-tree over a block store whose internal nodes hold FIFO buffers of pending inserts, deletes and queries; an operation is appended at the root and rides down with later flushes, so it costs O((1/B) log_{M/B}(n/B)) amortized block transfers.",
    useCases:
      "Buffer trees are the batch-update engine of external-memory algorithms: ingest a stream of updates into a big index, then flush, and each update costs a fraction of an I/O because it shares the flush with the thousands of operations around it. Typical users are write-heavy analytics stores, LSM-style key-value engines, bulk geocoding or log-index pipelines, and the offline graph algorithms where a buffer tree beats a B-tree by a factor of B on batched inserts. The trade-off against a plain B-tree is latency and complexity: a B-tree applies each update immediately and a query sees it at once, while a buffer tree answers queries only after the buffers along their path are emptied, which is why `query()` returns a promise and `flush()` exists. It also needs M ≥ 2B and its own buffers to pay off — with a small batch, a sorted array plus a merge is simpler and often faster. Use it when updates arrive in batches big enough to amortize a flush, not for one-at-a-time interactive writes.",
    complexity: [
      { operation: "insert / delete", bound: "O((1/B) log_{M/B}(n/B)) amortized", note: "buffered at the root; the flush is shared by a whole batch" },
      { operation: "flush", bound: "O(X/B + f)", note: "X buffered operations, f fan-out pages — one page write per emptied node buffer" },
      { operation: "query (point)", bound: "O((1/B) log_{M/B}(n/B)) amortized", note: "the returned promise resolves when the query reaches the leaves" },
      { operation: "rangeQuery", bound: "O((1/B) log_{M/B}(n/B) + k/B)", note: "k = reported entries" },
      { operation: "minimum / takeMinimum", bound: "O(h · M/B)", note: "empties the buffers on the leftmost path" },
      { operation: "space", bound: "O(n/B) blocks", note: "plus buffer blocks; rebuilt when they exceed 8⌈n/B⌉ + 8" },
    ],
    caveats: [
      "Queries are asynchronous: `query()` and `rangeQuery()` return promises that resolve after a flush, so a value inserted in the same synchronous batch is not visible to a synchronous caller.",
      "`size`, `minimum`, `takeMinimum` and `validate` flush first; reading `size` is therefore a mutating (though semantically invisible) operation.",
      "Requires M ≥ 2B; the block store enforces it, and a fan-out below 4 would break the split logic.",
      "Every key and value must be encodable; results that pass through the store come back as structural copies, not the same object.",
      "The demo page reads `_loadNode(..., true)`, which uses the store's non-counting `peek`, so drawing the tree does not add transfers — the numbers are the operations' own.",
    ],
    tags: ["buffer tree", "external memory", "batched updates", "B-tree", "block store", "I/O"],
  },

  factory: {
    create: (ctx) => {
      const store = new MemoryBlockStore({ blockSize: B, memorySize: M });
      const tree = new BufferTree<number, string>({ store });
      for (const key of seededOrder(ctx.seed, SEED_POOL, 12)) tree.insert(key, `v${key}`);
      setProbe<Probe>(tree, { label: "seeded", delta: { pages: 0, reads: 0, writes: 0, transfers: 0 } });
      return tree;
    },
    initialState:
      "Twelve keys were buffered at the root at mount; the page's first read of `size` flushes them into leaves, so the opening drawing already shows the built tree and the writes that cost. Insert a few keys to refill the root buffer, then press flush and watch the cascade's page writes.",
  },

  methods: [
    {
      name: "size",
      signature: "get size(): number",
      doc: "Number of live keys — flushes every buffer first.",
      note: "Flushes pending updates, so it is not a free read.",
      invoke: (tree) => probeRun(tree, "size (flushes)", () => tree.size),
      resultKind: "number",
    },
    {
      name: "insert",
      signature: "insert(key: K, value: V): void",
      doc: "Buffers an insertion (replacing an equal key).",
      mutates: true,
      params: [
        { name: "key", type: "number", required: true, kind: "number" },
        { name: "value", type: "V", required: true, kind: "value" },
      ],
      invoke: (tree, args) =>
        probeRun(tree, `insert(${String(args[0])})`, () => tree.insert(arg<number>(args, 0, "key"), arg<unknown>(args, 1, "value") as string)),
      resultKind: "void",
      formatResult: (_value, tree) => {
        const view = internals(tree);
        return `buffered — ${view?._buffered ?? 0} op(s) in buffers, ${view?._size ?? 0} applied`;
      },
    },
    {
      name: "delete",
      signature: "delete(key: K): void",
      doc: "Buffers a deletion; deleting an absent key is a no-op.",
      mutates: true,
      params: [{ name: "key", type: "number", required: true, kind: "number" }],
      invoke: (tree, args) => probeRun(tree, `delete(${String(args[0])})`, () => tree.delete(arg<number>(args, 0, "key"))),
      resultKind: "void",
      formatResult: (_value, tree) => `buffered — ${internals(tree)?._buffered ?? 0} op(s) pending`,
    },
    {
      name: "query",
      signature: "query(key: K): Promise<V | undefined>",
      doc: "A buffered point query; the promise resolves once it reaches the leaves.",
      params: [{ name: "key", type: "number", required: true, kind: "number" }],
      runnable: false,
      note: "Returns a Promise; the visualizer cannot await it. Use flush() then query from code.",
      invoke: (tree, args) => tree.query(arg<number>(args, 0, "key")),
      resultKind: "auto",
    },
    {
      name: "rangeQuery",
      signature: "rangeQuery(lo: K, hi: K): Promise<Array<[K, V]>>",
      doc: "A buffered range query; resolves with the entries in [lo, hi].",
      params: [
        { name: "lo", type: "number", required: true, kind: "number" },
        { name: "hi", type: "number", required: true, kind: "number" },
      ],
      runnable: false,
      note: "Returns a Promise; not runnable from the form.",
      invoke: (tree, args) => tree.rangeQuery(arg<number>(args, 0, "lo"), arg<number>(args, 1, "hi")),
      resultKind: "auto",
    },
    {
      name: "flush",
      signature: "flush(): void",
      doc: "Empties every buffer synchronously, cascading operations to the leaves.",
      mutates: true,
      invoke: (tree) => probeRun(tree, "flush()", () => tree.flush()),
      resultKind: "void",
      formatResult: (_value, tree) =>
        `flushed — ${internals(tree)?._buffered ?? 0} buffered op(s) left, ${internals(tree)?._blocks ?? 0} block(s)`,
    },
    {
      name: "minimum",
      signature: "minimum(): [K, V] | undefined",
      doc: "The smallest applied entry (empties the leftmost path).",
      mutates: true,
      invoke: (tree) => probeRun(tree, "minimum()", () => tree.minimum()),
      resultKind: "json",
    },
    {
      name: "takeMinimum",
      signature: "takeMinimum(): [K, V] | undefined",
      doc: "Removes and returns the smallest entry (empties the leftmost path).",
      mutates: true,
      invoke: (tree) => probeRun(tree, "takeMinimum()", () => tree.takeMinimum()),
      resultKind: "json",
    },
    {
      name: "validate",
      signature: "validate(): true | string",
      doc: "Checks buffers, ordering, occupancy, depth and the size counter — then flushes.",
      mutates: true,
      invoke: (tree) => probeRun(tree, "validate()", () => tree.validate()),
      resultKind: "auto",
    },
  ],

  statics: [
    {
      name: "externalSort",
      signature: "externalSort(values, compare, options): T[]",
      doc: "Run formation plus a k-way merge over a real block store, reporting the device counters.",
      params: [
        {
          name: "values",
          type: "Iterable<T>",
          required: true,
          kind: "json",
          placeholder: "[42, 7, 19, 3, 88, 21, 5, 60, 12, 33, 78, 1, 90, 44, 27, 8, 55, 2]",
        },
        { name: "blockSize", type: "number", required: false, kind: "integer", default: "4", description: "B in elements; M = 8B." },
      ],
      invoke: (args) => {
        const values = arg<number[]>(args, 0, "values");
        const blockSize = optArg<number>(args, 1) ?? B;
        const store = new MemoryBlockStore({ blockSize, memorySize: blockSize * 8 });
        const sorted = externalSort(values, (a, b) => a - b, { store });
        return {
          sorted,
          reads: store.reads,
          writes: store.writes,
          transfers: store.blockTransfers,
          blockSize,
        };
      },
      resultKind: "custom",
      formatResult: (value) => {
        const result = value as { sorted: number[]; reads: number; writes: number; transfers: number; blockSize: number };
        return `[${result.sorted.join(", ")}] — ${result.transfers} transfer(s) (${result.reads}r/${result.writes}w), B=${result.blockSize}`;
      },
    },
  ],

  visualizer: {
    view: "Root buffer + child buffers + device counters",
    note:
      "Real internals: the staged operations are the live `_staging` array, the counts come from `_rootBuffer`, and the child rows are the root record's kid descriptors read with the store's non-counting `peek` — drawing adds no transfers. Counter deltas are the real `reads`/`writes` of the MemoryBlockStore around the last call. The page reads `size` only through `deriveState`'s private counters, so buffers stay visible instead of being flushed by the render pass.",
    render(host, tree) {
      const view = internals(tree);
      const probe = getProbe<Probe>(tree);
      const store = view?._io?.store;
      const counters = countersOf(store);
      if (!view) {
        renderSections(host, [
          {
            id: "fallback",
            title: "Tree internals not readable — counters only",
            render: (body) =>
              renderGrid(body, [["page reads", String(counters.reads)], ["page writes", String(counters.writes)]], {
                headers: ["metric", "value"],
                alignNumbers: false,
              }),
          },
        ]);
        return;
      }
      let kids: KidInfo[] = [];
      try {
        kids = view._loadNode(view._rootId, true).kids;
      } catch {
        kids = [];
      }
      const staged: SequenceCell[] = view._staging.map((op) => ({
        label: opLabel(op),
        sub: `staged`,
        tone: "hot",
      }));
      if (view._rootBuffer.count > 0) {
        const buffered: SequenceCell[] = Array.from({ length: view._rootBuffer.count }, (_, index) => ({
          label: `op ${index + 1}`,
          sub: index === view._rootBuffer.count - 1 ? `tail fill ${view._rootBuffer.fill}` : "buffered",
          tone: "good",
        }));
        staged.unshift(...buffered);
      }
      const leafRows: string[][] = [];
      for (const kid of kids.slice(0, 4)) {
        if (!kid.leaf) continue;
        try {
          const entries = view._readLeaf(kid.id, true);
          leafRows.push([`leaf ${kid.id}`, entries.map(([key, value]) => `${labelOf(key)}→${labelOf(value)}`).join("  ") || "empty"]);
        } catch {
          leafRows.push([`leaf ${kid.id}`, "unreadable"]);
        }
      }
      const kidRows = kids.map((kid, index) => [
        String(index),
        kid.leaf ? "leaf" : "node",
        kid.hasSep && kid.sep !== undefined ? `≤ ${labelOf(kid.sep)}` : "last",
        String(kid.count),
        kid.below ? "yes" : "no",
      ]);
      renderSections(host, [
        {
          id: "buffer",
          title: `Root buffer — ${view._rootBuffer.count} op(s) in the buffer, ${view._staging.length} staged in memory · fan-out ${view._fanout}, B=${view._blockSize}`,
          render: (body) =>
            renderSequence(body, staged, {
              caption: staged.length
                ? "inserts show as +key, deletes as −key; a full buffer block (B ops) rides down on the next flush"
                : "root buffer empty — insert a few keys to refill it",
              maxCells: 40,
              indices: false,
            }),
        },
        {
          id: "kids",
          title: `Root page — ${kids.length} child(ren), level ${kids.length ? "0" : "leaf root"}; buffered = ops waiting in that child's buffer`,
          render: (body) => {
            if (kidRows.length === 0) {
              renderGrid(body, [["—", "root is a leaf", "", "0", ""]], {
                headers: ["child", "kind", "separator", "buffered", "below"],
                alignNumbers: false,
              });
              return;
            }
            renderGrid(body, kidRows, {
              headers: ["child", "kind", "separator", "buffered", "below"],
              alignNumbers: false,
              highlightRows: kidRows.map((row, index) => (Number(row[3]) > 0 || row[4] === "yes" ? index : -1)).filter((index) => index >= 0),
            });
          },
        },
        {
          id: "leaves",
          title: "Leaf pages (peeked, uncounted)",
          render: (body) =>
            leafRows.length > 0
              ? renderGrid(body, leafRows, { headers: ["page", "entries"], alignNumbers: false })
              : renderGrid(body, [["—", "no leaf child at the root yet (flush to split)"]], { headers: ["page", "entries"], alignNumbers: false }),
        },
        {
          id: "io",
          title: "Device",
          render: (body) =>
            renderGrid(
              body,
              [
                ["block size B", String(store?.blockSize ?? B)],
                ["memory M", `${store?.memorySize ?? M} elements`],
                ["pages allocated", String(counters.pages)],
                ["page reads / writes", `${counters.reads} / ${counters.writes}`],
                ["applied size", String(view._size)],
                ["buffered ops", String(view._buffered)],
                ["leaf pages", String(view._leafCount)],
                ["buffer blocks", String(view._bufferBlocks)],
                ["last op", probe ? `${probe.label} — ${probe.delta.reads}r/${probe.delta.writes}w` : "—"],
              ],
              { headers: ["metric", "value"], alignNumbers: false },
            ),
        },
      ]);
    },
  },

  deriveState: (tree): readonly SnapshotField[] => {
    const view = internals(tree);
    const counters = countersOf(storeOf(tree));
    const probe = getProbe<Probe>(tree);
    return [
      { label: "applied size", value: String(view?._size ?? 0), hint: "keys actually in leaves" },
      { label: "buffered ops", value: String(view?._buffered ?? 0), hint: "pending in buffers" },
      { label: "leaf pages", value: String(view?._leafCount ?? 0) },
      { label: "blocks owned", value: String(view?._blocks ?? 0) },
      { label: "page reads / writes", value: `${counters.reads} / ${counters.writes}` },
      { label: "block transfers", value: String(counters.transfers) },
      { label: "fan-out", value: String(view?._fanout ?? 0), hint: "M / B, at least 4" },
      { label: "last op", value: probe ? `${probe.label} — ${probe.delta.reads}r/${probe.delta.writes}w` : "—" },
    ];
  },
});
