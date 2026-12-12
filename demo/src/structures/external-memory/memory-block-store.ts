/**
 * MemoryBlockStore — the in-memory block device every external-memory structure writes through.
 *
 * This page is the device-level view: the allocated block ids, each block's payload size, the free
 * list, and the live read/write counters. `resetCounters()` is exposed so a session can zero the
 * meter without rebuilding the store.
 */
import { MemoryBlockStore } from "@ds/external-memory/index.ts";
import { defineStructure, arg } from "../../registry/types.ts";
import type { SnapshotField } from "../../registry/types.ts";
import { renderGrid, renderSequence } from "../../viz/index.ts";
import type { SequenceCell } from "../../viz/index.ts";
import {
  countersOf,
  decodeText,
  deltaCounters,
  encodeText,
  getProbe,
  renderSections,
  setProbe,
} from "./kit.ts";
import type { Counters, StoreLike } from "./kit.ts";

const B = 4;
const M = 64;
const LABELS = ["alpha", "bravo", "charlie", "delta", "echo", "foxtrot"];

interface StoreInternals {
  _blocks: Map<number, ArrayBuffer>;
  _freeIds: number[];
  _nextBlock: number;
}

interface Probe {
  label: string;
  delta: Counters;
}

function internals(store: MemoryBlockStore): StoreInternals {
  return store as unknown as StoreInternals;
}

function probeRun<T>(store: MemoryBlockStore, label: string, run: () => T): T {
  const before = countersOf(store as unknown as StoreLike);
  const value = run();
  setProbe<Probe>(store, { label, delta: deltaCounters(before, countersOf(store as unknown as StoreLike)) });
  return value;
}

function payloadSummary(buffer: ArrayBuffer): string {
  const text = decodeText(buffer);
  const printable = /^[\x20-\x7e]*$/.test(text);
  const shown = printable ? JSON.stringify(text) : `${buffer.byteLength} bytes`;
  return `${shown} · ${buffer.byteLength} B`;
}

export const memoryBlockStore = defineStructure<MemoryBlockStore>({
  meta: {
    id: "memory-block-store",
    name: "MemoryBlockStore",
    module: "external-memory",
    phase: 7,
    family: "Block device",
    summary:
      "A block store in the I/O model: fixed-size blocks of B elements, allocated and freed by integer id, with every read and write counted as one block transfer.",
    useCases:
      "Every external-memory structure needs a device under it, and this one is the reference: a real, inspectable block store that counts transfers instead of pretending they are free. Use it as the `BlockStore` in front of a buffer tree, an external priority queue or an interval tree when you want the I/O accounting the algorithms promise, and as a test double in place of a file or SSD during development so unit tests can assert exact transfer counts. The trade-off against a real device is stark: everything is in one JavaScript Map, so a read that should cost a disk seek costs a pointer lookup, and the numbers are honest only about *algorithmic* transfers, not latency, parallelism or durability. Compared with a mock that returns canned data, it actually stores and validates payloads (nodes must decode, tags must match), so it catches layout bugs a mock would hide. Swap in a file-backed store for production; keep this one for reasoning and tests.",
    complexity: [
      { operation: "allocate / free", bound: "O(1)", note: "directory operation, not a transfer; freed ids are reused" },
      { operation: "read(block)", bound: "O(B)", note: "one transfer, increments `reads`; returns a copy of the payload" },
      { operation: "write(block, data)", bound: "O(B)", note: "one transfer, increments `writes`" },
      { operation: "peek(block)", bound: "O(B)", note: "same payload, does NOT count — used by validate and by these pages when drawing" },
      { operation: "space", bound: "O(B) per block", note: "payloads are capped by maxBlockBytes (Infinity by default)" },
    ],
    caveats: [
      "Everything lives in one Map, so this is an algorithmic I/O model, not a disk: no seeks, no latency, no parallelism, no persistence.",
      "`read` and `write` count transfers; `peek` deliberately does not, which is why inspection and validation can be free while real operations are not.",
      "The store enforces M ≥ 2B and a positive integer block size, but it accepts any payload up to maxBlockBytes — element-count checks are the structures' job.",
      "Freed block ids are reused, so an id does not identify a generation; stale handles read whatever now occupies that block.",
      "Payloads are copied in and out (ArrayBuffer), not aliased.",
    ],
    tags: ["block store", "external memory", "device", "I/O model", "block transfers", "simulator"],
  },

  factory: {
    create: () => {
      const store = new MemoryBlockStore({ blockSize: B, memorySize: M });
      for (const label of LABELS) {
        const id = store.allocate();
        store.write(id, encodeText(label));
      }
      store.resetCounters();
      setProbe<Probe>(store, { label: "seeded", delta: { pages: 0, reads: 0, writes: 0, transfers: 0 } });
      return store;
    },
    initialState:
      "B=4, M=64 store holding six blocks (ids 0…5) written at construction, then zeroed with resetCounters(): six pages allocated, zero reads and writes. Run read() or write() to make the counters move, or free an id and re-allocate it to watch the free list.",
  },

  methods: [
    { name: "pageCount", signature: "get pageCount(): number", doc: "Number of allocated blocks.", invoke: (store) => store.pageCount, resultKind: "number" },
    { name: "reads", signature: "get reads(): number", doc: "Successful block reads since construction or reset.", invoke: (store) => store.reads, resultKind: "number" },
    { name: "writes", signature: "get writes(): number", doc: "Successful block writes since construction or reset.", invoke: (store) => store.writes, resultKind: "number" },
    { name: "blockTransfers", signature: "get blockTransfers(): number", doc: "reads + writes.", invoke: (store) => store.blockTransfers, resultKind: "number" },
    {
      name: "allocate",
      signature: "allocate(): number",
      doc: "Reserves a block and returns its id (not a transfer).",
      mutates: true,
      invoke: (store) => probeRun(store, "allocate()", () => store.allocate()),
      resultKind: "number",
      formatResult: (value) => `block ${String(value)} allocated (directory only — no transfer)`,
    },
    {
      name: "read",
      signature: "read(block: number): ArrayBuffer",
      doc: "Reads a block's payload; counts one transfer.",
      mutates: true,
      params: [{ name: "block", type: "number", required: true, kind: "integer" }],
      invoke: (store, args) => probeRun(store, `read(${String(args[0])})`, () => store.read(arg<number>(args, 0, "block"))),
      resultKind: "custom",
      formatResult: (value) => `${payloadSummary(value as ArrayBuffer)} — 1 read counted`,
    },
    {
      name: "peek",
      signature: "peek(block: number): ArrayBuffer | undefined",
      doc: "Reads a block without counting (inspection).",
      params: [{ name: "block", type: "number", required: true, kind: "integer" }],
      invoke: (store, args) => probeRun(store, `peek(${String(args[0])})`, () => store.peek?.(arg<number>(args, 0, "block"))),
      resultKind: "custom",
      formatResult: (value) =>
        value === undefined ? "no payload (or no peek on this store)" : `${payloadSummary(value as ArrayBuffer)} — uncounted`,
    },
    {
      name: "write",
      signature: "write(block: number, data: ArrayBuffer): void",
      doc: "Writes a payload to an allocated block; counts one transfer.",
      mutates: true,
      params: [
        { name: "block", type: "number", required: true, kind: "integer" },
        { name: "data", type: "string", required: true, kind: "string", placeholder: "hello" },
      ],
      invoke: (store, args) =>
        probeRun(store, `write(${String(args[0])})`, () => store.write(arg<number>(args, 0, "block"), encodeText(arg<string>(args, 1, "data")))),
      resultKind: "void",
      formatResult: (value, store) => `written — ${store.pageCount} page(s), ${store.blockTransfers} transfer(s)${String(value ?? "")}`,
    },
    {
      name: "free",
      signature: "free(block: number): void",
      doc: "Releases a block; its id goes back to the free list.",
      mutates: true,
      params: [{ name: "block", type: "number", required: true, kind: "integer" }],
      invoke: (store, args) => probeRun(store, `free(${String(args[0])})`, () => store.free(arg<number>(args, 0, "block"))),
      resultKind: "void",
      formatResult: (_value, store) => `freed — ${store.pageCount} page(s) left`,
    },
    {
      name: "resetCounters",
      signature: "resetCounters(): void",
      doc: "Zeroes reads and writes without touching the blocks.",
      mutates: true,
      invoke: (store) => {
        store.resetCounters();
        setProbe<Probe>(store, { label: "resetCounters()", delta: { pages: 0, reads: 0, writes: 0, transfers: 0 } });
      },
      resultKind: "void",
      formatResult: (_value, store) => `counters zeroed — ${store.pageCount} page(s) still allocated`,
    },
  ],

  visualizer: {
    view: "Page pool + device counters",
    note:
      "Real internals: the pool is built from the store's `_blocks` map and `_freeIds` list, and the counters are the store's own `reads`/`writes`/`pageCount`. The last-op ledger is a real counter delta; `peek` is shown separately because it deliberately does not count.",
    render(host, store) {
      const view = internals(store);
      const probe = getProbe<Probe>(store);
      const counters = countersOf(store as unknown as StoreLike);
      const allocated = view._blocks instanceof Map ? view._blocks : new Map<number, ArrayBuffer>();
      const highest = Math.max(view._nextBlock ?? 0, allocated.size);
      const cells: SequenceCell[] = [];
      for (let id = 0; id < highest; id += 1) {
        const payload = allocated.get(id);
        if (payload) {
          cells.push({
            label: `#${id}`,
            sub: `${payload.byteLength} B`,
            tone: "good",
            title: decodeText(payload).slice(0, 80),
          });
        } else {
          cells.push({
            label: `#${id}`,
            sub: view._freeIds.includes(id) ? "freed" : "unallocated",
            tone: "dim",
            title: "not in the map",
          });
        }
      }
      const freeList = view._freeIds.length > 0 ? view._freeIds.join(", ") : "empty";
      renderSections(host, [
        {
          id: "pool",
          title: `Page pool — ${store.pageCount} allocated of ${highest} id(s) issued · B=${store.blockSize}, M=${store.memorySize}`,
          render: (body) =>
            renderSequence(body, cells, {
              caption: probe
                ? `${probe.label}: +${probe.delta.pages} page(s), ${probe.delta.reads} read(s), ${probe.delta.writes} write(s)`
                : "allocate() adds a block, write() makes a transfer, free() returns the id to the list",
              maxCells: 48,
              indices: false,
            }),
        },
        {
          id: "counters",
          title: "Device counters",
          render: (body) =>
            renderGrid(
              body,
              [
                ["block size B", `${store.blockSize} elements`],
                ["memory size M", `${store.memorySize} elements`],
                ["max payload", store.maxBlockBytes === Number.POSITIVE_INFINITY ? "unbounded" : `${store.maxBlockBytes} B`],
                ["pages allocated", String(store.pageCount)],
                ["reads", String(store.reads)],
                ["writes", String(store.writes)],
                ["block transfers", String(store.blockTransfers)],
                ["free list", freeList],
                ["last op", probe ? `${probe.label} — ${probe.delta.reads}r/${probe.delta.writes}w` : "—"],
              ],
              { headers: ["metric", "value"], alignNumbers: false },
            ),
        },
      ]);
      void counters;
    },
  },

  deriveState: (store): readonly SnapshotField[] => {
    const view = internals(store);
    const probe = getProbe<Probe>(store);
    return [
      { label: "pageCount", value: String(store.pageCount) },
      { label: "reads", value: String(store.reads) },
      { label: "writes", value: String(store.writes) },
      { label: "blockTransfers", value: String(store.blockTransfers), hint: "reads + writes" },
      { label: "blockSize (B)", value: String(store.blockSize) },
      { label: "memorySize (M)", value: String(store.memorySize) },
      { label: "free ids", value: view._freeIds.length > 0 ? view._freeIds.join(", ") : "none" },
      { label: "last op", value: probe ? `${probe.label} — ${probe.delta.reads}r/${probe.delta.writes}w` : "—" },
    ];
  },
});
