/**
 * ExternalPriorityQueue — a BufferTree of (value, serial) plus an in-memory min-buffer.
 *
 * Drawn from the live instance: the min-buffer (`_min`, kept in descending order so the minimum is
 * at the end) and the tree's buffer counters. Pops that empty the min-buffer trigger a refill from
 * the tree's leftmost leaves, which the I/O ledger shows as a burst of reads and writes.
 */
import { ExternalPriorityQueue, MemoryBlockStore } from "@ds/external-memory/index.ts";
import { defineStructure, arg } from "../../registry/types.ts";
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

interface TreeInternals {
  _io: { store: StoreLike };
  _rootBuffer: { count: number; fill: number };
  _size: number;
  _leafCount: number;
  _blocks: number;
  _bufferBlocks: number;
  _buffered: number;
  _fanout: number;
}

interface PqInternals {
  _tree: TreeInternals;
  _min: Array<[unknown, number]>;
  _minCapacity: number;
  _count: number;
  _nextSerial: number;
}

interface Probe {
  label: string;
  delta: Counters;
  refilled: boolean;
}

function internals(pq: ExternalPriorityQueue<number>): PqInternals | undefined {
  const view = pq as unknown as PqInternals;
  return view && view._tree ? view : undefined;
}

function storeOf(pq: ExternalPriorityQueue<number>): StoreLike | undefined {
  return internals(pq)?._tree?._io?.store;
}

function probeRun<T>(pq: ExternalPriorityQueue<number>, label: string, run: () => T, refilled = false): T {
  const store = storeOf(pq);
  const before = countersOf(store);
  const value = run();
  setProbe<Probe>(pq, { label, delta: deltaCounters(before, countersOf(store)), refilled });
  return value;
}

export const externalPriorityQueue = defineStructure<ExternalPriorityQueue<number>>({
  meta: {
    id: "external-priority-queue",
    name: "ExternalPriorityQueue",
    module: "external-memory",
    phase: 7,
    family: "External-memory priority queue",
    summary:
      "Arge's buffer-tree priority queue: elements live in a buffered B-tree over a block store plus an in-memory min-buffer of Θ(M) elements, so push and pop cost O((1/B) log_{M/B}(n/B)) amortized transfers.",
    useCases:
      "Use it when a priority queue is too big for RAM but its workload is a stream of pushes and pops rather than random access — external Dijkstra and A*, event-driven simulation with millions of pending events, and the merge phase of external sorting all fit. The design batches the expensive part: an in-memory min-buffer answers most pops in O(1), and when it empties a single refill drains Θ(M) elements from the tree's leftmost path, so the I/O is paid once per M pops instead of once per pop. Against a binary heap on disk it wins by a factor of B because every refill reads whole blocks; against a B-tree keyed by value it wins because the leftmost path is the only path it ever touches, which keeps the working set small. The trade-off is that it needs M ≥ 2B and that values must be encodable, so an in-memory heap is still the right choice whenever the queue fits in memory.",
    complexity: [
      { operation: "push", bound: "O((1/B) log_{M/B}(n/B)) amortized", note: "small values enter the min-buffer, larger ones are buffered in the tree" },
      { operation: "pop / peek", bound: "O(1) amortized", note: "served from the min-buffer; a refill costs O((M/B) log_{M/B}(n/B)) and yields Θ(M) elements" },
      { operation: "space", bound: "O(n/B) blocks", note: "plus the Θ(M) min-buffer" },
      { operation: "min-buffer capacity", bound: "max(B, ⌊M/4⌋) elements", note: "a full buffer evicts its largest element into the tree" },
    ],
    caveats: [
      "Requires M ≥ 2B; with a tiny memory the tree buffer cannot function and the store rejects the configuration.",
      "Equal values pop in push order, which the implementation gets from a serial number — not from the comparator.",
      "Values must be encodable; anything that passes through the store returns as a structural copy, not the original object.",
      "A pop that triggers a refill is much more expensive than a pop served from the min-buffer, so the amortized bound hides bursty I/O.",
      "The in-memory min-buffer is lost on reload; only the tree is in the store.",
    ],
    tags: ["external memory", "priority queue", "buffer tree", "Dijkstra", "event simulation", "I/O"],
  },

  factory: {
    create: (ctx) => {
      const store = new MemoryBlockStore({ blockSize: B, memorySize: M });
      const pq = new ExternalPriorityQueue<number>({ store, compare: (a, b) => a - b });
      for (const value of seededOrder(ctx.seed, SEED_POOL, 12)) pq.push(value);
      setProbe<Probe>(pq, { label: "seeded", delta: { pages: 0, reads: 0, writes: 0, transfers: 0 }, refilled: false });
      return pq;
    },
    initialState:
      `Twelve values pushed into a B=${B}, M=${M} queue. The min-buffer holds the Θ(M) smallest in descending order (the minimum is the rightmost cell) and the rest sit in the buffer tree. Pop until the buffer empties to watch a refill's burst of page reads.`,
  },

  methods: [
    { name: "size", signature: "get size(): number", doc: "Number of queued elements, buffered or not.", invoke: (pq) => pq.size, resultKind: "number" },
    {
      name: "push",
      signature: "push(value: T): void",
      doc: "Queues a value; small values go to the min-buffer, larger ones into the tree.",
      mutates: true,
      params: [{ name: "value", type: "T", required: true, kind: "value" }],
      invoke: (pq, args) => probeRun(pq, `push(${String(args[0])})`, () => pq.push(arg<number>(args, 0, "value"))),
      resultKind: "void",
      formatResult: (_value, pq) => `pushed — size ${pq.size}, min-buffer ${internals(pq)?._min.length ?? 0}/${internals(pq)?._minCapacity ?? 0}`,
    },
    {
      name: "pop",
      signature: "pop(): T | undefined",
      doc: "Removes and returns the minimum, refilling the min-buffer from the tree when needed.",
      mutates: true,
      invoke: (pq) => {
        const view = internals(pq);
        const before = view?._min.length ?? 0;
        const value = probeRun(pq, "pop()", () => pq.pop());
        const filled = (view?._min.length ?? 0) > before;
        const store = storeOf(pq);
        const probe = getProbe<Probe>(pq);
        if (probe) setProbe<Probe>(pq, { ...probe, refilled: filled, label: `pop() → ${labelOf(value)}` });
        void store;
        return value;
      },
      resultKind: "auto",
    },
    {
      name: "peek",
      signature: "peek(): T | undefined",
      doc: "The minimum without removing it (may refill).",
      mutates: true,
      invoke: (pq) => probeRun(pq, "peek()", () => pq.peek()),
      resultKind: "auto",
    },
    {
      name: "validate",
      signature: "validate(): true | string",
      doc: "Flushes the tree and checks buffers, order and the size count.",
      mutates: true,
      invoke: (pq) => probeRun(pq, "validate()", () => pq.validate()),
      resultKind: "auto",
    },
  ],

  visualizer: {
    view: "Min-buffer + buffer tree",
    note:
      "Real internals: the min-buffer is the live `_min` array (descending, so the last cell is the minimum), and the tree figures are its real `_rootBuffer`, `_buffered`, `_leafCount` and block counts. Reads/writes are the MemoryBlockStore's live counters and the ledger shows the last operation's delta, so a refill is visible as a burst.",
    render(host, pq) {
      const view = internals(pq);
      const probe = getProbe<Probe>(pq);
      const counters = countersOf(storeOf(pq));
      if (!view) {
        renderSections(host, [
          {
            id: "fallback",
            title: "Queue internals not readable — counters only",
            render: (body) =>
              renderGrid(body, [["reads", String(counters.reads)], ["writes", String(counters.writes)]], {
                headers: ["metric", "value"],
                alignNumbers: false,
              }),
          },
        ]);
        return;
      }
      const min = view._min;
      const minCells: SequenceCell[] = min.map(([value, serial], index) => ({
        label: labelOf(value),
        sub: `#${serial}`,
        tone: index === min.length - 1 ? "good" : "normal",
        title: index === min.length - 1 ? "minimum (next to pop)" : "in the min-buffer",
      }));
      const tree = view._tree;
      renderSections(host, [
        {
          id: "min",
          title: `Min-buffer — ${min.length}/${view._minCapacity} slots, descending; the rightmost cell is the minimum`,
          render: (body) =>
            renderSequence(body, minCells, {
              caption: probe
                ? `${probe.label}${probe.refilled ? " — REFILL: drained the leftmost leaves" : ""}: ${probe.delta.reads} read(s), ${probe.delta.writes} write(s)`
                : "pop until empty to trigger a refill",
              maxCells: 32,
              indices: false,
            }),
        },
        {
          id: "tree",
          title: "Buffer tree — everything not in the min-buffer",
          render: (body) =>
            renderGrid(
              body,
              [
                ["applied size", String(tree._size)],
                ["buffered ops", String(tree._buffered)],
                ["root buffer", `${tree._rootBuffer.count} op(s), tail fill ${tree._rootBuffer.fill}`],
                ["leaf pages", String(tree._leafCount)],
                ["blocks owned", String(tree._blocks)],
                ["buffer blocks", String(tree._bufferBlocks)],
                ["fan-out", String(tree._fanout)],
              ],
              { headers: ["metric", "value"], alignNumbers: false },
            ),
        },
        {
          id: "io",
          title: "Device",
          render: (body) =>
            renderGrid(
              body,
              [
                ["block size B", String(storeOf(pq)?.blockSize ?? B)],
                ["memory M", `${storeOf(pq)?.memorySize ?? M} elements`],
                ["pages allocated", String(counters.pages)],
                ["page reads / writes", `${counters.reads} / ${counters.writes}`],
                ["block transfers", String(counters.transfers)],
                ["last op", probe ? `${probe.label} — ${probe.delta.reads}r/${probe.delta.writes}w` : "—"],
              ],
              { headers: ["metric", "value"], alignNumbers: false },
            ),
        },
      ]);
    },
  },

  deriveState: (pq): readonly SnapshotField[] => {
    const view = internals(pq);
    const counters = countersOf(storeOf(pq));
    const probe = getProbe<Probe>(pq);
    return [
      { label: "size", value: String(pq.size) },
      { label: "min-buffer", value: `${view?._min.length ?? 0}/${view?._minCapacity ?? 0}`, hint: "Θ(M) smallest, descending" },
      { label: "root of min-buffer", value: view && view._min.length > 0 ? labelOf(view._min[view._min.length - 1][0]) : "—" },
      { label: "applied in tree", value: String(view?._tree._size ?? 0) },
      { label: "buffered ops", value: String(view?._tree._buffered ?? 0) },
      { label: "page reads / writes", value: `${counters.reads} / ${counters.writes}` },
      { label: "last op", value: probe ? `${probe.label}${probe.refilled ? " · refill" : ""}` : "—" },
    ];
  },
});
