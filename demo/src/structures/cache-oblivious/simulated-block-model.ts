/**
 * SimulatedBlockModel — the meter every other cache-oblivious page is measured with.
 *
 * This page is a cache-slot view of a *stateful* simulator: the N slots really hold the model's LRU
 * set (`_cache`), and every `access()` either hits (no transfer) or misses (a transfer plus an
 * eviction). The access log is recorded by a pass-through wrapper around the real `access`, so the
 * miss count, the evicted block and the cumulative `transfers` all come from the live instance.
 */
import { SimulatedBlockModel } from "@ds/cache-oblivious/index.ts";
import { defineStructure, arg, optArg } from "../../registry/types.ts";
import type { SnapshotField } from "../../registry/types.ts";
import { renderGrid, renderSequence } from "../../viz/index.ts";
import type { SequenceCell } from "../../viz/index.ts";
import {
  clearLog,
  getProbe,
  instrument,
  mark,
  renderSections,
  setProbe,
  since,
} from "./kit.ts";
import type { AccessEvent } from "./kit.ts";

interface AccessProbe {
  label: string;
  index: number;
  region: number;
  hit: boolean;
  transfers: number;
}

/** The model's live cache is a `Map` whose keys encode `block * 16 + region` (see `access`). */
interface ModelInternals {
  _cache: Map<number, true>;
  _cacheBlocks: number;
  _transfers: number;
}

const B = 4;
const CACHE = 16;
const SEED_ACCESSES: readonly (readonly [number, number])[] = [
  [0, 0],
  [1, 0],
  [2, 0],
  [3, 0],
  [8, 0],
  [4, 0],
  [12, 0],
  [0, 0],
  [5, 0],
  [9, 0],
];

function internals(model: SimulatedBlockModel): ModelInternals {
  return model as unknown as ModelInternals;
}

function record(model: SimulatedBlockModel, label: string, index: number, region: number, hit: boolean): void {
  setProbe<AccessProbe>(model, {
    label,
    index,
    region,
    hit,
    transfers: model.transfers,
  });
}

export const simulatedBlockModel = defineStructure<SimulatedBlockModel>({
  meta: {
    id: "simulated-block-model",
    name: "SimulatedBlockModel",
    module: "cache-oblivious",
    phase: 7,
    family: "Ideal-cache simulator",
    summary:
      "A counting stand-in for the memory hierarchy: callers report the array position they touch, and the model counts one transfer whenever that position falls in a block that is not in its simulated cache.",
    useCases:
      "Use it to reason about I/O without hardware: feed the array positions a layout visits and vary the block size B and cache size M to watch the transfer count scale, which is how cache-oblivious claims (O(log_B n) for any B) are checked experimentally. That is exactly what this library's packed array, van Emde Boas tree and funnel sort do internally, and what a database or storage team does when comparing a B-tree against a cache-oblivious alternative before committing to a layout. It is also a teaching device: watching a small cache evict the block a later lookup needs makes the difference between hits and transfers concrete. The trade-off is fidelity — it models an ideal, fully associative cache with LRU eviction and no prefetch, write-back or set conflicts, so real numbers are worse; and because it stores no data it can only count, never verify, an algorithm's results. Reach for a real profiler once the layout is chosen.",
    complexity: [
      { operation: "access(index, region)", bound: "O(1) expected", note: "one transfer on a miss, zero on a hit" },
      { operation: "transfers", bound: "O(1)", note: "cumulative block loads since construction or reset()" },
      { operation: "reset()", bound: "O(1)", note: "empties the simulated cache and zeroes the counter" },
      { operation: "cacheBlocks", bound: "floor(M / B)", note: "the number of whole blocks the cache holds" },
      { operation: "an algorithm with T block touches", bound: "≤ T transfers", note: "exactly the misses; the model counts nothing else" },
    ],
    caveats: [
      "It counts transfers only — it does not store data, so it can never validate that an algorithm is correct.",
      "The cache is fully associative with exact LRU; real caches are set-associative, prefetch and write back, so measured I/O is usually higher.",
      "A `region` is a separate address space of 16 possible regions; accesses in different regions never share a block even at the same index.",
      "Transfers are cumulative until `reset()` — a fresh page load starts from whatever the factory seeded.",
    ],
    tags: ["cache", "memory hierarchy", "I/O model", "simulator", "block transfers", "ideal cache"],
  },

  factory: {
    create: () => {
      const model = new SimulatedBlockModel({ blockSize: B, cacheSize: CACHE });
      instrument(model);
      for (const [index, region] of SEED_ACCESSES) model.access(index, region);
      record(model, "factory seed", SEED_ACCESSES[SEED_ACCESSES.length - 1][0], 0, false);
      return model;
    },
    initialState:
      "A B=4, M=16 model (four cache slots) after ten seeded accesses over blocks 0…3; blocks 1, 2 and 3 are resident and the counter reads the number of misses that sequence caused. Run access() with an index in a new block to watch an eviction and a transfer.",
  },

  methods: [
    {
      name: "blockSize",
      signature: "get blockSize(): number",
      doc: "The block size B in elements.",
      invoke: (model) => model.blockSize,
      resultKind: "number",
    },
    {
      name: "cacheSize",
      signature: "get cacheSize(): number",
      doc: "The simulated cache size M in elements.",
      invoke: (model) => model.cacheSize,
      resultKind: "number",
    },
    {
      name: "cacheBlocks",
      signature: "get cacheBlocks(): number",
      doc: "How many whole blocks fit in the cache, floor(M / B).",
      invoke: (model) => model.cacheBlocks,
      resultKind: "number",
    },
    {
      name: "transfers",
      signature: "get transfers(): number",
      doc: "Block loads since construction or the last reset().",
      invoke: (model) => model.transfers,
      resultKind: "number",
    },
    {
      name: "reset",
      signature: "reset(): void",
      doc: "Empties the simulated cache and zeroes the transfer counter.",
      mutates: true,
      invoke: (model) => {
        model.reset();
        clearLog(model);
        setProbe<AccessProbe>(model, { label: "reset", index: -1, region: 0, hit: false, transfers: 0 });
      },
      resultKind: "void",
    },
    {
      name: "access",
      signature: "access(index: number, region?: number): boolean",
      doc: "Reports a touch of `index` and returns true when it caused a transfer (a miss).",
      params: [
        { name: "index", type: "number", required: true, kind: "integer", description: "Non-negative array position." },
        {
          name: "region",
          type: "number",
          required: false,
          kind: "integer",
          default: "0",
          description: "Separate address space in [0, 16); defaults to 0.",
        },
      ],
      mutates: true,
      invoke: (model, args) => {
        instrument(model);
        const from = mark(model);
        const index = arg<number>(args, 0, "index");
        const region = optArg<number>(args, 1) ?? 0;
        const hit = model.access(index, region);
        const events = since(model, from);
        record(model, `access(${index}, ${region})`, index, region, hit);
        void events;
        return hit;
      },
      resultKind: "boolean",
      formatResult: (value, model) =>
        value
          ? `true — MISS: one transfer, transfers now ${model.transfers}`
          : "false — hit: the block was already resident",
    },
  ],

  visualizer: {
    view: "Cache slots + access log",
    note:
      "The slots are the model's own LRU set (read from the private `_cache` map, least-recent first); the log is recorded by a delegating wrapper around `access`, so hit/miss and the transfer counter are the live instance's. No data is drawn because the simulator stores none.",
    render(host, model) {
      const state = internals(model);
      const probe = getProbe<AccessProbe>(model);
      const events = since(model, 0);
      const recent = events.slice(-10);
      const touchedBlocks = new Map<number, { count: number; last: boolean }>();
      for (const event of events) {
        if (event.region !== 0) continue;
        const entry = touchedBlocks.get(event.block) ?? { count: 0, last: false };
        entry.count += 1;
        touchedBlocks.set(event.block, entry);
      }
      if (probe && probe.index >= 0) {
        const entry = touchedBlocks.get(Math.floor(probe.index / model.blockSize));
        if (entry) entry.last = true;
      }

      // Cache slots: the model's Map is insertion-ordered, so the last entry is the most recent.
      const resident = [...(state._cache?.keys() ?? [])];
      const slots: SequenceCell[] = [];
      for (let slot = 0; slot < model.cacheBlocks; slot += 1) {
        const encoded = resident[slot];
        if (encoded === undefined) {
          slots.push({ label: "empty", tone: "dim", sub: `slot ${slot}` });
          continue;
        }
        const block = Math.floor(encoded / 16);
        const region = encoded % 16;
        const isLast = slot === resident.length - 1;
        slots.push({
          label: `b${block}`,
          sub: `slot ${slot}${region > 0 ? ` · r${region}` : ""}`,
          tone: isLast ? "hot" : "good",
          title: isLast ? "most recently used block" : "resident block",
        });
      }

      // The address space: one cell per block, with the number of accesses it absorbed.
      const maxBlock = Math.max(3, ...touchedBlocks.keys(), probe ? Math.floor(Math.max(0, probe.index) / model.blockSize) : 0);
      const blocks: SequenceCell[] = [];
      for (let block = 0; block <= maxBlock; block += 1) {
        const entry = touchedBlocks.get(block);
        blocks.push({
          label: `b${block}`,
          sub: entry ? `${entry.count} touch${entry.count === 1 ? "" : "es"}` : "untouched",
          tone: entry?.last ? "hot" : entry ? "good" : "dim",
        });
      }

      renderSections(host, [
        {
          id: "cache",
          title: `Cache: ${resident.length}/${model.cacheBlocks} slots resident · B=${model.blockSize} elements · M=${model.cacheSize} · ${model.transfers} transfer(s)`,
          render: (body) =>
            renderSequence(body, slots, {
              caption: probe
                ? `last access ${probe.label}: ${probe.hit ? "HIT (no transfer)" : "MISS (one transfer)"} · counter ${probe.transfers}`
                : "run access() to fill the cache",
              maxCells: 32,
            }),
        },
        {
          id: "blocks",
          title: "Address space — one cell per block, hot is the block of the last access",
          render: (body) => renderSequence(body, blocks, { maxCells: 48 }),
        },
        {
          id: "log",
          title: "Access log (most recent last) — miss ⇒ transfer",
          render: (body) => {
            if (recent.length === 0) {
              renderGrid(body, [["—", "no accesses recorded since reset"]], { headers: ["access", "result"] });
              return;
            }
            const rows = recent.map((event: AccessEvent) => [
              `#${event.index} r${event.region}`,
              `block ${event.block}`,
              event.hit ? "hit" : "MISS",
              event.transfer > 0 ? `+${event.transfer}` : "+0",
            ]);
            renderGrid(body, rows, {
              headers: ["index · region", "block", "result", "transfers"],
              alignNumbers: false,
              highlightRows: probe ? [recent.length - 1] : [],
            });
          },
        },
        {
          id: "ledger",
          title: "Model",
          render: (body) =>
            renderGrid(
              body,
              [
                ["block size B", `${model.blockSize} elements`],
                ["cache size M", `${model.cacheSize} elements`],
                ["cache blocks", String(model.cacheBlocks)],
                ["transfers", String(model.transfers)],
                ["accesses recorded", String(events.length)],
              ],
              { headers: ["metric", "value"], alignNumbers: false },
            ),
        },
      ]);
    },
  },

  deriveState: (model): readonly SnapshotField[] => {
    const state = internals(model);
    const resident = state._cache?.size ?? 0;
    const misses = since(model, 0).filter((event) => !event.hit).length;
    return [
      { label: "blockSize (B)", value: String(model.blockSize) },
      { label: "cacheSize (M)", value: String(model.cacheSize) },
      { label: "cacheBlocks", value: `${model.cacheBlocks} (floor(M/B))` },
      { label: "resident", value: `${resident}/${model.cacheBlocks} slots` },
      { label: "transfers", value: String(model.transfers), hint: "cumulative until reset()" },
      { label: "misses in log", value: `${misses} of ${since(model, 0).length} recorded`, hint: "hits are free" },
      { label: "last access", value: getProbe<AccessProbe>(model)?.label ?? "—" },
    ];
  },
});
