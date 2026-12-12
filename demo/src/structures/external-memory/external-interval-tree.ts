/**
 * ExternalIntervalTree — a weight-balanced B-tree over interval endpoints with slab structures.
 *
 * The bars are the real intervals: the adapter enumerates the tree's own index B-list through its
 * leaf chain with the pager's non-counting peek, so the drawing costs no transfers. A stabbing
 * query highlights the intervals that contain the point and the ledger reports the page reads and
 * writes it caused.
 */
import { ExternalIntervalTree, MemoryBlockStore } from "@ds/external-memory/index.ts";
import { defineStructure, arg, optArg } from "../../registry/types.ts";
import type { SnapshotField } from "../../registry/types.ts";
import { renderGrid, renderSequence } from "../../viz/index.ts";
import type { SequenceCell } from "../../viz/index.ts";
import { renderIntervalLine } from "../interval-trees/one-d.ts";
import {
  countersOf,
  deltaCounters,
  getProbe,
  peekEntries,
  renderSections,
  seededOrder,
  setProbe,
} from "./kit.ts";
import type { Counters, ListDesc, PeekList, StoreLike } from "./kit.ts";

const B = 4;
const M = 64;

type Iv = [number, number, number, unknown];

interface ItInternals {
  _pager: { blocks: number; io: { store: StoreLike } };
  _index: PeekList;
  _indexDesc: ListDesc;
  _B: number;
  _live: number;
  _dead: number;
  _root: number;
  _rootLevel: number;
}

interface Probe {
  label: string;
  point?: number;
  delta: Counters;
  hits: number;
}

function internals(tree: ExternalIntervalTree<string>): ItInternals | undefined {
  const view = tree as unknown as ItInternals;
  return view && view._index ? view : undefined;
}

function storeOf(tree: ExternalIntervalTree<string>): StoreLike | undefined {
  return internals(tree)?._pager?.io?.store;
}

function intervalsOf(view: ItInternals): Iv[] {
  const raw = peekEntries(view._index, view._indexDesc) as Iv[];
  return raw.slice().sort((a, b) => a[2] - b[2]);
}

function probeRun<T>(tree: ExternalIntervalTree<string>, label: string, run: () => T, point?: number, hits = 0): T {
  const store = storeOf(tree);
  const before = countersOf(store);
  const value = run();
  setProbe<Probe>(tree, { label, point, delta: deltaCounters(before, countersOf(store)), hits });
  return value;
}

function seedIntervals(seed: number): Array<[number, number, string]> {
  const starts = seededOrder(seed, [0, 1, 2, 3, 4, 5, 6, 7, 8, 9], 8);
  return starts.map((start, index) => [start, start + 1 + (start % 4), `i${index}`] as [number, number, string]);
}

export const externalIntervalTree = defineStructure<ExternalIntervalTree<string>>({
  meta: {
    id: "external-interval-tree",
    name: "ExternalIntervalTree",
    module: "external-memory",
    phase: 7,
    family: "External-memory interval index",
    summary:
      "A weight-balanced B-tree over interval endpoints, with each node's intervals split into left-of, right-of and spanning slabs, so a stabbing query reports all k intervals containing a point in O(log_B n + k/B) block transfers.",
    useCases:
      "Reach for it when an interval index outgrows memory: firewall and IP-range lookup tables, calendar and scheduling conflict checks over years of bookings, genomics feature tracks, and time-series retention rules all ask the same stabbing question against millions of intervals. The external layout matters because the alternative — a centered interval tree in RAM — dies once the intervals and their values exceed the heap, and rebuilding it on startup is not acceptable for a service. Against a segment tree over compressed coordinates it uses space O(n/B) rather than O(n) nodes over the coordinate range, which matters when coordinates are sparse. Against simply sorting by start and scanning, it turns an O(n) scan into O(log_B n + k/B) page reads, which is the whole point when n is a billion. The trade-off is update cost and complexity: inserts trigger weight-balanced splits and slab rebuilds, and deletes tombstone until a rebuild, so a static interval set is still better served by a sorted array and a binary search.",
    complexity: [
      { operation: "stab(point)", bound: "O(log_B n + k/B) transfers", note: "k = reported intervals; one page read per level plus the slabs' pages" },
      { operation: "insert(lo, hi, value)", bound: "O(log_B n) amortized", note: "weight-balanced split, plus slab placement" },
      { operation: "delete(lo, hi, value?)", bound: "O(log_B n) amortized", note: "tombstones until dead > live, then a rebuild" },
      { operation: "space", bound: "O(n/B) blocks", note: "each node's intervals live in left/right/slab sublists" },
      { operation: "validate", bound: "O(n/B) transfers", note: "walks the pages with the non-counting peek" },
    ],
    caveats: [
      "Requires M ≥ 2B and an encodable value; the store encodes endpoints and values into blocks of B.",
      "Deletes are tombstoned and only compacted when dead entries outnumber live ones, so memory can grow between rebuilds.",
      "Results of `stab` are in insertion order, which is a documented convenience, not the tree's traversal order.",
      "The page enumerates the index B-list through its real leaf chain with the pager's `peek`, so what you see costs no transfers — but leaf membership of the *slab* pages is not part of that chain.",
      "Coordinates must be finite and lo ≤ hi; the constructor validates every insert.",
    ],
    tags: ["external memory", "interval tree", "stabbing query", "B-tree", "I/O", "block store"],
  },

  factory: {
    create: (ctx) => {
      const store = new MemoryBlockStore({ blockSize: B, memorySize: M });
      const tree = new ExternalIntervalTree<string>({ store });
      for (const [lo, hi, value] of seedIntervals(ctx.seed)) tree.insert(lo, hi, value);
      setProbe<Probe>(tree, { label: "seeded", delta: { pages: 0, reads: 0, writes: 0, transfers: 0 }, hits: 0 });
      return tree;
    },
    initialState:
      "Eight seeded intervals [lo, hi] inserted in a seeded order, drawn in insertion order. Run stab(p) with a point such as 3 to see which intervals contain it, and watch the page-read delta in the ledger.",
  },

  methods: [
    { name: "size", signature: "get size(): number", doc: "Number of live intervals.", invoke: (tree) => tree.size, resultKind: "number" },
    {
      name: "insert",
      signature: "insert(lo: number, hi: number, value: T): void",
      doc: "Inserts the closed interval [lo, hi] with a value.",
      mutates: true,
      params: [
        { name: "lo", type: "number", required: true, kind: "number" },
        { name: "hi", type: "number", required: true, kind: "number" },
        { name: "value", type: "T", required: true, kind: "value" },
      ],
      invoke: (tree, args) =>
        probeRun(tree, `insert(${String(args[0])}, ${String(args[1])})`, () =>
          tree.insert(arg<number>(args, 0, "lo"), arg<number>(args, 1, "hi"), arg<unknown>(args, 2, "value") as string),
        ),
      resultKind: "void",
      formatResult: (_value, tree) => `inserted — size ${tree.size}`,
    },
    {
      name: "delete",
      signature: "delete(lo: number, hi: number, value?: T): boolean",
      doc: "Removes the earliest interval with these endpoints (and this value, when given).",
      mutates: true,
      params: [
        { name: "lo", type: "number", required: true, kind: "number" },
        { name: "hi", type: "number", required: true, kind: "number" },
        { name: "value", type: "T | undefined", required: false, kind: "value" },
      ],
      invoke: (tree, args) =>
        probeRun(tree, `delete(${String(args[0])}, ${String(args[1])})`, () =>
          tree.delete(arg<number>(args, 0, "lo"), arg<number>(args, 1, "hi"), optArg<unknown>(args, 2) as string | undefined),
        ),
      resultKind: "boolean",
    },
    {
      name: "stab",
      signature: "stab(point: number): T[]",
      doc: "Values of every closed interval containing `point`, in insertion order.",
      params: [{ name: "point", type: "number", required: true, kind: "number" }],
      invoke: (tree, args) => {
        const point = arg<number>(args, 0, "point");
        let hits = 0;
        const value = probeRun(tree, `stab(${point})`, () => {
          const result = tree.stab(point);
          hits = result.length;
          return result;
        }, point);
        const probe = getProbe<Probe>(tree);
        if (probe) setProbe<Probe>(tree, { ...probe, hits });
        return value;
      },
      resultKind: "list",
    },
    {
      name: "validate",
      signature: "validate(): true | string",
      doc: "Walks the live tree and checks bounds, separation and slab membership.",
      mutates: true,
      invoke: (tree) => probeRun(tree, "validate()", () => tree.validate()),
      resultKind: "auto",
    },
  ],

  visualizer: {
    view: "Interval bars + stabbing query + page ledger",
    note:
      "The bars are the real stored intervals, enumerated from the tree's own index B-list through its leaf chain with the pager's non-counting `peek` (so drawing adds no transfers) and sorted by their insertion serial. Page counts are the pager's real owned-block count; the per-leaf grouping inside the slabs is not part of that chain, so it is not drawn — the ledger reports entries-per-owned-page instead, which is the honest occupancy number.",
    render(host, tree) {
      const view = internals(tree);
      const probe = getProbe<Probe>(tree);
      const counters = countersOf(storeOf(tree));
      if (!view) {
        renderSections(host, [
          {
            id: "fallback",
            title: "Index not readable — size only",
            render: (body) => renderGrid(body, [["size", String(tree.size)]], { headers: ["metric", "value"], alignNumbers: false }),
          },
        ]);
        return;
      }
      const intervals = intervalsOf(view);
      const point = probe?.point;
      const hitValues = new Set<string>();
      if (point !== undefined) {
        for (const [, , , value] of intervals) {
          if (typeof value === "string") hitValues.add(value);
        }
      }
      const bars = intervals.map(([lo, hi, , value], index) => ({
        lo,
        hi,
        label: String(value),
        row: index,
        tone: (point !== undefined && lo <= point && point <= hi ? "hot" : "normal") as "hot" | "normal",
        title: `[${lo}, ${hi}] ${String(value)}`,
      }));
      const cells: SequenceCell[] = intervals.map(([lo, hi, seq, value]) => ({
        label: `[${lo},${hi}]`,
        sub: String(value),
        tone: point !== undefined && lo <= point && point <= hi ? "hot" : "normal",
        title: `insertion #${seq}`,
      }));
      const pages = view._pager.blocks;
      const occupancy = pages > 0 ? (view._live / (pages * view._B)) * 100 : 0;
      renderSections(host, [
        {
          id: "bars",
          title: `Intervals on the number line — ${intervals.length} live, B=${view._B}${point !== undefined ? `, stabbing at ${point} (${probe?.hits ?? 0} hit(s))` : ""}`,
          render: (body) =>
            renderIntervalLine(body, {
              caption:
                point !== undefined
                  ? `stab(${point}) touched ${probe?.delta.reads ?? 0} page read(s) and ${probe?.delta.writes ?? 0} write(s); hot bars contain the point`
                  : "run stab(point) to highlight the intervals that contain it",
              bars,
              markers: point !== undefined ? [{ at: point, label: `p=${point}`, tone: "hot" }] : [],
              emptyLabel: "no intervals",
            }),
        },
        {
          id: "order",
          title: "Insertion order (the order stab reports)",
          render: (body) => renderSequence(body, cells, { maxCells: 40, indices: false }),
        },
        {
          id: "pages",
          title: "Pages",
          render: (body) =>
            renderGrid(
              body,
              [
                ["entries", String(view._live)],
                ["blocks owned by the pager", String(pages)],
                ["entries per owned page / B", `${occupancy.toFixed(1)}%`],
                ["page reads / writes", `${counters.reads} / ${counters.writes}`],
                ["block transfers", String(counters.transfers)],
                ["last stab", probe?.point !== undefined ? `${probe.label} → ${probe.hits} hit(s), ${probe.delta.reads}r/${probe.delta.writes}w` : "—"],
              ],
              { headers: ["metric", "value"], alignNumbers: false },
            ),
        },
      ]);
      void hitValues;
    },
  },

  deriveState: (tree): readonly SnapshotField[] => {
    const view = internals(tree);
    const counters = countersOf(storeOf(tree));
    const probe = getProbe<Probe>(tree);
    return [
      { label: "size", value: String(tree.size) },
      { label: "B", value: String(view?._B ?? B) },
      { label: "pages owned", value: String(view?._pager.blocks ?? 0) },
      { label: "page reads / writes", value: `${counters.reads} / ${counters.writes}` },
      { label: "live / dead", value: `${view?._live ?? 0} / ${view?._dead ?? 0}`, hint: "deletes tombstone until a rebuild" },
      { label: "last stab", value: probe?.point !== undefined ? `p=${probe.point} → ${probe.hits} hit(s)` : "—" },
    ];
  },
});
