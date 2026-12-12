/**
 * ExternalPrioritySearchTree — a weight-balanced base tree over x, with a min-y Y-set per node.
 *
 * Points come from the tree's own index B-list (peeked through its leaf chain), so the drawing is
 * the real x-ordered content and costs no transfers. The Y-set table is read from the root record
 * with the pager's non-counting peek: each row is a child, its x range, the lowest y stored in its
 * Y-set and how many points are stored below it — the structure's whole invariant.
 */
import { ExternalPrioritySearchTree, MemoryBlockStore } from "@ds/external-memory/index.ts";
import { defineStructure, arg } from "../../registry/types.ts";
import type { SnapshotField } from "../../registry/types.ts";
import { labelOf, renderGrid, renderSequence } from "../../viz/index.ts";
import type { SequenceCell } from "../../viz/index.ts";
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

type Pt = [number, number, number, unknown];

interface Kid {
  id: number;
  sep: number[];
  ycount: number;
  ymin: number[];
  ymax: number[];
  below: number;
}

interface Inner {
  kids: Kid[];
  level: number;
}

interface PstInternals {
  _pager: { blocks: number; io: { store: StoreLike } };
  _index: PeekList;
  _indexDesc: ListDesc;
  _readInner: (id: number, level: number, peek?: boolean) => Inner;
  _B: number;
  _live: number;
  _dead: number;
  _root: number;
  _rootLevel: number;
}

interface Probe {
  label: string;
  window?: [number, number, number];
  delta: Counters;
  hits: number;
}

function internals(tree: ExternalPrioritySearchTree<string>): PstInternals | undefined {
  const view = tree as unknown as PstInternals;
  return view && view._index ? view : undefined;
}

function storeOf(tree: ExternalPrioritySearchTree<string>): StoreLike | undefined {
  return internals(tree)?._pager?.io?.store;
}

function pointsOf(view: PstInternals): Pt[] {
  const raw = peekEntries(view._index, view._indexDesc) as Pt[];
  return raw.slice().sort((a, b) => a[0] - b[0] || a[1] - b[1] || a[2] - b[2]);
}

function probeRun<T>(tree: ExternalPrioritySearchTree<string>, label: string, run: () => T, window?: [number, number, number], hits = 0): T {
  const store = storeOf(tree);
  const before = countersOf(store);
  const value = run();
  setProbe<Probe>(tree, { label, window, delta: deltaCounters(before, countersOf(store)), hits });
  return value;
}

function seedPoints(seed: number): Array<[number, number, string]> {
  const xs = seededOrder(seed, [1, 2, 3, 4, 5, 6, 7, 8, 9], 9);
  const ys = seededOrder(seed + 7, [2, 9, 4, 12, 6, 1, 8, 3, 11], 9);
  return xs.map((x, index) => [x, ys[index], `p${x}`] as [number, number, string]);
}

export const externalPrioritySearchTree = defineStructure<ExternalPrioritySearchTree<string>>({
  meta: {
    id: "external-priority-search-tree",
    name: "ExternalPrioritySearchTree",
    module: "external-memory",
    phase: 7,
    family: "External-memory three-sided query index",
    summary:
      "Arge–Samoladas–Vitter's external priority search tree: an x-ordered weight-balanced B-tree whose nodes keep a Y-set of the lowest-y points below each child, answering xMin ≤ x ≤ xMax, y ≤ yMax in O(log_B n + k/B) transfers.",
    useCases:
      "The three-sided query is the workhorse of spatial and temporal reporting: 'all sensors in this longitude band reporting below this battery level', 'all flights in this time window under this altitude', 'all products in this price band with stock below a threshold'. When the point set is too large for memory, this is the structure that answers it with a logarithmic number of page reads instead of scanning every block, because the Y-sets let it skip a whole subtree as soon as its minimum y is above the limit. Against an R-tree it has a worst-case I/O guarantee on this specific query shape rather than a heuristic, and against a range tree with a priority search tree at every node it uses only one Y-set per node, so it fits the block budget. The trade-off is narrowness: it handles three-sided queries only, so four-sided rectangles, nearest neighbours or arbitrary polygons need another index, and the Y-set sweeps make updates heavier than a plain B-tree insert.",
    complexity: [
      { operation: "query3Sided(xMin, xMax, yMax)", bound: "O(log_B n + k/B) transfers", note: "Y-sets report B points per internal node, so the two boundary paths dominate" },
      { operation: "insert(x, y, value)", bound: "O(log_B n) amortized", note: "weight-balanced split plus Y-set sweep updates" },
      { operation: "delete(x, y)", bound: "O(log_B n) amortized", note: "retires the earliest matching insertion; tombstones until a rebuild" },
      { operation: "space", bound: "O(n/B) blocks", note: "one Y-set block per child plus the base-tree pages" },
      { operation: "Y-set", bound: "at most B points", note: "the B lowest-y points of the child's subtree that are not stored higher" },
    ],
    caveats: [
      "Three-sided only: xMin ≤ x ≤ xMax and y ≤ yMax. It cannot answer yMin bounds or four-sided rectangles without extra work.",
      "Duplicate points are allowed, and delete retires the earliest matching insertion — not necessarily the one you meant.",
      "Requires M ≥ 2B; coordinates must be finite and values encodable.",
      "The Y-set table on the page is the root's view only; deeper nodes have their own Y-sets, and their pages are not enumerated.",
      "Deletes tombstone until dead entries outnumber live ones, so the page count can stay high after many deletes.",
    ],
    tags: ["external memory", "priority search tree", "three-sided query", "Y-set", "I/O", "spatial"],
  },

  factory: {
    create: (ctx) => {
      const store = new MemoryBlockStore({ blockSize: B, memorySize: M });
      const tree = new ExternalPrioritySearchTree<string>({ store });
      for (const [x, y, value] of seedPoints(ctx.seed)) tree.insert(x, y, value);
      setProbe<Probe>(tree, { label: "seeded", delta: { pages: 0, reads: 0, writes: 0, transfers: 0 }, hits: 0 });
      return tree;
    },
    initialState:
      "Nine seeded points (x, y) in a B=4, M=64 tree. The strip is x-ordered — the base tree's leaf order — and the table below it is the root's Y-set per child with its x range and lowest y. Run query3Sided(3, 8, 6) to highlight the points in the window.",
  },

  methods: [
    { name: "size", signature: "get size(): number", doc: "Number of live points.", invoke: (tree) => tree.size, resultKind: "number" },
    {
      name: "insert",
      signature: "insert(x: number, y: number, value: T): void",
      doc: "Inserts the point (x, y) with a value.",
      mutates: true,
      params: [
        { name: "x", type: "number", required: true, kind: "number" },
        { name: "y", type: "number", required: true, kind: "number" },
        { name: "value", type: "T", required: true, kind: "value" },
      ],
      invoke: (tree, args) =>
        probeRun(tree, `insert(${String(args[0])}, ${String(args[1])})`, () =>
          tree.insert(arg<number>(args, 0, "x"), arg<number>(args, 1, "y"), arg<unknown>(args, 2, "value") as string),
        ),
      resultKind: "void",
      formatResult: (_value, tree) => `inserted — size ${tree.size}`,
    },
    {
      name: "delete",
      signature: "delete(x: number, y: number): boolean",
      doc: "Removes the earliest point with these coordinates.",
      mutates: true,
      params: [
        { name: "x", type: "number", required: true, kind: "number" },
        { name: "y", type: "number", required: true, kind: "number" },
      ],
      invoke: (tree, args) =>
        probeRun(tree, `delete(${String(args[0])}, ${String(args[1])})`, () =>
          tree.delete(arg<number>(args, 0, "x"), arg<number>(args, 1, "y")),
        ),
      resultKind: "boolean",
    },
    {
      name: "query3Sided",
      signature: "query3Sided(xMin, xMax, yMax): T[]",
      doc: "Values with xMin ≤ x ≤ xMax and y ≤ yMax, in insertion order.",
      params: [
        { name: "xMin", type: "number", required: true, kind: "number" },
        { name: "xMax", type: "number", required: true, kind: "number" },
        { name: "yMax", type: "number", required: true, kind: "number" },
      ],
      invoke: (tree, args) => {
        const xMin = arg<number>(args, 0, "xMin");
        const xMax = arg<number>(args, 1, "xMax");
        const yMax = arg<number>(args, 2, "yMax");
        let hits = 0;
        const value = probeRun(tree, `query3Sided(${xMin}, ${xMax}, ${yMax})`, () => {
          const result = tree.query3Sided(xMin, xMax, yMax);
          hits = result.length;
          return result;
        }, [xMin, xMax, yMax]);
        const probe = getProbe<Probe>(tree);
        if (probe) setProbe<Probe>(tree, { ...probe, hits });
        return value;
      },
      resultKind: "list",
    },
    {
      name: "validate",
      signature: "validate(): true | string",
      doc: "Walks the tree and checks separation, Y-sets and the size count.",
      mutates: true,
      invoke: (tree) => probeRun(tree, "validate()", () => tree.validate()),
      resultKind: "auto",
    },
  ],

  visualizer: {
    view: "x-ordered points + root Y-sets + I/O",
    note:
      "The points are the real x-ordered contents of the tree's index B-list, peeked through its leaf chain so drawing costs no transfers. The Y-set table is read from the live root record with the pager's non-counting peek; deeper Y-sets exist but are not enumerated here. Query cost is the MemoryBlockStore's real read/write delta around the call.",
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
      const points = pointsOf(view);
      const window = probe?.window;
      const inWindow = (point: Pt): boolean =>
        window !== undefined && point[0] >= window[0] && point[0] <= window[1] && point[1] <= window[2];
      const cells: SequenceCell[] = points.map(([x, y, , value]) => ({
        label: `(${x}, ${y})`,
        sub: String(value),
        tone: window !== undefined && inWindow([x, y, 0, value]) ? "hot" : "normal",
      }));
      let kidRows: string[][] = [];
      try {
        if (view._root >= 0) {
          const node = view._readInner(view._root, view._rootLevel, true);
          let previous = "−∞";
          kidRows = node.kids.map((kid, index) => {
            const upper = kid.sep?.[0];
            const range = `${previous} … ${upper === undefined ? "∞" : String(upper)}`;
            previous = upper === undefined ? previous : String(upper);
            return [
              String(index),
              range,
              kid.ymin && kid.ymin.length > 0 ? String(kid.ymin[0]) : "—",
              String(kid.ycount),
              String(kid.below),
            ];
          });
        }
      } catch {
        kidRows = [];
      }
      renderSections(host, [
        {
          id: "points",
          title: `x-ordered points — ${points.length} live, B=${view._B}${window ? `, window x∈[${window[0]}, ${window[1]}], y ≤ ${window[2]}` : ""}`,
          render: (body) =>
            renderSequence(body, cells, {
              caption: probe
                ? `${probe.label} → ${probe.hits} hit(s), ${probe.delta.reads} page read(s), ${probe.delta.writes} write(s)`
                : "run query3Sided(xMin, xMax, yMax) to highlight the reported points",
              maxCells: 40,
              indices: false,
            }),
        },
        {
          id: "yset",
          title: "Root Y-sets — the lowest y stored per child, and how much sits below",
          render: (body) => {
            if (kidRows.length === 0) {
              renderGrid(body, [["—", "root is a leaf", "—", "0", "0"]], {
                headers: ["child", "x range", "min y", "Y-set", "below"],
                alignNumbers: false,
              });
              return;
            }
            renderGrid(body, kidRows, {
              headers: ["child", "x range", "min y", "Y-set", "below"],
              alignNumbers: false,
              highlightRows: window
                ? kidRows.map((_, index) => index).filter((index) => index === 0)
                : [],
            });
          },
        },
        {
          id: "io",
          title: "Device",
          render: (body) =>
            renderGrid(
              body,
              [
                ["pages owned", String(view._pager.blocks)],
                ["page reads / writes", `${counters.reads} / ${counters.writes}`],
                ["block transfers", String(counters.transfers)],
                ["live / dead", `${view._live} / ${view._dead}`],
                ["last query", probe ? `${probe.label} → ${probe.hits} hit(s)` : "—"],
                ["last query I/O", probe ? `${probe.delta.reads}r/${probe.delta.writes}w` : "—"],
              ],
              { headers: ["metric", "value"], alignNumbers: false },
            ),
        },
      ]);
      void labelOf;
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
      { label: "live / dead", value: `${view?._live ?? 0} / ${view?._dead ?? 0}` },
      { label: "last query", value: probe?.window ? `${probe.label} → ${probe.hits} hit(s)` : "—" },
    ];
  },
});
