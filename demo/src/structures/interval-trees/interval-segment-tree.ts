/**
 * PHASE 6 — IntervalSegmentTree adapter (Part 17, id `interval-segment-tree`).
 *
 * This is the coordinate-compressed interval tree: every interval is decomposed into canonical
 * segment-tree nodes over the elementary cells between sorted coordinates. The page draws the
 * decomposition itself — the query interval is split into the canonical nodes the library stores it
 * in, and the table lists exactly which intervals live at each of those nodes (read from the live
 * private `_tree` array).
 */
import { IntervalSegmentTree } from "@ds/interval-trees/index.ts";
import { arg, defineStructure, optArg } from "../../registry/types.ts";
import { labelOf } from "../../viz/index.ts";
import { mulberry32 } from "../spatial/spatial-viz.ts";
import {
  createQueryMemory,
  formatInterval,
  formatValues,
  intervalParam,
  labels,
  liveEntries,
  numberParam,
  trimNumber,
  valueParam,
} from "./shared.ts";
import type { Interval } from "./shared.ts";
import { renderCells, renderIntervalLine, subHost } from "./one-d.ts";

const COORDINATES: readonly number[] = [0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20];
const SEED_COUNT = 10;

interface EntryView {
  interval: Interval;
  value: unknown;
  seq: number;
  active: boolean;
}

interface TreeView {
  _coordinates?: number[];
  _tree?: EntryView[][];
}

function internals(tree: IntervalSegmentTree<unknown>): { coordinates: number[]; nodes: EntryView[][] } {
  const view = tree as unknown as TreeView;
  const coordinates = Array.isArray(view._coordinates) ? view._coordinates : [];
  const nodes = Array.isArray(view._tree) ? view._tree : [];
  return { coordinates, nodes: nodes.map((list) => (Array.isArray(list) ? list.filter((entry) => entry.active) : [])) };
}

function cellsOf(coordinates: readonly number[]): number {
  return Math.max(0, coordinates.length - 1);
}

/** Canonical node ids for the closed cell range `[loCell, hiCell]`, mirroring the library. */
function canonicalNodes(cells: number, loCell: number, hiCell: number): number[] {
  const found: number[] = [];
  if (cells <= 0) return found;
  const visit = (node: number, left: number, right: number): void => {
    if (loCell <= left && right <= hiCell) {
      found.push(node);
      return;
    }
    const mid = (left + right) >> 1;
    if (loCell <= mid) visit(node * 2, left, mid);
    if (hiCell > mid) visit(node * 2 + 1, mid + 1, right);
  };
  visit(1, 0, cells - 1);
  return found;
}

function upperBound(coordinates: readonly number[], value: number): number {
  let lo = 0;
  let hi = coordinates.length;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if ((coordinates[mid] as number) <= value) lo = mid + 1;
    else hi = mid;
  }
  return lo;
}

/** Cell range covered by a node id, or null when the id is outside the tree. */
function nodeRange(node: number, cells: number): { left: number; right: number } | null {
  if (cells <= 0) return null;
  let found: { left: number; right: number } | null = null;
  const walk = (index: number, left: number, right: number): void => {
    if (found !== null) return;
    if (index === node) {
      found = { left, right };
      return;
    }
    // Heap ids grow with depth, so a smaller id cannot contain `node`.
    if (left === right || node < index * 2) return;
    const mid = (left + right) >> 1;
    walk(index * 2, left, mid);
    walk(index * 2 + 1, mid + 1, right);
  };
  walk(1, 0, cells - 1);
  return found;
}

type IstQuery =
  | { kind: "stab"; point: number; hits: unknown[]; nodes: number[] }
  | { kind: "overlap"; lo: number; hi: number; hits: unknown[]; nodes: number[] }
  | { kind: "enclosing"; point: number; hits: unknown[] };

const queryMemory = createQueryMemory<IstQuery>();

function describe(query: IstQuery | undefined): string {
  if (query === undefined) return "no query yet";
  switch (query.kind) {
    case "stab":
      return `stab(${trimNumber(query.point)}) → ${query.hits.length} hit${query.hits.length === 1 ? "" : "s"}`;
    case "overlap":
      return `overlap([${trimNumber(query.lo)}, ${trimNumber(query.hi)}]) → ${query.hits.length} hit${query.hits.length === 1 ? "" : "s"}`;
    case "enclosing":
      return `enclosing(${trimNumber(query.point)}) → ${query.hits.length} hit${query.hits.length === 1 ? "" : "s"}`;
  }
}

const pointParam = numberParam("point", "number", "Point on the coordinate line; must lie within the coordinates to report anything.", {
  integer: false,
  placeholder: "7",
});

export const intervalSegmentTree = defineStructure<IntervalSegmentTree<unknown>>({
  meta: {
    id: "interval-segment-tree",
    name: "IntervalSegmentTree",
    module: "interval-trees",
    phase: 6,
    family: "Coordinate-compressed interval index",
    summary:
      "The classic (Bentley) segment tree over the elementary cells between a fixed set of coordinates: each interval is stored at the O(log m) canonical nodes that cover it, so a stabbing query reads the lists on one root-to-leaf path. Best at stabbing queries when every endpoint lies on a known grid.",
    useCases:
      "Niche: as a standalone index it only fits when every interval endpoint comes from a small, fixed coordinate set known up front — time slots on a 15-minute grid, channel numbers, or a coordinate-compressed batch in an offline sweep. Its real home is as a building block inside sweep-line algorithms (rectangle union area, rectangle stabbing, counting), usually with counts or aggregates per node rather than full lists. Compared with the augmented interval tree it gives O(log m + k) stabbing and O(log m) insert/delete, but it stores each interval up to O(log m) times and rejects any endpoint off the grid. This implementation answers overlap() and enclosing() with a linear scan, so use AugmentedIntervalTree (dynamic) or CenteredIntervalTree (static) for general interval workloads.",
    complexity: [
      { operation: "construct (m coordinates)", bound: "O(m log m)", note: "sorts and deduplicates the coordinates; a 4m+4 node array of empty lists" },
      { operation: "insert", bound: "O(log m)", note: "≤ 2 log m canonical nodes, one list append each" },
      { operation: "delete", bound: "O(log m) expected", note: "swap-removes the entry from each canonical node by its recorded slot" },
      { operation: "stab(point)", bound: "O(log m + k) + O(k log k)", note: "one root-to-leaf path (two on an exact coordinate) plus the point bucket; sorted into insertion order" },
      { operation: "overlap(interval)", bound: "O(n)", note: "linear scan over the stored entries" },
      { operation: "enclosing(point)", bound: "O(n)", note: "linear scan, strict containment" },
      { operation: "size / isEmpty", bound: "O(1)" },
      { operation: "toArray / serialize", bound: "O(n)", note: "insertion order; coordinates are serialized too" },
      { operation: "validate", bound: "O(m + n log m)" },
      { operation: "space", bound: "O(m + n log m)" },
    ],
    caveats: [
      "The coordinate universe is fixed at construction: an interval whose endpoint is not one of the coordinates throws RangeError, so you must know the grid up front. This demo uses the coordinates 0, 2, 4, …, 20.",
      "An interval is stored in up to O(log m) canonical nodes (plus a per-entry slot map), so memory is O(m + n log m) rather than the O(n) of an interval tree.",
      "Intervals are closed and stabbing includes both endpoints; a query exactly on a coordinate reads both adjacent paths and the point bucket so intervals ending there are reported.",
      "Only stab() uses the tree; overlap() and enclosing() scan every stored entry.",
      "delete(interval, value?) removes the earliest active entry with those endpoints (and that value, when given).",
    ],
    tags: ["interval", "segment tree", "coordinate compression", "canonical decomposition", "overlap", "genomics"],
  },

  factory: {
    create: (ctx) => {
      const tree = new IntervalSegmentTree<unknown>(COORDINATES);
      const random = mulberry32(ctx.seed ^ 0x51ed);
      const names = labels(SEED_COUNT);
      const lastCell = COORDINATES.length - 2;
      for (let index = 0; index < SEED_COUNT; index++) {
        const a = Math.floor(random() * lastCell);
        const span = 1 + Math.floor(random() * (lastCell - a));
        const b = Math.min(lastCell, a + span);
        tree.insert(
          { lo: COORDINATES[a] as number, hi: COORDINATES[b] as number },
          names[index] as string,
        );
      }
      const lo = COORDINATES[2] as number;
      const hi = COORDINATES[6] as number;
      const hits = tree.overlap({ lo, hi });
      queryMemory.remember(tree, {
        kind: "overlap",
        lo,
        hi,
        hits,
        nodes: canonicalNodes(cellsOf(COORDINATES), 2, 5),
      });
      return tree;
    },
    initialState:
      "10 seeded intervals snapped to the coordinate grid [0, 2, 4, …, 20], then overlap([4, 12]) so the first paint shows the canonical decomposition (cells 2–5) that the query reads.",
  },

  methods: [
    {
      name: "insert",
      signature: "insert(interval: Interval, value: T): void",
      doc: "Store a closed interval whose endpoints are both on the coordinate grid; it is decomposed into canonical nodes.",
      params: [
        intervalParam("interval", "Closed interval; both endpoints must be one of the tree's coordinates."),
        valueParam(),
      ],
      invoke: (tree, args) => {
        const result = tree.insert(arg(args, 0, "interval"), arg(args, 1, "value"));
        queryMemory.remember(tree, undefined);
        return result;
      },
      resultKind: "void",
      mutates: true,
    },
    {
      name: "delete",
      signature: "delete(interval: Interval, value?: T): boolean",
      doc: "Remove the earliest active entry with these endpoints (and this value when supplied).",
      params: [
        intervalParam("interval", "Endpoints of the entry to remove; must be on the grid."),
        {
          name: "value",
          type: "T",
          required: false,
          kind: "value",
          placeholder: "(optional)",
          description: "When given, only that exact value is removed.",
        },
      ],
      invoke: (tree, args) => {
        const result = tree.delete(arg(args, 0, "interval"), optArg(args, 1));
        queryMemory.remember(tree, undefined);
        return result;
      },
      resultKind: "boolean",
      mutates: true,
    },
    {
      name: "stab",
      signature: "stab(point: number): T[]",
      doc: "Report every interval containing the point; walks the path to the point's cell plus the coordinate bucket when the point lands exactly on a coordinate.",
      params: [pointParam],
      invoke: (tree, args) => {
        const point = arg<number>(args, 0, "point");
        const hits = tree.stab(point);
        const { coordinates } = internals(tree);
        const cells = cellsOf(coordinates);
        const index = upperBound(coordinates, point) - 1;
        const nodes: number[] = [];
        if (cells > 0 && index >= 0) {
          const leaf = Math.min(index, cells - 1);
          collectPathNodes(1, 0, cells - 1, leaf, nodes);
          if (index > 0 && coordinates[index] === point) {
            collectPathNodes(1, 0, cells - 1, Math.min(index - 1, cells - 1), nodes);
          }
        }
        queryMemory.remember(tree, { kind: "stab", point, hits, nodes });
        return hits;
      },
      resultKind: "list",
      formatResult: (value) => formatValues(value),
    },
    {
      name: "overlap",
      signature: "overlap(interval: Interval): T[]",
      doc: "Report every interval intersecting the query interval, touching endpoints included.",
      params: [intervalParam("interval", "Query interval; overlap is closed.")],
      invoke: (tree, args) => {
        const query = arg<Interval>(args, 0, "interval");
        const hits = tree.overlap(query);
        const { coordinates } = internals(tree);
        const cells = cellsOf(coordinates);
        const loCell = Math.max(0, upperBound(coordinates, query.lo) - 1);
        const hiCell = Math.min(cells - 1, Math.max(loCell, upperBound(coordinates, query.hi) - 1));
        queryMemory.remember(tree, {
          kind: "overlap",
          lo: query.lo,
          hi: query.hi,
          hits,
          nodes: cells > 0 ? canonicalNodes(cells, loCell, hiCell) : [],
        });
        return hits;
      },
      resultKind: "list",
      formatResult: (value) => formatValues(value),
    },
    {
      name: "enclosing",
      signature: "enclosing(point: number): T[]",
      doc: "Report intervals strictly containing the point (lo < point < hi).",
      params: [pointParam],
      invoke: (tree, args) => {
        const point = arg<number>(args, 0, "point");
        const hits = tree.enclosing(point);
        queryMemory.remember(tree, { kind: "enclosing", point, hits });
        return hits;
      },
      resultKind: "list",
      formatResult: (value) => formatValues(value),
    },
    {
      name: "size",
      signature: "get size(): number",
      doc: "Number of live intervals.",
      invoke: (tree) => tree.size,
      resultKind: "number",
    },
    {
      name: "isEmpty",
      signature: "isEmpty(): boolean",
      doc: "True when the index holds no intervals.",
      invoke: (tree) => tree.isEmpty(),
      resultKind: "boolean",
    },
    {
      name: "clear",
      signature: "clear(): void",
      doc: "Discard every interval and reset the canonical nodes.",
      invoke: (tree) => {
        const result = tree.clear();
        queryMemory.remember(tree, undefined);
        return result;
      },
      resultKind: "void",
      mutates: true,
    },
    {
      name: "toArray",
      signature: "toArray(): [Interval, T][]",
      doc: "Copy the live `[interval, value]` pairs in insertion order.",
      invoke: (tree) => tree.toArray(),
      resultKind: "entries",
    },
    {
      name: "serialize",
      signature: "serialize(): string",
      doc: "Emit the JSON record, including the coordinate grid, that static deserialize() reads back.",
      invoke: (tree) => tree.serialize(),
      resultKind: "string",
    },
    {
      name: "validate",
      signature: "validate(): true | string",
      doc: "Check the coordinates, the canonical-node placement and every stored interval.",
      invoke: (tree) => tree.validate(),
    },
    {
      name: "[Symbol.iterator]()",
      signature: "[Symbol.iterator](): IterableIterator<[Interval, T]>",
      doc: "Iterate a snapshot of the pairs in insertion order.",
      invoke: (tree) => tree[Symbol.iterator](),
      resultKind: "iterator",
    },
  ],

  statics: [
    {
      name: "deserialize",
      signature: "static deserialize<T>(json: unknown): IntervalSegmentTree<T>",
      doc: "Rebuild from a serialized record; the coordinates are read back from the payload.",
      params: [
        {
          name: "json",
          type: "string | object",
          required: true,
          kind: "json",
          placeholder: '{"type":"IntervalSegmentTree","version":1,"coordinates":[0,2,4],"entries":[...]}',
          description: "Serialized IntervalSegmentTree record.",
        },
      ],
      invoke: (args) => IntervalSegmentTree.deserialize(args[0]),
      returnsInstance: true,
    },
  ],

  visualizer: {
    view: "Canonical decomposition",
    note: "Real structure: coordinate grid and node buckets are read from the live private `_coordinates` / `_tree` arrays. Canonical nodes are recomputed with the library's own decomposition rule so the brackets match the nodes it stored the query in; results are the library's return value.",
    render(host, tree) {
      host.replaceChildren();
      const { coordinates, nodes } = internals(tree);
      const cells = cellsOf(coordinates);
      const entries = liveEntries(tree);
      const query = entries.length === 0 ? undefined : queryMemory.recall(tree);
      const hitLabels = new Set((query?.hits ?? []).map((value) => labelOf(value)));
      const ordered = [...entries].sort((a, b) => a.interval.lo - b.interval.lo || a.seq - b.seq);

      const canonical = new Set(query !== undefined && "nodes" in query ? query.nodes : []);
      const brackets =
        query !== undefined && query.kind === "overlap" && cells > 0
          ? [...canonical].map((node, index) => {
              const range = nodeRange(node, cells);
              return {
                lo: coordinates[range?.left ?? 0] as number,
                hi: coordinates[(range?.right ?? 0) + 1] as number,
                label: `n${node} · ${(nodes[node] ?? []).length}`,
                tone: "hot" as const,
                row: index % 2,
              };
            })
          : [];

      const lineHost = subHost(host);
      renderIntervalLine(lineHost, {
        caption:
          entries.length === 0
            ? "interval segment tree · empty"
            : `interval segment tree · ${tree.size} interval${tree.size === 1 ? "" : "s"} · ${coordinates.length} coordinates · ${cells} cells · ${describe(query)}${query !== undefined && query.kind === "overlap" ? ` · ${canonical.size} canonical nodes` : ""}`,
        min: coordinates.length > 0 ? (coordinates[0] as number) : 0,
        max: coordinates.length > 0 ? (coordinates[coordinates.length - 1] as number) : 1,
        bars: ordered.map((entry, row) => ({
          lo: entry.interval.lo,
          hi: entry.interval.hi,
          label: labelOf(entry.value),
          row,
          tone: hitLabels.has(labelOf(entry.value)) ? ("good" as const) : ("normal" as const),
          title: `${labelOf(entry.value)} ${formatInterval(entry.interval)}`,
        })),
        markers:
          query !== undefined && (query.kind === "stab" || query.kind === "enclosing")
            ? [{ at: query.point, label: `q=${trimNumber(query.point)}`, tone: "hot" as const }]
            : [],
        brackets,
        emptyLabel: "empty interval segment tree — insert a coordinate-aligned interval",
        minWidth: 660,
      });

      // Coordinate grid under the bars, so the cells the decomposition indexes are visible.
      const gridHost = subHost(host);
      renderCells(gridHost, {
        caption: `elementary cells (cell i spans coordinates[i]..coordinates[i+1])${query !== undefined && query.kind === "overlap" ? " · highlighted cells are covered by the query interval" : ""}`,
        rows: [
          {
            label: "cell",
            cells: Array.from({ length: cells }, (_unused, index) => ({
              text: `${trimNumber(coordinates[index] as number)}–${trimNumber(coordinates[index + 1] as number)}`,
              tone:
                query !== undefined && query.kind === "overlap" && (coordinates[index] as number) >= query.lo && (coordinates[index + 1] as number) <= query.hi
                  ? ("hot" as const)
                  : ("normal" as const),
            })),
          },
        ],
        minWidth: 620,
      });

      if (nodes.length === 0) return;
      const tableHost = subHost(host);
      const rows: Array<{ label: string; cells: Array<{ text: string; tone?: "normal" | "hot" | "good" | "dim" }> }> = [];
      for (let node = 1; node < nodes.length; node++) {
        const list = nodes[node] ?? [];
        if (list.length === 0) continue;
        const range = nodeRange(node, cells);
        rows.push({
          label: `n${node}`,
          cells: [
            { text: range === null ? "—" : `[${trimNumber(coordinates[range.left] as number)}, ${trimNumber(coordinates[range.right + 1] as number)}]`, tone: canonical.has(node) ? "hot" : "normal" },
            { text: list.map((entry) => labelOf(entry.value)).join(","), tone: canonical.has(node) ? "hot" : "normal" },
            { text: formatInterval(list[0]?.interval ?? { lo: 0, hi: 0 }) },
          ],
        });
      }
      renderCells(tableHost, {
        caption:
          "canonical nodes that hold at least one interval · a query reads only O(log m) of them; `n5`-style labels are the node ids in the live 4m+4 array",
        rows,
        colLabels: ["span", "intervals", "first interval"],
        emptyLabel: "no canonical node holds an interval yet",
        minWidth: 480,
      });
    },
    dispose(host) {
      host.replaceChildren();
    },
  },

  deriveState: (tree) => {
    const { coordinates, nodes } = internals(tree);
    const query = queryMemory.recall(tree);
    const occupied = nodes.filter((list) => list.length > 0).length;
    return [
      { label: "size", value: String(tree.size) },
      { label: "coordinates", value: String(coordinates.length) },
      { label: "cells", value: String(cellsOf(coordinates)), hint: "elementary intervals between adjacent coordinates" },
      { label: "occupied nodes", value: String(occupied), hint: "canonical nodes holding at least one interval" },
      { label: "last query", value: describe(query), hint: query === undefined ? "no query yet" : `${query.hits.length} result(s) highlighted` },
    ];
  },
});

function collectPathNodes(node: number, left: number, right: number, leaf: number, out: number[]): void {
  out.push(node);
  if (left === right) return;
  const mid = (left + right) >> 1;
  if (leaf <= mid) collectPathNodes(node * 2, left, mid, leaf, out);
  else collectPathNodes(node * 2 + 1, mid + 1, right, leaf, out);
}
