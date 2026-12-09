/**
 * PHASE 6 — CenteredIntervalTree adapter (Part 17, id `centered-interval-tree`).
 *
 * The library exports this class as both `CenteredIntervalTree` and `IntervalTree`; this page is the
 * one place it appears, and the alias is named in the summary/tags so search finds either spelling.
 *
 * The drawing is the real structure: the center strip and per-node sorted lists come from the live
 * private `_root` (a balanced centered tree, rebuilt lazily after mutations), and the highlighted
 * path is the actual root-to-leaf walk that `stab` performs.
 */
import { CenteredIntervalTree } from "@ds/interval-trees/index.ts";
import { arg, defineStructure, optArg } from "../../registry/types.ts";
import { labelOf } from "../../viz/index.ts";
import {
  createQueryMemory,
  formatInterval,
  formatValues,
  intervalParam,
  labels,
  liveEntries,
  numberParam,
  seededIntervals,
  trimNumber,
  valueParam,
} from "./shared.ts";
import type { Interval } from "./shared.ts";
import { renderCells, renderIntervalLine, subHost } from "./one-d.ts";

const SEED_COUNT = 10;
const SEED_MIN = 0;
const SEED_MAX = 20;

interface NodeView {
  center: number;
  byLo: Array<{ interval: Interval; value: unknown; seq: number; active: boolean }>;
  byHi: Array<{ interval: Interval; value: unknown; seq: number; active: boolean }>;
  minLo: number;
  maxHi: number;
  left: NodeView | null;
  right: NodeView | null;
}

function rootOf(tree: CenteredIntervalTree<unknown>): NodeView | null {
  const root = (tree as unknown as { _root?: NodeView | null })._root;
  if (root === null || root === undefined) return null;
  return typeof root === "object" && "center" in root && "left" in root ? root : null;
}

function depthOf(root: NodeView | null): number {
  if (root === null) return 0;
  let best = 0;
  const stack: Array<{ node: NodeView; depth: number }> = [{ node: root, depth: 1 }];
  while (stack.length > 0) {
    const { node, depth } = stack.pop() as { node: NodeView; depth: number };
    best = Math.max(best, depth);
    if (node.left !== null) stack.push({ node: node.left, depth: depth + 1 });
    if (node.right !== null) stack.push({ node: node.right, depth: depth + 1 });
  }
  return best;
}

/** The centers on the stabbing path, mirroring `IntervalTree.stab`'s root-to-leaf walk. */
function stabPath(root: NodeView | null, point: number): number[] {
  const centers: number[] = [];
  let node = root;
  while (node !== null) {
    centers.push(node.center);
    if (point < node.center) node = node.left;
    else if (point > node.center) node = node.right;
    else break;
  }
  return centers;
}

/** Nodes whose subtree bounds intersect the query, mirroring `collectOverlap`'s prune rule. */
function visitedCenters(root: NodeView | null, lo: number, hi: number): Set<number> {
  const visited = new Set<number>();
  const walk = (node: NodeView | null): void => {
    if (node === null || node.maxHi < lo || node.minLo > hi) return;
    visited.add(node.center);
    walk(node.left);
    walk(node.right);
  };
  walk(root);
  return visited;
}

type CenteredQuery =
  | { kind: "stab"; point: number; hits: unknown[]; path: number[] }
  | { kind: "overlap"; lo: number; hi: number; hits: unknown[]; visited: Set<number> }
  | { kind: "enclosing"; point: number; hits: unknown[]; path: number[] };

const queryMemory = createQueryMemory<CenteredQuery>();

function describe(query: CenteredQuery | undefined): string {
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

const pointParam = numberParam("point", "number", "Point on the number line; endpoints count as inside.", {
  integer: false,
  placeholder: "6",
});

export const centeredIntervalTree = defineStructure<CenteredIntervalTree<unknown>>({
  meta: {
    id: "centered-interval-tree",
    name: "CenteredIntervalTree",
    module: "interval-trees",
    phase: 6,
    family: "Centered interval index (static, rebuild-on-write)",
    summary:
      "The Edelsbrunner–McCreight centered interval tree: each interval lives at the highest node whose center it spans, in lists sorted by start and by end, so a stabbing query walks one root-to-leaf path and reads a prefix of each list. Best at static sets queried many times; also exported as `IntervalTree` (same class).",
    useCases:
      "Default choice for a static or read-mostly interval set — a genome annotation set, an archived calendar, a fixed list of retention windows — queried with many stabbing (\"what covers this point\") lookups. Its O(log n + k) stabbing bound beats the augmented tree's O(min(n, k log n)), and each interval is stored once instead of O(log m) times as in a segment tree. The cost is writes: insert/delete only mark the tree dirty and the next query rebuilds it in O(n log n), so for a set that changes between queries use AugmentedIntervalTree. Interval-overlap queries prune by subtree bounds and are typically fast but O(n) in the worst case.",
    complexity: [
      { operation: "build (n inserts)", bound: "O(n log n)", note: "one balanced rebuild, deferred to the first query" },
      { operation: "insert", bound: "O(1) recorded + O(n log n) rebuild", note: "marks dirty; rebuilt on the next query" },
      { operation: "delete", bound: "O(1) expected recorded + rebuild", note: "deletion-index lookup, same lazy invalidation" },
      { operation: "stab(point)", bound: "O(log n + k) + O(k log k)", note: "one path; prefix of byLo or byHi per node; results sorted into insertion order" },
      { operation: "overlap(interval)", bound: "O(n) worst", note: "subtree lo/hi pruning plus byLo/byHi prefixes; usually close to output-sensitive" },
      { operation: "enclosing(point)", bound: "O(log n + k) + O(k log k)", note: "strict containment" },
      { operation: "size / isEmpty", bound: "O(1)" },
      { operation: "toArray / serialize", bound: "O(n)", note: "insertion order" },
      { operation: "validate", bound: "O(n)", note: "entries only while a rebuild is pending" },
    ],
    caveats: [
      "Writes are lazy: insert/delete only mark the tree dirty and the next query pays the full O(n log n) rebuild — do not interleave writes and queries in a hot loop.",
      "Intervals are closed and stabbing includes both endpoints; enclosing is strict (lo < p < hi).",
      "Each node stores every interval that spans its center in two sorted lists, so a node's list can be long even when the tree is shallow.",
      "The alias `IntervalTree` is the exact same class; this demo registers it once, under `centered-interval-tree`.",
      "Results are returned in insertion order rather than tree order, and delete(interval, value?) removes the earliest matching entry.",
    ],
    tags: ["interval", "centered interval tree", "IntervalTree", "stabbing", "overlap", "static", "scheduling"],
  },

  factory: {
    create: (ctx) => {
      const tree = new CenteredIntervalTree<unknown>();
      const intervals = seededIntervals(ctx.seed, SEED_COUNT, { min: SEED_MIN, max: SEED_MAX, maxSpan: 8 });
      const names = labels(SEED_COUNT);
      intervals.forEach((interval, index) => tree.insert(interval, names[index] as string));
      let point = 6;
      for (let candidate = SEED_MIN; candidate <= SEED_MAX; candidate++) {
        if (tree.stab(candidate).length >= 2) {
          point = candidate;
          break;
        }
      }
      const hits = tree.stab(point);
      queryMemory.remember(tree, { kind: "stab", point, hits, path: stabPath(rootOf(tree), point) });
      return tree;
    },
    initialState:
      "10 seeded intervals on [0, 20] labelled A–J, then a stabbing query. The centered tree is built lazily on that first query; the center strip shows the real root-to-leaf path it walked.",
  },

  methods: [
    {
      name: "insert",
      signature: "insert(interval: Interval, value: T): void",
      doc: "Store a closed interval/value pair; the centered tree is rebuilt lazily on the next query.",
      params: [intervalParam("interval", "Closed interval to store; lo <= hi."), valueParam()],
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
        intervalParam("interval", "Endpoints of the entry to remove."),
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
      doc: "Report every interval containing the point; walks one root-to-leaf path of centers.",
      params: [pointParam],
      invoke: (tree, args) => {
        const point = arg<number>(args, 0, "point");
        const hits = tree.stab(point);
        queryMemory.remember(tree, { kind: "stab", point, hits, path: stabPath(rootOf(tree), point) });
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
        queryMemory.remember(tree, {
          kind: "overlap",
          lo: query.lo,
          hi: query.hi,
          hits,
          visited: visitedCenters(rootOf(tree), query.lo, query.hi),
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
        queryMemory.remember(tree, { kind: "enclosing", point, hits, path: stabPath(rootOf(tree), point) });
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
      doc: "Discard every interval and reset the lazily built tree.",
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
      doc: "Emit the versioned JSON record that static deserialize() reads back.",
      invoke: (tree) => tree.serialize(),
      resultKind: "string",
    },
    {
      name: "validate",
      signature: "validate(): true | string",
      doc: "Check the size counter, sorted lists, center partitioning and stored intervals.",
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
      signature: "static deserialize<T>(json: unknown): CenteredIntervalTree<T>",
      doc: "Rebuild the centered tree from the JSON record produced by serialize().",
      params: [
        {
          name: "json",
          type: "string | object",
          required: true,
          kind: "json",
          placeholder: '{"type":"IntervalTree","version":1,"entries":[{"lo":2,"hi":7,"value":"A"}]}',
          description: "Serialized IntervalTree / CenteredIntervalTree record.",
        },
      ],
      invoke: (args) => CenteredIntervalTree.deserialize(args[0]),
      returnsInstance: true,
    },
  ],

  visualizer: {
    view: "Centers + sorted lists",
    note: "Real structure: the center strip and the per-node byLo/byHi lists are read from the live private `_root` after the library's lazy rebuild. The highlighted path is `stab`'s root-to-leaf walk replayed over that same root; results are the library's return value.",
    render(host, tree) {
      host.replaceChildren();
      const entries = liveEntries(tree);
      const query = entries.length === 0 ? undefined : queryMemory.recall(tree);
      const root = rootOf(tree);
      const hitLabels = new Set((query?.hits ?? []).map((value) => labelOf(value)));
      const ordered = [...entries].sort((a, b) => a.interval.lo - b.interval.lo || a.seq - b.seq);

      // Center markers along the top of the line: the values every walk compares against.
      const centers: number[] = [];
      const walk = (node: NodeView | null, depth: number): void => {
        if (node === null || depth > 6) return;
        centers.push(node.center);
        walk(node.left, depth + 1);
        walk(node.right, depth + 1);
      };
      walk(root, 0);

      const path = new Set<number>(query !== undefined && "path" in query ? query.path : []);
      const visited = query !== undefined && "visited" in query ? query.visited : new Set<number>();

      const lineHost = subHost(host);
      renderIntervalLine(lineHost, {
        caption:
          entries.length === 0
            ? "centered interval tree · empty"
            : `centered interval tree · ${tree.size} interval${tree.size === 1 ? "" : "s"} · ${centers.length} centers · ${describe(query)}${query === undefined ? "" : ` · path ${[...path].map((center) => trimNumber(center)).join(" → ") || "(none)"}`}`,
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
        brackets:
          query !== undefined && query.kind === "overlap"
            ? [{ lo: query.lo, hi: query.hi, label: `overlap ${formatInterval({ lo: query.lo, hi: query.hi })}`, tone: "hot" as const }]
            : centers.length > 0
              ? []
              : [],
        emptyLabel: "empty centered interval tree — insert an interval or run insert()",
        minWidth: 640,
      });

      if (root === null) return;

      const tableHost = subHost(host);
      const rows: Array<{ label: string; cells: Array<{ text: string; tone?: "normal" | "hot" | "good" | "dim" }> }> = [];
      const collect = (node: NodeView | null): void => {
        if (node === null) return;
        collect(node.left);
        const onPath = path.has(node.center);
        const seen = visited.has(node.center);
        const tone = onPath ? "hot" : seen ? "good" : "normal";
        rows.push({
          label: trimNumber(node.center),
          cells: [
            { text: node.byLo.map((entry) => labelOf(entry.value)).join(",") || "—", tone },
            { text: node.byHi.map((entry) => labelOf(entry.value)).join(",") || "—", tone },
            { text: `[${trimNumber(node.minLo)}, ${trimNumber(node.maxHi)}]` },
          ],
        });
        collect(node.right);
      };
      collect(root);
      renderCells(tableHost, {
        caption:
          "one row per center (in-order) · byLo sorted by start, byHi sorted by end · the walk reads a prefix of exactly one list per node, which is why stabbing is O(log n + k)",
        rows,
        colLabels: ["byLo", "byHi", "subtree range"],
        emptyLabel: "no centers yet",
        minWidth: 520,
      });
    },
    dispose(host) {
      host.replaceChildren();
    },
  },

  deriveState: (tree) => {
    const query = queryMemory.recall(tree);
    const root = rootOf(tree);
    return [
      { label: "size", value: String(tree.size) },
      { label: "centers", value: root === null ? "—" : String(countCenters(root)), hint: "nodes in the centered tree" },
      { label: "depth", value: String(depthOf(root)) },
      { label: "build", value: "lazy", hint: "rebuilt on the first query after a mutation" },
      { label: "last query", value: describe(query), hint: query === undefined ? "no query yet" : `${query.hits.length} result(s) highlighted` },
    ];
  },
});

function countCenters(root: NodeView): number {
  let count = 0;
  const stack: NodeView[] = [root];
  while (stack.length > 0) {
    const node = stack.pop() as NodeView;
    count++;
    if (node.left !== null) stack.push(node.left);
    if (node.right !== null) stack.push(node.right);
  }
  return count;
}
