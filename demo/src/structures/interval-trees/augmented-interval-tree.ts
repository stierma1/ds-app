/**
 * PHASE 6 — AugmentedIntervalTree adapter (Part 17, id `augmented-interval-tree`).
 *
 * Draws the real structure: every bar is a live entry read from the protected `entries` list, and
 * the augmentation table below the line is read from the live private `_root` AVL nodes
 * (`maxHi` / `minLo` per subtree). The visited/pruned counts come from replaying the library's own
 * pruning rule over that root, so the picture explains why stabbing is O(log n + k).
 */
import { AugmentedIntervalTree } from "@ds/interval-trees/index.ts";
import { arg, defineStructure, optArg } from "../../registry/types.ts";
import type { ParamDescriptor } from "../../registry/types.ts";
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

/* -------------------------------------------------------------------------- */
/* Real-tree access                                                            */
/* -------------------------------------------------------------------------- */

interface NodeView {
  entry: { interval: Interval; value: unknown; seq: number };
  left: NodeView | null;
  right: NodeView | null;
  height: number;
  minLo: number;
  maxHi: number;
}

function rootOf(tree: AugmentedIntervalTree<unknown>): NodeView | null {
  const root = (tree as unknown as { _root?: NodeView | null })._root;
  if (root === null || root === undefined) return null;
  return typeof root === "object" && "entry" in root && "left" in root ? root : null;
}

function heightOf(root: NodeView | null): number {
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

type TraceKind = "stab" | "overlap" | "enclosing";

interface Trace {
  visited: Set<number>;
  matched: Set<number>;
  pruned: number;
}

/** Replays the library's subtree-bound pruning exactly (`maxHi`/`minLo` are the augmentation). */
function trace(root: NodeView | null, kind: TraceKind, lo: number, hi: number, point: number): Trace {
  const result: Trace = { visited: new Set(), matched: new Set(), pruned: 0 };
  const walk = (node: NodeView | null): void => {
    if (node === null) return;
    const prune =
      kind === "enclosing"
        ? node.maxHi <= point || node.minLo >= point
        : node.maxHi < lo || node.minLo > hi;
    if (prune) {
      result.pruned++;
      return;
    }
    result.visited.add(node.entry.seq);
    const interval = node.entry.interval;
    const hit =
      kind === "stab"
        ? interval.lo <= point && point <= interval.hi
        : kind === "enclosing"
          ? interval.lo < point && point < interval.hi
          : interval.lo <= hi && lo <= interval.hi;
    if (hit) result.matched.add(node.entry.seq);
    walk(node.left);
    walk(node.right);
  };
  walk(root);
  return result;
}

function inOrder(root: NodeView | null): NodeView[] {
  const nodes: NodeView[] = [];
  const walk = (node: NodeView | null): void => {
    if (node === null) return;
    walk(node.left);
    nodes.push(node);
    walk(node.right);
  };
  walk(root);
  return nodes;
}

/* -------------------------------------------------------------------------- */
/* Last query                                                                  */
/* -------------------------------------------------------------------------- */

type AugQuery =
  | { kind: "stab"; point: number; hits: unknown[]; trace: Trace }
  | { kind: "overlap"; lo: number; hi: number; hits: unknown[]; trace: Trace }
  | { kind: "enclosing"; point: number; hits: unknown[]; trace: Trace };

const queryMemory = createQueryMemory<AugQuery>();

function describe(query: AugQuery | undefined): string {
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

/* -------------------------------------------------------------------------- */
/* Params                                                                      */
/* -------------------------------------------------------------------------- */

const pointParam: ParamDescriptor = numberParam("point", "number", "Point on the number line; endpoints count as inside.", {
  integer: false,
  placeholder: "6",
});

/* -------------------------------------------------------------------------- */
/* Adapter                                                                     */
/* -------------------------------------------------------------------------- */

export const augmentedIntervalTree = defineStructure<AugmentedIntervalTree<unknown>>({
  meta: {
    id: "augmented-interval-tree",
    name: "AugmentedIntervalTree",
    module: "interval-trees",
    phase: 6,
    family: "Dynamic interval index (augmented AVL)",
    summary:
      "An AVL tree keyed by interval start, where every node caches the minimum start and maximum end of its subtree so stabbing and overlap queries skip subtrees that cannot match. Best at dynamic interval sets: O(log n) insert and delete with no rebuilds.",
    useCases:
      "Default choice for a dynamic set of intervals: calendar and booking conflict checks, \"which events cover this instant\", overlapping genomic features, or time windows that are added and removed continuously. Each write is O(log n) worst case and queries never trigger a rebuild. The centered interval tree (CenteredIntervalTree) has a tighter O(log n + k) stabbing bound, but every write forces an O(n log n) rebuild on the next query, so it only wins for sets that are loaded once and queried many times. A segment tree over coordinates (IntervalSegmentTree) only pays off when every endpoint lies on a fixed, known grid. For a handful of intervals, a linear scan is simpler and just as fast.",
    complexity: [
      { operation: "build (n inserts)", bound: "O(n log n)", note: "one AVL insert per interval" },
      { operation: "insert", bound: "O(log n)", note: "rotations refresh minLo/maxHi" },
      { operation: "delete", bound: "O(log n)", note: "plus O(1) expected deletion-index lookup" },
      { operation: "stab(point)", bound: "O(min(n, k log n)) + O(k log k)", note: "prunes subtrees with maxHi < p or minLo > p; finds one match in O(log n); results sorted into insertion order" },
      { operation: "overlap(interval)", bound: "O(min(n, k log n)) + O(k log k)", note: "same subtree-bound pruning" },
      { operation: "enclosing(point)", bound: "O(min(n, k log n)) + O(k log k)", note: "strict containment, lo < p < hi" },
      { operation: "size / isEmpty", bound: "O(1)" },
      { operation: "toArray / serialize", bound: "O(n)", note: "insertion order" },
      { operation: "validate", bound: "O(n)" },
    ],
    caveats: [
      "Intervals are closed: stab(p) and overlap(q) include entries whose endpoint equals the query, while enclosing(p) is strict (lo < p < hi).",
      "One interval per AVL node, keyed by (lo, hi, insertion order), so duplicate intervals are separate nodes.",
      "delete(interval, value?) removes the earliest active entry with those endpoints and, when a value is supplied, that exact value — omit the value to remove the earliest match.",
      "Reporting is O(min(n, k log n)), not O(log n + k): each match can cost its own root path. The centered tree has the tighter stabbing bound if the set is static.",
      "Query results are sorted into insertion order (an extra O(k log k)), not tree order, so the returned values stay stable across rebalances.",
      "The `seed` option is accepted for compatibility and ignored: the AVL layout is deterministic.",
    ],
    tags: ["interval", "interval tree", "stabbing", "overlap", "augmented", "avl", "scheduling"],
  },

  factory: {
    create: (ctx) => {
      const tree = new AugmentedIntervalTree<unknown>();
      const intervals = seededIntervals(ctx.seed, SEED_COUNT, { min: SEED_MIN, max: SEED_MAX, maxSpan: 7 });
      const names = labels(SEED_COUNT);
      intervals.forEach((interval, index) => {
        tree.insert(interval, names[index] as string);
      });
      // Pick a stabbing point that actually reports something, deterministically.
      let point = 6;
      for (let candidate = SEED_MIN; candidate <= SEED_MAX; candidate++) {
        if (tree.stab(candidate).length >= 2) {
          point = candidate;
          break;
        }
      }
      const hits = tree.stab(point);
      queryMemory.remember(tree, {
        kind: "stab",
        point,
        hits,
        trace: trace(rootOf(tree), "stab", point, point, point),
      });
      return tree;
    },
    initialState: `10 seeded intervals on [${SEED_MIN}, ${SEED_MAX}] labelled A–J, inserted one at a time, then stab(6-ish) so the first paint highlights the containing bars and the pruned AVL nodes.`,
  },

  methods: [
    {
      name: "insert",
      signature: "insert(interval: Interval, value: T): void",
      doc: "Insert one closed interval with a value, rebalancing the AVL tree and refreshing each subtree's max end.",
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
      doc: "Remove the earliest active entry with these endpoints (and this value when supplied); report whether one was removed.",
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
      doc: "Report every interval containing the point, endpoints included, in insertion order.",
      params: [pointParam],
      invoke: (tree, args) => {
        const point = arg<number>(args, 0, "point");
        const hits = tree.stab(point);
        queryMemory.remember(tree, {
          kind: "stab",
          point,
          hits,
          trace: trace(rootOf(tree), "stab", point, point, point),
        });
        return hits;
      },
      resultKind: "list",
      formatResult: (value) => formatValues(value),
    },
    {
      name: "overlap",
      signature: "overlap(interval: Interval): T[]",
      doc: "Report every interval intersecting the query interval, touching endpoints included.",
      params: [intervalParam("interval", "Query interval; overlap is closed on both ends.")],
      invoke: (tree, args) => {
        const query = arg<Interval>(args, 0, "interval");
        const hits = tree.overlap(query);
        queryMemory.remember(tree, {
          kind: "overlap",
          lo: query.lo,
          hi: query.hi,
          hits,
          trace: trace(rootOf(tree), "overlap", query.lo, query.hi, query.lo),
        });
        return hits;
      },
      resultKind: "list",
      formatResult: (value) => formatValues(value),
    },
    {
      name: "enclosing",
      signature: "enclosing(point: number): T[]",
      doc: "Report intervals strictly containing the point, i.e. lo < point < hi.",
      params: [pointParam],
      invoke: (tree, args) => {
        const point = arg<number>(args, 0, "point");
        const hits = tree.enclosing(point);
        queryMemory.remember(tree, {
          kind: "enclosing",
          point,
          hits,
          trace: trace(rootOf(tree), "enclosing", point, point, point),
        });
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
      doc: "Discard every interval and reset the tree.",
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
      doc: "Check the size counter, the AVL balance and every stored interval.",
      invoke: (tree) => tree.validate(),
    },
    {
      name: "[Symbol.iterator]()",
      signature: "[Symbol.iterator](): IterableIterator<[Interval, T]>",
      doc: "Iterate a snapshot of the `[interval, value]` pairs in insertion order.",
      invoke: (tree) => tree[Symbol.iterator](),
      resultKind: "iterator",
    },
  ],

  statics: [
    {
      name: "deserialize",
      signature: "static deserialize<T>(json: unknown): AugmentedIntervalTree<T>",
      doc: "Rebuild the tree from the JSON record produced by serialize().",
      params: [
        {
          name: "json",
          type: "string | object",
          required: true,
          kind: "json",
          placeholder: '{"type":"AugmentedIntervalTree","version":1,"entries":[{"lo":2,"hi":7,"value":"A"}]}',
          description: "Serialized AugmentedIntervalTree record.",
        },
      ],
      invoke: (args) => AugmentedIntervalTree.deserialize(args[0]),
      returnsInstance: true,
    },
  ],

  visualizer: {
    view: "Number line + augmentation",
    note: "Real structure: bars come from the live `entries` list and the augmentation table from the live private AVL `_root` (each node's subtree `maxHi`/`minLo`). Visited/pruned counts replay the library's own prune rule; results are the library's return value.",
    render(host, tree) {
      host.replaceChildren();
      const entries = liveEntries(tree);
      // A remembered query is only meaningful while its bars exist; render resets bypass this,
      // so an empty structure must not paint a stale stabbing marker.
      const query = entries.length === 0 ? undefined : queryMemory.recall(tree);
      const root = rootOf(tree);
      const ordered = [...entries].sort((a, b) => a.interval.lo - b.interval.lo || a.seq - b.seq);
      const hitLabels = new Set((query?.hits ?? []).map((value) => labelOf(value)));

      const lineHost = subHost(host);
      const bars = ordered.map((entry, row) => ({
        lo: entry.interval.lo,
        hi: entry.interval.hi,
        label: labelOf(entry.value),
        row,
        tone: hitLabels.has(labelOf(entry.value)) ? ("good" as const) : ("normal" as const),
        title: `${labelOf(entry.value)} ${formatInterval(entry.interval)}`,
      }));
      const markers =
        query === undefined
          ? []
          : query.kind === "stab" || query.kind === "enclosing"
            ? [{ at: query.point, label: `${query.kind}(${trimNumber(query.point)})`, tone: "hot" as const }]
            : [];
      const brackets =
        query !== undefined && query.kind === "overlap"
          ? [{ lo: query.lo, hi: query.hi, label: `overlap ${formatInterval({ lo: query.lo, hi: query.hi })}`, tone: "hot" as const }]
          : [];

      renderIntervalLine(lineHost, {
        caption:
          entries.length === 0
            ? "augmented interval tree · empty"
            : `augmented interval tree · ${tree.size} interval${tree.size === 1 ? "" : "s"} · AVL height ${heightOf(root)} · ${describe(query)}${query === undefined ? "" : ` · ${query.trace.visited.size} nodes visited, ${query.trace.pruned} subtrees pruned`}`,
        bars,
        markers,
        brackets,
        emptyLabel: "empty augmented interval tree — insert an interval or run insert()",
        minWidth: 640,
      });

      if (root === null) {
        return;
      }

      const tableHost = subHost(host);
      const nodes = inOrder(root);
      const rows = nodes.map((node) => {
        const seq = node.entry.seq;
        const visitTone = query?.trace.matched.has(seq)
          ? "good"
          : query?.trace.visited.has(seq)
            ? "hot"
            : query?.trace.pruned !== undefined && query.trace.pruned > 0 && !query.trace.visited.has(seq)
              ? "dim"
              : "normal";
        return {
          label: labelOf(node.entry.value),
          cells: [
            { text: formatInterval(node.entry.interval), tone: visitTone } as const,
            { text: trimNumber(node.maxHi), tone: node.maxHi >= (query?.kind === "stab" ? query.point : -Infinity) ? ("hot" as const) : ("normal" as const) },
            { text: trimNumber(node.minLo) },
            { text: String(node.height) },
          ],
        };
      });
      renderCells(tableHost, {
        caption: "in-order AVL nodes · each node caches its subtree's max end (maxHi) and min start (minLo) — the max-endpoint augmentation that makes stabbing O(log n + k)",
        rows,
        colLabels: ["interval", "maxHi", "minLo", "height"],
        minWidth: 460,
      });
    },
    dispose(host) {
      host.replaceChildren();
    },
  },

  deriveState: (tree) => {
    const query = queryMemory.recall(tree);
    const root = rootOf(tree);
    const entries = liveEntries(tree);
    return [
      { label: "size", value: String(tree.size) },
      { label: "intervals", value: String(entries.length) },
      { label: "AVL height", value: String(heightOf(root)), hint: "node count on the deepest root-to-leaf path" },
      { label: "root maxHi", value: root === null ? "—" : trimNumber(root.maxHi), hint: "largest end in the whole tree" },
      { label: "last query", value: describe(query), hint: query === undefined ? "no query yet" : `${query.hits.length} result(s) highlighted` },
    ];
  },
});
