/**
 * PHASE 6 — PrioritySearchTree adapter (Part 17, id `priority-search-tree`).
 *
 * A genuinely 2-D structure: a treap keyed on x whose nodes cache the minimum y of their subtree.
 * The view reuses the spatial chart, drawing the x-range as a strip and the priority bound as a
 * horizontal line, with the reported points lit up. Every point is read from the live `_entries`
 * list; the drawn tree bounds are not invented.
 */
import { PrioritySearchTree } from "@ds/interval-trees/index.ts";
import { arg, defineStructure } from "../../registry/types.ts";
import {
  computeDomain,
  createSpatialChart,
  drawPolyline,
  drawQueryBox,
  drawScatter,
  makePointSet,
  renderSpatialEmpty,
} from "../spatial/spatial-viz.ts";
import type { ScatterPoint } from "../spatial/spatial-viz.ts";
import { formatHits } from "../spatial/shared.ts";
import { labelOf } from "../../viz/index.ts";
import {
  createQueryMemory,
  numberParam,
  trimNumber,
  valueParam,
} from "./shared.ts";

const SEED_COUNT = 12;

interface PstEntryView {
  x: number;
  y: number;
  value: unknown;
  seq: number;
  active: boolean;
}

function entriesOf(tree: PrioritySearchTree<unknown>): PstEntryView[] {
  const entries = (tree as unknown as { _entries?: PstEntryView[] })._entries;
  if (!Array.isArray(entries)) return [];
  return entries.filter((entry) => entry.active !== false);
}

interface PstNodeView {
  point: PstEntryView;
  left: PstNodeView | null;
  right: PstNodeView | null;
  minX: number;
  maxX: number;
  minY: number;
}

function rootOf(tree: PrioritySearchTree<unknown>): PstNodeView | null {
  const root = (tree as unknown as { _root?: PstNodeView | null })._root;
  if (root === null || root === undefined) return null;
  return typeof root === "object" && "point" in root && "left" in root ? root : null;
}

function depthOf(root: PstNodeView | null): number {
  if (root === null) return 0;
  let best = 0;
  const stack: Array<{ node: PstNodeView; depth: number }> = [{ node: root, depth: 1 }];
  while (stack.length > 0) {
    const { node, depth } = stack.pop() as { node: PstNodeView; depth: number };
    best = Math.max(best, depth);
    if (node.left !== null) stack.push({ node: node.left, depth: depth + 1 });
    if (node.right !== null) stack.push({ node: node.right, depth: depth + 1 });
  }
  return best;
}

type PstQuery = { kind: "3sided"; xMin: number; xMax: number; yMax: number; hits: unknown[] };

const queryMemory = createQueryMemory<PstQuery>();

function describe(query: PstQuery | undefined): string {
  if (query === undefined) return "no query yet";
  return `query3Sided(x∈[${trimNumber(query.xMin)}, ${trimNumber(query.xMax)}], y≤${trimNumber(query.yMax)}) → ${query.hits.length} hit${query.hits.length === 1 ? "" : "s"}`;
}

export const prioritySearchTree = defineStructure<PrioritySearchTree<unknown>>({
  meta: {
    id: "priority-search-tree",
    name: "PrioritySearchTree",
    module: "interval-trees",
    phase: 6,
    family: "3-sided 2-D range index (treap)",
    summary:
      "A treap ordered on x whose every node caches the minimum-y entry of its subtree, so a three-sided query — xMin ≤ x ≤ xMax and y ≤ yMax — prunes on both keys with linear memory. Best at three-sided (one bound open) 2-D queries on a dynamic point set.",
    useCases:
      "Niche: it answers exactly one query shape — x in a window and y below a threshold — such as \"items in this time window priced under $B\", or interval stabbing by reduction (store [lo, hi] as the point (lo, −hi); p is stabbed when lo ≤ p and −hi ≤ −p). For a fully bounded rectangle use RangeTreeD (O(log² n + k) in 2-D but O(n log n) memory) or, more often in practice, a kd-tree; for interval stabbing itself, an interval tree is the direct tool. Choose the priority search tree when one bound is naturally one-sided, the set changes, and linear memory matters.",
    complexity: [
      { operation: "build (n inserts)", bound: "O(n log n) expected", note: "random treap priorities" },
      { operation: "insert", bound: "O(log n) expected", note: "refreshes the cached min-y entry and x bounds along the path" },
      { operation: "delete", bound: "O(log n) expected", note: "plus O(m) for m identical (x, y) points" },
      { operation: "query3Sided", bound: "O(log n + k) typical, O(k log n) worst", note: "prunes outside the x window or entirely above yMax; results sorted into insertion order" },
      { operation: "size / isEmpty", bound: "O(1)" },
      { operation: "toArray", bound: "O(n)", note: "insertion order triples" },
      { operation: "serialize", bound: "O(n)" },
      { operation: "validate", bound: "O(n)" },
    ],
    caveats: [
      "Three-sided only: xMin ≤ x ≤ xMax and y ≤ yMax. For a lower bound on y, negate y on insert and query; for a fully bounded rectangle use the 2-D range tree instead.",
      "This is a treap-based variant, not McCreight's leaf-oriented priority search tree: a query visits O(log n + k) nodes when matches cluster in x, but up to O(k log n) when they are spread thinly.",
      "Duplicate (x, y) points are allowed; delete(x, y) removes the earliest insertion of that exact point.",
      "The treap layout depends on the seeded priorities; deserialize() re-inserts in insertion order with the seed you pass, so the layout (not the query results) can differ from the original if the seed differs.",
      "The y side is a minimum, not a maximum: 'y ≤ yMax' is the prunable side (the tree caches subtree minima).",
    ],
    tags: ["priority search tree", "3-sided query", "2-D", "treap", "stabbing", "dominance", "range search"],
  },

  factory: {
    create: (ctx) => {
      const tree = new PrioritySearchTree<unknown>({ seed: ctx.seed });
      for (const { point, label } of makePointSet(ctx.seed, SEED_COUNT, {
        min: 0,
        max: 10,
        separation: 0.9,
        decimals: 1,
      })) {
        tree.insert(point[0] as number, point[1] as number, label);
      }
      const xMin = 2.5;
      const xMax = 7.5;
      const yMax = 6;
      const hits = tree.query3Sided(xMin, xMax, yMax);
      queryMemory.remember(tree, { kind: "3sided", xMin, xMax, yMax, hits });
      return tree;
    },
    initialState:
      "12 seeded labelled points in a 10×10 square inserted into a seeded treap, then query3Sided(x∈[2.5, 7.5], y≤6) so the strip, the threshold and the reported points are visible immediately.",
  },

  methods: [
    {
      name: "insert",
      signature: "insert(x: number, y: number, value: T): void",
      doc: "Insert one point; the treap rotates by seeded priority and refreshes subtree bounds.",
      params: [
        numberParam("x", "number", "Search key (the bounded side).", { integer: false, placeholder: "4.5" }),
        numberParam("y", "number", "Priority coordinate; queries keep y ≤ yMax.", { integer: false, placeholder: "3.2" }),
        valueParam(),
      ],
      invoke: (tree, args) => {
        const result = tree.insert(
          arg<number>(args, 0, "x"),
          arg<number>(args, 1, "y"),
          arg(args, 2, "value"),
        );
        queryMemory.remember(tree, undefined);
        return result;
      },
      resultKind: "void",
      mutates: true,
    },
    {
      name: "delete",
      signature: "delete(x: number, y: number): boolean",
      doc: "Remove the earliest insertion of this exact point and report whether one was removed.",
      params: [
        numberParam("x", "number", "Exact x of the point.", { integer: false, placeholder: "4.5" }),
        numberParam("y", "number", "Exact y of the point.", { integer: false, placeholder: "3.2" }),
      ],
      invoke: (tree, args) => {
        const result = tree.delete(arg<number>(args, 0, "x"), arg<number>(args, 1, "y"));
        queryMemory.remember(tree, undefined);
        return result;
      },
      resultKind: "boolean",
      mutates: true,
    },
    {
      name: "query3Sided",
      signature: "query3Sided(xMin: number, xMax: number, yMax: number): T[]",
      doc: "Report values with xMin ≤ x ≤ xMax and y ≤ yMax, in insertion order.",
      params: [
        numberParam("xMin", "number", "Inclusive lower x bound.", { integer: false, placeholder: "2.5" }),
        numberParam("xMax", "number", "Inclusive upper x bound.", { integer: false, placeholder: "7.5" }),
        numberParam("yMax", "number", "Inclusive upper y (priority) bound.", { integer: false, placeholder: "6" }),
      ],
      invoke: (tree, args) => {
        const xMin = arg<number>(args, 0, "xMin");
        const xMax = arg<number>(args, 1, "xMax");
        const yMax = arg<number>(args, 2, "yMax");
        const hits = tree.query3Sided(xMin, xMax, yMax);
        queryMemory.remember(tree, { kind: "3sided", xMin, xMax, yMax, hits });
        return hits;
      },
      resultKind: "list",
      formatResult: (value) => formatHits(value),
    },
    {
      name: "size",
      signature: "get size(): number",
      doc: "Number of live points.",
      invoke: (tree) => tree.size,
      resultKind: "number",
    },
    {
      name: "isEmpty",
      signature: "isEmpty(): boolean",
      doc: "True when the tree holds no points.",
      invoke: (tree) => tree.isEmpty(),
      resultKind: "boolean",
    },
    {
      name: "clear",
      signature: "clear(): void",
      doc: "Discard every point and reset the treap.",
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
      signature: "toArray(): [number, number, T][]",
      doc: "Copy the live [x, y, value] triples in insertion order.",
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
      doc: "Check the size counter, the treap key order, the heap priorities and cached bounds.",
      invoke: (tree) => tree.validate(),
    },
    {
      name: "[Symbol.iterator]()",
      signature: "[Symbol.iterator](): IterableIterator<[number, number, T]>",
      doc: "Iterate a snapshot of the triples in insertion order.",
      invoke: (tree) => tree[Symbol.iterator](),
      resultKind: "iterator",
    },
  ],

  statics: [
    {
      name: "deserialize",
      signature: "static deserialize<T>(json: unknown, options?): PrioritySearchTree<T>",
      doc: "Rebuild the treap from serialize() output; pass the same seed to reproduce the layout.",
      params: [
        {
          name: "json",
          type: "string | object",
          required: true,
          kind: "json",
          placeholder: '{"type":"PrioritySearchTree","version":1,"entries":[[2,3,"A"]]}',
          description: "Serialized PrioritySearchTree record.",
        },
      ],
      invoke: (args) => PrioritySearchTree.deserialize(args[0]),
      returnsInstance: true,
    },
  ],

  visualizer: {
    view: "Strip + priority threshold",
    note: "Real structure: every dot is a live `_entries` triple and the highlighted set is the library's query3Sided result. The shaded rectangle is the query itself (x-strip truncated at the y threshold), not a reconstruction of the tree's pruning.",
    render(host, tree) {
      const entries = entriesOf(tree);
      const query = queryMemory.recall(tree);
      if (entries.length === 0) {
        renderSpatialEmpty(host, "empty priority search tree — insert a point or run insert()");
        return;
      }
      const hitLabels = new Set((query?.hits ?? []).map((value) => labelOf(value)));
      const points: ScatterPoint[] = entries.map((entry) => ({
        x: entry.x,
        y: entry.y,
        label: labelOf(entry.value),
        title: `${labelOf(entry.value)} · (${trimNumber(entry.x)}, ${trimNumber(entry.y)})`,
        tone: hitLabels.has(labelOf(entry.value)) ? "good" : "normal",
      }));

      const domain = computeDomain(points);
      const root = rootOf(tree);
      const chart = createSpatialChart(host, {
        points,
        domain,
        caption:
          `priority search tree · ${tree.size} point${tree.size === 1 ? "" : "s"} · treap depth ${depthOf(root)} · ${describe(query)}`,
        minWidth: 560,
      });

      drawScatter(chart, points);
      if (query === undefined) return;

      // The three-sided region: x window × y ≤ yMax, clipped to the drawn domain.
      drawQueryBox(chart, {
        minX: query.xMin,
        minY: domain.minY,
        maxX: query.xMax,
        maxY: Math.min(domain.maxY, query.yMax),
        label: `x∈[${trimNumber(query.xMin)}, ${trimNumber(query.xMax)}] · y ≤ ${trimNumber(query.yMax)} · ${query.hits.length} hit${query.hits.length === 1 ? "" : "s"}`,
      });
      drawPolyline(chart, {
        points: [
          { x: domain.minX, y: query.yMax },
          { x: domain.maxX, y: query.yMax },
        ],
        tone: "hot",
        dashed: true,
        label: `yMax = ${trimNumber(query.yMax)}`,
      });
      // Repaint the hits above the box so the highlighted dots stay readable.
      drawScatter(chart, points.filter((point) => point.tone === "good"));
      chart.legend([
        { label: "x-window × y-threshold", color: "#ffb454", shape: "line" },
        { label: "reported point", color: "#5ad48a", shape: "dot" },
        { label: "other point", color: "#4cc2ff", shape: "dot" },
      ]);
    },
    dispose(host) {
      host.replaceChildren();
    },
  },

  deriveState: (tree) => {
    const query = queryMemory.recall(tree);
    const root = rootOf(tree);
    const entries = entriesOf(tree);
    return [
      { label: "size", value: String(tree.size) },
      { label: "points", value: String(entries.length) },
      { label: "depth", value: String(depthOf(root)), hint: "treap height (random priorities)" },
      { label: "root minY", value: root === null ? "—" : trimNumber(root.minY), hint: "the cached priority that prunes y > yMax subtrees" },
      { label: "last query", value: describe(query), hint: query === undefined ? "no query yet" : `${query.hits.length} result(s) highlighted` },
    ];
  },
});
