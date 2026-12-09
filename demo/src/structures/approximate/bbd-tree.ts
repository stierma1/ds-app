/**
 * PHASE 6 — BBDTree adapter.
 *
 * Draws the REAL box decomposition: each node's `outer` cell, its optional `hole` (the region
 * excluded from the cell — this is what makes a BBD cell a box minus a box) and its `shrinkBox`,
 * read from the live private `_root`. The "pruned" styling is a UI-side replay of the library's
 * own rule (`box distance > d/(1+ε)`) applied to the stored inner boxes, not a recorded trace.
 */
import { BBDTree } from "@ds/approximate/index.ts";
import { arg, defineStructure, optArg } from "../../registry/types.ts";
import type { ParamDescriptor } from "../../registry/types.ts";
import {
  computeDomain,
  createSpatialChart,
  drawCircles,
  drawPartition,
  drawQueryBox,
  drawScatter,
  makePointSet,
  renderSpatialEmpty,
  valueLabel,
} from "../spatial/spatial-viz.ts";
import type { Domain, RectSpec, ScatterPoint } from "../spatial/spatial-viz.ts";
import {
  formatPoint,
  numberParam,
  parseEntries,
  pointParam,
  spatialEntries,
  toXY,
} from "../spatial/shared.ts";
import {
  bruteNearest,
  clearApprox,
  distanceRatio,
  distanceToRect,
  fmt,
  formatApproxResult,
  formatApproxResults,
  pointsByLabel,
  recallApprox,
  rememberApprox,
} from "./common.ts";
import type { ApproxHit, Rect } from "./common.ts";

const DIMENSIONS = 2;
const EPSILON = 0.25;
const LEAF_SIZE = 8;
const SEED_COUNT = 16;
const INITIAL_QUERY: readonly [number, number] = [6.9, 6.9];
const MAX_CELLS = 80;

/* -------------------------------------------------------------------------- */
/* Real-tree access                                                            */
/* -------------------------------------------------------------------------- */

interface BbdBoxView {
  min: number[];
  max: number[];
}

interface BbdEntryView {
  point: number[];
  value: unknown;
  seq: number;
  active: boolean;
}

interface BbdNodeView {
  kind: number;
  outer: BbdBoxView;
  hole: BbdBoxView | null;
  inner: BbdBoxView;
  shrinkBox: BbdBoxView | null;
  left: BbdNodeView | null;
  right: BbdNodeView | null;
  entries: BbdEntryView[] | null;
  count: number;
  coincident: boolean;
}

const LEAF = 0;
const SPLIT = 1;
const SHRINK = 2;

function rootOf(tree: BBDTree<unknown>): BbdNodeView | null {
  const root = (tree as unknown as { _root?: BbdNodeView | null })._root;
  if (root === null || root === undefined) return null;
  return typeof root === "object" && "outer" in root && "inner" in root ? root : null;
}

function rectOf(box: BbdBoxView): Rect {
  return { minX: box.min[0], minY: box.min[1], maxX: box.max[0], maxY: box.max[1] };
}

interface Cell {
  node: BbdNodeView;
  depth: number;
}

/** O(n): every node breadth-first, so a cap keeps the shallow cells. */
function collectCells(root: BbdNodeView | null): Cell[] {
  const cells: Cell[] = [];
  if (root === null) return cells;
  const queue: Cell[] = [{ node: root, depth: 0 }];
  while (queue.length > 0) {
    const cell = queue.shift() as Cell;
    cells.push(cell);
    if (cell.node.left !== null) queue.push({ node: cell.node.left, depth: cell.depth + 1 });
    if (cell.node.right !== null) queue.push({ node: cell.node.right, depth: cell.depth + 1 });
  }
  return cells;
}

interface TreeShape {
  nodes: number;
  height: number;
  leaves: number;
  maxLeaf: number;
  internal: number;
  shrinks: number;
  holes: number;
  totalEntries: number;
}

/** O(n): shape statistics read from the stored decomposition. */
function shapeOf(root: BbdNodeView | null): TreeShape {
  const shape: TreeShape = {
    nodes: 0,
    height: 0,
    leaves: 0,
    maxLeaf: 0,
    internal: 0,
    shrinks: 0,
    holes: 0,
    totalEntries: 0,
  };
  if (root === null) return shape;
  const stack: Cell[] = [{ node: root, depth: 1 }];
  while (stack.length > 0) {
    const { node, depth } = stack.pop() as Cell;
    shape.nodes++;
    shape.height = Math.max(shape.height, depth);
    if (node.hole !== null) shape.holes++;
    if (node.kind === SHRINK) shape.shrinks++;
    if (node.entries !== null) {
      shape.leaves++;
      shape.maxLeaf = Math.max(shape.maxLeaf, node.entries.length);
      shape.totalEntries += node.entries.length;
    } else {
      shape.internal++;
      if (node.left !== null) stack.push({ node: node.left, depth: depth + 1 });
      if (node.right !== null) stack.push({ node: node.right, depth: depth + 1 });
    }
  }
  return shape;
}

/* -------------------------------------------------------------------------- */
/* Query recording                                                             */
/* -------------------------------------------------------------------------- */

const shrunkenWidth = (best: number, epsilon: number): number => best / (1 + epsilon);

function recordNearest(
  tree: BBDTree<unknown>,
  point: number[],
  k: number,
  epsilon: number,
  results: readonly { value: unknown; distance: number }[],
): void {
  const entries = spatialEntries(tree);
  const exact = bruteNearest(entries, point);
  const byLabel = pointsByLabel(entries);
  const hits: ApproxHit[] = results.map((result) => ({
    value: result.value,
    distance: result.distance,
    point: byLabel.get(valueLabel(result.value)) ?? [],
  }));
  rememberApprox(tree, { kind: "nearest", point, k, epsilon, hits, exact });
}

function recordAnnulus(
  tree: BBDTree<unknown>,
  center: number[],
  inner: number,
  outer: number,
  values: readonly unknown[],
): void {
  const entries = spatialEntries(tree);
  const byLabel = pointsByLabel(entries);
  const hits: ApproxHit[] = values.map((value) => {
    const point = byLabel.get(valueLabel(value)) ?? [];
    return {
      value,
      distance: Math.hypot((point[0] ?? 0) - center[0], (point[1] ?? 0) - center[1]),
      point,
    };
  });
  rememberApprox(tree, { kind: "annulus", center, inner, outer, hits });
}

/* -------------------------------------------------------------------------- */
/* Params                                                                      */
/* -------------------------------------------------------------------------- */

const valueParam: ParamDescriptor = {
  name: "value",
  type: "T",
  required: true,
  kind: "value",
  placeholder: 'Q, 42, "note"',
  description: "Value stored with the point. JSON is parsed; plain text stays a string.",
};

const epsilonParam = numberParam("epsilon", "number", "Query-time relative error; blank uses the construction ε.", {
  required: false,
  integer: false,
  placeholder: String(EPSILON),
});

const kParam = numberParam("k", "number", "How many neighbours to return; 0 returns none.", {
  required: false,
  defaultValue: "1",
  placeholder: "1",
});

const entriesParam: ParamDescriptor = {
  name: "points",
  type: "Iterable<[Point, T]>",
  required: true,
  kind: "json",
  placeholder: '[[[1, 2], "A"], [[4, 5], "B"]]',
  description: "JSON array of [point, value] pairs; bare points get labels P1, P2, ….",
};

/* -------------------------------------------------------------------------- */
/* Adapter                                                                     */
/* -------------------------------------------------------------------------- */

export const bbdTree = defineStructure<BBDTree<unknown>>({
  meta: {
    id: "bbd-tree",
    name: "BBDTree",
    module: "approximate",
    phase: 6,
    family: "Approximate point index",
    summary:
      "Balanced box-decomposition tree (Arya, Mount et al.): every cell is a quadtree box minus at most one quadtree hole, built by alternating fair splits and shrinks so depth is O(log n) and cells have bounded aspect ratio — the structure behind worst-case (1+ε) nearest-neighbour bounds.",
    useCases:
      "Mainly a theoretical/teaching structure: it is the data structure that proves (1+ε)-approximate nearest-neighbour and range search run in O(log n) time for fixed d and ε regardless of how the points are distributed. The shrink step is what makes that work — a tight cluster inside a huge sparse cell is cut out in one step instead of by a long chain of splits. In practice an (approximate) kd-tree is simpler and usually as fast on real data, so choose the BBD-tree only when you need a worst-case guarantee against adversarial or extremely clustered inputs in low to moderate dimension. The hidden constants grow like (d/ε)^d, so in high dimensions approximate graph or IVF indexes win by far.",
    complexity: [
      { operation: "build", bound: "O(n log n)", note: "Morton sort, compressed quadtree, balanced fair-split/shrink decomposition" },
      { operation: "nearest / nearestK", bound: "O(ε^{-d} log n)", note: "best-first on box distance; stops once the nearest unvisited box is beyond (k-th distance)/(1+ε); constants grow with d; ε = 0 is exact" },
      { operation: "search (box)", bound: "O(log n + ε^{-(d-1)} + k)", note: "prunes cells whose inner box misses the exact box and reports a subtree once its inner box is inside the ε-widened box (Arya–Mount); bounded-aspect query boxes; k includes reported band points" },
      { operation: "annulus", bound: "O(n) worst", note: "exact shell: prunes cells beyond R or entirely inside r, but must open every cell crossing either sphere" },
      { operation: "insert", bound: "O(d) recorded", note: "marks the tree dirty; rebuilt O(n log n) on the next query" },
      { operation: "delete", bound: "O(d) recorded + rebuild", note: "rebuilt before the next query" },
      { operation: "depth", bound: "≤ 3·log_{3/2}(n / leafSize) + 3", note: "fair split / shrink invariant; maxDepth (default 192) is only a safety cap" },
      { operation: "serialize / toArray", bound: "O(n)", note: "entries plus leafSize/maxDepth; nodes are not serialized" },
      { operation: "validate", bound: "O(n·d)", note: "checks every cell against its parent and every leaf entry against its cell" },
    ],
    caveats: [
      "The guarantee is on distance, not identity: the returned point may differ from the exact nearest while staying within (1+ε) of its distance.",
      "The 1+ε bound needs Euclidean distance; a custom metric falls back to an exact linear scan for nearest and annulus queries. Box search is coordinate-based and stays pruned.",
      "ε = 0 is exact and slower; the approximation only changes the traversal stopping rule, never the stored decomposition.",
      "insert() and delete() mark the tree dirty and the next query rebuilds everything, so bulk loading with build() is the intended path.",
      "Box search widens the query box by ε·max(span, 1) per axis, so it can return points that are outside the box you asked for — by design, never omitting one inside it.",
      "serialize() stores entries, leafSize and maxDepth, not the cells; deserialize() rebuilds the decomposition.",
    ],
    tags: ["approximate", "bbd-tree", "box decomposition", "nearest neighbour", "epsilon"],
  },

  factory: {
    create: (ctx) => {
      const tree = new BBDTree<unknown>({
        dimensions: DIMENSIONS,
        epsilon: EPSILON,
        leafSize: LEAF_SIZE,
      });
      for (const { point, label } of makePointSet(ctx.seed, SEED_COUNT, {
        min: 0,
        max: 10,
        separation: 1.25,
        decimals: 1,
      })) {
        tree.insert(point, label);
      }
      const start = [INITIAL_QUERY[0], INITIAL_QUERY[1]];
      const result = tree.nearest(start);
      recordNearest(tree, start, 1, tree.epsilon, result === undefined ? [] : [result]);
      return tree;
    },
    initialState:
      "16 labelled points (seeded, ≥1.25 apart) inserted into an ε=0.25 BBD-tree with leafSize 8, then nearest([6.9, 6.9]) runs so the first paint shows the query ball and the cells the pruning rule discards.",
  },

  methods: [
    {
      name: "insert",
      signature: "insert(point: Point, value: T): void",
      doc: "Append an entry; the decomposition is rebuilt before the next query.",
      params: [pointParam("point", "Coordinates to insert."), valueParam],
      invoke: (tree, args) => {
        const result = tree.insert(arg(args, 0, "point"), arg(args, 1, "value"));
        clearApprox(tree);
        return result;
      },
      resultKind: "void",
      mutates: true,
    },
    {
      name: "delete",
      signature: "delete(point: Point, value?: T): boolean",
      doc: "Remove the oldest entry at a point (optionally only when its value matches) and report whether one was removed.",
      params: [
        pointParam("point", "Exact coordinates of the entry to remove."),
        {
          name: "value",
          type: "T",
          required: false,
          kind: "value",
          placeholder: "(optional)",
          description: "When given, only an entry with this exact value is removed.",
        },
      ],
      invoke: (tree, args) => {
        const result = tree.delete(arg(args, 0, "point"), optArg(args, 1));
        clearApprox(tree);
        return result;
      },
      resultKind: "boolean",
      mutates: true,
    },
    {
      name: "nearest",
      signature: "nearest(point: Point, epsilon?: number): ApproximateResult<T> | undefined",
      doc: "Approximate nearest neighbour by best-first box search; distance is within (1+ε) of the true nearest.",
      params: [pointParam("point", "Query point."), epsilonParam],
      invoke: (tree, args) => {
        const point = arg<number[]>(args, 0, "point");
        const epsilon = optArg<number>(args, 1) ?? tree.epsilon;
        const result = tree.nearest(point, optArg<number>(args, 1));
        recordNearest(tree, point, 1, epsilon, result === undefined ? [] : [result]);
        return result;
      },
      resultKind: "json",
      formatResult: (value) => formatApproxResult(value),
    },
    {
      name: "nearestK",
      signature: "nearestK(point: Point, k: number, epsilon?: number): ApproximateResult<T>[]",
      doc: "Up to k approximate neighbours, sorted by distance then insertion order.",
      params: [pointParam("point", "Query point."), kParam, epsilonParam],
      invoke: (tree, args) => {
        const point = arg<number[]>(args, 0, "point");
        const k = optArg<number>(args, 1) ?? 1;
        const epsilon = optArg<number>(args, 2) ?? tree.epsilon;
        const results = tree.nearestK(point, k, optArg<number>(args, 2));
        recordNearest(tree, point, k, epsilon, results);
        return results;
      },
      resultKind: "list",
      formatResult: (value) => formatApproxResults(value),
    },
    {
      name: "search",
      signature: "search(bounds: Bounds, epsilon?: number): T[]",
      doc: "Every value in the exact box, plus possibly some points of the ε-widened band (never one outside it), in insertion order.",
      params: [
        pointParam("min", "Lower corner of the query box (inclusive)."),
        pointParam("max", "Upper corner of the query box (inclusive)."),
        epsilonParam,
      ],
      invoke: (tree, args) => {
        const min = arg<number[]>(args, 0, "min");
        const max = arg<number[]>(args, 1, "max");
        const argument = optArg<number>(args, 2);
        const results = tree.search({ min, max }, argument);
        rememberApprox(tree, {
          kind: "box",
          min,
          max,
          count: results.length,
          epsilon: argument ?? tree.epsilon,
          epsilonSource: argument === undefined ? "construction" : "query",
        });
        return results;
      },
      resultKind: "list",
    },
    {
      name: "annulus",
      signature: "annulus(center: Point, inner: number, outer: number): T[]",
      doc: "Every value whose distance from the centre lies in the closed shell [inner, outer].",
      params: [
        pointParam("center", "Centre of the shell."),
        numberParam("inner", "number", "Inner radius (inclusive).", { integer: false, defaultValue: "2" }),
        numberParam("outer", "number", "Outer radius (inclusive).", { integer: false, defaultValue: "4.5" }),
      ],
      invoke: (tree, args) => {
        const center = arg<number[]>(args, 0, "center");
        const inner = arg<number>(args, 1, "inner");
        const outer = arg<number>(args, 2, "outer");
        const results = tree.annulus(center, inner, outer);
        recordAnnulus(tree, center, inner, outer, results);
        return results;
      },
      resultKind: "list",
    },
    {
      name: "build",
      signature: "build(points: Iterable<[Point, T]>): void",
      doc: "Replace the contents with a freshly decomposed point set.",
      params: [entriesParam],
      invoke: (tree, args) => {
        const result = tree.build(parseEntries(arg(args, 0, "points"), DIMENSIONS));
        clearApprox(tree);
        return result;
      },
      resultKind: "void",
      mutates: true,
    },
    {
      name: "size",
      signature: "get size(): number",
      doc: "Number of live entries.",
      invoke: (tree) => tree.size,
      resultKind: "number",
    },
    {
      name: "dimensions",
      signature: "readonly dimensions: number",
      doc: "Fixed dimensionality every stored point must have.",
      invoke: (tree) => tree.dimensions,
      resultKind: "number",
    },
    {
      name: "epsilon",
      signature: "readonly epsilon: number",
      doc: "Construction-time relative error.",
      invoke: (tree) => tree.epsilon,
      resultKind: "number",
    },
    {
      name: "leafSize",
      signature: "readonly leafSize: number",
      doc: "Maximum entries per leaf before a cell is decomposed further.",
      invoke: (tree) => tree.leafSize,
      resultKind: "number",
    },
    {
      name: "maxDepth",
      signature: "readonly maxDepth: number",
      doc: "Hard depth cap; the balanced invariant keeps real depth far below it.",
      invoke: (tree) => tree.maxDepth,
      resultKind: "number",
    },
    {
      name: "isEmpty",
      signature: "isEmpty(): boolean",
      doc: "True when the index holds no entries.",
      invoke: (tree) => tree.isEmpty(),
      resultKind: "boolean",
    },
    {
      name: "clear",
      signature: "clear(): void",
      doc: "Drop every entry and reset the decomposition.",
      invoke: (tree) => {
        const result = tree.clear();
        clearApprox(tree);
        return result;
      },
      resultKind: "void",
      mutates: true,
    },
    {
      name: "toArray",
      signature: "toArray(): T[]",
      doc: "Copy the live values in insertion order.",
      invoke: (tree) => tree.toArray(),
      resultKind: "list",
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
      doc: "Check cell containment, holes, fair-split/shrink invariants, and entry counts.",
      invoke: (tree) => tree.validate(),
    },
    {
      name: "[Symbol.iterator]()",
      signature: "[Symbol.iterator](): IterableIterator<T>",
      doc: "Iterate a snapshot of the values in insertion order.",
      invoke: (tree) => tree[Symbol.iterator](),
      resultKind: "iterator",
      note: "Snapshot iterator: mutating the index before consuming it throws ConcurrentModificationError.",
    },
  ],

  statics: [
    {
      name: "deserialize",
      signature: "static deserialize<T>(json: unknown): BBDTree<T>",
      doc: "Rebuild a BBD-tree from the JSON record produced by serialize().",
      params: [
        {
          name: "json",
          type: "string | object",
          required: true,
          kind: "json",
          placeholder: '{"type":"BBDTree","version":1,"dimensions":2,"epsilon":0.25,"entries":[]}',
          description: "Serialized record (string or already-parsed object).",
        },
      ],
      invoke: (args) => {
        const tree = BBDTree.deserialize<unknown>(args[0]);
        clearApprox(tree);
        return tree;
      },
      returnsInstance: true,
    },
  ],

  visualizer: {
    view: "Nested cells + query ball",
    note: "Real decomposition: outer cells, holes and shrink boxes are the stored fields of the live `_root` nodes; boxes are drawn shallow-first and capped at 80. Cells dimmed as 'pruned' are recomputed with the library's rule (inner-box distance > d/(1+ε)) at the last query distance — not a recorded visit log.",
    render(host, tree) {
      const entries = spatialEntries(tree);
      const root = rootOf(tree);
      const query = recallApprox(tree);
      if (entries.length === 0) {
        renderSpatialEmpty(host, "empty BBD-tree — insert a point or run build()");
        return;
      }
      if (root === null) {
        renderSpatialEmpty(host, "BBD-tree internals are not reachable on this instance — cannot draw the real decomposition");
        return;
      }
      if (tree.dimensions !== DIMENSIONS) {
        renderSpatialEmpty(host, `this view draws 2-D trees; this index has ${tree.dimensions} dimensions`);
        return;
      }

      const cells = collectCells(root);
      const shown = cells.slice(0, MAX_CELLS);
      const hidden = cells.length - shown.length;
      const best = query?.kind === "nearest" ? query.hits[0]?.distance : undefined;
      const limit = best === undefined ? undefined : shrunkenWidth(best, tree.epsilon);
      let pruned = 0;

      const cellRects: RectSpec[] = [];
      const holes: RectSpec[] = [];
      const shrinks: RectSpec[] = [];
      for (const { node, depth } of shown) {
        const inner = rectOf(node.inner);
        const isPruned = limit !== undefined && distanceToRect(query?.kind === "nearest" ? query.point : [0, 0], inner) > limit + 1e-9;
        if (isPruned) pruned++;
        cellRects.push({
          ...rectOf(node.outer),
          depth,
          tone: isPruned ? "dim" : undefined,
          dashed: node.kind === SHRINK || isPruned,
        });
        if (node.hole !== null) holes.push({ ...rectOf(node.hole), depth, dashed: true });
        if (node.shrinkBox !== null) shrinks.push({ ...rectOf(node.shrinkBox), depth, dashed: true });
      }

      const hitLabels = new Set((query?.kind === "nearest" ? query.hits : []).map((hit) => valueLabel(hit.value)));
      const points: ScatterPoint[] = entries.map((entry) => {
        const label = valueLabel(entry.value);
        return {
          ...toXY(entry.point),
          label,
          title: `${label} · ${formatPoint(entry.point)}`,
          tone: hitLabels.has(label) ? "good" : "normal",
        };
      });

      const markers: ScatterPoint[] = [];
      if (query?.kind === "nearest" && query.exact !== undefined) {
        markers.push({
          ...toXY(query.exact.point),
          label: `exact d=${fmt(query.exact.distance)}`,
          tone: "good",
          radius: 7.5,
        });
      }
      if (query?.kind === "nearest" && query.hits[0] !== undefined) {
        markers.push({
          ...toXY(query.hits[0].point),
          label: `returned d=${fmt(query.hits[0].distance)}`,
          tone: "hot",
          radius: 4,
        });
      }

      const shape = shapeOf(root);
      const idealHeight = shape.leaves > 1 ? Math.ceil(Math.log2(shape.leaves)) : 1;
      const caption = [
        `BBD-tree · 2-D · ε=${fmt(effectiveEpsilon(tree, query))}${usedConstructionEpsilon(query) ? " (construction ε)" : ""} · ${tree.size} points`,
        `${shape.nodes} cells · depth ${shape.height} (ideal ${idealHeight}) · max leaf ${shape.maxLeaf}`,
        query?.kind === "nearest" && query.hits[0] !== undefined
          ? `nearest d=${fmt(query.hits[0].distance)} · pruned ${pruned}/${shown.length} shown cells`
          : describeQuery(query),
        hidden > 0 ? `${hidden} deeper cells hidden` : "",
      ]
        .filter((part) => part.length > 0)
        .join(" · ");

      const chart = createSpatialChart(host, {
        points: [...points, ...markers],
        domain: computeDomain([...points, ...markers]),
        caption,
        minWidth: 640,
        height: 380,
      });

      drawPartition(chart, cellRects, { labels: false, opacity: 0.05 });
      drawPartition(
        chart,
        holes.map((rect) => ({ ...rect, tone: "bad" as const })),
        { labels: false, opacity: 0.1 },
      );
      drawPartition(
        chart,
        shrinks.map((rect) => ({ ...rect, tone: "hot" as const })),
        { labels: false, opacity: 0.06 },
      );

      if (query?.kind === "nearest" && query.hits[0] !== undefined && query.exact !== undefined) {
        drawCircles(chart, [
          {
            ...toXY(query.point),
            r: query.exact.distance,
            label: `true NN ball r=${fmt(query.exact.distance)}`,
            tone: "good",
          },
          {
            ...toXY(query.point),
            r: query.hits[0].distance,
            label: `returned r=${fmt(query.hits[0].distance)}`,
            tone: "hot",
          },
        ]);
        drawScatter(chart, [{ ...toXY(query.point), label: "q", tone: "hot", radius: 5 }]);
      }
      if (query?.kind === "box") {
        drawQueryBox(chart, {
          minX: query.min[0],
          minY: query.min[1],
          maxX: query.max[0],
          maxY: query.max[1],
          label: `search · ε=${fmt(effectiveEpsilon(tree, query))}${usedConstructionEpsilon(query) ? " (construction ε)" : ""} · ${query.count} hit${query.count === 1 ? "" : "s"}`,
        });
      }
      if (query?.kind === "annulus") {
        drawCircles(chart, [
          { ...toXY(query.center), r: query.outer, label: `R=${fmt(query.outer)}`, tone: "hot" },
          { ...toXY(query.center), r: query.inner, label: `r=${fmt(query.inner)}`, tone: "dim" },
        ]);
      }

      drawScatter(chart, points);
      drawScatter(chart, markers, { labels: true });
      chart.legend([
        { label: "outer cell (depth-tinted)", color: "#6d8bff", shape: "square" },
        { label: "hole (excluded region)", color: "#ff6b6b", shape: "line" },
        { label: "shrink box", color: "#ffb454", shape: "line" },
        { label: "pruned cell (dim)", color: "#7d879c", shape: "square" },
      ]);
    },
    dispose(host) {
      host.replaceChildren();
    },
  },

  deriveState: (tree) => {
    const shape = shapeOf(rootOf(tree));
    const ideal = shape.leaves > 1 ? Math.ceil(Math.log2(shape.leaves)) : 1;
    const query = recallApprox(tree);
    const fields = [
      { label: "size", value: String(tree.size) },
      { label: "dimensions", value: String(tree.dimensions) },
      { label: "epsilon", value: fmt(tree.epsilon) },
      { label: "leaf size", value: String(tree.leafSize) },
      { label: "max depth cap", value: String(tree.maxDepth) },
      { label: "cells / height", value: `${shape.nodes} / ${shape.height}`, hint: `ideal height for ${shape.leaves} leaves is ${ideal}` },
      { label: "balance", value: `${shape.height} vs ${ideal}`, hint: "actual depth / perfect-binary depth; ≤ 3·log_{3/2}(n/leafSize)+3" },
      { label: "leaves", value: `${shape.leaves} · max ${shape.maxLeaf} entries`, hint: `${shape.shrinks} shrink nodes, ${shape.holes} cells with a hole` },
    ];
    if (query?.kind === "nearest" && query.exact !== undefined && query.hits[0] !== undefined) {
      const ratio = distanceRatio(query.hits[0].distance, query.exact.distance);
      fields.push(
        { label: "exact / returned", value: `${fmt(query.exact.distance)} → ${fmt(query.hits[0].distance)}` },
        { label: "ratio", value: ratio === undefined ? "n/a" : `×${fmt(ratio)}`, hint: `bound ≤ 1+ε = ${fmt(1 + query.epsilon)}` },
      );
    } else if (query?.kind === "box") {
      const epsilon = effectiveEpsilon(tree, query);
      fields.push(
        {
          label: "query ε",
          value: fmt(epsilon),
          hint:
            query.epsilonSource === "construction"
              ? `no ε argument supplied · construction ε · widened box (1+ε) = ${fmt(1 + epsilon)}`
              : `effective for this search · widened box (1+ε) = ${fmt(1 + epsilon)}`,
        },
        { label: "last query", value: describeQuery(query) },
      );
    } else {
      fields.push({ label: "last query", value: describeQuery(query) });
    }
    return fields;
  },
});

/** ε actually used by the last ε-bearing query; the construction ε when no such query ran. */
function effectiveEpsilon(
  tree: BBDTree<unknown>,
  query: ReturnType<typeof recallApprox>,
): number {
  if (query?.kind === "nearest") return query.epsilon;
  if (query?.kind === "box") return query.epsilon ?? tree.epsilon;
  return tree.epsilon;
}

/** True when the remembered box query ran with the construction ε because no argument was given. */
function usedConstructionEpsilon(query: ReturnType<typeof recallApprox>): boolean {
  return query?.kind === "box" && query.epsilonSource === "construction";
}

function describeQuery(query: ReturnType<typeof recallApprox>): string {
  if (query === undefined) return "no query yet";
  switch (query.kind) {
    case "nearest":
      return `nearest k=${query.k} → ${query.hits.length} hit${query.hits.length === 1 ? "" : "s"}`;
    case "box":
      return `search → ${query.count} hit${query.count === 1 ? "" : "s"}`;
    case "annulus":
      return `annulus [${fmt(query.inner)}, ${fmt(query.outer)}] → ${query.hits.length} hit${query.hits.length === 1 ? "" : "s"}`;
    case "kernel":
      return "kernel build";
  }
}
