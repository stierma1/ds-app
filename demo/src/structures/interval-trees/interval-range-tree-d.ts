/**
 * PHASE 6 — RangeTreeD / RangeTree2D adapter (Part 17, id `interval-range-tree-d`).
 *
 * ⚠️ This is the module's dedicated id. The `spatial` module already registers the same library
 * class under `range-tree-d`; Part 17 owns this second page so the interval & range chapter is
 * complete, and the registry's duplicate-id guard stays happy.
 *
 * The drawing is the real structure: the primary x-partition, each node's subtree box and the
 * canonical decomposition of the last box query are read from the live private `_root`, including
 * each node's secondary sorted array over y.
 */
import { RangeTreeD } from "@ds/interval-trees/index.ts";
import { euclideanDistance } from "@ds/spatial/index.ts";
import { arg, defineStructure, optArg } from "../../registry/types.ts";
import {
  computeDomain,
  createSpatialChart,
  depthColor,
  drawPartition,
  drawPolyline,
  drawQueryBox,
  drawScatter,
  drawSplits,
  makePointSet,
  renderSpatialEmpty,
  valueLabel,
} from "../spatial/spatial-viz.ts";
import type { RectSpec, ScatterPoint, SplitSpec } from "../spatial/spatial-viz.ts";
import {
  describeQuery,
  distanceStatics,
  distanceToBox,
  formatHits,
  formatPoint,
  numberParam,
  parseEntries,
  pointParam,
  recallQuery,
  rememberQuery,
  spatialEntries,
  toXY,
} from "../spatial/shared.ts";
import type { LabeledPoint, QueryHit } from "../spatial/shared.ts";
import { renderCells, subHost } from "./one-d.ts";
import { createQueryMemory, trimNumber } from "./shared.ts";

const DIMENSIONS = 2;
const SEED_COUNT = 12;
const INITIAL_MIN: readonly [number, number] = [2.5, 3];
const INITIAL_MAX: readonly [number, number] = [7, 7.5];

interface EntryView {
  point: number[];
  value: unknown;
  seq: number;
  active: boolean;
}

interface RangeNodeView {
  dim: number;
  entry: EntryView;
  left: RangeNodeView | null;
  right: RangeNodeView | null;
  secondary: RangeNodeView | null;
  sorted: EntryView[] | null;
  min: number[];
  max: number[];
}

function rootOf(tree: RangeTreeD<unknown>): RangeNodeView | null {
  const root = (tree as unknown as { _root?: RangeNodeView | null })._root;
  if (root === null || root === undefined) return null;
  return typeof root === "object" && "entry" in root && "dim" in root ? root : null;
}

function heightOf(root: RangeNodeView | null): number {
  if (root === null) return 0;
  let best = 0;
  const stack: Array<{ node: RangeNodeView; depth: number }> = [{ node: root, depth: 1 }];
  while (stack.length > 0) {
    const { node, depth } = stack.pop() as { node: RangeNodeView; depth: number };
    best = Math.max(best, depth);
    if (node.left !== null) stack.push({ node: node.left, depth: depth + 1 });
    if (node.right !== null) stack.push({ node: node.right, depth: depth + 1 });
  }
  return best;
}

function countSecondary(root: RangeNodeView | null): number {
  if (root === null) return 0;
  let count = 0;
  const stack: RangeNodeView[] = [root];
  while (stack.length > 0) {
    const node = stack.pop() as RangeNodeView;
    if (node.sorted !== null) count++;
    if (node.left !== null) stack.push(node.left);
  }
  return count;
}

/** Vertical primary split planes plus a faint rectangle per node's subtree extent. */
function collectPartition(root: RangeNodeView | null): { splits: SplitSpec[]; boxes: RectSpec[] } {
  const splits: SplitSpec[] = [];
  const boxes: RectSpec[] = [];
  const walk = (node: RangeNodeView | null, depth: number): void => {
    if (node === null) return;
    const dim = node.dim % DIMENSIONS;
    const yLo = node.min[1] as number;
    const yHi = node.max[1] as number;
    if (node.left !== null || node.right !== null) {
      splits.push(
        dim === 0
          ? { axis: "x", at: node.entry.point[0] as number, from: yLo, to: yHi, depth }
          : {
              axis: "y",
              at: node.entry.point[1] as number,
              from: node.min[0] as number,
              to: node.max[0] as number,
              depth,
            },
      );
    }
    boxes.push({
      minX: node.min[0] as number,
      minY: yLo,
      maxX: node.max[0] as number,
      maxY: yHi,
      depth,
      tone: "dim",
      opacity: 0.04,
    });
    walk(node.left, depth + 1);
    walk(node.right, depth + 1);
  };
  walk(root, 0);
  return { splits, boxes };
}

interface CanonicalView {
  node: RangeNodeView;
  count: number;
  xLo: number;
  xHi: number;
}

/** Canonical decomposition of the box query, mirroring the library's prune-and-descend walk. */
function canonicalNodes(
  root: RangeNodeView | null,
  min: readonly number[],
  max: readonly number[],
): { canonical: CanonicalView[]; partial: number } {
  const canonical: CanonicalView[] = [];
  let partial = 0;
  const walk = (node: RangeNodeView | null): void => {
    if (node === null) return;
    const lo = min[0] as number;
    const hi = max[0] as number;
    if ((node.max[0] as number) < lo || (node.min[0] as number) > hi) return;
    if ((node.min[0] as number) >= lo && (node.max[0] as number) <= hi) {
      const yLo = min[1] as number;
      const yHi = max[1] as number;
      const count = (node.sorted ?? []).filter((entry) => {
        const y = entry.point[1] as number;
        return y >= yLo && y <= yHi;
      }).length;
      canonical.push({
        node,
        count,
        xLo: node.min[0] as number,
        xHi: node.max[0] as number,
      });
      return;
    }
    partial++;
    walk(node.left);
    walk(node.right);
  };
  walk(root);
  return { canonical, partial };
}

function recordBox(tree: RangeTreeD<unknown>, min: number[], max: number[]): void {
  const root = rootOf(tree);
  const results = tree.search({ min, max });
  const center = min.map((value, axis) => (value + (max[axis] as number)) / 2);
  const entries = spatialEntries(tree);
  const hits: QueryHit[] = results.map((value) => {
    const match = entries.find((entry) => valueLabel(entry.value) === valueLabel(value));
    return {
      value,
      distance: match ? euclideanDistance(center, match.point) : distanceToBox(center, min, max),
    };
  });
  const { canonical, partial } = canonicalNodes(root, min, max);
  rememberQuery(tree, {
    kind: "box",
    min,
    max,
    hits,
    visited: entries.map((entry) => toXY(entry.point)),
  });
  queryMemory.remember(tree, {
    canonical: canonical.map((item) => ({ count: item.count, xLo: item.xLo, xHi: item.xHi })),
    partial,
  });
}

interface CanonicalSummary {
  canonical: Array<{ count: number; xLo: number; xHi: number }>;
  partial: number;
}

const queryMemory = createQueryMemory<CanonicalSummary>();

export const intervalRangeTreeD = defineStructure<RangeTreeD<unknown>>({
  meta: {
    id: "interval-range-tree-d",
    name: "RangeTreeD",
    module: "interval-trees",
    phase: 6,
    family: "d-dimensional range tree (2-D reporting)",
    summary:
      "The d-dimensional range tree, also exported as `RangeTree2D`: a balanced primary tree on the first coordinate whose nodes carry structures on the next coordinate (sorted arrays at the last level), so an axis-aligned box query reports in O(log^d n + k) with O(n log^{d-1} n) memory.",
    useCases:
      "Mostly a teaching/building block structure: it is the textbook answer to orthogonal range reporting (\"every point inside this box\") with a worst-case O(log^d n + k) bound, but it pays O(n log^{d-1} n) memory and rebuilds in full after any write. In practice box queries over 2-3-D points are served by a kd-tree (linear memory, O(√n + k) worst case in 2-D, also does nearest neighbour), an R-tree, or a B-tree over a composite or space-filling-curve key. Choose the range tree when the point set is static or bulk-loaded, queries are boxes, and a guaranteed polylogarithmic bound matters more than memory. If one side of the box is open, a priority search tree answers it in linear memory.",
    complexity: [
      { operation: "build", bound: "O(n log^{d-1} n)", note: "O(n log n) in 2-D" },
      { operation: "insert", bound: "O(d) amortized + deferred rebuild", note: "records the entry and marks the tree dirty" },
      { operation: "delete", bound: "O(d) amortized + deferred rebuild", note: "exact-coordinate deletion index; marks the tree dirty" },
      { operation: "next box query after a write", bound: "+ O(n log^{d-1} n)", note: "lazy full rebuild" },
      { operation: "search (box)", bound: "O(log^d n + k) + O(k log k)", note: "O(log² n + k) in 2-D; no fractional cascading; results sorted into insertion order" },
      { operation: "orthogonalRange / range(min, max)", bound: "O(log^d n + k)", note: "aliases of search returning values" },
      { operation: "nearest", bound: "O(n log k + k log k)", note: "not augmented for distance — exact linear scan" },
      { operation: "range(point, radius)", bound: "O(n + k log k)", note: "linear scan, then a sort of the k hits by distance; never triggers the rebuild" },
      { operation: "size / isEmpty", bound: "O(1)" },
      { operation: "toArray / serialize", bound: "O(n)" },
      { operation: "validate", bound: "O(n log^{d-1} n)", note: "O(n log n) in 2-D; entries only while a rebuild is pending" },
    ],
    caveats: [
      "Memory is O(n log^{d-1} n): every primary node stores a secondary structure over its subtree, so a 2-D tree holds about n log n entries, not n.",
      "Writes are lazy: insert/delete only mark the tree dirty and the next box query rebuilds it in O(n log^{d-1} n), so bulk-load with build() when you can.",
      "The id here is `interval-range-tree-d`; the identical class is also registered by the spatial chapter as `range-tree-d`, deliberately on a separate page.",
      "Box bounds are closed on both ends; search({min, max}) reports values, while range(min, max) is the same query in the Part 17 spelling.",
      "The metric overload range(point, radius) is inherited from Part 15, is a linear scan, and returns nearest-result objects, not values — keep the two forms straight.",
    ],
    tags: ["range tree", "RangeTreeD", "RangeTree2D", "2-D", "orthogonal range", "rectangle query", "canonical nodes"],
  },

  factory: {
    create: (ctx) => {
      const tree = new RangeTreeD<unknown>({ dimensions: DIMENSIONS });
      for (const { point, label } of makePointSet(ctx.seed, SEED_COUNT, {
        min: 0,
        max: 10,
        separation: 1.1,
        decimals: 1,
      })) {
        tree.insert(point, label);
      }
      recordBox(tree, [INITIAL_MIN[0], INITIAL_MIN[1]], [INITIAL_MAX[0], INITIAL_MAX[1]]);
      return tree;
    },
    initialState:
      "12 seeded labelled points in a 10×10 square, bulk-inserted into a 2-D range tree (primary tree on x, secondary sorted arrays on y), then search([2.5, 3] … [7, 7.5]) so the canonical decomposition is visible on the first frame.",
  },

  methods: [
    {
      name: "build",
      signature: "build(points: Iterable<[Point, T]>): void",
      doc: "Replace the contents with point/value pairs and rebuild the primary and secondary structures.",
      params: [
        {
          name: "points",
          type: "Iterable<[Point, T]>",
          required: true,
          kind: "json",
          placeholder: '[[[1, 2], "A"], [[4, 5], "B"]]',
          description: "JSON array of [point, value] pairs; bare points get labels P1, P2, ….",
        },
      ],
      invoke: (tree, args) => {
        const entries = parseEntries(arg(args, 0, "points"), DIMENSIONS) as LabeledPoint[];
        const result = tree.build(entries);
        rememberQuery(tree, undefined);
        queryMemory.remember(tree, undefined);
        return result;
      },
      resultKind: "void",
      mutates: true,
    },
    {
      name: "insert",
      signature: "insert(point: Point, value: T): void",
      doc: "Store one point; the range tree rebuilds lazily on the next query.",
      params: [pointParam("point", "Coordinates of the point to insert."), {
        name: "value",
        type: "T",
        required: true,
        kind: "value",
        placeholder: 'Q, 42, "note"',
        description: "Value stored with the point.",
      }],
      invoke: (tree, args) => {
        const result = tree.insert(arg<number[]>(args, 0, "point"), arg(args, 1, "value"));
        rememberQuery(tree, undefined);
        queryMemory.remember(tree, undefined);
        return result;
      },
      resultKind: "void",
      mutates: true,
    },
    {
      name: "delete",
      signature: "delete(point: Point, value?: T): boolean",
      doc: "Remove the oldest entry at a point (optionally only when its value matches).",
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
        const result = tree.delete(arg<number[]>(args, 0, "point"), optArg(args, 1));
        rememberQuery(tree, undefined);
        queryMemory.remember(tree, undefined);
        return result;
      },
      resultKind: "boolean",
      mutates: true,
    },
    {
      name: "search",
      signature: "search(bounds: { min: Point; max: Point }): T[]",
      doc: "Report every value inside a closed axis-aligned box, in insertion order.",
      params: [
        pointParam("min", "Lower corner of the box (inclusive)."),
        pointParam("max", "Upper corner of the box (inclusive)."),
      ],
      invoke: (tree, args) => {
        const min = arg<number[]>(args, 0, "min");
        const max = arg<number[]>(args, 1, "max");
        recordBox(tree, min, max);
        return tree.search({ min, max });
      },
      resultKind: "list",
      formatResult: (value) => describeResult(value),
    },
    {
      name: "orthogonalRange",
      signature: "orthogonalRange(min: Point, max: Point): T[]",
      doc: "Part 17 spelling of the closed box query; identical to search() but returns values directly.",
      params: [
        pointParam("min", "Lower corner of the box (inclusive)."),
        pointParam("max", "Upper corner of the box (inclusive)."),
      ],
      invoke: (tree, args) => {
        const min = arg<number[]>(args, 0, "min");
        const max = arg<number[]>(args, 1, "max");
        recordBox(tree, min, max);
        return tree.orthogonalRange(min, max);
      },
      resultKind: "list",
      formatResult: (value) => describeResult(value),
    },
    {
      name: "range",
      signature: "range(min: Point, max: Point): T[]",
      doc: "Closed box query; the Part 15 overload range(point, radius) is instead the metric radius query (nearest cards cover that shape).",
      params: [
        pointParam("min", "Lower corner of the box (inclusive)."),
        pointParam("max", "Upper corner of the box (inclusive)."),
      ],
      invoke: (tree, args) => {
        const min = arg<number[]>(args, 0, "min");
        const max = arg<number[]>(args, 1, "max");
        recordBox(tree, min, max);
        return tree.range(min, max);
      },
      resultKind: "list",
      formatResult: (value) => describeResult(value),
    },
    {
      name: "nearest",
      signature: "nearest(point: Point, k?: number): NearestResult<T>[]",
      doc: "Inherited from the point-index base: the k entries closest to a point under the index metric.",
      params: [
        pointParam("point", "Query point."),
        numberParam("k", "number", "How many neighbours to return.", {
          required: false,
          defaultValue: "1",
          placeholder: "1",
        }),
      ],
      invoke: (tree, args) => {
        const point = arg<number[]>(args, 0, "point");
        const k = optArg<number>(args, 1) ?? 1;
        return tree.nearest(point, k);
      },
      resultKind: "list",
      formatResult: (value) => formatHits(value),
      note: "This is the metric nearest-neighbour query inherited from Part 15, not part of the box-reporting contract; a range tree answers it without the pruning a kd-tree would use.",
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
      doc: "Fixed dimensionality this index was built for (this page uses 2).",
      invoke: (tree) => tree.dimensions,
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
      doc: "Drop every entry and reset the tree.",
      invoke: (tree) => {
        const result = tree.clear();
        rememberQuery(tree, undefined);
        queryMemory.remember(tree, undefined);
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
      doc: "Check the size counter, the primary partition and every secondary array.",
      invoke: (tree) => tree.validate(),
    },
    {
      name: "[Symbol.iterator]()",
      signature: "[Symbol.iterator](): IterableIterator<T>",
      doc: "Iterate a snapshot of the values in insertion order.",
      invoke: (tree) => tree[Symbol.iterator](),
      resultKind: "iterator",
    },
  ],

  statics: [
    {
      name: "deserialize",
      signature: "static deserialize<T>(json: unknown, options?): RangeTreeD<T>",
      doc: "Rebuild the range tree from serialize() output; the metric is a function and is not serialized.",
      params: [
        {
          name: "json",
          type: "string | object",
          required: true,
          kind: "json",
          placeholder: '{"type":"RangeTreeD","version":1,"dimensions":2,"entries":[[[1,2],"A"]]}',
          description: "Serialized RangeTreeD record.",
        },
      ],
      invoke: (args) => RangeTreeD.deserialize(args[0], { dimensions: DIMENSIONS }),
      returnsInstance: true,
    },
    ...distanceStatics,
  ],

  visualizer: {
    view: "Primary tree + canonical rectangle decomposition",
    note: "Real structure: the split planes, subtree boxes, secondary arrays and canonical decomposition come from the live private `_root`, not from a reconstruction. The shaded rectangle is the query itself; the outlined boxes are the canonical nodes whose secondary arrays the query reads. Results are the library's return value.",
    render(host, tree) {
      host.replaceChildren();
      const entries = spatialEntries(tree);
      const root = rootOf(tree);
      const query = recallQuery(tree);
      if (entries.length === 0) {
        renderSpatialEmpty(host, "empty range tree — insert a point or run build()");
        return;
      }
      if (root === null) {
        renderSpatialEmpty(host, "range tree internals are not reachable on this instance — cannot draw the real partition");
        return;
      }

      const points: ScatterPoint[] = entries.map((entry) => ({
        ...toXY(entry.point),
        label: valueLabel(entry.value),
        title: `${valueLabel(entry.value)} · ${formatPoint(entry.point)}`,
      }));
      const hitLabels = new Set((query?.hits ?? []).map((hit) => valueLabel(hit.value)));
      for (const point of points) {
        if (point.label !== undefined && hitLabels.has(point.label)) point.tone = "good";
      }

      const domain = computeDomain(points);
      const chartHost = subHost(host);
      const chart = createSpatialChart(chartHost, {
        points,
        domain,
        caption: `range tree (2-D) · ${tree.size} point${tree.size === 1 ? "" : "s"} · depth ${heightOf(root)} · ${describeQuery(query)}`,
        minWidth: 560,
      });

      const { splits, boxes } = collectPartition(root);
      drawSplits(chart, splits);
      drawPartition(chart, boxes);
      if (query?.kind === "box") {
        drawQueryBox(chart, {
          minX: query.min[0] as number,
          minY: query.min[1] as number,
          maxX: query.max[0] as number,
          maxY: query.max[1] as number,
          label: `search · ${query.hits.length} hit${query.hits.length === 1 ? "" : "s"}`,
        });
        const summary = queryMemory.recall(tree);
        for (const node of summary?.canonical ?? []) {
          drawPartition(chart, [
            {
              minX: node.xLo,
              minY: domain.minY,
              maxX: node.xHi,
              maxY: domain.maxY,
              depth: 1,
              tone: "hot",
              opacity: 0.05,
            },
          ]);
        }
      }
      drawScatter(chart, points);
      chart.legend([
        { label: "primary split plane", color: depthColor(0), shape: "line" },
        { label: "canonical node (secondary arrays read)", color: "#ffb454", shape: "line" },
        { label: "reported point", color: "#5ad48a", shape: "dot" },
      ]);

      const summary = queryMemory.recall(tree);
      if (summary === undefined || summary.canonical.length === 0) return;

      const tableHost = subHost(host);
      renderCells(tableHost, {
        caption: `canonical decomposition of the last box query · ${summary.canonical.length} node${summary.canonical.length === 1 ? "" : "s"} fully inside, ${summary.partial} partially visited · each canonical node binary-searches its secondary y-array`,
        rows: summary.canonical.map((node, index) => ({
          label: `#${index + 1}`,
          cells: [
            { text: `[${trimNumber(node.xLo)}, ${trimNumber(node.xHi)}]`, tone: "hot" as const },
            { text: String(node.count), tone: node.count > 0 ? ("good" as const) : ("dim" as const) },
          ],
        })),
        colLabels: ["x-span", "reported"],
        minWidth: 360,
      });
    },
    dispose(host) {
      host.replaceChildren();
    },
  },

  deriveState: (tree) => {
    const root = rootOf(tree);
    const query = recallQuery(tree);
    const summary = queryMemory.recall(tree);
    const entries = spatialEntries(tree);
    return [
      { label: "size", value: String(tree.size) },
      { label: "points", value: String(entries.length) },
      { label: "depth", value: String(heightOf(root)) },
      { label: "secondary arrays", value: String(countSecondary(root)), hint: "one sorted y-array per primary node" },
      { label: "last query", value: describeQuery(query), hint: summary === undefined ? "no box query yet" : `${summary.canonical.length} canonical node(s)` },
    ];
  },
});

function describeResult(value: unknown): string {
  if (!Array.isArray(value)) return String(value);
  if (value.length === 0) return "no results";
  return `${value.length} result${value.length === 1 ? "" : "s"}: ${value.map((item) => valueLabel(item)).join(" · ")}`;
}
