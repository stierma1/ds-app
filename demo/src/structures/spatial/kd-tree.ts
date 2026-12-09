/**
 * PHASE 6 — KdTree adapter.
 *
 * Visualizes the REAL tree: split planes, traversal path and query overlays are read from the
 * live instance's `_root` (TypeScript-`private`, still reachable at runtime). If a future
 * refactor removes that field the view degrades to an explicit empty state instead of
 * inventing a partition.
 */
import { KdTree, euclideanDistance } from "@ds/spatial/index.ts";
import { arg, defineStructure, optArg } from "../../registry/types.ts";
import type { ParamDescriptor } from "../../registry/types.ts";
import {
  createSpatialChart,
  computeDomain,
  depthColor,
  drawCircles,
  drawPolyline,
  drawQueryBox,
  drawScatter,
  drawSplits,
  makePointSet,
  renderSpatialEmpty,
  valueLabel,
} from "./spatial-viz.ts";
import type { Domain, Pt, ScatterPoint, SplitSpec } from "./spatial-viz.ts";
import {
  describeQuery,
  distanceStatics,
  distanceToBox,
  formatHits,
  formatPoint,
  numberParam,
  parseEntries,
  parsePoint,
  pointParam,
  recallQuery,
  rememberQuery,
  spatialEntries,
  toXY,
} from "./shared.ts";
import type { LabeledPoint, QueryHit } from "./shared.ts";

const DIMENSIONS = 2;
const SEED_COUNT = 16;
const INITIAL_QUERY: readonly [number, number] = [6.5, 6.5];
const INITIAL_K = 3;

/* -------------------------------------------------------------------------- */
/* Real-tree access                                                            */
/* -------------------------------------------------------------------------- */

interface KdEntryView {
  point: number[];
  value: unknown;
  seq: number;
  active: boolean;
}

interface KdNodeView {
  entry: KdEntryView;
  left: KdNodeView | null;
  right: KdNodeView | null;
  size: number;
}

/** Read the live root without pretending it is public: validate the shape before use. */
function rootOf(tree: KdTree<unknown>): KdNodeView | null {
  const root = (tree as unknown as { _root?: KdNodeView | null })._root;
  if (root === null || root === undefined) return null;
  return typeof root === "object" && "entry" in root && "left" in root ? root : null;
}

function heightOf(root: KdNodeView | null): number {
  if (root === null) return 0;
  const stack: Array<{ node: KdNodeView; depth: number }> = [{ node: root, depth: 1 }];
  let best = 0;
  while (stack.length > 0) {
    const { node, depth } = stack.pop() as { node: KdNodeView; depth: number };
    best = Math.max(best, depth);
    if (node.left !== null) stack.push({ node: node.left, depth: depth + 1 });
    if (node.right !== null) stack.push({ node: node.right, depth: depth + 1 });
  }
  return best;
}

/** Every node's split plane, clipped to the box its subtree occupies. */
function collectSplits(
  root: KdNodeView | null,
  domain: Domain,
): SplitSpec[] {
  const splits: SplitSpec[] = [];
  const walk = (node: KdNodeView | null, depth: number, box: Domain): void => {
    if (node === null) return;
    const axis = depth % DIMENSIONS;
    const at = node.entry.point[axis] as number;
    if (node.left !== null || node.right !== null) {
      splits.push(
        axis === 0
          ? { axis: "x", at, from: box.minY, to: box.maxY, depth }
          : { axis: "y", at, from: box.minX, to: box.maxX, depth },
      );
    }
    if (axis === 0) {
      walk(node.left, depth + 1, { ...box, maxX: at });
      walk(node.right, depth + 1, { ...box, minX: at });
    } else {
      walk(node.left, depth + 1, { ...box, maxY: at });
      walk(node.right, depth + 1, { ...box, minY: at });
    }
  };
  walk(root, 0, domain);
  return splits;
}

function traceBox(root: KdNodeView | null, min: readonly number[], max: readonly number[]): Pt[] {
  const visited: Pt[] = [];
  const walk = (node: KdNodeView | null, depth: number): void => {
    if (node === null) return;
    visited.push(toXY(node.entry.point));
    const axis = depth % DIMENSIONS;
    const coordinate = node.entry.point[axis] as number;
    if ((min[axis] as number) <= coordinate) walk(node.left, depth + 1);
    if ((max[axis] as number) >= coordinate) walk(node.right, depth + 1);
  };
  walk(root, 0);
  return visited;
}

/** Replays `KdTree.nearest`'s visit order over the real tree, including its pruning rule. */
function traceNearest(root: KdNodeView | null, point: readonly number[], k: number): Pt[] {
  const visited: Pt[] = [];
  const best: number[] = [];
  const walk = (node: KdNodeView | null, depth: number): void => {
    if (node === null) return;
    visited.push(toXY(node.entry.point));
    best.push(euclideanDistance(point, node.entry.point));
    best.sort((a, b) => a - b);
    if (best.length > k) best.pop();
    const axis = depth % DIMENSIONS;
    const difference = (point[axis] as number) - (node.entry.point[axis] as number);
    const near = difference < 0 ? node.left : node.right;
    const far = difference < 0 ? node.right : node.left;
    walk(near, depth + 1);
    const threshold = best.length >= k ? (best[best.length - 1] as number) : Infinity;
    if (!Number.isFinite(threshold) || Math.abs(difference) <= threshold) walk(far, depth + 1);
  };
  walk(root, 0);
  return visited;
}

function traceRadius(root: KdNodeView | null, point: readonly number[], radius: number): Pt[] {
  const visited: Pt[] = [];
  const walk = (node: KdNodeView | null, depth: number): void => {
    if (node === null) return;
    visited.push(toXY(node.entry.point));
    const axis = depth % DIMENSIONS;
    const difference = (point[axis] as number) - (node.entry.point[axis] as number);
    if (difference <= radius) walk(node.left, depth + 1);
    if (difference >= -radius) walk(node.right, depth + 1);
  };
  walk(root, 0);
  return visited;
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

const kParam = numberParam("k", "number", "How many neighbours to return; 0 returns none.", {
  required: false,
  defaultValue: "1",
  placeholder: "1",
});

const radiusParam = numberParam("radius", "number", "Search radius under the index metric.", {
  integer: false,
  defaultValue: "2",
  placeholder: "2.5",
});

/* -------------------------------------------------------------------------- */
/* Adapter                                                                     */
/* -------------------------------------------------------------------------- */

export const kdTree = defineStructure<KdTree<unknown>>({
  meta: {
    id: "kd-tree",
    name: "KdTree",
    module: "spatial",
    phase: 6,
    family: "Spatial point index",
    summary:
      "Binary tree over points that splits on one coordinate per level at the median; the default exact index for nearest-neighbour, k-NN, radius and box queries on low-dimensional (2-D to roughly 10-D) points.",
    useCases:
      "Default choice for exact nearest-neighbour, k-NN, radius and axis-aligned box queries over static or bulk-loaded points in 2 to about 10 dimensions (point clouds, k-NN classifiers, geographic points, feature descriptors). It beats ball and cover trees in low dimensions: in the library's 3-D audit at n = 640k a nearest query cost about 43 distance evaluations here versus roughly 390 for a ball or cover tree. Prefer a uniform grid (SpatialHash) when density is even and the query radius is fixed, as in particle or game broad-phase, but note that grid's nearest() is a linear scan. Past roughly 10 to 20 dimensions the split planes stop pruning: use a ball or vantage-point tree for moderate dimensions or non-Euclidean metrics, and an approximate graph or IVF index for large high-dimensional embedding sets. For rectangles rather than points use an R-tree.",
    complexity: [
      { operation: "build", bound: "O(n log n)", note: "introselect median per level — worst case, not just expected" },
      { operation: "insert", bound: "O(log n) average (random order), O(log² n) amortized worst sequence, O(n log n) worst single insert", note: "BST descent plus a scapegoat rebuild of any subtree whose larger child exceeds 3/4 of it; one insert can trigger an O(m log m) subtree rebuild, and sorted, clustered, or duplicated insertion orders rebuild often enough to cost O(log² n) amortized (measured 10k→640k points)" },
      { operation: "delete", bound: "O(d) amortized, O(n log n) worst (the periodic rebuild)", note: "exact-coordinate map finds the entry; it is tombstoned and the tree rebuilt once tombstones reach 64 and half the live count" },
      { operation: "nearest (d = 2–3)", bound: "O(log n) average", note: "split-plane pruning; O(n) worst case" },
      { operation: "nearest (high d)", bound: "O(n)", note: "pruning dies — see caveats" },
      { operation: "k-nearest", bound: "O(log n + k log k) average", note: "bounded max-heap collector" },
      { operation: "orthogonal range", bound: "O(√n + k) in 2-D", note: "O(n^{1-1/d} + k) on a median-built tree (Lee–Wong); can approach O(n) after unbalanced incremental inserts" },
      { operation: "radius query", bound: "O(log n + k) average", note: "same split-plane pruning; O(n) worst case" },
      { operation: "size / isEmpty", bound: "O(1)" },
      { operation: "toArray / serialize", bound: "O(n)", note: "insertion order, not tree order" },
      { operation: "validate", bound: "O(n·d)" },
    ],
    caveats: [
      "Curse of dimensionality: above roughly 10–20 dimensions (or whenever n is not much larger than 2^d) the split-plane bound stops pruning and nearest-neighbour queries degrade to a linear scan.",
      "Splits are axis-aligned at stored points, not at box midpoints, so clustered or duplicated coordinates give thin, unbalanced regions; the scapegoat rebuild fixes height, not region shape.",
      "With a custom metric, nearest and radius queries fall back to an exact linear scan — the pruning bound is only valid for Euclidean distance. Box search is coordinate-based and stays pruned.",
      "delete() tombstones an entry and the tree is rebuilt once tombstones dominate; toArray() is insertion order, not tree order.",
      "Every point must have exactly `dimensions` coordinates; a mismatched insert throws.",
    ],
    tags: ["spatial", "kd-tree", "nearest neighbour", "range search", "point cloud", "k-nn"],
  },

  factory: {
    create: (ctx) => {
      const tree = new KdTree<unknown>({ dimensions: DIMENSIONS });
      for (const { point, label } of makePointSet(ctx.seed, SEED_COUNT, {
        min: 0,
        max: 10,
        separation: 1.25,
        decimals: 1,
      })) {
        tree.insert(point, label);
      }
      const start = [INITIAL_QUERY[0], INITIAL_QUERY[1]];
      const results = tree.nearest(start, INITIAL_K);
      rememberQuery(tree, {
        kind: "nearest",
        point: start,
        k: INITIAL_K,
        hits: results.map((result) => ({ value: result.value, distance: result.distance })),
        visited: traceNearest(rootOf(tree), start, INITIAL_K),
      });
      return tree;
    },
    initialState:
      "16 labelled points (seeded, at least 1.25 apart) in a 10×10 square, inserted one by one, then nearest([6.5, 6.5], 3) is run so the first paint shows a query.",
  },

  methods: [
    {
      name: "insert",
      signature: "insert(point: Point, value: T): void",
      doc: "Store a value at a point, splitting down the tree and rebuilding an unbalanced subtree if needed.",
      params: [pointParam("point", "Coordinates to insert."), valueParam],
      invoke: (tree, args) => {
        const result = tree.insert(arg(args, 0, "point"), arg(args, 1, "value"));
        rememberQuery(tree, undefined);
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
        rememberQuery(tree, undefined);
        return result;
      },
      resultKind: "boolean",
      mutates: true,
    },
    {
      name: "nearest",
      signature: "nearest(point: Point, k?: number): NearestResult<T>[]",
      doc: "Return up to k nearest values, sorted by increasing distance with insertion-order ties.",
      params: [pointParam("point", "Query point."), kParam],
      invoke: (tree, args) => {
        const point = arg<number[]>(args, 0, "point");
        const k = optArg<number>(args, 1) ?? 1;
        const results = tree.nearest(point, k);
        rememberQuery(tree, {
          kind: "nearest",
          point,
          k,
          hits: results.map((result) => ({ value: result.value, distance: result.distance })),
          visited: traceNearest(rootOf(tree), point, k),
        });
        return results;
      },
      resultKind: "list",
      formatResult: (value) => formatHits(value),
    },
    {
      name: "range",
      signature: "range(point: Point, radius: number): NearestResult<T>[]",
      doc: "Return every value within radius of a point, sorted by distance.",
      params: [pointParam("point", "Center of the radius query."), radiusParam],
      invoke: (tree, args) => {
        const point = arg<number[]>(args, 0, "point");
        const radius = arg<number>(args, 1, "radius");
        const results = tree.range(point, radius);
        rememberQuery(tree, {
          kind: "radius",
          point,
          radius,
          hits: results.map((result) => ({ value: result.value, distance: result.distance })),
          visited: traceRadius(rootOf(tree), point, radius),
        });
        return results;
      },
      resultKind: "list",
      formatResult: (value) => formatHits(value),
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
        rememberQuery(tree, {
          kind: "box",
          min,
          max,
          hits,
          visited: traceBox(rootOf(tree), min, max),
        });
        return results;
      },
      resultKind: "list",
    },
    {
      name: "build",
      signature: "build(points: Iterable<[Point, T]>): void",
      doc: "Replace the contents with a balanced tree over the given point/value pairs.",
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
        return result;
      },
      resultKind: "void",
      mutates: true,
    },
    {
      name: "size",
      signature: "get size(): number",
      doc: "Number of live entries (tombstoned entries are excluded).",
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
      doc: "Check the size counter, every stored point, and the kd-tree split invariants.",
      invoke: (tree) => tree.validate(),
    },
    {
      name: "[Symbol.iterator]()",
      signature: "[Symbol.iterator](): IterableIterator<T>",
      doc: "Iterate a snapshot of the values in insertion order.",
      invoke: (tree) => tree[Symbol.iterator](),
      resultKind: "iterator",
      note: "Snapshot iterator: mutating the tree before consuming it throws ConcurrentModificationError.",
    },
  ],

  statics: [
    {
      name: "deserialize",
      signature: "static deserialize<T>(json: unknown): KdTree<T>",
      doc: "Rebuild a kd-tree from the JSON record produced by serialize().",
      params: [
        {
          name: "json",
          type: "string | object",
          required: true,
          kind: "json",
          placeholder: '{"type":"KdTree","version":1,"dimensions":2,"entries":[[[1,2],"A"]]}',
          description: "Serialized KdTree record (string or already-parsed object).",
        },
      ],
      invoke: (args) => {
        const tree = KdTree.deserialize(args[0]);
        rememberQuery(tree, undefined);
        return tree;
      },
      returnsInstance: true,
    },
    ...distanceStatics,
  ],

  visualizer: {
    view: "Partition + query",
    note: "Real tree: split planes, traversal path and the highlighted nodes come from the live private `_root`, not from a reconstruction. The traversal is replayed with the library's own pruning rule, so a tie exactly on the pruning boundary may differ by one node. Nearest/range results are the library's return value.",
    render(host, tree) {
      const entries = spatialEntries(tree);
      const root = rootOf(tree);
      const query = recallQuery(tree);
      if (entries.length === 0) {
        renderSpatialEmpty(host, "empty kd-tree — insert a point or run build()");
        return;
      }
      if (root === null) {
        renderSpatialEmpty(
          host,
          "kd-tree internals are not reachable on this instance — cannot draw the real partition",
        );
        return;
      }
      if (tree.dimensions !== DIMENSIONS) {
        renderSpatialEmpty(host, `this view draws 2-D trees; this index has ${tree.dimensions} dimensions`);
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
      if (query?.kind === "box") {
        for (const point of points) {
          const { x, y } = point;
          const inside =
            x >= (query.min[0] as number) &&
            x <= (query.max[0] as number) &&
            y >= (query.min[1] as number) &&
            y <= (query.max[1] as number);
          if (inside) point.tone = "good";
        }
      }

      const domain = computeDomain(points);
      const chart = createSpatialChart(host, {
        points,
        domain,
        caption: `kd-tree · 2-D · ${tree.size} point${tree.size === 1 ? "" : "s"} · depth ${heightOf(root)} · ${describeQuery(query)}`,
        minWidth: 560,
      });

      drawSplits(chart, collectSplits(root, domain));

      if (query?.kind === "box") {
        drawQueryBox(chart, {
          minX: query.min[0] as number,
          minY: query.min[1] as number,
          maxX: query.max[0] as number,
          maxY: query.max[1] as number,
          label: `search · ${query.hits.length} hit${query.hits.length === 1 ? "" : "s"}`,
        });
      }
      if (query?.kind === "nearest" && query.hits.length > 0) {
        const radius = Math.max(...query.hits.map((hit) => hit.distance));
        drawCircles(chart, [
          {
            ...toXY(query.point),
            r: radius,
            label: `k=${query.k} · r=${radius.toFixed(2)}`,
            tone: "hot",
          },
        ]);
        drawScatter(chart, [{ ...toXY(query.point), label: "q", tone: "hot", radius: 5 }]);
      }
      if (query?.kind === "radius") {
        drawCircles(chart, [
          {
            ...toXY(query.point),
            r: query.radius,
            label: `r=${query.radius}`,
            tone: "hot",
          },
        ]);
        drawScatter(chart, [{ ...toXY(query.point), label: "q", tone: "hot", radius: 5 }]);
      }
      if (query !== undefined && query.visited.length > 1) {
        drawPolyline(chart, {
          points: query.visited,
          tone: "hot",
          opacity: 0.55,
          label: "traversal",
        });
      }

      drawScatter(chart, points);
      chart.legend([
        { label: "split plane (depth-tinted)", color: depthColor(0), shape: "line" },
        { label: "visited node path", color: "#ffb454", shape: "dashed" },
        { label: "returned point", color: "#5ad48a", shape: "dot" },
      ]);
    },
    dispose(host) {
      host.replaceChildren();
    },
  },

  deriveState: (tree) => {
    const root = rootOf(tree);
    const query = recallQuery(tree);
    return [
      { label: "size", value: String(tree.size) },
      { label: "dimensions", value: String(tree.dimensions) },
      { label: "height", value: String(heightOf(root)), hint: "node count on the deepest root-to-leaf path" },
      { label: "metric", value: "Euclidean" },
      { label: "last query", value: describeQuery(query), hint: `${queryCountText(query)}` },
    ];
  },
});

function queryCountText(query: ReturnType<typeof recallQuery>): string {
  if (query === undefined) return "no query has been run yet";
  return `${query.hits.length} result${query.hits.length === 1 ? "" : "s"} highlighted`;
}
