/**
 * PHASE 6 — BallTree adapter.
 *
 * Draws the REAL ball tree: every circle's centre is a node's stored `center` entry and its radius
 * is the node's own `radius` (the exact maximum distance to its subtree), read from the live
 * instance's private `_root`. Sibling balls overlap — that is a property of the metric split, not a
 * drawing bug, and the view leaves the overlap visible.
 *
 * The "can skip" tone is a replay of the library's own branch-and-bound: children are ordered by
 * `d(query, center) - radius` and every later child is dropped once the bound exceeds the k-th
 * distance.
 */
import { BallTree, euclideanDistance } from "@ds/spatial/index.ts";
import { theme } from "../../viz/index.ts";
import { arg, defineStructure, optArg } from "../../registry/types.ts";
import type { ParamDescriptor } from "../../registry/types.ts";
import {
  computeDomain,
  createSpatialChart,
  drawCircles,
  drawPolyline,
  drawQueryBox,
  drawScatter,
  makePointSet,
  renderSpatialEmpty,
  valueLabel,
} from "./spatial-viz.ts";
import type { Pt, ScatterPoint } from "./spatial-viz.ts";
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
import type { LabeledPoint, QueryHit, SpatialQuery } from "./shared.ts";

const DIMENSIONS = 2;
const SEED_COUNT = 16;
const INITIAL_QUERY: readonly [number, number] = [6.5, 6.5];
const INITIAL_K = 3;

/* -------------------------------------------------------------------------- */
/* Real-tree access                                                            */
/* -------------------------------------------------------------------------- */

interface BallEntryView {
  point: number[];
  value: unknown;
  seq: number;
  active: boolean;
}

interface BallNodeView {
  center: BallEntryView;
  radius: number;
  count: number;
  children: BallNodeView[] | null;
  entries: BallEntryView[] | null;
}

function rootOf(tree: BallTree<unknown>): BallNodeView | null {
  const root = (tree as unknown as { _root?: BallNodeView | null })._root;
  if (root === null || root === undefined) return null;
  return typeof root === "object" && "center" in root && "radius" in root ? root : null;
}

interface NodeAtDepth {
  node: BallNodeView;
  depth: number;
}

function collectNodes(root: BallNodeView | null): NodeAtDepth[] {
  const out: NodeAtDepth[] = [];
  const stack: NodeAtDepth[] = root === null ? [] : [{ node: root, depth: 0 }];
  while (stack.length > 0) {
    const item = stack.pop() as NodeAtDepth;
    out.push(item);
    for (const child of item.node.children ?? []) {
      stack.push({ node: child, depth: item.depth + 1 });
    }
  }
  return out;
}

function heightOf(root: BallNodeView | null): number {
  return collectNodes(root).reduce((best, item) => Math.max(best, item.depth + 1), 0);
}

function leafCount(root: BallNodeView | null): number {
  return collectNodes(root).filter((item) => item.node.entries !== null).length;
}

const entryKey = (point: readonly number[]): string => `${point[0]},${point[1]}`;

type MetricFn = (a: readonly number[], b: readonly number[]) => number;

/** Euclidean distance from a point to a closed box (0 inside). Same bound the library uses. */
function distanceToBounds(point: readonly number[], min: readonly number[], max: readonly number[]): number {
  let sum = 0;
  for (let axis = 0; axis < point.length; axis++) {
    const value = point[axis] as number;
    const lo = min[axis] as number;
    const hi = max[axis] as number;
    const delta = value < lo ? lo - value : value > hi ? value - hi : 0;
    sum += delta * delta;
  }
  return Math.sqrt(sum);
}

interface TraceResult {
  examined: Pt[];
  visited: Set<BallNodeView>;
}

function traceNearest(root: BallNodeView | null, point: readonly number[], k: number, metric: MetricFn): TraceResult {
  const examined: Pt[] = [];
  const visited = new Set<BallNodeView>();
  const best: number[] = [];
  const walk = (node: BallNodeView, centerDistance: number): void => {
    visited.add(node);
    if (node.entries !== null) {
      for (const entry of node.entries) {
        if (!entry.active) continue;
        examined.push(toXY(entry.point));
        best.push(entry === node.center ? centerDistance : metric(point, entry.point));
        best.sort((a, b) => a - b);
        if (best.length > k) best.pop();
      }
      return;
    }
    const children = (node.children ?? []).map((child) => {
      const distance = metric(point, child.center.point);
      return { child, distance, bound: distance - child.radius };
    });
    children.sort((a, b) => a.bound - b.bound);
    for (const item of children) {
      const full = k > 0 && best.length >= k;
      const threshold = full ? (best[best.length - 1] as number) : Number.POSITIVE_INFINITY;
      if (full && item.bound > threshold) break;
      walk(item.child, item.distance);
    }
  };
  if (root !== null) walk(root, metric(point, root.center.point));
  return { examined, visited };
}

function traceRadius(root: BallNodeView | null, point: readonly number[], radius: number, metric: MetricFn): TraceResult {
  const examined: Pt[] = [];
  const visited = new Set<BallNodeView>();
  const walk = (node: BallNodeView, centerDistance: number): void => {
    if (centerDistance - node.radius > radius) return;
    visited.add(node);
    if (node.entries !== null) {
      for (const entry of node.entries) {
        if (entry.active) examined.push(toXY(entry.point));
      }
      return;
    }
    for (const child of node.children ?? []) {
      walk(child, metric(point, child.center.point));
    }
  };
  if (root !== null) walk(root, metric(point, root.center.point));
  return { examined, visited };
}

function traceBox(root: BallNodeView | null, min: readonly number[], max: readonly number[]): TraceResult {
  const examined: Pt[] = [];
  const visited = new Set<BallNodeView>();
  const walk = (node: BallNodeView): void => {
    if (distanceToBounds(node.center.point, min, max) > node.radius) return;
    visited.add(node);
    if (node.entries !== null) {
      for (const entry of node.entries) {
        if (!entry.active) continue;
        const point = entry.point;
        let inside = true;
        for (let axis = 0; axis < DIMENSIONS; axis++) {
          if ((point[axis] as number) < (min[axis] as number) || (point[axis] as number) > (max[axis] as number)) {
            inside = false;
            break;
          }
        }
        if (inside) examined.push(toXY(point));
      }
      return;
    }
    for (const child of node.children ?? []) walk(child);
  };
  if (root !== null) walk(root);
  return { examined, visited };
}

/** Recompute which balls the remembered query would descend into (used only for toning). */
function visitedFor(root: BallNodeView | null, query: SpatialQuery, metric: MetricFn): Set<BallNodeView> {
  if (query.kind === "nearest") return traceNearest(root, query.point, query.k, metric).visited;
  if (query.kind === "radius") return traceRadius(root, query.point, query.radius, metric).visited;
  return traceBox(root, query.min, query.max).visited;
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

const metricOf = (tree: BallTree<unknown>) =>
  tree.metric as (a: readonly number[], b: readonly number[]) => number;

/* -------------------------------------------------------------------------- */
/* Adapter                                                                     */
/* -------------------------------------------------------------------------- */

export const ballTree = defineStructure<BallTree<unknown>>({
  meta: {
    id: "ball-tree",
    name: "BallTree",
    module: "spatial",
    phase: 6,
    family: "Spatial point index",
    summary:
      "Binary metric tree of nested balls: each node's centre is one of its own entries (the one nearest the middle of two far-apart poles) and its radius is the exact maximum distance to its subtree; leaf buckets of up to `leafSize` entries hold the points. Best at exact k-NN under a true metric in moderate dimensions.",
    useCases:
      "Niche in low dimensions, useful in moderate ones: choose it for exact k-NN or radius search when the data has roughly 10–50 dimensions, or the distance is a custom true metric, where kd-tree split planes stop pruning. For 2-D/3-D points a kd-tree is clearly better — in the library's 3-D audit at n = 640k a nearest query cost about 387 distance evaluations here versus about 43 for the kd-tree. Compared with a vantage-point tree it supports cheap incremental inserts and prunes box queries with a ball-box bound, at the cost of a centre and count per node. In truly high dimensions (hundreds) it degrades to a linear scan like every exact tree, and approximate graph or IVF indexes are the practical choice.",
    complexity: [
      { operation: "build", bound: "O(n log n)", note: "three farthest-point passes per level; median fallback when a side exceeds 95% keeps height O(log n)" },
      { operation: "insert", bound: "O(h) + amortized rebuilds", note: "descends to the nearest leaf growing radii; scapegoat subtree rebuilds, and a full rebuild each time the size doubles" },
      { operation: "delete", bound: "O(d) amortized tombstone + O(n log n) rebuild", note: "rebuilt once tombstones reach 64 and half the live count" },
      { operation: "nearest", bound: "O(log n) average", note: "bound d(q, centre) − radius; O(n) worst case, degrades with dimension" },
      { operation: "k-nearest", bound: "O(log n + k log k) average", note: "children ordered by lower bound" },
      { operation: "radius query", bound: "O(log n + k) average", note: "every ball meeting the query ball is visited; O(n) worst case" },
      { operation: "orthogonal box (search)", bound: "O(n) worst case", note: "pruned by the Euclidean ball-box distance; exact linear scan under a custom metric" },
      { operation: "size / isEmpty", bound: "O(1)" },
      { operation: "toArray / serialize", bound: "O(n)", note: "insertion order, not tree order" },
      { operation: "validate", bound: "O(n·h)", note: "rechecks every ancestor radius" },
    ],
    caveats: [
      "Sibling balls overlap by construction: centres are member entries (not centroids) and radii are exact enclosing distances, so overlapping circles in the drawing are the real structure, not an error to fix. Every point lives in exactly one leaf bucket; an internal node's centre merely references one of them.",
      "Curse of dimensionality: in high dimensions distances concentrate, the bound d − radius almost never exceeds the current k-th distance, and pruning disappears; the tree then costs more than the linear scan it degenerates to.",
      "Each node stores a centre reference, a radius, a subtree count and child links, so memory exceeds a kd-tree's one-point nodes; leaf buckets also retain tombstoned entries until the next rebuild.",
      "Inserts descend to the nearest ball and widen its ancestors, which slowly loosens pruning; the library rebuilds the whole tree each time the size doubles so the damage is bounded.",
      "With a custom metric the Euclidean ball-box bound is invalid, so `search` falls back to an exact linear scan.",
    ],
    tags: ["spatial", "ball tree", "nearest neighbour", "metric space", "bounding ball", "k-nn"],
  },

  factory: {
    create: (ctx) => {
      // leafSize 4 keeps the drawn hierarchy readable; the default of 1 makes every point its own ball.
      const tree = new BallTree<unknown>({ dimensions: DIMENSIONS, leafSize: 4 });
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
      const trace = traceNearest(rootOf(tree), start, INITIAL_K, metricOf(tree));
      rememberQuery(tree, {
        kind: "nearest",
        point: start,
        k: INITIAL_K,
        hits: results.map((result) => ({ value: result.value, distance: result.distance })),
        visited: trace.examined,
      });
      return tree;
    },
    initialState:
      "16 labelled points (seeded, at least 1.25 apart) in a 10×10 square, built with leafSize 4 so leaves hold real points; nearest([6.5, 6.5], 3) is run so the first paint shows the nested balls and exactly which balls that query can skip.",
  },

  methods: [
    {
      name: "insert",
      signature: "insert(point: Point, value: T): void",
      doc: "Store a value at a point, descending to the nearest ball and widening its radius. Rebuilds when the size doubles.",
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
      doc: "Remove the oldest entry at a point (optionally only when its value matches). Tombstoned and rebuilt once tombstones dominate.",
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
      doc: "Return up to k nearest values by the ball bound, sorted by distance with insertion-order ties.",
      params: [pointParam("point", "Query point."), kParam],
      invoke: (tree, args) => {
        const point = arg<number[]>(args, 0, "point");
        const k = optArg<number>(args, 1) ?? 1;
        const results = tree.nearest(point, k);
        const trace = traceNearest(rootOf(tree), point, k, metricOf(tree));
        rememberQuery(tree, {
          kind: "nearest",
          point,
          k,
          hits: results.map((result) => ({ value: result.value, distance: result.distance })),
          visited: trace.examined,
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
      params: [pointParam("point", "Centre of the radius query."), radiusParam],
      invoke: (tree, args) => {
        const point = arg<number[]>(args, 0, "point");
        const radius = arg<number>(args, 1, "radius");
        const results = tree.range(point, radius);
        const trace = traceRadius(rootOf(tree), point, radius, metricOf(tree));
        rememberQuery(tree, {
          kind: "radius",
          point,
          radius,
          hits: results.map((result) => ({ value: result.value, distance: result.distance })),
          visited: trace.examined,
        });
        return results;
      },
      resultKind: "list",
      formatResult: (value) => formatHits(value),
    },
    {
      name: "search",
      signature: "search(bounds: { min: Point; max: Point }): T[]",
      doc: "Report every value inside a closed axis-aligned box, in insertion order; uses the ball-box bound.",
      params: [
        pointParam("min", "Lower corner of the box (inclusive)."),
        pointParam("max", "Upper corner of the box (inclusive)."),
      ],
      invoke: (tree, args) => {
        const min = arg<number[]>(args, 0, "min");
        const max = arg<number[]>(args, 1, "max");
        const results = tree.search({ min, max });
        const centerPoint = min.map((value, axis) => (value + (max[axis] as number)) / 2);
        const entries = spatialEntries(tree);
        const hits: QueryHit[] = results.map((value) => {
          const match = entries.find((entry) => valueLabel(entry.value) === valueLabel(value));
          return {
            value,
            distance: match
              ? euclideanDistance(centerPoint, match.point)
              : distanceToBox(centerPoint, min, max),
          };
        });
        const trace = traceBox(rootOf(tree), min, max);
        rememberQuery(tree, { kind: "box", min, max, hits, visited: trace.examined });
        return results;
      },
      resultKind: "list",
    },
    {
      name: "build",
      signature: "build(points: Iterable<[Point, T]>): void",
      doc: "Replace the contents and rebuild the ball tree from scratch.",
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
      name: "leafSize",
      signature: "readonly leafSize: number",
      doc: "Maximum number of entries in a leaf ball.",
      invoke: (tree) => tree.leafSize,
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
      doc: 'Emit a versioned JSON record with type "BallTree". The metric is a function and is not serialized.',
      invoke: (tree) => tree.serialize(),
      resultKind: "string",
    },
    {
      name: "validate",
      signature: "validate(): true | string",
      doc: "Check the size counter, every ball's enclosing radius and the leaf/subtree counts.",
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
      signature: "static deserialize<T>(json: unknown, options?: PointIndexOptions): BallTree<T>",
      doc: "Validate a serialized ball tree and rebuild it, passing a non-Euclidean metric through options.",
      params: [
        {
          name: "json",
          type: "string | object",
          required: true,
          kind: "json",
          placeholder: '{"type":"BallTree","version":1,"dimensions":2,"entries":[[[1,2],"A"]]}',
          description: "Serialized BallTree record (string or already-parsed object).",
        },
      ],
      invoke: (args) => {
        const tree = BallTree.deserialize(args[0]);
        rememberQuery(tree, undefined);
        return tree;
      },
      returnsInstance: true,
    },
    ...distanceStatics,
  ],

  visualizer: {
    view: "Nested balls + skipped balls",
    note: "Real structure: each circle is a node's `center` entry and its stored enclosing `radius` from the live private `_root`; leaf circles are filled and internal circles are outlines, so nesting is visible. Balls overlap because centres are real entries and radii are exact enclosing distances — that overlap is the structure, not a layout bug. The dimmed balls are the ones the remembered query's branch-and-bound can skip (`d(query, centre) - radius` beyond the k-th distance); the drawn skip set is replayed with the library's ordering rule, so an exact tie may differ by one ball.",
    render(host, tree) {
      const entries = spatialEntries(tree);
      const root = rootOf(tree);
      const query = recallQuery(tree);
      if (entries.length === 0) {
        renderSpatialEmpty(host, "empty ball tree — insert a point or run build()");
        return;
      }
      if (root === null) {
        renderSpatialEmpty(
          host,
          "ball-tree internals are not reachable on this instance — cannot draw the real enclosing balls",
        );
        return;
      }
      if (tree.dimensions !== DIMENSIONS) {
        renderSpatialEmpty(host, `this view draws 2-D trees; this index has ${tree.dimensions} dimensions`);
        return;
      }

      const metric = metricOf(tree);
      const nodes = collectNodes(root);
      const visited = query === undefined ? new Set<BallNodeView>() : visitedFor(root, query, metric);
      const visitedKeys = new Set((query?.visited ?? []).map((point) => entryKey([point.x, point.y])));
      const hitLabels = new Set((query?.hits ?? []).map((hit) => valueLabel(hit.value)));

      const points: ScatterPoint[] = entries.map((entry) => {
        const { x, y } = toXY(entry.point);
        const label = valueLabel(entry.value);
        const inQuery = query === undefined ? true : visitedKeys.has(entryKey([x, y]));
        return {
          x,
          y,
          label,
          tone: hitLabels.has(label) ? "good" : inQuery ? "normal" : "dim",
          title: `${label} · ${formatPoint(entry.point)}`,
        };
      });

      const skipped = query === undefined ? 0 : nodes.length - visited.size;
      const caption = [
        `ball tree · 2-D · ${tree.size} point${tree.size === 1 ? "" : "s"}`,
        `${nodes.length} balls (${leafCount(root)} leaves, leaf size ${tree.leafSize}) · depth ${heightOf(root)}`,
        describeQuery(query),
        query === undefined || query.kind === "box" ? "" : `can skip ${skipped} of ${nodes.length} balls`,
      ]
        .filter((part) => part.length > 0)
        .join(" · ");

      const chart = createSpatialChart(host, {
        points,
        domain: computeDomain(points),
        caption,
        minWidth: 620,
      });

      drawCircles(
        chart,
        nodes.map(({ node, depth }) => ({
          ...toXY(node.center.point),
          r: node.radius,
          tone: query !== undefined && !visited.has(node) ? "dim" : "normal",
          filled: node.entries !== null && node.entries.length > 1,
          dashed: node.entries === null,
          label: depth === 0 ? `root r=${node.radius.toFixed(2)}` : undefined,
        })),
      );

      if (query?.kind === "box") {
        drawQueryBox(chart, {
          minX: query.min[0] as number,
          minY: query.min[1] as number,
          maxX: query.max[0] as number,
          maxY: query.max[1] as number,
          label: `search · ${query.hits.length} hit${query.hits.length === 1 ? "" : "s"}`,
        });
      }

      if (query !== undefined && query.kind !== "box") {
        const radius =
          query.kind === "radius"
            ? query.radius
            : Math.max(0, ...query.hits.map((hit) => hit.distance));
        drawCircles(chart, [
          {
            ...toXY(query.point),
            r: radius,
            label: query.kind === "radius" ? `query r=${radius}` : `k=${query.k} · r=${radius.toFixed(2)}`,
            tone: "hot",
          },
        ]);
        drawScatter(chart, [{ ...toXY(query.point), label: "q", tone: "hot", radius: 5 }]);
      }

      if (query !== undefined && query.kind !== "box" && query.visited.length > 1) {
        drawPolyline(chart, {
          points: query.visited,
          tone: "hot",
          opacity: 0.4,
          label: "entries examined",
        });
      }

      drawScatter(chart, points);
      chart.legend([
        { label: "ball (centre + enclosing radius)", color: theme.nodeStroke, shape: "line" },
        { label: "leaf ball (actual points)", color: theme.muted, shape: "dashed" },
        { label: "ball the query can skip", color: theme.faint, shape: "dot" },
        { label: "query ball", color: theme.hot, shape: "line" },
        { label: "returned point", color: theme.good, shape: "dot" },
      ]);
    },
    dispose(host) {
      host.replaceChildren();
    },
  },

  deriveState: (tree) => {
    const root = rootOf(tree);
    const nodes = collectNodes(root);
    const query = recallQuery(tree);
    const skipped = query === undefined ? 0 : Math.max(0, nodes.length - visitedFor(root, query, metricOf(tree)).size);
    return [
      { label: "size", value: String(tree.size) },
      { label: "dimensions", value: String(tree.dimensions) },
      { label: "metric", value: tree.metric === euclideanDistance ? "Euclidean" : "custom" },
      { label: "depth", value: String(heightOf(root)), hint: `${nodes.length} balls · ${leafCount(root)} leaves` },
      { label: "leaf size", value: String(tree.leafSize) },
      {
        label: "skippable balls",
        value: query === undefined || query.kind === "box" ? "—" : `${skipped} / ${nodes.length}`,
        hint: "balls the remembered query's bound can prune",
      },
      { label: "last query", value: describeQuery(query), hint: `${query?.visited.length ?? 0} entries examined` },
    ];
  },
});
