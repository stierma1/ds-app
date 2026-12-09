/**
 * PHASE 6 — CoverTree adapter.
 *
 * Draws the REAL cover tree: each node's `level`, its stored `radius` (the exact maximum distance
 * from its centre to a descendant) and its children, read from the live private `_root`. The
 * teaching point is the level/radius relationship: a node on level L covers points within `2^L`,
 * its children sit within `2^(child level + 1)` of it, and two nodes on level L or above are more
 * than `2^L` apart (nesting, covering, separation). A drawn radius is therefore below `2^(L+1)`, and
 * radii shrink by roughly half per level down.
 *
 * Deep drawings are capped by depth on the *circles* only (every node entry is still a drawn
 * point), and the caption says how many circles were hidden.
 */
import { CoverTree, euclideanDistance } from "@ds/spatial/index.ts";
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
/** Circles deeper than this are omitted from the drawing (the nodes themselves are still points). */
const MAX_CIRCLE_DEPTH = 4;

/* -------------------------------------------------------------------------- */
/* Real-tree access                                                            */
/* -------------------------------------------------------------------------- */

interface CoverEntryView {
  point: number[];
  value: unknown;
  seq: number;
  active: boolean;
}

interface CoverNodeView {
  entry: CoverEntryView;
  level: number;
  radius: number;
  parentDistance?: number;
  children?: CoverNodeView[];
  bucket?: CoverEntryView[];
}

function rootOf(tree: CoverTree<unknown>): CoverNodeView | null {
  const root = (tree as unknown as { _root?: CoverNodeView | null })._root;
  if (root === null || root === undefined) return null;
  return typeof root === "object" && "entry" in root && "level" in root ? root : null;
}

interface NodeAtDepth {
  node: CoverNodeView;
  depth: number;
}

function collectNodes(root: CoverNodeView | null): NodeAtDepth[] {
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

function heightOf(root: CoverNodeView | null): number {
  return collectNodes(root).reduce((best, item) => Math.max(best, item.depth + 1), 0);
}

function levelRange(root: CoverNodeView | null): { high: number; low: number } {
  const levels = collectNodes(root).map((item) => item.node.level);
  if (levels.length === 0) return { high: 0, low: 0 };
  return { high: Math.max(...levels), low: Math.min(...levels) };
}

const entryKey = (point: readonly number[]): string => `${point[0]},${point[1]}`;

type MetricFn = (a: readonly number[], b: readonly number[]) => number;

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
  visited: Set<CoverNodeView>;
}

function traceNearest(root: CoverNodeView | null, point: readonly number[], k: number, metric: MetricFn): TraceResult {
  // Mirrors the library: a measured child's entries are offered at once (tightening the k-th
  // distance), a child whose cached parent distance already puts its ball out of reach is skipped
  // unmeasured, and the survivors are entered in order of `d - radius`.
  const examined: Pt[] = [];
  const visited = new Set<CoverNodeView>();
  const best: number[] = [];
  const consider = (entryPoint: readonly number[], distance: number): void => {
    examined.push(toXY(entryPoint));
    best.push(distance);
    best.sort((a, b) => a - b);
    if (best.length > k) best.pop();
  };
  const threshold = (): number =>
    k > 0 && best.length >= k ? (best[best.length - 1] as number) : Number.POSITIVE_INFINITY;
  const offer = (node: CoverNodeView, distance: number): void => {
    visited.add(node);
    if (node.entry.active) consider(node.entry.point, distance);
    for (const entry of node.bucket ?? []) {
      if (entry.active) consider(entry.point, distance);
    }
  };
  const walk = (node: CoverNodeView, centerDistance: number): void => {
    const children: Array<{ child: CoverNodeView; distance: number; bound: number }> = [];
    for (const child of node.children ?? []) {
      const cheap = Math.abs(centerDistance - (child.parentDistance ?? 0)) - child.radius;
      if (child.parentDistance !== undefined && cheap > threshold()) continue;
      const distance = metric(point, child.entry.point);
      offer(child, distance);
      if ((child.children ?? []).length > 0) children.push({ child, distance, bound: distance - child.radius });
    }
    children.sort((a, b) => a.bound - b.bound);
    for (const item of children) {
      if (item.bound > threshold()) break;
      walk(item.child, item.distance);
    }
  };
  if (root !== null) {
    const rootDistance = metric(point, root.entry.point);
    offer(root, rootDistance);
    walk(root, rootDistance);
  }
  return { examined, visited };
}

function traceRadius(root: CoverNodeView | null, point: readonly number[], radius: number, metric: MetricFn): TraceResult {
  const examined: Pt[] = [];
  const visited = new Set<CoverNodeView>();
  const walk = (node: CoverNodeView, centerDistance: number): void => {
    if (centerDistance - node.radius > radius) return;
    visited.add(node);
    if (node.entry.active) examined.push(toXY(node.entry.point));
    for (const entry of node.bucket ?? []) {
      if (entry.active) examined.push(toXY(entry.point));
    }
    for (const child of node.children ?? []) {
      walk(child, metric(point, child.entry.point));
    }
  };
  if (root !== null) walk(root, metric(point, root.entry.point));
  return { examined, visited };
}

function traceBox(root: CoverNodeView | null, min: readonly number[], max: readonly number[]): TraceResult {
  const examined: Pt[] = [];
  const visited = new Set<CoverNodeView>();
  const walk = (node: CoverNodeView): void => {
    if (distanceToBounds(node.entry.point, min, max) > node.radius) return;
    visited.add(node);
    const inside = (point: readonly number[]): boolean => {
      for (let axis = 0; axis < DIMENSIONS; axis++) {
        if ((point[axis] as number) < (min[axis] as number) || (point[axis] as number) > (max[axis] as number)) {
          return false;
        }
      }
      return true;
    };
    if (node.entry.active && inside(node.entry.point)) examined.push(toXY(node.entry.point));
    for (const entry of node.bucket ?? []) {
      if (entry.active && inside(entry.point)) examined.push(toXY(entry.point));
    }
    for (const child of node.children ?? []) walk(child);
  };
  if (root !== null) walk(root);
  return { examined, visited };
}

function visitedFor(root: CoverNodeView | null, query: SpatialQuery, metric: MetricFn): Set<CoverNodeView> {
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

const metricOf = (tree: CoverTree<unknown>) =>
  tree.metric as (a: readonly number[], b: readonly number[]) => number;

/* -------------------------------------------------------------------------- */
/* Adapter                                                                     */
/* -------------------------------------------------------------------------- */

export const coverTree = defineStructure<CoverTree<unknown>>({
  meta: {
    id: "cover-tree",
    name: "CoverTree",
    module: "spatial",
    phase: 6,
    family: "Spatial point index",
    summary:
      "Cover tree (Beygelzimer–Kakade–Langford, base 2, compressed explicit levels) whose nodes live on integer levels and keep all three invariants: nesting (a child's level is below its parent's), covering (a child on level i is within 2^(i+1) of its parent) and separation (two nodes on level i or above are more than 2^i apart). An insert attaches the point under its nearest node whose 2^level cover contains it, on the only level both rules allow, and every node stores the exact maximum distance to its descendants for pruning.",
    useCases:
      "Mostly of theoretical interest: the cover tree is famous for query and insert bounds of O(c^O(1) log n) in terms of the data's expansion constant c, but in practice it is rarely the fastest exact index. Its real strength is fully incremental insertion under any true metric with no rebuilds, so it suits metric data that arrives one point at a time. For 2-D/3-D points a kd-tree is far faster — on uniform 3-D data at n = 160k a nearest query here costs about 190 distance evaluations (about 80 in 2-D), several times a kd-tree's. For static metric data a ball or vantage-point tree is simpler and usually as fast, and in high dimensions approximate graph or IVF indexes win.",
    complexity: [
      { operation: "build", bound: "O(n·h)", note: "sequential insertion in insertion order; h is bounded by the log of the data's distance ratio (max/min)" },
      { operation: "insert", bound: "O(h) expected", note: "incremental — no rebuild; radius-pruned search for the nearest covering node, O(c^6 log n) for expansion constant c in the classical analysis" },
      { operation: "delete", bound: "O(d) amortized tombstone + O(n·h) rebuild", note: "the tombstoned node keeps routing, so the invariants hold; rebuilt by reinsertion once tombstones reach 64 and half the live count" },
      { operation: "nearest", bound: "O(log n) average", note: "bound d − radius, children skipped unmeasured via cached parent distances; O(c^12 log n) classically, O(n) worst case, degrades with dimension" },
      { operation: "k-nearest", bound: "O(log n + k log k) average", note: "children sorted by lower bound" },
      { operation: "radius query", bound: "O(log n + k) average", note: "same bound; O(n) worst case" },
      { operation: "orthogonal box (search)", bound: "O(n) worst case", note: "pruned by the Euclidean ball-box distance; linear scan under a custom metric" },
      { operation: "size / isEmpty", bound: "O(1)" },
      { operation: "toArray / serialize", bound: "O(n)", note: "insertion order, not level order" },
      { operation: "validate", bound: "O(n·h) + separation search", note: "rechecks levels, nesting, covering, every ancestor radius, then separation per node with a radius-pruned search (O(n²) worst case)" },
    ],
    caveats: [
      "The level ladder is geometric (2^L), so the tree can be deep for widely spread coordinates; the adapter draws circles only to depth 4 and lists how many it hid, while every node entry is still drawn as a point.",
      "Pruning uses the node's stored `radius`, the exact maximum distance to any descendant — tighter than the classical 2^(L+1) cover bound. Separation keeps node centers on a level apart, but the descendant balls of nodes on the same level may still overlap.",
      "The expansion-constant bounds hold for the data's expansion constant c, which grows exponentially with intrinsic dimension; the separation invariant makes the tree wide near the root (many children per node), so the constants are large.",
      "Curse of dimensionality: once distances concentrate, `d - radius` stops separating children and queries approach a linear scan, exactly as with ball and vantage-point trees.",
      "The tree is built by sequential insertion, so the shape (and therefore pruning quality) depends on insertion order; `build()` replays insertion order rather than balancing.",
      "Deletions are tombstoned and rebuilt away once they dominate; until then tombstoned entries still occupy nodes and their radii (keeping nesting, covering and separation intact). With a custom metric, box queries fall back to an exact linear scan.",
    ],
    tags: ["spatial", "cover tree", "metric space", "nearest neighbour", "incremental index", "level hierarchy"],
  },

  factory: {
    create: (ctx) => {
      const tree = new CoverTree<unknown>({ dimensions: DIMENSIONS });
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
      "16 labelled points (seeded, at least 1.25 apart) inserted one at a time, then nearest([6.5, 6.5], 3) so the first paint shows the real level ladder and which cover balls the query visits.",
  },

  methods: [
    {
      name: "insert",
      signature: "insert(point: Point, value: T): void",
      doc: "Insert incrementally: raise the root's level if the point lies outside its cover, find the nearest node whose 2^level cover contains the point, and attach it under that node on the level just below ceil(log2 d) — the only level that keeps covering and separation.",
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
      doc: "Remove the oldest entry at a point (optionally only when its value matches). Tombstoned; rebuilt once tombstones dominate.",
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
      doc: "Return up to k nearest values by the cover bound, sorted by distance with insertion-order ties.",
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
        const center = min.map((value, axis) => (value + (max[axis] as number)) / 2);
        const entries = spatialEntries(tree);
        const hits: QueryHit[] = results.map((value) => {
          const match = entries.find((entry) => valueLabel(entry.value) === valueLabel(value));
          return {
            value,
            distance: match ? euclideanDistance(center, match.point) : distanceToBox(center, min, max),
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
      doc: "Replace the contents and rebuild by replaying insertion order (the shape depends on that order).",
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
      doc: 'Emit a versioned JSON record with type "CoverTree". The metric is a function and is not serialized.',
      invoke: (tree) => tree.serialize(),
      resultKind: "string",
    },
    {
      name: "validate",
      signature: "validate(): true | string",
      doc: "Recheck every node's level, nesting, covering (2^(level+1) to the parent), separation (more than 2^level between nodes on a level), cached parent distance and descendant radius.",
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
      signature: "static deserialize<T>(json: unknown, options?: PointIndexOptions): CoverTree<T>",
      doc: "Validate a serialized cover tree and rebuild it by replaying its insertion order.",
      params: [
        {
          name: "json",
          type: "string | object",
          required: true,
          kind: "json",
          placeholder: '{"type":"CoverTree","version":1,"dimensions":2,"entries":[[[1,2],"A"]]}',
          description: "Serialized CoverTree record (string or already-parsed object).",
        },
      ],
      invoke: (args) => {
        const tree = CoverTree.deserialize(args[0]);
        rememberQuery(tree, undefined);
        return tree;
      },
      returnsInstance: true,
    },
    ...distanceStatics,
  ],

  visualizer: {
    view: "Level ladder + cover balls",
    note: "Real structure: every circle is a node's stored `radius` centred on its entry from the live private `_root`, and the label on the top two levels shows that node's `level` and radius. A node on level L covers 2^L and its radius stays below 2^(L+1), so radii shrink by about half per level — the ladder is the teaching point. Circles deeper than depth 4 are omitted from the drawing to keep it readable (the caption counts them); every node entry is still drawn as a labelled point. Dimmed balls are the ones the remembered query's cover bound can skip.",
    render(host, tree) {
      const entries = spatialEntries(tree);
      const root = rootOf(tree);
      const query = recallQuery(tree);
      if (entries.length === 0) {
        renderSpatialEmpty(host, "empty cover tree — insert a point or run build()");
        return;
      }
      if (root === null) {
        renderSpatialEmpty(
          host,
          "cover-tree internals are not reachable on this instance — cannot draw the real level ladder",
        );
        return;
      }
      if (tree.dimensions !== DIMENSIONS) {
        renderSpatialEmpty(host, `this view draws 2-D trees; this index has ${tree.dimensions} dimensions`);
        return;
      }

      const metric = metricOf(tree);
      const nodes = collectNodes(root);
      const visited = query === undefined ? new Set<CoverNodeView>() : visitedFor(root, query, metric);
      const visitedKeys = new Set((query?.visited ?? []).map((point) => entryKey([point.x, point.y])));
      const hitLabels = new Set((query?.hits ?? []).map((hit) => valueLabel(hit.value)));
      const levels = levelRange(root);
      const circles = nodes.filter((item) => item.depth <= MAX_CIRCLE_DEPTH);
      const hiddenCircles = nodes.length - circles.length;
      const skipped = query === undefined ? 0 : Math.max(0, nodes.length - visited.size);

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

      const caption = [
        `cover tree · 2-D · ${tree.size} point${tree.size === 1 ? "" : "s"}`,
        `${nodes.length} nodes · depth ${heightOf(root)} · levels ${levels.high}→${levels.low}`,
        describeQuery(query),
        query === undefined || query.kind === "box" ? "" : `skips ${skipped} of ${nodes.length} balls`,
        hiddenCircles > 0 ? `${hiddenCircles} circle${hiddenCircles === 1 ? "" : "s"} below depth ${MAX_CIRCLE_DEPTH} not drawn` : "",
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
        circles.map(({ node, depth }) => ({
          ...toXY(node.entry.point),
          r: node.radius,
          tone: query !== undefined && !visited.has(node) ? "dim" : "normal",
          label: depth <= 1 ? `L${node.level} r=${node.radius.toFixed(2)}` : undefined,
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
        { label: "cover ball (radius < 2^(level+1))", color: theme.nodeStroke, shape: "line" },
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
    const levels = levelRange(root);
    const query = recallQuery(tree);
    const skipped = query === undefined ? 0 : Math.max(0, nodes.length - visitedFor(root, query, metricOf(tree)).size);
    return [
      { label: "size", value: String(tree.size) },
      { label: "dimensions", value: String(tree.dimensions) },
      { label: "metric", value: tree.metric === euclideanDistance ? "Euclidean" : "custom" },
      { label: "depth", value: String(heightOf(root)), hint: `${nodes.length} nodes` },
      { label: "levels", value: `${levels.high} → ${levels.low}`, hint: "cover 2^level, separation 2^level, children within 2^(level+1); drawn radius is the exact enclosing distance" },
      {
        label: "skippable balls",
        value: query === undefined || query.kind === "box" ? "—" : `${skipped} / ${nodes.length}`,
        hint: "balls the remembered query can prune",
      },
      { label: "last query", value: describeQuery(query), hint: `${query?.visited.length ?? 0} entries examined` },
    ];
  },
});
