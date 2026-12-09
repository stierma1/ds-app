/**
 * PHASE 6 — MetricTree adapter.
 *
 * `MetricTree` is a median-split metric tree. It is not a Burkhard–Keller tree (whose children are
 * keyed by exact integer distance), so the library exports no `BKTree` alias. `serialize()` tags
 * the record `"MetricTree"`.
 *
 * The drawing reads the real nodes from the live private `_root`: each pivot's split radius, its
 * bucket of equidistant entries and its `children` map keyed 0 (inside) / 1 (outside). The query
 * band around a pivot is the interval `[|d - r|, d + r]`; a child is visited only when its split
 * sphere meets that band, which is the whole reason a metric tree's pruning works.
 */
import { MetricTree, euclideanDistance } from "@ds/spatial/index.ts";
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

interface MetricEntryView {
  point: number[];
  value: unknown;
  seq: number;
  active: boolean;
}

interface MetricNodeView {
  entry: MetricEntryView;
  radius: number;
  bucket?: MetricEntryView[];
  children?: Map<number, MetricNodeView>;
}

function rootOf(tree: MetricTree<unknown>): MetricNodeView | null {
  const root = (tree as unknown as { _root?: MetricNodeView | null })._root;
  if (root === null || root === undefined) return null;
  return typeof root === "object" && "entry" in root && "children" in root ? root : null;
}

function isDirty(tree: MetricTree<unknown>): boolean {
  return Boolean((tree as unknown as { _dirty?: boolean })._dirty);
}

function childrenOf(node: MetricNodeView): { inside: MetricNodeView | null; outside: MetricNodeView | null } {
  return {
    inside: node.children?.get(0) ?? null,
    outside: node.children?.get(1) ?? null,
  };
}

interface NodeAtDepth {
  node: MetricNodeView;
  depth: number;
}

function collectNodes(root: MetricNodeView | null): NodeAtDepth[] {
  const out: NodeAtDepth[] = [];
  const stack: NodeAtDepth[] = root === null ? [] : [{ node: root, depth: 0 }];
  while (stack.length > 0) {
    const item = stack.pop() as NodeAtDepth;
    out.push(item);
    const { inside, outside } = childrenOf(item.node);
    if (inside !== null) stack.push({ node: inside, depth: item.depth + 1 });
    if (outside !== null) stack.push({ node: outside, depth: item.depth + 1 });
  }
  return out;
}

function heightOf(root: MetricNodeView | null): number {
  return collectNodes(root).reduce((best, item) => Math.max(best, item.depth + 1), 0);
}

function entryCount(root: MetricNodeView | null): number {
  let count = 0;
  for (const { node } of collectNodes(root)) count += 1 + (node.bucket?.length ?? 0);
  return count;
}

const entryKey = (point: readonly number[]): string => `${point[0]},${point[1]}`;

type MetricFn = (a: readonly number[], b: readonly number[]) => number;

function traceNearest(root: MetricNodeView | null, point: readonly number[], k: number, metric: MetricFn): Pt[] {
  const visited: Pt[] = [];
  const best: number[] = [];
  const walk = (node: MetricNodeView | null): void => {
    if (node === null) return;
    visited.push(toXY(node.entry.point));
    best.push(metric(point, node.entry.point));
    best.sort((a, b) => a - b);
    if (best.length > k) best.pop();
    for (const entry of node.bucket ?? []) {
      if (!entry.active) continue;
      visited.push(toXY(entry.point));
      best.push(metric(point, entry.point));
      best.sort((a, b) => a - b);
      if (best.length > k) best.pop();
    }
    const distance = metric(point, node.entry.point);
    const threshold = k > 0 && best.length >= k ? (best[best.length - 1] as number) : Number.POSITIVE_INFINITY;
    const { inside, outside } = childrenOf(node);
    if (distance <= node.radius) {
      walk(inside);
      if (!(node.radius - distance > threshold)) walk(outside);
    } else {
      walk(outside);
      if (!(distance - node.radius > threshold)) walk(inside);
    }
  };
  walk(root);
  return visited;
}

function traceRadius(root: MetricNodeView | null, point: readonly number[], radius: number, metric: MetricFn): Pt[] {
  const visited: Pt[] = [];
  const walk = (node: MetricNodeView | null): void => {
    if (node === null) return;
    visited.push(toXY(node.entry.point));
    for (const entry of node.bucket ?? []) {
      if (entry.active) visited.push(toXY(entry.point));
    }
    const distance = metric(point, node.entry.point);
    const { inside, outside } = childrenOf(node);
    if (distance - node.radius <= radius) walk(inside);
    if (node.radius - distance <= radius) walk(outside);
  };
  walk(root);
  return visited;
}

/** Nodes the remembered query descends into; the rest are pruned by the distance interval test. */
function visitedNodes(root: MetricNodeView | null, query: SpatialQuery, metric: MetricFn): Set<MetricNodeView> {
  const seen = new Set<MetricNodeView>();
  if (query.kind === "box") {
    for (const item of collectNodes(root)) seen.add(item.node);
    return seen;
  }
  if (query.kind === "nearest") {
    const best: number[] = [];
    const walk = (node: MetricNodeView | null): void => {
      if (node === null) return;
      seen.add(node);
      best.push(metric(query.point, node.entry.point));
      best.sort((a, b) => a - b);
      if (best.length > query.k) best.pop();
      for (const entry of node.bucket ?? []) {
        if (!entry.active) continue;
        best.push(metric(query.point, entry.point));
        best.sort((a, b) => a - b);
        if (best.length > query.k) best.pop();
      }
      const distance = metric(query.point, node.entry.point);
      const threshold =
        query.k > 0 && best.length >= query.k
          ? (best[best.length - 1] as number)
          : Number.POSITIVE_INFINITY;
      const { inside, outside } = childrenOf(node);
      if (distance <= node.radius) {
        walk(inside);
        if (!(node.radius - distance > threshold)) walk(outside);
      } else {
        walk(outside);
        if (!(distance - node.radius > threshold)) walk(inside);
      }
    };
    walk(root);
    return seen;
  }
  const walk = (node: MetricNodeView | null): void => {
    if (node === null) return;
    seen.add(node);
    const distance = metric(query.point, node.entry.point);
    const { inside, outside } = childrenOf(node);
    if (distance - node.radius <= query.radius) walk(inside);
    if (node.radius - distance <= query.radius) walk(outside);
  };
  walk(root);
  return seen;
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

const metricOf = (tree: MetricTree<unknown>) =>
  tree.metric as (a: readonly number[], b: readonly number[]) => number;

/* -------------------------------------------------------------------------- */
/* Adapter                                                                     */
/* -------------------------------------------------------------------------- */

export const metricTree = defineStructure<MetricTree<unknown>>({
  meta: {
    id: "metric-tree",
    name: "MetricTree",
    module: "spatial",
    phase: 6,
    family: "Spatial point index",
    summary:
      "Balanced binary metric tree: each pivot splits the remaining entries at their median distance into an inside and an outside child, with a leaf bucket for entries no split can separate. In this library it uses the same split routine as VantagePointTree. It is not a Burkhard–Keller (BK) tree, and the library exports no `BKTree` alias.",
    useCases:
      "Mostly a teaching/compatibility structure here: algorithmically it is the vantage-point tree again (first-entry pivot, median-distance split, same depth cap and triangle-inequality pruning), differing only in storing its two children in a map keyed 0/1. Use it, like the VP tree, for exact nearest or radius search under a true metric when kd-tree pruning fails — moderate dimensions or non-Euclidean distances; for low-dimensional Euclidean points a kd-tree is faster. It is not a Burkhard–Keller tree: a real BK-tree keys children by each exact integer distance to the pivot and is the usual choice for edit- or Hamming-distance lookups (spell checking, near-duplicate hashes); here children are only inside/outside the median radius. Points must still be fixed-length numeric arrays, so a string metric needs an encoding into coordinates.",
    complexity: [
      { operation: "build", bound: "O(n log n)", note: "introselect median distance per node; depth capped at 2·⌈log2(n+1)⌉ + 8" },
      { operation: "insert / delete", bound: "O(d) record + O(n log n) lazy rebuild", note: "sets `_dirty`; the next nearest/range rebuilds" },
      { operation: "nearest (low to moderate d)", bound: "O(log n) average", note: "triangle-inequality ball/shell bound" },
      { operation: "nearest (high d)", bound: "O(n)", note: "bounds overlap once distances concentrate — see caveats" },
      { operation: "radius query", bound: "O(log n + k) average", note: "ball/shell interval test per node; O(n) worst case" },
      { operation: "orthogonal box (search)", bound: "O(n)", note: "not an orthogonal index — exact linear scan" },
      { operation: "size / isEmpty", bound: "O(1)" },
      { operation: "toArray / serialize", bound: "O(n)", note: 'serializes with type "MetricTree"' },
      { operation: "validate", bound: "O(n·h)", note: "rechecks every ancestor radius" },
    ],
    caveats: [
      "The metric must be a true metric (triangle inequality). A similarity score or a non-metric distance (for example raw cosine distance) invalidates the bound and can return wrong answers without any error.",
      "Mutations only mark the tree dirty: `_root` keeps pointing at the LAST BUILT tree until the next nearest/range, so a drawing after an insert shows the old structure until a query rebuilds it — the adapter labels that state as stale.",
      "Leaf buckets hold entries that are equidistant from the pivot (duplicates, cocircular points) or that reached the depth cap; with continuous data they are mostly empty, with coarse discrete metrics they can be large and are scanned linearly.",
      "Orthogonal box queries are exact linear scans; the tree stores distances, not coordinate cuts.",
      "This is not a BK-tree: children are inside/outside the median radius, not keyed by exact distance, and the library exports no `BKTree`/`BurkhardKellerTree` alias for it.",
    ],
    tags: ["spatial", "metric tree", "nearest neighbour", "edit distance", "metric space"],
  },

  factory: {
    create: (ctx) => {
      const tree = new MetricTree<unknown>({ dimensions: DIMENSIONS });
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
        visited: traceNearest(rootOf(tree), start, INITIAL_K, metricOf(tree)),
      });
      return tree;
    },
    initialState:
      "16 labelled points (seeded, at least 1.25 apart) in a 10×10 square; nearest([6.5, 6.5], 3) builds the metric tree, so the first paint shows real split radii, the 0/1 child edges and the query band.",
  },

  methods: [
    {
      name: "insert",
      signature: "insert(point: Point, value: T): void",
      doc: "Store a value at a point. Marks the tree stale; the next distance query rebuilds it.",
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
      doc: "Remove the oldest entry at a point (optionally only when its value matches). Marks the tree stale.",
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
      doc: "Return up to k nearest values by the configured metric, sorted by distance with insertion-order ties.",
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
          visited: traceNearest(rootOf(tree), point, k, metricOf(tree)),
        });
        return results;
      },
      resultKind: "list",
      formatResult: (value) => formatHits(value),
    },
    {
      name: "range",
      signature: "range(point: Point, radius: number): NearestResult<T>[]",
      doc: "Return every value within radius of a point under the metric, sorted by distance.",
      params: [pointParam("point", "Centre of the radius query."), radiusParam],
      invoke: (tree, args) => {
        const point = arg<number[]>(args, 0, "point");
        const radius = arg<number>(args, 1, "radius");
        const results = tree.range(point, radius);
        rememberQuery(tree, {
          kind: "radius",
          point,
          radius,
          hits: results.map((result) => ({ value: result.value, distance: result.distance })),
          visited: traceRadius(rootOf(tree), point, radius, metricOf(tree)),
        });
        return results;
      },
      resultKind: "list",
      formatResult: (value) => formatHits(value),
    },
    {
      name: "search",
      signature: "search(bounds: { min: Point; max: Point }): T[]",
      doc: "Report every value inside a closed axis-aligned box, in insertion order. A linear scan.",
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
          visited: entries.map((entry) => toXY(entry.point)),
        });
        return results;
      },
      resultKind: "list",
    },
    {
      name: "build",
      signature: "build(points: Iterable<[Point, T]>): void",
      doc: "Replace the contents and build a balanced metric tree over the supplied pairs.",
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
      doc: 'Emit a versioned JSON record typed "MetricTree".',
      invoke: (tree) => tree.serialize(),
      resultKind: "string",
    },
    {
      name: "validate",
      signature: "validate(): true | string",
      doc: "Check the size counter, split radii and the 0/1 child invariants.",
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
      signature: "static deserialize<T>(json: unknown, options?: PointIndexOptions): MetricTree<T>",
      doc: 'Validate a serialized "MetricTree" record and rebuild it. Pass `options.metric` when the metric is not Euclidean, because functions are not serialized.',
      params: [
        {
          name: "json",
          type: "string | object",
          required: true,
          kind: "json",
          placeholder: '{"type":"MetricTree","version":1,"dimensions":2,"entries":[[[1,2],"A"]]}',
          description: "Serialized MetricTree record (string or already-parsed object).",
        },
      ],
      invoke: (args) => {
        const tree = MetricTree.deserialize(args[0]);
        rememberQuery(tree, undefined);
        return tree;
      },
      returnsInstance: true,
    },
    ...distanceStatics,
  ],

  visualizer: {
    view: "Distance split tree + query band",
    note: "Real structure: split circles and pivot positions come from the live private `_root`; the 0/1 edges are the node's own `children` map (0 = inside the split radius, 1 = outside). The wider pair of circles around the root pivot is the query's admissible distance band [|d-r|, d+r]: a child is visited only when its split sphere meets that band, and pruned balls are drawn dim. After a mutation the tree is marked dirty and `_root` still holds the last built tree, so the caption says stale until a query rebuilds it.",
    render(host, tree) {
      const entries = spatialEntries(tree);
      const root = rootOf(tree);
      const query = recallQuery(tree);
      const dirty = isDirty(tree);
      if (entries.length === 0) {
        renderSpatialEmpty(host, "empty metric tree — insert a point or run build()");
        return;
      }
      if (root === null) {
        renderSpatialEmpty(
          host,
          "metric-tree internals are not reachable on this instance — cannot draw the real distance splits",
        );
        return;
      }
      if (tree.dimensions !== DIMENSIONS) {
        renderSpatialEmpty(host, `this view draws 2-D trees; this index has ${tree.dimensions} dimensions`);
        return;
      }

      const metric = metricOf(tree);
      const nodes = collectNodes(root);
      const kept = query === undefined ? new Set<MetricNodeView>() : visitedNodes(root, query, metric);
      const visitedKeys = new Set((query?.visited ?? []).map((point) => entryKey([point.x, point.y])));
      const hitLabels = new Set((query?.hits ?? []).map((hit) => valueLabel(hit.value)));
      const bucketKeys = new Set<string>();
      for (const { node } of nodes) {
        for (const entry of node.bucket ?? []) bucketKeys.add(entryKey(entry.point));
      }

      const points: ScatterPoint[] = entries.map((entry) => {
        const { x, y } = toXY(entry.point);
        const label = valueLabel(entry.value);
        const inBucket = bucketKeys.has(entryKey([x, y]));
        const tone = hitLabels.has(label)
          ? "good"
          : query !== undefined && !visitedKeys.has(entryKey([x, y]))
            ? "dim"
            : "normal";
        return {
          x,
          y,
          label,
          tone,
          radius: inBucket ? 6 : undefined,
          title: `${label} · ${formatPoint(entry.point)}${inBucket ? " · bucket (equidistant with its pivot)" : ""}`,
        };
      });

      const caption = [
        `metric tree (median split) · 2-D · ${tree.size} point${tree.size === 1 ? "" : "s"}`,
        `${nodes.length} pivots · depth ${heightOf(root)}`,
        describeQuery(query),
        dirty ? `STALE: last built tree (${entryCount(root)} entries) — rebuilt on the next query` : "",
      ]
        .filter((part) => part.length > 0)
        .join(" · ");

      const chart = createSpatialChart(host, {
        points,
        domain: computeDomain(points),
        caption,
        minWidth: 620,
      });

      // Edges pivot → child pivot, coloured by the split side recorded in the children map.
      for (const { node } of nodes) {
        const { inside, outside } = childrenOf(node);
        if (inside !== null) {
          drawPolyline(chart, {
            points: [toXY(node.entry.point), toXY(inside.entry.point)],
            tone: "good",
            opacity: 0.55,
            dashed: true,
          });
        }
        if (outside !== null) {
          drawPolyline(chart, {
            points: [toXY(node.entry.point), toXY(outside.entry.point)],
            tone: "normal",
            opacity: 0.5,
            dashed: true,
          });
        }
      }

      // The split sphere itself: every point of the 0 child is no farther than this radius.
      drawCircles(
        chart,
        nodes.map(({ node, depth }) => ({
          ...toXY(node.entry.point),
          r: node.radius,
          tone: query !== undefined && !kept.has(node) ? "dim" : "normal",
          label: depth === 0 ? `split r=${node.radius.toFixed(2)}` : undefined,
        })),
      );

      if (query?.kind === "box") {
        drawQueryBox(chart, {
          minX: query.min[0] as number,
          minY: query.min[1] as number,
          maxX: query.max[0] as number,
          maxY: query.max[1] as number,
          label: `search · ${query.hits.length} hit${query.hits.length === 1 ? "" : "s"} (linear scan)`,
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

        // Why metric-tree pruning works: the child spheres are compared with this band around the pivot.
        const pivotDistance = metric(query.point, root.entry.point);
        const band = [Math.max(0, pivotDistance - radius), pivotDistance + radius];
        const bandCircles = band[1] > 0
          ? [
              {
                ...toXY(root.entry.point),
                r: band[1],
                label: `d+r=${band[1].toFixed(2)}`,
                tone: "bad" as const,
              },
              ...(band[0] > 0
                ? [{ ...toXY(root.entry.point), r: band[0], label: `|d-r|=${band[0].toFixed(2)}`, tone: "bad" as const }]
                : []),
            ]
          : [];
        drawCircles(chart, bandCircles);
      }

      if (query?.kind === "nearest" || query?.kind === "radius") {
        if (query.visited.length > 1) {
          drawPolyline(chart, {
            points: query.visited,
            tone: "hot",
            opacity: 0.45,
            label: "visit order",
          });
        }
      }

      drawScatter(chart, points);
      chart.legend([
        { label: "split sphere (0 child inside)", color: theme.nodeStroke, shape: "dashed" },
        { label: "0 edge (inside) / 1 edge (outside)", color: theme.good, shape: "line" },
        { label: "pruned pivot", color: theme.faint, shape: "dashed" },
        { label: "query band [|d-r|, d+r]", color: theme.bad, shape: "line" },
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
    const dirty = isDirty(tree);
    const query = recallQuery(tree);
    const buckets = nodes.reduce((sum, item) => sum + (item.node.bucket?.length ?? 0), 0);
    return [
      { label: "size", value: String(tree.size) },
      { label: "dimensions", value: String(tree.dimensions) },
      { label: "metric", value: tree.metric === euclideanDistance ? "Euclidean" : "custom" },
      { label: "depth", value: String(heightOf(root)), hint: `${nodes.length} pivots · ${buckets} bucket entries` },
      { label: "state", value: dirty ? "stale — rebuilt on the next query" : "built", hint: "mutations defer the rebuild" },
      { label: "last query", value: describeQuery(query), hint: `${query?.visited.length ?? 0} node visits replayed` },
    ];
  },
});
