/**
 * PHASE 6 — VantagePointTree adapter.
 *
 * Draws the REAL vantage-point tree: every circle is a node's own `radius` and every centre is the
 * node's stored vantage entry, read from the live instance's private `_root`. The pruning view is a
 * replay of `VantagePointTree.nearest` / `range`'s own triangle-inequality rule over that same
 * `_root`, so "pruned" means "the library would not descend here", not "far away".
 *
 * Mutations set `_dirty` and leave `_root` at the last built tree; the library rebuilds on the next
 * nearest/range. The drawing says so explicitly instead of passing the stale tree off as current.
 */
import { VantagePointTree, euclideanDistance } from "@ds/spatial/index.ts";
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

interface VpEntryView {
  point: number[];
  value: unknown;
  seq: number;
  active: boolean;
}

interface VpNodeView {
  entry: VpEntryView;
  radius: number;
  bucket?: VpEntryView[];
  left: VpNodeView | null;
  right: VpNodeView | null;
}

function rootOf(tree: VantagePointTree<unknown>): VpNodeView | null {
  const root = (tree as unknown as { _root?: VpNodeView | null })._root;
  if (root === null || root === undefined) return null;
  return typeof root === "object" && "entry" in root && "left" in root ? root : null;
}

function isDirty(tree: VantagePointTree<unknown>): boolean {
  return Boolean((tree as unknown as { _dirty?: boolean })._dirty);
}

interface NodeAtDepth {
  node: VpNodeView;
  depth: number;
}

function collectNodes(root: VpNodeView | null): NodeAtDepth[] {
  const out: NodeAtDepth[] = [];
  const stack: NodeAtDepth[] = root === null ? [] : [{ node: root, depth: 0 }];
  while (stack.length > 0) {
    const item = stack.pop() as NodeAtDepth;
    out.push(item);
    if (item.node.left !== null) stack.push({ node: item.node.left, depth: item.depth + 1 });
    if (item.node.right !== null) stack.push({ node: item.node.right, depth: item.depth + 1 });
  }
  return out;
}

function heightOf(root: VpNodeView | null): number {
  return collectNodes(root).reduce((best, item) => Math.max(best, item.depth + 1), 0);
}

function entryCount(root: VpNodeView | null): number {
  let count = 0;
  for (const { node } of collectNodes(root)) count += 1 + (node.bucket?.length ?? 0);
  return count;
}

const entryKey = (point: readonly number[]): string => `${point[0]},${point[1]}`;

/**
 * Replays `nearest`'s visit order over the real nodes. The pruning test is the library's:
 * inside subtree always; the outside subtree only when its shell lower bound `radius - d` does not
 * exceed the current k-th distance.
 */
function traceNearest(
  root: VpNodeView | null,
  point: readonly number[],
  k: number,
  metric: (a: readonly number[], b: readonly number[]) => number,
): Pt[] {
  const visited: Pt[] = [];
  const best: number[] = [];
  const walk = (node: VpNodeView | null): void => {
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
    const prune = (bound: number): boolean => !(bound > threshold);
    if (distance <= node.radius) {
      walk(node.left);
      if (prune(node.radius - distance)) walk(node.right);
    } else {
      walk(node.right);
      if (prune(distance - node.radius)) walk(node.left);
    }
  };
  walk(root);
  return visited;
}

function traceRadius(
  root: VpNodeView | null,
  point: readonly number[],
  radius: number,
  metric: (a: readonly number[], b: readonly number[]) => number,
): Pt[] {
  const visited: Pt[] = [];
  const walk = (node: VpNodeView | null): void => {
    if (node === null) return;
    visited.push(toXY(node.entry.point));
    for (const entry of node.bucket ?? []) {
      if (entry.active) visited.push(toXY(entry.point));
    }
    const distance = metric(point, node.entry.point);
    if (distance - node.radius <= radius) walk(node.left);
    if (node.radius - distance <= radius) walk(node.right);
  };
  walk(root);
  return visited;
}

/** Nodes the remembered query actually descends into; everything else is a pruned ball. */
function visitedNodes(
  root: VpNodeView | null,
  query: SpatialQuery,
  metric: (a: readonly number[], b: readonly number[]) => number,
): Set<VpNodeView> {
  const seen = new Set<VpNodeView>();
  if (query.kind === "box") {
    for (const item of collectNodes(root)) seen.add(item.node);
    return seen;
  }
  if (query.kind === "nearest") {
    const best: number[] = [];
    const walk = (node: VpNodeView | null): void => {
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
      if (distance <= node.radius) {
        walk(node.left);
        if (!(node.radius - distance > threshold)) walk(node.right);
      } else {
        walk(node.right);
        if (!(distance - node.radius > threshold)) walk(node.left);
      }
    };
    walk(root);
    return seen;
  }
  const walk = (node: VpNodeView | null): void => {
    if (node === null) return;
    seen.add(node);
    const distance = metric(query.point, node.entry.point);
    if (distance - node.radius <= query.radius) walk(node.left);
    if (node.radius - distance <= query.radius) walk(node.right);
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

const metricOf = (tree: VantagePointTree<unknown>) =>
  tree.metric as (a: readonly number[], b: readonly number[]) => number;

/* -------------------------------------------------------------------------- */
/* Adapter                                                                     */
/* -------------------------------------------------------------------------- */

export const vantagePointTree = defineStructure<VantagePointTree<unknown>>({
  meta: {
    id: "vantage-point-tree",
    name: "VantagePointTree",
    module: "spatial",
    phase: 6,
    family: "Spatial point index",
    summary:
      "Binary metric tree: each node takes a vantage point (here the first remaining entry), splits the rest at the median distance to it into an inside ball and an outside shell, and prunes with the triangle inequality. Best at exact nearest-neighbour search under an arbitrary true metric.",
    useCases:
      "Niche but genuinely useful: reach for it when you need exact nearest-neighbour or radius search under a distance that is not plain low-dimensional Euclidean — a custom true metric, or vectors of roughly 10–50 dimensions where kd-tree split planes stop pruning. It needs only distance evaluations, never coordinates, which makes it the simplest exact metric index to build. For 2-D/3-D Euclidean points a kd-tree is faster, and it also answers box queries, which this tree can only scan. In truly high dimensions (hundreds) every exact metric tree, this one included, degrades to a linear scan, and practitioners switch to approximate graph (HNSW) or IVF indexes. For discrete metrics such as edit or Hamming distance a classic BK-tree is the more common choice.",
    complexity: [
      { operation: "build", bound: "O(n log n) worst case", note: "linear-worst-case introselect median distance per node; depth capped at 2·⌈log2(n+1)⌉ + 8" },
      { operation: "insert / delete", bound: "O(d) record + O(n log n) lazy rebuild", note: "sets `_dirty`; the next nearest/range rebuilds" },
      { operation: "nearest (low to moderate d)", bound: "O(log n) average", note: "triangle-inequality ball/shell bound" },
      { operation: "nearest (high d)", bound: "O(n)", note: "distances concentrate and the bounds stop pruning — see caveats" },
      { operation: "k-nearest", bound: "O(log n + k log k) average", note: "same bound against the k-th distance" },
      { operation: "radius query", bound: "O(log n + k) average", note: "ball/shell interval test per node; O(n) worst case" },
      { operation: "orthogonal box (search)", bound: "O(n)", note: "not an orthogonal index — exact linear scan" },
      { operation: "size / isEmpty", bound: "O(1)" },
      { operation: "toArray / serialize", bound: "O(n)", note: "insertion order, not tree order" },
      { operation: "validate", bound: "O(n·h)", note: "rechecks every ancestor radius" },
    ],
    caveats: [
      "Curse of dimensionality: as dimension grows pairwise distances concentrate, the query ball straddles almost every split radius and queries approach a linear scan.",
      "Mutations only mark the tree dirty. `_root` still points at the LAST BUILT tree until the next nearest/range, so a drawing after an insert shows the pre-mutation structure — the adapter labels that state as stale. Box search scans the entry list and does not trigger a rebuild.",
      "Orthogonal box queries are exact linear scans: a vantage-point tree stores distances, not coordinate ranges.",
      "The vantage point is simply the first remaining entry, not a sampled or optimised choice, so pruning quality depends on insertion order. Splits stop at depth 2·⌈log2(n+1)⌉ + 8 and the remainder becomes a leaf bucket, which bounds recursion on adversarial input but makes those buckets linear scans.",
      "A custom metric must satisfy the triangle inequality (a true metric); with a similarity score or a non-metric distance the pruning is unsound and the library cannot detect it.",
    ],
    tags: ["spatial", "vantage point tree", "metric tree", "nearest neighbour", "similarity search", "metric space"],
  },

  factory: {
    create: (ctx) => {
      const tree = new VantagePointTree<unknown>({ dimensions: DIMENSIONS });
      for (const { point, label } of makePointSet(ctx.seed, SEED_COUNT, {
        min: 0,
        max: 10,
        separation: 1.25,
        decimals: 1,
      })) {
        tree.insert(point, label);
      }
      const start = [INITIAL_QUERY[0], INITIAL_QUERY[1]];
      // The query also builds the tree, so the first paint is a real, current `_root`.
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
      "16 labelled points (seeded, at least 1.25 apart) in a 10×10 square inserted one at a time; nearest([6.5, 6.5], 3) then builds the vantage-point tree, so the first paint shows a current tree plus its query.",
  },

  methods: [
    {
      name: "insert",
      signature: "insert(point: Point, value: T): void",
      doc: "Store a value at a point. The tree is marked stale and rebuilt on the next distance query.",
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
      doc: "Return up to k nearest values, sorted by distance with insertion-order ties. Rebuilds the tree first if it is stale.",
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
      doc: "Return every value within radius of a point, sorted by distance.",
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
      doc: "Report every value inside a closed axis-aligned box, in insertion order. A linear scan: the tree stores no coordinate bounds.",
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
      doc: "Replace the contents and build a balanced vantage-point tree over the supplied pairs.",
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
      doc: 'Emit a versioned JSON record with type "VantagePointTree". The metric is a function and is not serialized.',
      invoke: (tree) => tree.serialize(),
      resultKind: "string",
    },
    {
      name: "validate",
      signature: "validate(): true | string",
      doc: "Check the size counter and the vantage-point invariants (inside/outside radii, no stale buckets).",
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
      signature: "static deserialize<T>(json: unknown, options?: PointIndexOptions): VantagePointTree<T>",
      doc: "Validate a serialized record and rebuild the tree with the configured metric (default Euclidean).",
      params: [
        {
          name: "json",
          type: "string | object",
          required: true,
          kind: "json",
          placeholder: '{"type":"VantagePointTree","version":1,"dimensions":2,"entries":[[[1,2],"A"]]}',
          description: "Serialized VantagePointTree record (string or already-parsed object).",
        },
      ],
      invoke: (args) => {
        const tree = VantagePointTree.deserialize(args[0]);
        rememberQuery(tree, undefined);
        return tree;
      },
      returnsInstance: true,
    },
    ...distanceStatics,
  ],

  visualizer: {
    view: "Vantage balls + query pruning",
    note: "Real structure: every dashed circle is the `radius` stored on a node of the live private `_root`, centred on that node's vantage entry. Points inside a circle belong to its inside subtree, points outside to the outside subtree. After a mutation `_root` is the last built tree (the library rebuilds lazily), so the caption marks that state as stale rather than calling it current. Pruning is replayed with the library's own `radius - d` / `d - radius` bounds; a tie exactly on the bound can differ by one subtree from the live call.",
    render(host, tree) {
      const entries = spatialEntries(tree);
      const root = rootOf(tree);
      const query = recallQuery(tree);
      const dirty = isDirty(tree);
      if (entries.length === 0) {
        renderSpatialEmpty(host, "empty vantage-point tree — insert a point or run build()");
        return;
      }
      if (root === null) {
        renderSpatialEmpty(
          host,
          "vantage-point tree internals are not reachable on this instance — cannot draw the real balls",
        );
        return;
      }
      if (tree.dimensions !== DIMENSIONS) {
        renderSpatialEmpty(host, `this view draws 2-D trees; this index has ${tree.dimensions} dimensions`);
        return;
      }

      const metric = metricOf(tree);
      const nodes = collectNodes(root);
      const kept = query === undefined ? new Set<VpNodeView>() : visitedNodes(root, query, metric);
      const visitedKeys = new Set((query?.visited ?? []).map((point) => entryKey([point.x, point.y])));
      const hitLabels = new Set((query?.hits ?? []).map((hit) => valueLabel(hit.value)));

      const points: ScatterPoint[] = entries.map((entry) => {
        const { x, y } = toXY(entry.point);
        const label = valueLabel(entry.value);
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
          title: `${label} · ${formatPoint(entry.point)}`,
        };
      });

      const caption = [
        `vantage-point tree · 2-D · ${tree.size} point${tree.size === 1 ? "" : "s"}`,
        `${nodes.length} nodes · depth ${heightOf(root)}`,
        describeQuery(query),
        dirty ? `STALE: drawing the last built tree (${entryCount(root)} entries) — rebuilt on the next query` : "",
      ]
        .filter((part) => part.length > 0)
        .join(" · ");

      const chart = createSpatialChart(host, {
        points,
        domain: computeDomain(points),
        caption,
        minWidth: 620,
      });

      // One circle per real node: its stored split radius, centred on its vantage entry.
      drawCircles(
        chart,
        nodes.map(({ node, depth }) => ({
          ...toXY(node.entry.point),
          r: node.radius,
          tone: query !== undefined && !kept.has(node) ? "dim" : "normal",
          label: depth <= 1 ? `r=${node.radius.toFixed(1)}` : undefined,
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
      }

      if (query?.kind === "nearest" || query?.kind === "radius") {
        if (query.visited.length > 1) {
          drawPolyline(chart, {
            points: query.visited,
            tone: "hot",
            opacity: 0.5,
            label: "visit order",
          });
        }
      }

      drawScatter(chart, points);
      chart.legend([
        { label: "vantage ball d ≤ r (inside = left)", color: theme.nodeStroke, shape: "dashed" },
        { label: "pruned ball", color: theme.faint, shape: "dashed" },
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
    const dirty = isDirty(tree);
    const query = recallQuery(tree);
    const visited = query?.visited.length ?? 0;
    return [
      { label: "size", value: String(tree.size) },
      { label: "dimensions", value: String(tree.dimensions) },
      { label: "metric", value: tree.metric === euclideanDistance ? "Euclidean" : "custom" },
      { label: "depth", value: String(heightOf(root)), hint: `${nodes.length} nodes in the drawn tree` },
      { label: "state", value: dirty ? "stale — rebuilt on the next query" : "built", hint: "mutations defer the rebuild" },
      {
        label: "last query",
        value: describeQuery(query),
        hint: query === undefined ? "no query has been run yet" : `${visited} node visit${visited === 1 ? "" : "s"} replayed`,
      },
    ];
  },
});
