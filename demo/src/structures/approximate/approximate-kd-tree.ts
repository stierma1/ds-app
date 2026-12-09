/**
 * PHASE 6 — ApproximateKdTree adapter.
 *
 * Visualizes the REAL tree: every rectangle is a node's stored tight bounding box
 * (`node.min`/`node.max`), read from the live private `_root`. Leaves are buckets of at most
 * `leafSize` entries (`node.entries`); internal nodes hold no entries. The comparison between the
 * returned neighbour and the brute-force exact neighbour is measured on the same live entry
 * set — the brute force is a UI-side check, never a stand-in for the library query.
 */
import { ApproximateKdTree, expandBounds } from "@ds/approximate/index.ts";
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
  fmt,
  pointsByLabel,
  recallApprox,
  rememberApprox,
} from "./common.ts";
import type { ApproxHit } from "./common.ts";

const DIMENSIONS = 2;
const EPSILON = 0.25;
/** Small buckets so the 16 seed points still show a few levels of partition. */
const LEAF_SIZE = 2;
const SEED_COUNT = 16;
const INITIAL_QUERY: readonly [number, number] = [7.2, 7.2];
const MAX_BOXES = 48;

/* -------------------------------------------------------------------------- */
/* Real-tree access                                                            */
/* -------------------------------------------------------------------------- */

interface AkdEntryView {
  point: number[];
  value: unknown;
  seq: number;
  active: boolean;
}

interface AkdNodeView {
  /** Leaf bucket in insertion order, or null for an internal node. */
  entries: AkdEntryView[] | null;
  left: AkdNodeView | null;
  right: AkdNodeView | null;
  min: number[];
  max: number[];
  count: number;
}

function rootOf(tree: ApproximateKdTree<unknown>): AkdNodeView | null {
  const root = (tree as unknown as { _root?: AkdNodeView | null })._root;
  if (root === null || root === undefined) return null;
  return typeof root === "object" && "entries" in root && "left" in root && "min" in root ? root : null;
}

interface NodeBox {
  rect: RectSpec;
  depth: number;
}

/** O(n): every node's stored box, breadth-first so a cap keeps the shallow cells. */
function collectBoxes(root: AkdNodeView | null): NodeBox[] {
  const boxes: NodeBox[] = [];
  if (root === null) return boxes;
  const queue: Array<{ node: AkdNodeView; depth: number }> = [{ node: root, depth: 0 }];
  while (queue.length > 0) {
    const { node, depth } = queue.shift() as { node: AkdNodeView; depth: number };
    boxes.push({
      rect: {
        minX: node.min[0],
        minY: node.min[1],
        maxX: node.max[0],
        maxY: node.max[1],
        depth,
      },
      depth,
    });
    if (node.left !== null) queue.push({ node: node.left, depth: depth + 1 });
    if (node.right !== null) queue.push({ node: node.right, depth: depth + 1 });
  }
  return boxes;
}

function heightOf(root: AkdNodeView | null): number {
  if (root === null) return 0;
  let height = 0;
  const stack: Array<{ node: AkdNodeView; depth: number }> = [{ node: root, depth: 1 }];
  while (stack.length > 0) {
    const { node, depth } = stack.pop() as { node: AkdNodeView; depth: number };
    height = Math.max(height, depth);
    if (node.left !== null) stack.push({ node: node.left, depth: depth + 1 });
    if (node.right !== null) stack.push({ node: node.right, depth: depth + 1 });
  }
  return height;
}

/** O(n): number of nodes, for the "boxes shown / total" caption. */
function countNodes(root: AkdNodeView | null): number {
  return collectBoxes(root).length;
}

/* -------------------------------------------------------------------------- */
/* Query recording                                                             */
/* -------------------------------------------------------------------------- */

function recordNearest(
  tree: ApproximateKdTree<unknown>,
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
  tree: ApproximateKdTree<unknown>,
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

/** ε actually used by the last ε-bearing query; the construction ε when no such query ran. */
function effectiveEpsilon(
  tree: ApproximateKdTree<unknown>,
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

/* -------------------------------------------------------------------------- */
/* Result formatting                                                           */
/* -------------------------------------------------------------------------- */

/**
 * `errorBound` is a guaranteed upper bound on `distance / trueDistance` — a RATIO that is at
 * least 1, not a distance. Printed next to `d=` as "bound ≤ 1" it read like a distance bound,
 * so label it explicitly and round UP: a printed ratio bound must never understate the promise.
 */
function ratioBoundText(value: number): string {
  return (Math.ceil(value * 100) / 100).toFixed(2);
}

function formatNearestResult(value: unknown): string {
  if (value === undefined) return "no result (index is empty)";
  if (typeof value !== "object" || value === null || !("distance" in value)) return valueLabel(value);
  const result = value as { value: unknown; distance: number; errorBound?: number };
  const bound = result.errorBound === undefined ? "" : ` · ratio ≤ ${ratioBoundText(result.errorBound)}`;
  return `${valueLabel(result.value)} · d=${fmt(result.distance)}${bound}`;
}

function formatNearestResults(value: unknown): string {
  if (!Array.isArray(value)) return valueLabel(value);
  if (value.length === 0) return "no results";
  return value.map((item) => formatNearestResult(item)).join(" · ");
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

const buildEntriesParam: ParamDescriptor = {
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

export const approximateKdTree = defineStructure<ApproximateKdTree<unknown>>({
  meta: {
    id: "approximate-kd-tree",
    name: "ApproximateKdTree",
    module: "approximate",
    phase: 6,
    family: "Approximate point index",
    summary:
      "Median-split kd-tree with a tight bounding box at every node and leaf buckets of at most leafSize points, whose nearest-neighbour search prunes any subtree whose box distance exceeds the current k-th distance divided by (1+ε), so it may return a point up to (1+ε) times farther than the true nearest.",
    useCases:
      "Niche: (1+ε) pruning on a kd-tree is the classic way to speed up nearest-neighbour search on moderate-dimensional descriptors (roughly 10–30 dimensions) when a slightly farther answer is acceptable — the idea behind libraries such as ANN and, with randomized trees, FLANN. In 2-D/3-D an exact kd-tree is already fast, so the approximation buys little; set ε = 0 and this is an ordinary exact kd-tree. Compared with the BBD-tree it is simpler and usually as fast in practice, but has no worst-case bound because its cells can become long and thin. It is not how large embedding stores work: for millions of high-dimensional vectors practitioners use graph (HNSW) or IVF/product-quantization indexes, against which any kd-tree degrades badly.",
    complexity: [
      { operation: "build", bound: "O(n log n)", note: "introselect median per level — worst case; stops at buckets of ≤ leafSize, depth ≤ ⌈log₂(n / leafSize)⌉" },
      { operation: "nearest / nearestK", bound: "O(ε^{-d} log n) typical, O(n) worst", note: "depth-first, nearer child first; prunes boxes beyond (k-th distance)/(1+ε); ε = 0 is exact" },
      { operation: "search (box)", bound: "O(log n + ε^{-(d-1)} + k) typical, O(n) worst", note: "prunes boxes that miss the exact box, reports a box whole once it is inside the box widened by ε·max(span, 1) per axis; k includes reported band points" },
      { operation: "annulus", bound: "O(n) worst", note: "exact shell; prunes boxes beyond R or entirely inside r, but every box crossing either sphere is opened" },
      { operation: "insert", bound: "O(d) recorded", note: "marks the tree dirty; rebuilt O(n log n) before the next query" },
      { operation: "delete", bound: "O(d) recorded + rebuild", note: "rebuilt before the next query" },
      { operation: "size / dimensions / epsilon", bound: "O(1)" },
      { operation: "serialize / toArray", bound: "O(n)", note: "entries plus leafSize — nodes are not serialized" },
      { operation: "validate", bound: "O(n·d)" },
    ],
    caveats: [
      "The ε bound is on DISTANCE, not on which point you get: a different but nearly as close point can be returned, and ties may resolve differently from an exact search.",
      "ε = 0 selects exact search and is never faster; ε never changes the build, only the pruning threshold.",
      "The reported `errorBound` is 1 when the search happened to be exact, so it is a bound on that query — not a promise that every query is approximate.",
      "insert() and delete() only mark the index dirty; the whole tree is rebuilt on the next query, so this is not an online dynamic index.",
      "A custom metric bypasses the tree for nearest and annulus queries and falls back to an exact linear scan, so no approximation is involved and no pruning benefit is gained. Box search is coordinate-based and stays pruned.",
      "Leaves are buckets of up to `leafSize` points (default 8; this page uses 2 so the 16 seed points still split a few times), scanned linearly — a larger leafSize gives a shallower tree with fewer boxes but more distance computations per visited leaf.",
    ],
    tags: ["approximate", "kd-tree", "nearest neighbour", "epsilon", "ann"],
  },

  factory: {
    create: (ctx) => {
      const tree = new ApproximateKdTree<unknown>({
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
      "16 labelled points (seeded, ≥1.25 apart) inserted into an ε=0.25 kd-tree with leafSize 2, then nearest([7.2, 7.2]) runs so the first paint shows the true nearest (brute force) against the returned point.",
  },

  methods: [
    {
      name: "insert",
      signature: "insert(point: Point, value: T): void",
      doc: "Append an entry; the tree is rebuilt before the next query.",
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
      doc: "Approximate nearest neighbour; the returned distance is within (1+ε) of the true nearest distance.",
      params: [pointParam("point", "Query point."), epsilonParam],
      invoke: (tree, args) => {
        const point = arg<number[]>(args, 0, "point");
        const epsilon = optArg<number>(args, 1) ?? tree.epsilon;
        const result = tree.nearest(point, optArg<number>(args, 1));
        recordNearest(tree, point, 1, epsilon, result === undefined ? [] : [result]);
        return result;
      },
      resultKind: "json",
      formatResult: (value) => formatNearestResult(value),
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
      formatResult: (value) => formatNearestResults(value),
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
      doc: "Replace the contents with a freshly built balanced tree.",
      params: [buildEntriesParam],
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
      doc: "Number of live entries (deleted tombstones excluded).",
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
      doc: "Construction-time relative error used when a query omits its own ε.",
      invoke: (tree) => tree.epsilon,
      resultKind: "number",
    },
    {
      name: "leafSize",
      signature: "readonly leafSize: number",
      doc: "Leaf-size option, stored in the serialized record for API symmetry; this tree keeps one point per node and does not use it.",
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
      doc: "Drop every entry and the tree.",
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
      doc: "Check entry storage, ε, and the kd-tree split/box invariants.",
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
      signature: "static deserialize<T>(json: unknown): ApproximateKdTree<T>",
      doc: "Rebuild an approximate kd-tree from the JSON record produced by serialize().",
      params: [
        {
          name: "json",
          type: "string | object",
          required: true,
          kind: "json",
          placeholder: '{"type":"ApproximateKdTree","version":1,"dimensions":2,"epsilon":0.25,"entries":[]}',
          description: "Serialized record (string or already-parsed object).",
        },
      ],
      invoke: (args) => {
        const tree = ApproximateKdTree.deserialize<unknown>(args[0]);
        clearApprox(tree);
        return tree;
      },
      returnsInstance: true,
    },
    {
      name: "expandBounds",
      signature: "expandBounds(bounds: Bounds, epsilon: number, dimensions: number): Bounds",
      doc: "Widen a closed box by ε times each axis span — the same expansion the box query uses.",
      params: [
        pointParam("min", "Lower corner of the box."),
        pointParam("max", "Upper corner of the box."),
        numberParam("epsilon", "number", "Relative expansion; 0 returns the box unchanged.", {
          integer: false,
          defaultValue: String(EPSILON),
        }),
        numberParam("dimensions", "number", "Coordinate count to expand.", { defaultValue: "2" }),
      ],
      invoke: (args) =>
        expandBounds(
          { min: args[0] as number[], max: args[1] as number[] },
          args[2] as number,
          args[3] as number,
        ),
      resultKind: "json",
    },
  ],

  visualizer: {
    view: "Partition + NN comparison",
    note: "Real tree: the rectangles are each node's stored tight box (node.min/node.max) from the live `_root`. The green 'exact' marker comes from a UI-side brute-force scan of the same live entries, used only to measure the (1+ε) ratio; 'returned' is the library's own `nearest()` result. Boxes beyond 48 shallow-first nodes are not drawn.",
    render(host, tree) {
      const entries = spatialEntries(tree);
      const root = rootOf(tree);
      const query = recallApprox(tree);
      if (entries.length === 0) {
        renderSpatialEmpty(host, "empty approximate kd-tree — insert a point or run build()");
        return;
      }
      if (root === null) {
        renderSpatialEmpty(host, "kd-tree internals are not reachable on this instance — cannot draw the real partition");
        return;
      }
      if (tree.dimensions !== DIMENSIONS) {
        renderSpatialEmpty(host, `this view draws 2-D trees; this index has ${tree.dimensions} dimensions`);
        return;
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
      if (query?.kind === "nearest") {
        const exact = query.exact;
        const returned = query.hits[0];
        if (returned !== undefined) {
          markers.push({
            ...toXY(returned.point),
            label: `returned d=${fmt(returned.distance)}`,
            tone: "hot",
            radius: 4,
          });
        }
        if (exact !== undefined) {
          markers.push({
            ...toXY(exact.point),
            label: `exact d=${fmt(exact.distance)}`,
            tone: "good",
            radius: 7.5,
          });
        }
      }

      const domain: Domain = computeDomain([...points, ...markers]);
      const boxes = collectBoxes(root);
      const total = countNodes(root);
      const shown = boxes.slice(0, MAX_BOXES);
      const hidden = total - shown.length;
      const ratio =
        query?.kind === "nearest" && query.exact !== undefined && query.hits[0] !== undefined
          ? distanceRatio(query.hits[0].distance, query.exact.distance)
          : undefined;
      const caption = describeCaption(tree, query, heightOf(root), ratio, hidden);
      const chart = createSpatialChart(host, {
        points,
        domain,
        caption,
        minWidth: 620,
        height: 360,
      });

      drawPartition(
        chart,
        shown.map((box) => box.rect),
        { labels: false, opacity: 0.045 },
      );

      if (query?.kind === "nearest") {
        const exact = query.exact;
        const returned = query.hits[0];
        const circles = [];
        if (exact !== undefined) {
          circles.push({
            ...toXY(query.point),
            r: exact.distance,
            label: `true NN ball r=${fmt(exact.distance)}`,
            tone: "good" as const,
          });
        }
        if (returned !== undefined && exact !== undefined && returned.distance > exact.distance + 1e-9) {
          circles.push({
            ...toXY(query.point),
            r: returned.distance,
            label: `ε slack r=${fmt(returned.distance)}`,
            tone: "hot" as const,
          });
        }
        drawCircles(chart, circles);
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
        { label: "node box (depth-tinted)", color: "#6d8bff", shape: "square" },
        { label: "true NN ball / exact nearest", color: "#5ad48a", shape: "dot" },
        { label: "returned (approximate)", color: "#ffb454", shape: "dot" },
        { label: "query point", color: "#ff6b6b", shape: "dot" },
      ]);
    },
    dispose(host) {
      host.replaceChildren();
    },
  },

  deriveState: (tree) => {
    const query = recallApprox(tree);
    const root = rootOf(tree);
    const fields = [
      { label: "size", value: String(tree.size) },
      { label: "dimensions", value: String(tree.dimensions) },
      {
        label: "epsilon",
        value: fmt(tree.epsilon),
        hint: "construction ε — used when a query is called without an ε argument",
      },
      { label: "leaf size", value: String(tree.leafSize) },
      { label: "height", value: String(heightOf(root)), hint: `${countNodes(root)} nodes` },
    ];
    if (query?.kind === "nearest") {
      const exact = query.exact;
      const returned = query.hits[0];
      if (exact === undefined || returned === undefined) {
        fields.push({ label: "last query", value: "nearest → no result" });
        return fields;
      }
      const ratio = distanceRatio(returned.distance, exact.distance);
      fields.push(
        {
          label: "query ε",
          value: fmt(query.epsilon),
          hint: `effective for this query · ratio guarantee ≤ 1+ε = ${fmt(1 + query.epsilon)}`,
        },
        { label: "exact nearest", value: `${valueLabel(exact.value)} d=${fmt(exact.distance)}` },
        { label: "returned", value: `${valueLabel(returned.value)} d=${fmt(returned.distance)}` },
        {
          label: "distance ratio",
          value: ratio === undefined ? "undefined (exact distance 0)" : `×${fmt(ratio)}`,
          hint: `must be ≤ 1+ε = ${fmt(1 + query.epsilon)}`,
        },
        {
          label: "within bound",
          value: ratio === undefined || ratio <= 1 + query.epsilon + 1e-9 ? "yes" : "no",
        },
      );
      return fields;
    }
    if (query?.kind === "box") {
      const epsilon = effectiveEpsilon(tree, query);
      fields.push({
        label: "query ε",
        value: fmt(epsilon),
        hint:
          query.epsilonSource === "construction"
            ? `no ε argument supplied · construction ε · widened box (1+ε) = ${fmt(1 + epsilon)}`
            : `effective for this search · widened box (1+ε) = ${fmt(1 + epsilon)}`,
      });
    }
    fields.push({ label: "last query", value: describeQuery(query) });
    return fields;
  },
});

/* -------------------------------------------------------------------------- */
/* Captions                                                                    */
/* -------------------------------------------------------------------------- */

function describeQuery(query: ReturnType<typeof recallApprox>): string {
  if (query === undefined) return "no query yet — run nearest() to see the ε comparison";
  switch (query.kind) {
    case "nearest": {
      const exact = query.exact;
      const returned = query.hits[0];
      if (exact === undefined || returned === undefined) return "nearest → no result";
      const ratio = distanceRatio(returned.distance, exact.distance);
      return `nearest k=${query.k} · exact ${valueLabel(exact.value)} d=${fmt(exact.distance)} · returned ${valueLabel(returned.value)} d=${fmt(returned.distance)} · ratio ${ratio === undefined ? "n/a" : `×${fmt(ratio)}`}`;
    }
    case "box":
      return `search → ${query.count} hit${query.count === 1 ? "" : "s"}`;
    case "annulus":
      return `annulus [${fmt(query.inner)}, ${fmt(query.outer)}] → ${query.hits.length} hit${query.hits.length === 1 ? "" : "s"}`;
    case "kernel":
      return "kernel build";
  }
}

function describeCaption(
  tree: ApproximateKdTree<unknown>,
  query: ReturnType<typeof recallApprox>,
  height: number,
  ratio: number | undefined,
  hidden: number,
): string {
  // Report the ε this query actually ran with (construction ε when the argument was omitted),
  // never the construction value when the caller passed a different one.
  const epsilon = effectiveEpsilon(tree, query);
  const source = usedConstructionEpsilon(query) ? " (construction ε)" : "";
  const parts = [
    `approximate kd-tree · 2-D · ε=${fmt(epsilon)}${source} · ${tree.size} points · depth ${height}`,
    describeQuery(query),
  ];
  if (ratio !== undefined) parts.push(`ratio bound (1+ε)=${fmt(1 + epsilon)}`);
  else if (query?.kind === "box") parts.push(`ε-widened box (1+ε)=${fmt(1 + epsilon)}`);
  if (hidden > 0) parts.push(`${hidden} deeper boxes hidden`);
  return parts.join(" · ");
}
