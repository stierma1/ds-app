/**
 * PHASE 6 — AnnulusIndex adapter.
 *
 * `AnnulusIndex` is `BBDTree` with its own serialized type and the same closed-shell
 * `annulus(center, inner, outer)` query. It exposes NO witness or well-separated-pair API, so
 * this view draws the annulus and the real BBD cells — never an invented pair decomposition.
 */
import { AnnulusIndex } from "@ds/approximate/index.ts";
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
import type { RectSpec, ScatterPoint } from "../spatial/spatial-viz.ts";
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
  fmt,
  formatApproxResult,
  formatApproxResults,
  pointsByLabel,
  recallApprox,
  rememberApprox,
} from "./common.ts";
import type { ApproxHit } from "./common.ts";

const DIMENSIONS = 2;
const EPSILON = 0.25;
const LEAF_SIZE = 8;
const SEED_COUNT = 16;
const INITIAL_CENTER: readonly [number, number] = [5.2, 5.2];
const INITIAL_INNER = 2.2;
const INITIAL_OUTER = 4.2;

/* -------------------------------------------------------------------------- */
/* Real-tree access (inherited private BBD fields)                             */
/* -------------------------------------------------------------------------- */

interface BoxView {
  min: number[];
  max: number[];
}

interface BbdNodeView {
  kind: number;
  outer: BoxView;
  hole: BoxView | null;
  inner: BoxView;
  left: BbdNodeView | null;
  right: BbdNodeView | null;
  entries: unknown[] | null;
  count: number;
}

function rootOf(tree: AnnulusIndex<unknown>): BbdNodeView | null {
  const root = (tree as unknown as { _root?: BbdNodeView | null })._root;
  if (root === null || root === undefined) return null;
  return typeof root === "object" && "outer" in root && "inner" in root ? root : null;
}

interface Cell {
  node: BbdNodeView;
  depth: number;
}

/** O(n): outer cells breadth-first; the cap keeps shallow cells. */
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

function rectOf(box: BoxView): RectSpec {
  return { minX: box.min[0], minY: box.min[1], maxX: box.max[0], maxY: box.max[1] };
}

function heightOf(root: BbdNodeView | null): number {
  let height = 0;
  if (root === null) return height;
  const stack: Array<{ node: BbdNodeView; depth: number }> = [{ node: root, depth: 1 }];
  while (stack.length > 0) {
    const { node, depth } = stack.pop() as { node: BbdNodeView; depth: number };
    height = Math.max(height, depth);
    if (node.left !== null) stack.push({ node: node.left, depth: depth + 1 });
    if (node.right !== null) stack.push({ node: node.right, depth: depth + 1 });
  }
  return height;
}

/* -------------------------------------------------------------------------- */
/* Query recording                                                             */
/* -------------------------------------------------------------------------- */

function recordAnnulus(
  tree: AnnulusIndex<unknown>,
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

function recordNearest(
  tree: AnnulusIndex<unknown>,
  point: number[],
  k: number,
  epsilon: number,
  results: readonly { value: unknown; distance: number }[],
): void {
  const entries = spatialEntries(tree);
  const byLabel = pointsByLabel(entries);
  const hits: ApproxHit[] = results.map((result) => ({
    value: result.value,
    distance: result.distance,
    point: byLabel.get(valueLabel(result.value)) ?? [],
  }));
  rememberApprox(tree, {
    kind: "nearest",
    point,
    k,
    epsilon,
    hits,
    exact: bruteNearest(entries, point),
  });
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

const entriesParam: ParamDescriptor = {
  name: "points",
  type: "Iterable<[Point, T]>",
  required: true,
  kind: "json",
  placeholder: '[[[1, 2], "A"], [[4, 5], "B"]]',
  description: "JSON array of [point, value] pairs; bare points get labels P1, P2, ….",
};

const innerParam = numberParam("inner", "number", "Inner radius r (inclusive).", {
  integer: false,
  defaultValue: "2",
});

const outerParam = numberParam("outer", "number", "Outer radius R (inclusive).", {
  integer: false,
  defaultValue: "4.5",
});

/* -------------------------------------------------------------------------- */
/* Adapter                                                                     */
/* -------------------------------------------------------------------------- */

export const annulusIndex = defineStructure<AnnulusIndex<unknown>>({
  meta: {
    id: "annulus-index",
    name: "AnnulusIndex",
    module: "approximate",
    phase: 6,
    family: "Approximate point index",
    summary:
      "A BBDTree subclass with its own serialization tag, presented for its exact closed-shell query annulus(center, r, R): cells whose bounding box lies entirely beyond R or entirely inside r are skipped.",
    useCases:
      "Mostly a teaching structure: the class is the BBD-tree under another name (only the serialized type differs), and every point index in this module — BBDTree and ApproximateKdTree too — offers the same exact annulus query. Use a shell query when you repeatedly need \"all points between distance r and R of a centre\", such as distance-band filters or radial density profiles over a static set. For low-dimensional Euclidean points an exact kd-tree, or two radius queries from any index, does the same job; the exact shell gets no worst-case speed-up from the decomposition, because cells straddling either boundary sphere must still be opened. If you want the closest point, use nearest() instead.",
    complexity: [
      { operation: "build", bound: "O(n log n)", note: "same balanced box decomposition as BBDTree" },
      { operation: "annulus (shell [r, R])", bound: "O(n) worst", note: "exact: prunes cells beyond R or inside r; points packed just inside the hole or just outside R force those cells open, so no O(log n + k) bound holds" },
      { operation: "nearest / nearestK", bound: "O(ε^{-d} log n)", note: "inherited from BBDTree, (1+ε) bound" },
      { operation: "search (box)", bound: "O(log n + ε^{-(d-1)} + k)", note: "inherited; box widened by ε·max(span, 1) per axis" },
      { operation: "insert / delete", bound: "O(d) recorded + rebuild", note: "marks the index dirty; rebuilt O(n log n) before the next query" },
      { operation: "size / dimensions / epsilon", bound: "O(1)" },
      { operation: "serialize / toArray", bound: "O(n)", note: "entries plus leafSize/maxDepth; nodes are not serialized" },
      { operation: "validate", bound: "O(n·d)" },
    ],
    caveats: [
      "The annulus query is exact and ignores ε; ε only affects the inherited nearest() and box search().",
      "The annulus is closed on both ends: points exactly at r or R are included. r > R throws RangeError.",
      "insert() and delete() mark the index dirty and force a full rebuild on the next query.",
      "A custom metric bypasses the cell pruning for annulus queries and falls back to an exact linear scan.",
      "The distinct type tag (AnnulusIndex vs BBDTree) is the only difference from BBDTree, in the serialized record and in behaviour.",
    ],
    tags: ["approximate", "annulus", "bbd-tree", "shell query"],
  },

  factory: {
    create: (ctx) => {
      const index = new AnnulusIndex<unknown>({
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
        index.insert(point, label);
      }
      const center = [INITIAL_CENTER[0], INITIAL_CENTER[1]];
      const hits = index.annulus(center, INITIAL_INNER, INITIAL_OUTER);
      recordAnnulus(index, center, INITIAL_INNER, INITIAL_OUTER, hits);
      return index;
    },
    initialState:
      "16 labelled points (seeded, ≥1.25 apart) in an ε=0.25 BBD decomposition, then annulus([5.2, 5.2], 2.2, 4.2) runs so the first paint shows the ring and the points inside it.",
  },

  methods: [
    {
      name: "annulus",
      signature: "annulus(center: Point, inner: number, outer: number): T[]",
      doc: "Every value whose distance from the centre lies in the closed shell [inner, outer].",
      params: [
        pointParam("center", "Centre of the ring."),
        innerParam,
        outerParam,
      ],
      invoke: (index, args) => {
        const center = arg<number[]>(args, 0, "center");
        const inner = arg<number>(args, 1, "inner");
        const outer = arg<number>(args, 2, "outer");
        const results = index.annulus(center, inner, outer);
        recordAnnulus(index, center, inner, outer, results);
        return results;
      },
      resultKind: "list",
    },
    {
      name: "nearest",
      signature: "nearest(point: Point, epsilon?: number): ApproximateResult<T> | undefined",
      doc: "Approximate nearest neighbour, inherited from BBDTree (not an annulus query).",
      params: [pointParam("point", "Query point."), epsilonParam],
      invoke: (index, args) => {
        const point = arg<number[]>(args, 0, "point");
        const epsilon = optArg<number>(args, 1) ?? index.epsilon;
        const result = index.nearest(point, optArg<number>(args, 1));
        recordNearest(index, point, 1, epsilon, result === undefined ? [] : [result]);
        return result;
      },
      resultKind: "json",
      formatResult: (value) => formatApproxResult(value),
    },
    {
      name: "nearestK",
      signature: "nearestK(point: Point, k: number, epsilon?: number): ApproximateResult<T>[]",
      doc: "Up to k approximate neighbours, inherited from BBDTree.",
      params: [
        pointParam("point", "Query point."),
        numberParam("k", "number", "How many neighbours to return; 0 returns none.", {
          required: false,
          defaultValue: "1",
        }),
        epsilonParam,
      ],
      invoke: (index, args) => {
        const point = arg<number[]>(args, 0, "point");
        const k = optArg<number>(args, 1) ?? 1;
        const results = index.nearestK(point, k, optArg<number>(args, 2));
        recordNearest(index, point, k, optArg<number>(args, 2) ?? index.epsilon, results);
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
        pointParam("min", "Lower corner of the query box."),
        pointParam("max", "Upper corner of the query box."),
        epsilonParam,
      ],
      invoke: (index, args) => {
        const min = arg<number[]>(args, 0, "min");
        const max = arg<number[]>(args, 1, "max");
        const argument = optArg<number>(args, 2);
        const results = index.search({ min, max }, argument);
        rememberApprox(index, {
          kind: "box",
          min,
          max,
          count: results.length,
          epsilon: argument ?? index.epsilon,
          epsilonSource: argument === undefined ? "construction" : "query",
        });
        return results;
      },
      resultKind: "list",
    },
    {
      name: "insert",
      signature: "insert(point: Point, value: T): void",
      doc: "Append an entry; the decomposition is rebuilt before the next query.",
      params: [pointParam("point", "Coordinates to insert."), valueParam],
      invoke: (index, args) => {
        const result = index.insert(arg(args, 0, "point"), arg(args, 1, "value"));
        clearApprox(index);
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
      invoke: (index, args) => {
        const result = index.delete(arg(args, 0, "point"), optArg(args, 1));
        clearApprox(index);
        return result;
      },
      resultKind: "boolean",
      mutates: true,
    },
    {
      name: "build",
      signature: "build(points: Iterable<[Point, T]>): void",
      doc: "Replace the contents with a freshly decomposed point set.",
      params: [entriesParam],
      invoke: (index, args) => {
        const result = index.build(parseEntries(arg(args, 0, "points"), DIMENSIONS));
        clearApprox(index);
        return result;
      },
      resultKind: "void",
      mutates: true,
    },
    {
      name: "size",
      signature: "get size(): number",
      doc: "Number of live entries.",
      invoke: (index) => index.size,
      resultKind: "number",
    },
    {
      name: "dimensions",
      signature: "readonly dimensions: number",
      doc: "Fixed dimensionality every stored point must have.",
      invoke: (index) => index.dimensions,
      resultKind: "number",
    },
    {
      name: "epsilon",
      signature: "readonly epsilon: number",
      doc: "Construction-time relative error for the inherited nearest-neighbour search.",
      invoke: (index) => index.epsilon,
      resultKind: "number",
    },
    {
      name: "leafSize",
      signature: "readonly leafSize: number",
      doc: "Maximum entries per leaf before decomposition continues.",
      invoke: (index) => index.leafSize,
      resultKind: "number",
    },
    {
      name: "maxDepth",
      signature: "readonly maxDepth: number",
      doc: "Hard depth cap inherited from BBDTree.",
      invoke: (index) => index.maxDepth,
      resultKind: "number",
    },
    {
      name: "isEmpty",
      signature: "isEmpty(): boolean",
      doc: "True when the index holds no entries.",
      invoke: (index) => index.isEmpty(),
      resultKind: "boolean",
    },
    {
      name: "clear",
      signature: "clear(): void",
      doc: "Drop every entry and reset the decomposition.",
      invoke: (index) => {
        const result = index.clear();
        clearApprox(index);
        return result;
      },
      resultKind: "void",
      mutates: true,
    },
    {
      name: "toArray",
      signature: "toArray(): T[]",
      doc: "Copy the live values in insertion order.",
      invoke: (index) => index.toArray(),
      resultKind: "list",
    },
    {
      name: "serialize",
      signature: "serialize(): string",
      doc: "Emit the versioned JSON record tagged AnnulusIndex.",
      invoke: (index) => index.serialize(),
      resultKind: "string",
    },
    {
      name: "validate",
      signature: "validate(): true | string",
      doc: "Check cell, hole, split/shrink and entry-count invariants.",
      invoke: (index) => index.validate(),
    },
    {
      name: "[Symbol.iterator]()",
      signature: "[Symbol.iterator](): IterableIterator<T>",
      doc: "Iterate a snapshot of the values in insertion order.",
      invoke: (index) => index[Symbol.iterator](),
      resultKind: "iterator",
    },
  ],

  statics: [
    {
      name: "deserialize",
      signature: "static deserialize<T>(json: unknown): AnnulusIndex<T>",
      doc: "Rebuild an annulus index from the JSON record produced by serialize().",
      params: [
        {
          name: "json",
          type: "string | object",
          required: true,
          kind: "json",
          placeholder: '{"type":"AnnulusIndex","version":1,"dimensions":2,"epsilon":0.25,"entries":[]}',
          description: "Serialized record (string or already-parsed object).",
        },
      ],
      invoke: (args) => {
        const index = AnnulusIndex.deserialize<unknown>(args[0]);
        clearApprox(index);
        return index;
      },
      returnsInstance: true,
    },
  ],

  visualizer: {
    view: "Annulus + BBD cells",
    note: "Real structure: the faint rectangles are the stored outer cells of the live `_root` (AnnulusIndex inherits BBDTree's decomposition). There is no witness/WSPD pair API on this class, so no pairs are invented; the ring is the actual [inner, outer] query and the highlighted points are the library's `annulus()` return value.",
    render(host, index) {
      const entries = spatialEntries(index);
      const root = rootOf(index);
      const query = recallApprox(index);
      if (entries.length === 0) {
        renderSpatialEmpty(host, "empty annulus index — insert a point or run build()");
        return;
      }
      if (root === null) {
        renderSpatialEmpty(host, "BBD internals are not reachable on this instance — cannot draw the real cells");
        return;
      }
      if (index.dimensions !== DIMENSIONS) {
        renderSpatialEmpty(host, `this view draws 2-D indexes; this one has ${index.dimensions} dimensions`);
        return;
      }

      const hitLabels = new Set((query?.kind === "annulus" ? query.hits : []).map((hit) => valueLabel(hit.value)));
      const points: ScatterPoint[] = entries.map((entry) => {
        const label = valueLabel(entry.value);
        return {
          ...toXY(entry.point),
          label,
          title: `${label} · ${formatPoint(entry.point)}`,
          tone: hitLabels.has(label) ? "good" : "normal",
        };
      });

      const cells = collectCells(root);
      const shown = cells.slice(0, 80);
      const hidden = cells.length - shown.length;
      const rects: RectSpec[] = shown.map((cell) => ({
        ...rectOf(cell.node.outer),
        depth: cell.depth,
        dashed: cell.node.left === null,
      }));

      const domain = computeDomain(
        query?.kind === "nearest" ? [...points, { ...toXY(query.point) }] : points,
      );
      const caption =
        query?.kind === "annulus"
          ? `annulus index · 2-D · ε=${fmt(effectiveEpsilon(index, query))}${usedConstructionEpsilon(query) ? " (construction ε)" : ""} · ${index.size} points · ${shown.length} BBD cells · annulus (${fmt(query.center[0])}, ${fmt(query.center[1])}) [${fmt(query.inner)}, ${fmt(query.outer)}] → ${query.hits.length} hit${query.hits.length === 1 ? "" : "s"}${hidden > 0 ? ` · ${hidden} cells hidden` : ""}`
          : `annulus index · 2-D · ε=${fmt(effectiveEpsilon(index, query))}${usedConstructionEpsilon(query) ? " (construction ε)" : ""} · ${index.size} points · ${shown.length} BBD cells · ${describeQuery(query)}`;

      const chart = createSpatialChart(host, {
        points,
        domain,
        caption,
        minWidth: 620,
        height: 360,
      });
      drawPartition(chart, rects, { labels: false, opacity: 0.04 });

      if (query?.kind === "annulus") {
        drawCircles(chart, [
          {
            ...toXY(query.center),
            r: query.outer,
            label: `R=${fmt(query.outer)} · ${query.hits.length} in shell`,
            tone: "hot",
          },
          {
            ...toXY(query.center),
            r: query.inner,
            label: `r=${fmt(query.inner)}`,
            tone: "dim",
          },
        ]);
        drawScatter(chart, [{ ...toXY(query.center), label: "c", tone: "hot", radius: 5 }]);
      }
      if (query?.kind === "nearest" && query.hits[0] !== undefined) {
        drawCircles(chart, [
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
          label: `search · ${query.count} hit${query.count === 1 ? "" : "s"}`,
        });
      }

      drawScatter(chart, points);
      chart.legend([
        { label: "BBD outer cell", color: "#6d8bff", shape: "square" },
        { label: "annulus outer R", color: "#ffb454", shape: "line" },
        { label: "annulus inner r", color: "#7d879c", shape: "line" },
        { label: "in the shell", color: "#5ad48a", shape: "dot" },
      ]);
    },
    dispose(host) {
      host.replaceChildren();
    },
  },

  deriveState: (index) => {
    const root = rootOf(index);
    const cells = collectCells(root);
    const query = recallApprox(index);
    const fields = [
      { label: "size", value: String(index.size) },
      { label: "dimensions", value: String(index.dimensions) },
      { label: "epsilon", value: fmt(index.epsilon), hint: "applies to nearest(); annulus is exact" },
      { label: "leaf size", value: String(index.leafSize) },
      { label: "BBD cells / height", value: `${cells.length} / ${heightOf(root)}` },
      {
        label: "witness / WSPD API",
        value: "none",
        hint: "the class exposes the shell query only; pairs must be built by the caller",
      },
    ];
    if (query?.kind === "annulus") {
      const inside = query.hits.filter((hit) => hit.distance >= query.inner && hit.distance <= query.outer);
      fields.push(
        { label: "last shell", value: `[${fmt(query.inner)}, ${fmt(query.outer)}]` },
        { label: "hits", value: String(inside.length), hint: "all returned points lie in the closed shell" },
      );
    } else {
      fields.push({ label: "last query", value: describeQuery(query) });
    }
    return fields;
  },
});

/** ε actually used by the last ε-bearing query; the construction ε when no such query ran. */
function effectiveEpsilon(
  index: AnnulusIndex<unknown>,
  query: ReturnType<typeof recallApprox>,
): number {
  if (query?.kind === "nearest") return query.epsilon;
  if (query?.kind === "box") return query.epsilon ?? index.epsilon;
  return index.epsilon;
}

/** True when the remembered box query ran with the construction ε because no argument was given. */
function usedConstructionEpsilon(query: ReturnType<typeof recallApprox>): boolean {
  return query?.kind === "box" && query.epsilonSource === "construction";
}

function describeQuery(query: ReturnType<typeof recallApprox>): string {
  if (query === undefined) return "no query yet — run annulus() to see the ring";
  switch (query.kind) {
    case "nearest":
      return `nearest → ${query.hits.length} hit${query.hits.length === 1 ? "" : "s"}`;
    case "box":
      return `search → ${query.count} hit${query.count === 1 ? "" : "s"}`;
    case "annulus":
      return `annulus → ${query.hits.length} hit${query.hits.length === 1 ? "" : "s"}`;
    case "kernel":
      return "kernel build";
  }
}
