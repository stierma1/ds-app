/**
 * PHASE 6 — RangeTreeD adapter.
 *
 * The range tree is a range-REPORTING structure: its primary tree splits coordinate 0 and every
 * node carries a secondary structure over the next coordinate (a sorted array for the last
 * dimension). The view draws the primary partition, each node's subtree box, and — for the last
 * box query — the canonical nodes whose boxes lie fully inside the query, which is exactly the
 * decomposition `search` walks.
 */
import { RangeTreeD, euclideanDistance } from "@ds/spatial/index.ts";
import { arg, defineStructure, optArg } from "../../registry/types.ts";
import {
  computeDomain,
  createSpatialChart,
  depthColor,
  drawCircles,
  drawPartition,
  drawPolyline,
  drawQueryBox,
  drawScatter,
  drawSplits,
  makePointSet,
  renderSpatialEmpty,
  valueLabel,
} from "./spatial-viz.ts";
import type { RectSpec, ScatterPoint, SplitSpec } from "./spatial-viz.ts";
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
} from "./shared.ts";
import type { LabeledPoint, QueryHit } from "./shared.ts";

const DIMENSIONS = 2;
const SEED_COUNT = 16;
const INITIAL_MIN: readonly [number, number] = [2.5, 3];
const INITIAL_MAX: readonly [number, number] = [7, 7.5];

/* -------------------------------------------------------------------------- */
/* Real-tree access                                                            */
/* -------------------------------------------------------------------------- */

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
  const stack: Array<{ node: RangeNodeView; depth: number }> = [{ node: root, depth: 1 }];
  let best = 0;
  while (stack.length > 0) {
    const { node, depth } = stack.pop() as { node: RangeNodeView; depth: number };
    best = Math.max(best, depth);
    if (node.left !== null) stack.push({ node: node.left, depth: depth + 1 });
    if (node.right !== null) stack.push({ node: node.right, depth: depth + 1 });
  }
  return best;
}

function countSortedArrays(root: RangeNodeView | null): number {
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

/** Vertical primary split planes plus a faint box per node's subtree extent. */
function collectPartition(
  root: RangeNodeView | null,
): { splits: SplitSpec[]; boxes: RectSpec[] } {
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
          : { axis: "y", at: node.entry.point[1] as number, from: node.min[0] as number, to: node.max[0] as number, depth },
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

/** Canonical decomposition of a 2-D box query, mirroring `queryRange` in range-tree.ts. */
function canonicalNodes(
  root: RangeNodeView | null,
  min: readonly number[],
  max: readonly number[],
): { canonical: Array<{ node: RangeNodeView; count: number }>; partial: RangeNodeView[] } {
  const canonical: Array<{ node: RangeNodeView; count: number }> = [];
  const partial: RangeNodeView[] = [];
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
      canonical.push({ node, count });
      return;
    }
    partial.push(node);
    walk(node.left);
    walk(node.right);
  };
  walk(root);
  return { canonical, partial };
}

/* -------------------------------------------------------------------------- */
/* Recording helpers                                                           */
/* -------------------------------------------------------------------------- */

function recordBox(
  tree: RangeTreeD<unknown>,
  min: number[],
  max: number[],
  results: unknown[],
): void {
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
}

/* -------------------------------------------------------------------------- */
/* Adapter                                                                     */
/* -------------------------------------------------------------------------- */

export const rangeTreeD = defineStructure<RangeTreeD<unknown>>({
  meta: {
    id: "range-tree-d",
    name: "RangeTreeD",
    module: "spatial",
    phase: 6,
    family: "Spatial range-reporting index",
    summary:
      "d-dimensional range tree: a balanced tree on the first coordinate whose nodes carry a secondary range tree on the next coordinate (a sorted array for the last one), so axis-aligned box queries report in O(log^d n + k) with O(n log^(d-1) n) memory.",
    useCases:
      "Mostly a textbook structure: it is the classic way to get a guaranteed polylogarithmic box query, but practical systems rarely pay its O(n log^(d-1) n) memory and rebuild cost. Use it when the data is static or bulk-loaded, the only question is \"which points lie in this rectangle\", and you need a worst-case bound rather than a typical one. A kd-tree answers the same box query in linear memory (O(√n + k) worst case in 2-D, usually far less) and also serves nearest-neighbour queries, which this tree can only answer by scanning, so it is the usual default; databases get the same effect from a B-tree on a composite or space-filling-curve key, and R-trees index rectangles. With one coordinate the structure is just a sorted array.",
    complexity: [
      { operation: "build", bound: "O(n log^(d-1) n)", note: "introselect medians; secondary trees per level, sorted arrays for the last coordinate" },
      { operation: "orthogonal range (box)", bound: "O(log^d n + k log k)", note: "O(log^d n + k) reporting (2-D: O(log² n + k), no fractional cascading) plus an O(k log k) sort into insertion order" },
      { operation: "search (box)", bound: "O(log^d n + k log k)", note: "alias of the orthogonal query" },
      { operation: "nearest", bound: "O(n log k + k log k)", note: "not augmented for distance — exact linear scan" },
      { operation: "radius query", bound: "O(n + k log k)", note: "linear scan, then the k hits are sorted by distance" },
      { operation: "insert / delete", bound: "O(d) amortized", note: "updates the entry set and exact-coordinate map, marks the tree dirty" },
      { operation: "next box query after a mutation", bound: "O(n log^(d-1) n)", note: "lazy full rebuild; nearest and radius queries scan and do not rebuild" },
      { operation: "size / isEmpty", bound: "O(1)" },
      { operation: "space", bound: "O(n log^(d-1) n)", note: "the secondary structures dominate" },
      { operation: "validate", bound: "O(n log^(d-1) n)", note: "O(n) while a rebuild is pending" },
    ],
    caveats: [
      "Memory is O(n log^(d-1) n): in 2-D every primary node keeps its whole subtree sorted by y, so the index stores about n log n entry references, not n.",
      "Mutations are deferred: insert/delete only mark the tree dirty, and the next box query pays a full O(n log^(d-1) n) rebuild. Batch updates and use build() for bulk loads.",
      "It is not augmented for distance search: nearest() and range(point, radius) are exact but linear scans. Use a kd-tree when nearest-neighbour is the hot path.",
      "Every point must have exactly `dimensions` coordinates, and the metric is a function that is not serialized — pass it again through deserialize(json, { metric }).",
      "Results are reported in insertion order (`seq`), not sorted geometrically, so compare boxes against search() rather than assuming an order.",
    ],
    tags: ["spatial", "range tree", "orthogonal range", "box query", "reporting", "gis"],
  },

  factory: {
    create: (ctx) => {
      const tree = new RangeTreeD<unknown>({ dimensions: DIMENSIONS });
      for (const { point, label } of makePointSet(ctx.seed, SEED_COUNT, {
        min: 0,
        max: 10,
        separation: 1.25,
        decimals: 1,
      })) {
        tree.insert(point, label);
      }
      const min = [INITIAL_MIN[0], INITIAL_MIN[1]];
      const max = [INITIAL_MAX[0], INITIAL_MAX[1]];
      recordBox(tree, min, max, tree.search({ min, max }));
      return tree;
    },
    initialState:
      "16 labelled points (seeded, at least 1.25 apart) in a 10×10 square, then search({min:[2.5, 3], max:[7, 7.5]}) is run so the first paint shows a canonical decomposition.",
  },

  methods: [
    {
      name: "search",
      signature: "search(bounds: { min: Point; max: Point }): T[]",
      doc: "Report every value inside a closed axis-aligned box via canonical decomposition.",
      params: [
        pointParam("min", "Lower corner of the box (inclusive)."),
        pointParam("max", "Upper corner of the box (inclusive)."),
      ],
      invoke: (tree, args) => {
        const min = arg<number[]>(args, 0, "min");
        const max = arg<number[]>(args, 1, "max");
        const results = tree.search({ min, max });
        recordBox(tree, min, max, results);
        return results;
      },
      resultKind: "list",
    },
    {
      name: "orthogonalRange",
      signature: "orthogonalRange(min: Point, max: Point): T[]",
      doc: "Explicit box-reporting entry point; identical to search({ min, max }).",
      params: [
        pointParam("min", "Lower corner of the box (inclusive)."),
        pointParam("max", "Upper corner of the box (inclusive)."),
      ],
      invoke: (tree, args) => {
        const min = arg<number[]>(args, 0, "min");
        const max = arg<number[]>(args, 1, "max");
        const results = tree.orthogonalRange(min, max);
        recordBox(tree, min, max, results);
        return results;
      },
      resultKind: "list",
      note: "The class also overloads range(min, max) with this box form; the UI keeps the two range() forms separate.",
    },
    {
      name: "range",
      signature: "range(point: Point, radius: number): NearestResult<T>[]",
      doc: "Return every value within radius of a point (metric radius form), sorted by distance.",
      params: [
        pointParam("point", "Center of the radius query."),
        numberParam("radius", "number", "Search radius under the index metric.", {
          integer: false,
          defaultValue: "2",
          placeholder: "2.5",
        }),
      ],
      invoke: (tree, args) => {
        const point = arg<number[]>(args, 0, "point");
        const radius = arg<number>(args, 1, "radius");
        const results = tree.range(point, radius);
        rememberQuery(tree, {
          kind: "radius",
          point,
          radius,
          hits: results.map((result) => ({ value: result.value, distance: result.distance })),
          visited: spatialEntries(tree).map((entry) => toXY(entry.point)),
        });
        return results;
      },
      resultKind: "list",
      formatResult: (value) => formatHits(value),
    },
    {
      name: "nearest",
      signature: "nearest(point: Point, k?: number): NearestResult<T>[]",
      doc: "Return up to k nearest values by exact linear scan (this index is not augmented for distance).",
      params: [
        pointParam("point", "Query point."),
        numberParam("k", "number", "How many neighbours to return; 0 returns none.", {
          required: false,
          defaultValue: "1",
          placeholder: "1",
        }),
      ],
      invoke: (tree, args) => {
        const point = arg<number[]>(args, 0, "point");
        const k = optArg<number>(args, 1) ?? 1;
        const results = tree.nearest(point, k);
        rememberQuery(tree, {
          kind: "nearest",
          point,
          k,
          hits: results.map((result) => ({ value: result.value, distance: result.distance })),
          visited: spatialEntries(tree).map((entry) => toXY(entry.point)),
        });
        return results;
      },
      resultKind: "list",
      formatResult: (value) => formatHits(value),
      note: "Linear scan: a range tree stores no distance bounds, so every live point is examined.",
    },
    {
      name: "insert",
      signature: "insert(point: Point, value: T): void",
      doc: "Store a value at a point; the range tree is marked dirty and rebuilt on the next box query.",
      params: [pointParam("point", "Coordinates to insert."), {
        name: "value",
        type: "T",
        required: true,
        kind: "value",
        placeholder: "Q, 42, \"note\"",
        description: "Value stored with the point. JSON is parsed; plain text stays a string.",
      }],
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
      doc: "Remove the oldest entry at a point, mark the tree dirty, and report whether one was removed.",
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
      name: "build",
      signature: "build(points: Iterable<[Point, T]>): void",
      doc: "Replace the contents and rebuild every secondary structure.",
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
      doc: "Drop every entry and the auxiliary structures.",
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
      doc: "Check split invariants, subtree bounds and every secondary structure.",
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
      signature: "static deserialize<T>(json: unknown): RangeTreeD<T>",
      doc: "Rebuild a range tree from the JSON record produced by serialize().",
      params: [
        {
          name: "json",
          type: "string | object",
          required: true,
          kind: "json",
          placeholder: '{"type":"RangeTreeD","version":1,"dimensions":2,"entries":[[[1,2],"A"]]}',
          description: "Serialized RangeTreeD record (string or already-parsed object).",
        },
      ],
      invoke: (args) => {
        const tree = RangeTreeD.deserialize(args[0]);
        rememberQuery(tree, undefined);
        return tree;
      },
      returnsInstance: true,
    },
    ...distanceStatics,
  ],

  visualizer: {
    view: "Primary partition + canonical nodes",
    note: "Real structure: primary split planes and subtree boxes come from the live private `_root`. For a box query the highlighted rectangles are the canonical nodes `search` reports through, with the number of entries in each node's last-coordinate sorted array that fall inside the query. Nearest and radius queries scan linearly, so the dashed path is the actual insertion-order scan.",
    render(host, tree) {
      const entries = spatialEntries(tree);
      const root = rootOf(tree);
      const query = recallQuery(tree);
      if (entries.length === 0) {
        renderSpatialEmpty(host, "empty range tree — insert a point or run build()");
        return;
      }
      if (root === null) {
        renderSpatialEmpty(
          host,
          "range-tree internals are not reachable on this instance — cannot draw the real partition",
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

      const domain = computeDomain(points);
      const chart = createSpatialChart(host, {
        points,
        domain,
        caption: `range tree · 2-D · ${tree.size} point${tree.size === 1 ? "" : "s"} · primary depth ${heightOf(root)} · ${describeQuery(query)}`,
        minWidth: 560,
      });

      const partition = collectPartition(root);
      drawPartition(chart, partition.boxes, { labels: false });
      drawSplits(chart, partition.splits);

      if (query?.kind === "box") {
        const { canonical, partial } = canonicalNodes(root, query.min, query.max);
        drawPartition(
          chart,
          canonical.map(({ node, count }) => ({
            minX: node.min[0] as number,
            minY: node.min[1] as number,
            maxX: node.max[0] as number,
            maxY: node.max[1] as number,
            tone: "good" as const,
            label: `${count} in y-range`,
            opacity: 0.14,
          })),
          { labels: true },
        );
        drawPartition(
          chart,
          partial.map((node) => ({
            minX: node.min[0] as number,
            minY: node.min[1] as number,
            maxX: node.max[0] as number,
            maxY: node.max[1] as number,
            tone: "hot" as const,
            opacity: 0.05,
          })),
          { labels: false },
        );
        drawQueryBox(chart, {
          minX: query.min[0] as number,
          minY: query.min[1] as number,
          maxX: query.max[0] as number,
          maxY: query.max[1] as number,
          label: `search · ${query.hits.length} hit${query.hits.length === 1 ? "" : "s"} · ${canonical.length} canonical node${canonical.length === 1 ? "" : "s"}`,
        });
      }

      if (query?.kind === "nearest") {
        const radius = query.hits.length > 0 ? Math.max(...query.hits.map((hit) => hit.distance)) : 0;
        if (radius > 0) {
          drawCircles(chart, [
            { ...toXY(query.point), r: radius, label: `k=${query.k} · r=${radius.toFixed(2)}`, tone: "hot" },
          ]);
        }
        drawScatter(chart, [{ ...toXY(query.point), label: "q", tone: "hot", radius: 5 }]);
      }
      if (query?.kind === "radius") {
        drawCircles(chart, [
          { ...toXY(query.point), r: query.radius, label: `r=${query.radius}`, tone: "hot" },
        ]);
        drawScatter(chart, [{ ...toXY(query.point), label: "q", tone: "hot", radius: 5 }]);
      }
      if (query !== undefined && query.kind !== "box" && query.visited.length > 1) {
        drawPolyline(chart, {
          points: query.visited,
          tone: "hot",
          opacity: 0.35,
          label: "linear scan order",
        });
      }

      drawScatter(chart, points);
      chart.legend([
        { label: "x split (depth-tinted)", color: depthColor(0), shape: "line" },
        { label: "canonical node", color: "#5ad48a", shape: "square" },
        { label: "partial node", color: "#ffb454", shape: "square" },
        { label: "returned point", color: "#5ad48a", shape: "dot" },
      ]);
    },
    dispose(host) {
      host.replaceChildren();
    },
  },

  deriveState: (tree) => {
    const root = rootOf(tree);
    const dirty = Boolean((tree as unknown as { _dirty?: boolean })._dirty);
    const query = recallQuery(tree);
    return [
      { label: "size", value: String(tree.size) },
      { label: "dimensions", value: String(tree.dimensions) },
      { label: "primary height", value: String(heightOf(root)) },
      { label: "auxiliary arrays", value: String(countSortedArrays(root)), hint: "last-coordinate sorted arrays (2-D)" },
      { label: "state", value: dirty ? "dirty — rebuilt on next query" : "built", hint: "mutations defer the rebuild" },
      { label: "last query", value: describeQuery(query), hint: `${(query?.hits.length ?? 0)} result${(query?.hits.length ?? 0) === 1 ? "" : "s"} highlighted` },
    ];
  },
});
