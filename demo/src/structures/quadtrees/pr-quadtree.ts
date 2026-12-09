/**
 * PHASE 6 — PRQuadtree adapter.
 *
 * PR (point-region) quadtree: split the fixed region into four equal quadrants until a leaf holds
 * at most one point (`leafCapacity` 1). Points live only in leaves; internal cells are empty.
 * The adapter reads the live protected `root` and paints the real cell bounds and the leaf that
 * contains each point, so the split depth and the "one point per cell" invariant are visible.
 */
import { PRQuadtree, boxDistanceSquared, boxesIntersect } from "@ds/quadtrees/index.ts";
import type { Bounds } from "@ds/core/index.ts";
import { arg, defineStructure, optArg } from "../../registry/types.ts";
import {
  createSpatialChart,
  depthColor,
  drawCircles,
  drawPartition,
  drawQueryBox,
  drawScatter,
  makePointSet,
  renderSpatialEmpty,
  valueLabel,
} from "../spatial/spatial-viz.ts";
import type { ScatterPoint } from "../spatial/spatial-viz.ts";
import {
  describeQuery,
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
import {
  bucketRootOf,
  bucketStats,
  cellCenter,
  domainOf,
  leafCells,
  rectOf,
  visibleBucketCells,
  visitedLeaves,
} from "./quad-viz.ts";

const DIMENSIONS = 2;
const SEED_COUNT = 16;
const BOUNDS: Bounds = { min: [0, 0], max: [10, 10] };
const MAX_DEPTH = 8;
const LEAF_CAPACITY = 1;
const INITIAL_QUERY: readonly [number, number] = [6.5, 6.5];
const INITIAL_K = 3;

const valueParam = {
  name: "value",
  type: "T",
  required: true,
  kind: "value" as const,
  placeholder: 'Q, 42, "note"',
  description: "Value stored with the point. JSON is parsed; plain text stays a string.",
};

const kParam = numberParam("k", "number", "How many neighbours to return; 0 returns none.", {
  required: false,
  defaultValue: "1",
  placeholder: "1",
});

const radiusParam = numberParam("radius", "number", "Search radius.", {
  integer: false,
  defaultValue: "2",
  placeholder: "2.5",
});

export const prQuadtree = defineStructure<PRQuadtree<unknown>>({
  meta: {
    id: "pr-quadtree",
    name: "PRQuadtree",
    module: "quadtrees",
    phase: 6,
    family: "Point-region 2-D quadtree",
    summary:
      "A point-region quadtree: a fixed region splits into four equal quadrants whenever a leaf exceeds its capacity (one point on this page), so points live only in leaves and the shape depends only on the point set, not on insertion order.",
    useCases:
      "Reasonable default for dynamic 2-D points in a known, bounded world with uneven density (game entities, canvas hit-testing, simulation particles); with leafCapacity 1, as here, it is mostly a teaching configuration, and practical PR/bucket quadtrees hold 4–16 points per leaf. Midpoint splits make the tree independent of insertion order and let deletions merge cells back, which a point quadtree or an insertion-built kd-tree cannot do. Its weaknesses are depth driven by the closest pair of points rather than by n (two nearly equal points split all the way to maxDepth) and pointer chasing at every level. For static data a kd-tree usually answers queries faster; for roughly uniform density with a fixed query radius a uniform grid/spatial hash is simpler; in 3-D use the octree.",
    complexity: [
      { operation: "insert", bound: "O(depth) avg, O(n) worst", note: "one midpoint comparison per axis per level" },
      { operation: "split", bound: "O(b · depth)", note: "until each leaf has at most leafCapacity entries or maxDepth" },
      { operation: "delete", bound: "O(depth + b) avg, O(n) worst", note: "sibling leaves that fit one bucket merge back" },
      { operation: "nearest (2-D)", bound: "O(log n) typical, O(n) worst", note: "O(n) when points cluster into deep cells" },
      { operation: "range / search", bound: "O(depth + √n + k) avg, O(n) worst", note: "uniform data: the √n term is the cells a long thin box crosses without reporting points; square boxes cost O(depth + k)" },
      { operation: "build", bound: "O(n · depth)", note: "sequential inserts; same shape for any insertion order" },
      { operation: "depth", bound: "O(nodes)", note: "walks every node" },
      { operation: "size / isEmpty", bound: "O(1)" },
      { operation: "toArray / serialize", bound: "O(n)" },
      { operation: "validate", bound: "O(n)" },
    ],
    caveats: [
      "With leafCapacity 1, two coincident (or extremely close) points can never be separated; subdivision runs to maxDepth and that leaf keeps a bucket of several points.",
      "Splits are always at cell midpoints, so depth is set by the closest pair of points rather than by n and can exceed a point quadtree's depth for the same data.",
      "The universe is fixed at construction; points outside [0,0]–[10,10] throw RangeError.",
      "Subdivision stops at maxDepth (8 in this demo; library default 16, max 30). The drawing shows cells down to depth 5 and reports deeper ones as a hidden count.",
      "Every split allocates all four children, so empty quadrants cost nodes and memory is higher than the occupied-leaf count suggests.",
      "This is the library's only pointer-based 2-D bucket quadtree (the former RegionQuadtree ran the same algorithm and was removed; deserialize still accepts its legacy \"RegionQuadtree\" records). It indexes points; raster region quadtrees for images are not provided.",
    ],
    tags: ["quadtree", "PR quadtree", "point-region", "spatial", "2-D", "nearest neighbour"],
  },

  factory: {
    create: (ctx) => {
      const tree = new PRQuadtree<unknown>({
        dimensions: DIMENSIONS,
        bounds: BOUNDS,
        maxDepth: MAX_DEPTH,
        leafCapacity: LEAF_CAPACITY,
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
      const results = tree.nearest(start, INITIAL_K);
      rememberQuery(tree, {
        kind: "nearest",
        point: start,
        k: INITIAL_K,
        hits: results.map((result) => ({ value: result.value, distance: result.distance })),
        visited: visitedLeaves(
          bucketRootOf(tree),
          (bounds) => boxDistanceSquared(start, bounds) <= Math.max(...results.map((r) => r.distance)) ** 2,
        ).map((cell) => cellCenter(cell.bounds)),
      });
      return tree;
    },
    initialState:
      "16 labelled points inserted into [0,0]–[10,10] with leafCapacity 1, so every occupied cell is split until it contains a single point. The initial query is nearest([6.5, 6.5], 3).",
  },

  methods: [
    {
      name: "insert",
      signature: "insert(point: Point, value: T): void",
      doc: "Descend by midpoint comparisons and split the leaf until it can hold the point.",
      params: [pointParam("point", "Coordinates to insert; must lie inside the fixed universe."), valueParam],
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
      doc: "Remove the oldest entry at a point and collapse siblings that become uniform.",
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
      doc: "Return up to k nearest values by visiting cells in distance order.",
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
          visited: visitedLeaves(
            bucketRootOf(tree),
            (bounds) =>
              boxDistanceSquared(point, bounds) <= Math.max(0, ...results.map((r) => r.distance)) ** 2,
          ).map((cell) => cellCenter(cell.bounds)),
        });
        return results;
      },
      resultKind: "list",
      formatResult: (value) => formatHits(value),
    },
    {
      name: "range",
      signature: "range(point: Point, radius: number): NearestResult<T>[]",
      doc: "Return every value within radius of a point, visiting the leaves the disc reaches.",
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
          visited: visitedLeaves(
            bucketRootOf(tree),
            (bounds) => boxDistanceSquared(point, bounds) <= radius * radius,
          ).map((cell) => cellCenter(cell.bounds)),
        });
        return results;
      },
      resultKind: "list",
      formatResult: (value) => formatHits(value),
    },
    {
      name: "search",
      signature: "search(bounds: { min: Point; max: Point }): T[]",
      doc: "Report every value inside a closed box by descending only into intersecting cells.",
      params: [
        pointParam("min", "Lower corner of the box (inclusive)."),
        pointParam("max", "Upper corner of the box (inclusive)."),
      ],
      invoke: (tree, args) => {
        const min = arg<number[]>(args, 0, "min");
        const max = arg<number[]>(args, 1, "max");
        const results = tree.search({ min, max });
        const center = min.map((value, axis) => (value + (max[axis] as number)) / 2);
        const hits: QueryHit[] = results.map((value) => ({ value, distance: distanceToBox(center, min, max) }));
        rememberQuery(tree, {
          kind: "box",
          min,
          max,
          hits,
          visited: visitedLeaves(
            bucketRootOf(tree),
            (bounds) => boxesIntersect(bounds, { min, max }),
          ).map((cell) => cellCenter(cell.bounds)),
        });
        return results;
      },
      resultKind: "list",
    },
    {
      name: "build",
      signature: "build(points: Iterable<[Point, T]>): void",
      doc: "Replace the contents by inserting the given point/value pairs in order.",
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
      name: "depth",
      signature: "get depth(): number",
      doc: "Maximum occupied cell depth; zero when the tree is empty.",
      invoke: (tree) => tree.depth,
      resultKind: "number",
    },
    {
      name: "leafCapacity",
      signature: "readonly leafCapacity: number",
      doc: "Entries a leaf may hold before it splits; 1 for this instance, the PR invariant.",
      invoke: (tree) => tree.leafCapacity,
      resultKind: "number",
    },
    {
      name: "bounds",
      signature: "readonly bounds: Bounds",
      doc: "The fixed closed region the tree subdivides.",
      invoke: (tree) => ({ min: [...tree.bounds.min], max: [...tree.bounds.max] }),
      resultKind: "json",
    },
    {
      name: "isEmpty",
      signature: "isEmpty(): boolean",
      doc: "True when the tree holds no entries.",
      invoke: (tree) => tree.isEmpty(),
      resultKind: "boolean",
    },
    {
      name: "clear",
      signature: "clear(): void",
      doc: "Drop every entry and reset the tree to a single empty root cell.",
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
      doc: "Emit the versioned JSON record, including the region and subdivision limits.",
      invoke: (tree) => tree.serialize(),
      resultKind: "string",
    },
    {
      name: "validate",
      signature: "validate(): true | string",
      doc: "Check the size counter, stored points, bounds and one-point-per-cell leaf invariant.",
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
      signature: "static deserialize<T>(json: unknown, options?: Partial<QuadtreeOptions>): PRQuadtree<T>",
      doc: "Rebuild a PR quadtree from the JSON record produced by serialize(); a legacy \"RegionQuadtree\" record is also accepted.",
      params: [
        {
          name: "json",
          type: "string | object",
          required: true,
          kind: "json",
          placeholder: '{"type":"PRQuadtree","version":1,...}',
          description: "Serialized PRQuadtree record (string or already-parsed object).",
        },
      ],
      invoke: (args) => {
        const tree = PRQuadtree.deserialize(args[0]);
        rememberQuery(tree, undefined);
        return tree;
      },
      returnsInstance: true,
    },
    {
      name: "childIndex",
      signature: "childIndex(point: Point, pivot: Point): 0–3",
      doc: "Quadrant of a point after a midpoint split; bit 0 is x, bit 1 is y, ties go high.",
      params: [pointParam("point", "Point to route."), pointParam("pivot", "Split point of the cell.")],
      invoke: (args) => {
        const point = args[0] as number[];
        const pivot = args[1] as number[];
        let index = 0;
        for (let axis = 0; axis < 2; axis++) {
          if ((point[axis] as number) >= (pivot[axis] as number)) index |= 1 << axis;
        }
        return index;
      },
      resultKind: "number",
    },
  ],

  visualizer: {
    view: "Cells + contained points",
    note: "Draws the real bucket tree from the live protected `root`: every allocated cell bound, depth-tinted, with leaf occupancy. Internal cells are empty by construction; points appear only in leaves. The highlighted cells are the leaves whose boxes the query disc/box reaches (the library's candidate descent). Depth 5 is the drawing cap; deeper cells are counted in the caption.",
    render(host, tree) {
      const entries = spatialEntries(tree);
      const root = bucketRootOf(tree);
      const query = recallQuery(tree);
      if (entries.length === 0) {
        renderSpatialEmpty(host, "empty PR quadtree — insert a point or run build()");
        return;
      }
      if (root === null) {
        renderSpatialEmpty(
          host,
          "PR-quadtree internals are not reachable on this instance — cannot draw the real cells",
        );
        return;
      }

      const stats = bucketStats(root);
      const leaves = leafCells(root);
      const { cells, hidden } = visibleBucketCells(root);
      const points: ScatterPoint[] = entries.map((entry) => ({
        ...toXY(entry.point),
        label: valueLabel(entry.value),
        title: `${valueLabel(entry.value)} · ${formatPoint(entry.point)}`,
      }));
      const hitLabels = new Set((query?.hits ?? []).map((hit) => valueLabel(hit.value)));
      for (const point of points) {
        if (point.label !== undefined && hitLabels.has(point.label)) point.tone = "good";
      }

      const hiddenText = hidden > 0 ? ` · ${hidden} cell${hidden === 1 ? "" : "s"} deeper than 5 hidden` : "";
      const chart = createSpatialChart(host, {
        points,
        domain: domainOf(tree.bounds),
        caption: `PR quadtree · 2-D · leafCapacity ${tree.leafCapacity} (one point per leaf) · depth ${stats.maxDepth}/${tree.maxDepth} · ${stats.leaves} leaves · ${stats.occupiedLeaves} occupied · ${describeQuery(query)}${hiddenText}`,
        minWidth: 560,
      });

      const internal = cells.filter((cell) => (cell.children?.length ?? 0) > 0);
      drawPartition(
        chart,
        cells.map((cell) => rectOf(cell.bounds, { depth: cell.depth, opacity: 0.03 })),
        { labels: false },
      );
      drawPartition(
        chart,
        internal
          .filter((cell) => cell.depth <= 3)
          .map((cell) => rectOf(cell.bounds, { depth: cell.depth, label: `d${cell.depth}`, opacity: 0.01 })),
        { labels: true },
      );
      drawPartition(
        chart,
        leaves
          .filter((cell) => cell.count > 1)
          .map((cell) => rectOf(cell.bounds, { depth: cell.depth, tone: "bad", label: `${cell.count} pts`, opacity: 0.08 })),
        { labels: true },
      );

      if (query !== undefined) {
        const reach =
          query.kind === "radius"
            ? query.radius
            : query.kind === "nearest" && query.hits.length > 0
              ? Math.max(...query.hits.map((hit) => hit.distance))
              : 0;
        const visited = visitedLeaves(
          root,
          (bounds) =>
            query.kind === "box"
              ? boxesIntersect(bounds, { min: query.min, max: query.max })
              : boxDistanceSquared(query.point, bounds) <= reach * reach,
        );
        drawPartition(
          chart,
          visited.map((cell) =>
            rectOf(cell.bounds, { depth: cell.depth, tone: "hot", dashed: true, opacity: 0.14 }),
          ),
          { labels: false },
        );
      }

      if (query?.kind === "box") {
        drawQueryBox(chart, {
          minX: query.min[0] as number,
          minY: query.min[1] as number,
          maxX: query.max[0] as number,
          maxY: query.max[1] as number,
          label: `search · ${query.hits.length} hit${query.hits.length === 1 ? "" : "s"}`,
        });
      }
      if (query?.kind === "radius") {
        drawCircles(chart, [{ ...toXY(query.point), r: query.radius, label: `r=${query.radius}`, tone: "hot" }]);
      }
      if (query?.kind === "nearest" && query.hits.length > 0) {
        const radius = Math.max(...query.hits.map((hit) => hit.distance));
        drawCircles(chart, [
          { ...toXY(query.point), r: radius, label: `k=${query.k} · r=${radius.toFixed(2)}`, tone: "hot" },
        ]);
      }
      if (query !== undefined && query.kind !== "box") {
        drawScatter(chart, [{ ...toXY(query.point), label: "q", tone: "hot", radius: 5 }]);
      }

      drawScatter(chart, points);
      chart.legend([
        { label: "cell bound (depth tint)", color: depthColor(0), shape: "line" },
        { label: "leaf with one point", color: depthColor(2), shape: "line" },
        { label: "query candidate cells", color: "#ffb454", shape: "dashed" },
        { label: "returned point", color: "#5ad48a", shape: "dot" },
      ]);
    },
    dispose(host) {
      host.replaceChildren();
    },
  },

  deriveState: (tree) => {
    const stats = bucketStats(bucketRootOf(tree));
    const query = recallQuery(tree);
    const occupancy = stats.leaves === 0 ? 0 : stats.entries / stats.leaves;
    return [
      { label: "size", value: String(tree.size) },
      { label: "depth / maxDepth", value: `${stats.maxDepth} / ${tree.maxDepth}` },
      { label: "leaves", value: String(stats.leaves) },
      { label: "occupancy", value: `${stats.entries} entries / ${stats.leaves} leaves (avg ${occupancy.toFixed(2)})` },
      { label: "entries per level", value: stats.levels || "none" },
      { label: "last query", value: describeQuery(query), hint: `${query?.hits.length ?? 0} highlighted` },
    ];
  },
});
