/**
 * PHASE 6 — Octree adapter.
 *
 * Octree: the 3-D analogue of the PR quadtree, with eight octant children per cell and points in
 * leaves. The page draws an honest 2-D x/y PROJECTION of the leaf boxes plus a z-slice selector:
 * a 3-D structure cannot be shown faithfully on a flat canvas, so the note and the caption say
 * "projection" and the z extent is chosen by the slice control, not implied by the picture.
 */
import { Octree, boxDistanceSquared, childCount, childIndex } from "@ds/quadtrees/index.ts";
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
  mulberry32,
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
  recallQuery,
  rememberQuery,
  spatialEntries,
  toXY,
} from "../spatial/shared.ts";
import type { LabeledPoint, QueryHit } from "../spatial/shared.ts";
import {
  allLeafCells,
  bucketRootOf,
  bucketStats,
  domainOf,
  leafCells,
  point3Param,
  rectOf,
  visibleBucketCells,
} from "./quad-viz.ts";

const DIMENSIONS = 3 as const;
const SEED_COUNT = 16;
const BOUNDS: Bounds = { min: [0, 0, 0], max: [10, 10, 10] };
const MAX_DEPTH = 6;
const LEAF_CAPACITY = 2;
const SLICES = 4;
const BAND = 10 / SLICES;
const INITIAL_QUERY: readonly [number, number, number] = [6.5, 6.5, 5];
const INITIAL_K = 3;

/** Selected z slice per live octree: -1 means "all", 0..SLICES-1 is a slab. */
const sliceState = new WeakMap<object, number>();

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

const radiusParam = numberParam("radius", "number", "Search radius in 3-D.", {
  integer: false,
  defaultValue: "2",
  placeholder: "2.5",
});

function sliceLabel(slice: number): string {
  return slice < 0 ? "all z" : `z ${slice * BAND}–${(slice + 1) * BAND}`;
}

function addSliceControl(host: HTMLElement, tree: Octree<unknown>, selected: number, redraw: () => void): void {
  const doc = host.ownerDocument;
  if (doc === undefined) return;
  const row = doc.createElement("div");
  row.style.display = "flex";
  row.style.flexWrap = "wrap";
  row.style.gap = "6px";
  row.style.alignItems = "center";
  row.style.margin = "8px 0 0";
  row.style.fontFamily = "ui-monospace, SFMono-Regular, Menlo, monospace";
  row.style.fontSize = "11px";

  const label = doc.createElement("span");
  label.textContent = "z slice (layer):";
  label.style.opacity = "0.7";
  row.append(label);

  const values = [-1, ...Array.from({ length: SLICES }, (_unused, index) => index)];
  for (const value of values) {
    const button = doc.createElement("button");
    button.type = "button";
    button.textContent = sliceLabel(value);
    const active = value === selected;
    button.style.font = "inherit";
    button.style.padding = "2px 8px";
    button.style.borderRadius = "4px";
    button.style.cursor = "pointer";
    button.style.background = active ? "rgba(255,180,84,0.22)" : "transparent";
    button.style.border = `1px solid ${active ? "rgba(255,180,84,0.8)" : "rgba(255,255,255,0.2)"}`;
    button.style.color = "inherit";
    button.addEventListener("click", () => {
      sliceState.set(tree, value);
      redraw();
    });
    row.append(button);
  }
  host.insertBefore(row, host.firstChild);
}

export const octree = defineStructure<Octree<unknown>>({
  meta: {
    id: "octree",
    name: "Octree",
    module: "quadtrees",
    phase: 6,
    family: "3-D region octree",
    summary:
      "The 3-D analogue of the PR/bucket quadtree: a fixed cube splits into eight equal octants whenever a leaf holds more than leafCapacity points (2 on this page), so points live only in leaves.",
    useCases:
      "Default choice for dynamic 3-D points in a fixed, known volume with uneven density: point clouds, particle neighbourhoods, occupancy and level-of-detail selection. Like the PR quadtree, midpoint splits make the shape independent of insertion order and let deletes merge octants back. For static 3-D point sets a kd-tree usually answers k-NN with fewer node visits because it places its cuts at the data, and for meshes and ray tracing a BVH, which fits tight boxes to the geometry, is the standard choice. This class is a point index with leaf buckets and stores no voxel values, so volume rendering or isosurface extraction needs a separate sparse-voxel structure.",
    complexity: [
      { operation: "insert", bound: "O(depth) avg, O(n) worst", note: "three comparisons per level, then a leaf bucket" },
      { operation: "split", bound: "O(8 · b · depth)", note: "redistributes the leaf into eight octants" },
      { operation: "delete", bound: "O(depth + b) avg, O(n) worst", note: "octants that fit one bucket merge back after removal" },
      { operation: "nearest (3-D)", bound: "O(log n) typical, O(n) worst", note: "O(n) for clustered data or at maxDepth" },
      { operation: "range / search (3-D)", bound: "O(depth + n^(2/3) + k) avg, O(n) worst", note: "uniform data: the n^(2/3) term is the cells a thin slab crosses without reporting points; cube-shaped boxes cost O(depth + k)" },
      { operation: "build", bound: "O(n · depth)" },
      { operation: "depth", bound: "O(nodes)", note: "walks every node" },
      { operation: "size / isEmpty", bound: "O(1)" },
      { operation: "toArray / serialize", bound: "O(n)" },
      { operation: "validate", bound: "O(n)" },
    ],
    caveats: [
      "Every split allocates all eight children even if most stay empty, so a thin sheet or line of points produces many empty nodes.",
      "Points that stay within one cell (coincident or sub-resolution) subdivide to maxDepth and then share a bucket; this demo caps depth at 6 (library default 16, max 30).",
      "The universe is fixed at construction; points outside the [0,0,0]–[10,10,10] cube throw RangeError.",
      "The page draws an x/y projection, not the 3-D shape: boxes at different z overlap in the drawing, and the z-slice control is the only depth cue.",
      "Nearest and range bounds assume roughly uniform occupancy; clustered point clouds degrade toward a linear scan.",
    ],
    tags: ["octree", "3-D", "spatial", "point cloud", "collision", "level of detail"],
  },

  factory: {
    create: (ctx) => {
      const tree = new Octree<unknown>({
        dimensions: DIMENSIONS,
        bounds: BOUNDS,
        maxDepth: MAX_DEPTH,
        leafCapacity: LEAF_CAPACITY,
      });
      const random = mulberry32(ctx.seed ^ 0x9e3779b9);
      for (const { point, label } of makePointSet(ctx.seed, SEED_COUNT, {
        min: 0,
        max: 10,
        separation: 1.25,
        decimals: 1,
      })) {
        const z = Math.round(random() * 100) / 10;
        tree.insert([point[0] as number, point[1] as number, z], label);
      }
      const start = [INITIAL_QUERY[0], INITIAL_QUERY[1], INITIAL_QUERY[2]];
      const results = tree.nearest(start, INITIAL_K);
      const radius = Math.max(0, ...results.map((result) => result.distance));
      rememberQuery(tree, {
        kind: "nearest",
        point: start,
        k: INITIAL_K,
        hits: results.map((result) => ({ value: result.value, distance: result.distance })),
        visited: allLeafCells(bucketRootOf(tree))
          .filter((cell) => boxDistanceSquared(start, cell.bounds) <= radius * radius)
          .map((cell) => ({
            x: ((cell.bounds.min[0] as number) + (cell.bounds.max[0] as number)) / 2,
            y: ((cell.bounds.min[1] as number) + (cell.bounds.max[1] as number)) / 2,
          })),
      });
      sliceState.set(tree, -1);
      return tree;
    },
    initialState:
      "16 labelled 3-D points: seeded x/y in [0,10]² plus a deterministic z in [0,10], inserted into the [0,0,0]–[10,10,10] cube with leafCapacity 2. The initial query is nearest([6.5, 6.5, 5], 3). The canvas shows an x/y projection; use the z-slice buttons to pick a 2.5-deep slab.",
  },

  methods: [
    {
      name: "insert",
      signature: "insert(point: Point3, value: T): void",
      doc: "Insert a 3-D point into its octant leaf, splitting the leaf when it exceeds leafCapacity.",
      params: [point3Param("point", "3-D coordinates to insert; must lie inside the fixed cube."), valueParam],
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
      signature: "delete(point: Point3, value?: T): boolean",
      doc: "Remove the oldest entry at a point and collapse octants that become uniform.",
      params: [
        point3Param("point", "Exact 3-D coordinates of the entry to remove."),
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
      signature: "nearest(point: Point3, k?: number): NearestResult<T>[]",
      doc: "Return up to k nearest 3-D values using box-distance pruning over the octants.",
      params: [point3Param("point", "Query point in 3-D."), kParam],
      invoke: (tree, args) => {
        const point = arg<number[]>(args, 0, "point");
        const k = optArg<number>(args, 1) ?? 1;
        const results = tree.nearest(point, k);
        const radius = Math.max(0, ...results.map((result) => result.distance));
        rememberQuery(tree, {
          kind: "nearest",
          point,
          k,
          hits: results.map((result) => ({ value: result.value, distance: result.distance })),
          visited: allLeafCells(bucketRootOf(tree))
            .filter((cell) => boxDistanceSquared(point, cell.bounds) <= radius * radius)
            .map((cell) => ({
              x: ((cell.bounds.min[0] as number) + (cell.bounds.max[0] as number)) / 2,
              y: ((cell.bounds.min[1] as number) + (cell.bounds.max[1] as number)) / 2,
            })),
        });
        return results;
      },
      resultKind: "list",
      formatResult: (value) => formatHits(value),
    },
    {
      name: "range",
      signature: "range(point: Point3, radius: number): NearestResult<T>[]",
      doc: "Return every 3-D value within radius of a point.",
      params: [point3Param("point", "Centre of the radius query."), radiusParam],
      invoke: (tree, args) => {
        const point = arg<number[]>(args, 0, "point");
        const radius = arg<number>(args, 1, "radius");
        const results = tree.range(point, radius);
        rememberQuery(tree, {
          kind: "radius",
          point,
          radius,
          hits: results.map((result) => ({ value: result.value, distance: result.distance })),
          visited: allLeafCells(bucketRootOf(tree))
            .filter((cell) => boxDistanceSquared(point, cell.bounds) <= radius * radius)
            .map((cell) => ({
              x: ((cell.bounds.min[0] as number) + (cell.bounds.max[0] as number)) / 2,
              y: ((cell.bounds.min[1] as number) + (cell.bounds.max[1] as number)) / 2,
            })),
        });
        return results;
      },
      resultKind: "list",
      formatResult: (value) => formatHits(value),
    },
    {
      name: "search",
      signature: "search(bounds: { min: Point3; max: Point3 }): T[]",
      doc: "Report every value inside a closed 3-D box by descending into intersecting octants.",
      params: [
        point3Param("min", "Lower corner of the box (inclusive)."),
        point3Param("max", "Upper corner of the box (inclusive)."),
      ],
      invoke: (tree, args) => {
        const min = arg<number[]>(args, 0, "min");
        const max = arg<number[]>(args, 1, "max");
        const results = tree.search({ min, max });
        const center = min.map((value, axis) => (value + (max[axis] as number)) / 2);
        const hits: QueryHit[] = results.map((value) => ({ value, distance: distanceToBox(center, min, max) }));
        rememberQuery(tree, { kind: "box", min, max, hits, visited: [] });
        return results;
      },
      resultKind: "list",
    },
    {
      name: "build",
      signature: "build(points: Iterable<[Point3, T]>): void",
      doc: "Replace the contents by inserting the given 3-D point/value pairs in order.",
      params: [
        {
          name: "points",
          type: "Iterable<[Point3, T]>",
          required: true,
          kind: "json",
          placeholder: '[[[1, 2, 3], "A"], [[4, 5, 6], "B"]]',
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
      doc: "Maximum occupied octant depth; zero when the tree is empty.",
      invoke: (tree) => tree.depth,
      resultKind: "number",
    },
    {
      name: "leafCapacity",
      signature: "readonly leafCapacity: number",
      doc: "Entries a leaf holds before it splits into eight octants.",
      invoke: (tree) => tree.leafCapacity,
      resultKind: "number",
    },
    {
      name: "bounds",
      signature: "readonly bounds: Bounds",
      doc: "The fixed closed cube the octree subdivides.",
      invoke: (tree) => ({ min: [...tree.bounds.min], max: [...tree.bounds.max] }),
      resultKind: "json",
    },
    {
      name: "isEmpty",
      signature: "isEmpty(): boolean",
      doc: "True when the octree holds no entries.",
      invoke: (tree) => tree.isEmpty(),
      resultKind: "boolean",
    },
    {
      name: "clear",
      signature: "clear(): void",
      doc: "Drop every entry and reset the tree to a single empty root cube.",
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
      doc: "Emit the versioned JSON record, including the cube and subdivision limits.",
      invoke: (tree) => tree.serialize(),
      resultKind: "string",
    },
    {
      name: "validate",
      signature: "validate(): true | string",
      doc: "Check the size counter, stored 3-D points, bounds and bucket invariants.",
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
      signature: "static deserialize<T>(json: unknown, options?: Partial<QuadtreeOptions>): Octree<T>",
      doc: "Rebuild an octree from the JSON record produced by serialize().",
      params: [
        {
          name: "json",
          type: "string | object",
          required: true,
          kind: "json",
          placeholder: '{"type":"Octree","version":1,...}',
          description: "Serialized Octree record (string or already-parsed object).",
        },
      ],
      invoke: (args) => {
        const tree = Octree.deserialize(args[0]);
        rememberQuery(tree, undefined);
        sliceState.set(tree, -1);
        return tree;
      },
      returnsInstance: true,
    },
    {
      name: "childIndex",
      signature: "childIndex(point: Point3, pivot: Point3): 0–7",
      doc: "Octant index: bit 0 = x, bit 1 = y, bit 2 = z; a coordinate equal to the pivot goes high.",
      params: [point3Param("point", "Point to route."), point3Param("pivot", "Centre of the cell.")],
      invoke: (args) => childIndex(args[0] as number[], args[1] as number[], 3),
      resultKind: "number",
    },
    {
      name: "childCount",
      signature: "childCount(dimensions: number): number",
      doc: "Children per split: 2^dimensions — eight for an octree.",
      params: [numberParam("dimensions", "number", "2 for a quadtree, 3 for an octree.", { defaultValue: "3" })],
      invoke: (args) => childCount(args[0] as number),
      resultKind: "number",
    },
  ],

  visualizer: {
    view: "x/y projection + z slice",
    note: "This is a 2-D x/y PROJECTION of a 3-D octree, not the full 3-D shape: octant boxes at different z overlap on the canvas. The z-slice buttons filter the boxes (and the points) to a 2.5-deep slab; 'all z' draws every leaf projected. Boxes deeper than depth 5 are counted in the caption but not drawn. Leaf boxes and counts come from the live protected `root`.",
    render(host, tree, ctx) {
      const entries = spatialEntries(tree);
      const root = bucketRootOf(tree);
      const query = recallQuery(tree);
      const slice = sliceState.get(tree) ?? -1;
      if (entries.length === 0) {
        renderSpatialEmpty(host, "empty octree — insert a 3-D point or run build()");
        return;
      }
      if (root === null) {
        renderSpatialEmpty(host, "octree internals are not reachable on this instance — cannot draw the real octants");
        return;
      }

      const stats = bucketStats(root);
      const { cells, hidden } = visibleBucketCells(root);
      const allLeaves = leafCells(root);
      const overlaps = (bounds: Bounds): boolean =>
        slice < 0 ||
        ((bounds.max[2] as number) >= slice * BAND && (bounds.min[2] as number) <= (slice + 1) * BAND);

      const points: ScatterPoint[] = entries
        .filter((entry) => slice < 0 || ((entry.point[2] as number) >= slice * BAND && (entry.point[2] as number) <= (slice + 1) * BAND))
        .map((entry) => ({
          ...toXY(entry.point),
          label: valueLabel(entry.value),
          title: `${valueLabel(entry.value)} · ${formatPoint(entry.point)}`,
        }));
      const hitLabels = new Set((query?.hits ?? []).map((hit) => valueLabel(hit.value)));
      for (const point of points) {
        if (point.label !== undefined && hitLabels.has(point.label)) point.tone = "good";
      }

      const shownLeaves = cells.filter(
        (cell) => (cell.children?.length ?? 0) === 0 && overlaps(cell.bounds),
      );
      const shownPoints = allLeaves
        .filter((cell) => overlaps(cell.bounds))
        .reduce((total, cell) => total + cell.count, 0);
      const hiddenText = hidden > 0 ? ` · ${hidden} cell${hidden === 1 ? "" : "s"} deeper than 5 hidden` : "";
      const chart = createSpatialChart(host, {
        points,
        domain: domainOf(tree.bounds),
        caption: `octree · 3-D x/y projection · ${sliceLabel(slice)} · ${tree.size} points · depth ${stats.maxDepth}/${tree.maxDepth} · ${stats.leaves} leaves · ${stats.occupiedLeaves} occupied · ${shownLeaves.length} boxes, ${shownPoints} pts in slice · ${describeQuery(query)}${hiddenText}`,
        minWidth: 560,
      });

      drawPartition(
        chart,
        cells.map((cell) => rectOf(cell.bounds, { depth: cell.depth, opacity: 0.02 })),
        { labels: false },
      );
      drawPartition(
        chart,
        shownLeaves.map((cell) =>
          rectOf(cell.bounds, {
            depth: cell.depth,
            opacity: 0.08,
            label: cell.entries.length > 0 ? `${cell.entries.length}p` : undefined,
          }),
        ),
        { labels: true },
      );

      if (query !== undefined) {
        const reach =
          query.kind === "radius"
            ? query.radius
            : query.kind === "nearest" && query.hits.length > 0
              ? Math.max(...query.hits.map((hit) => hit.distance))
              : 0;
        if (query.kind !== "box" && reach > 0) {
          drawCircles(chart, [
            {
              ...toXY(query.point),
              r: reach,
              label: query.kind === "nearest" ? `k=${query.k} · r=${reach.toFixed(2)} (x/y)` : `r=${reach} (x/y)`,
              tone: "hot",
            },
          ]);
        }
        if (query.kind === "box") {
          drawQueryBox(chart, {
            minX: query.min[0] as number,
            minY: query.min[1] as number,
            maxX: query.max[0] as number,
            maxY: query.max[1] as number,
            label: `search · ${query.hits.length} hit${query.hits.length === 1 ? "" : "s"} (x/y projection)`,
          });
        }
        if (query.kind !== "box") {
          drawScatter(chart, [{ ...toXY(query.point), label: "q", tone: "hot", radius: 5 }]);
        }
      }

      drawScatter(chart, points);
      chart.legend([
        { label: "octant box (depth tint, x/y)", color: depthColor(0), shape: "line" },
        { label: "leaf occupancy", color: depthColor(2), shape: "line" },
        { label: "query projection", color: "#ffb454", shape: "dashed" },
        { label: "returned point", color: "#5ad48a", shape: "dot" },
      ]);

      addSliceControl(host, tree, slice, () => this.render(host, tree, ctx));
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
      { label: "depth / maxDepth", value: `${stats.maxDepth} / ${tree.maxDepth}`, hint: "8-way branching" },
      { label: "leaves", value: String(stats.leaves) },
      { label: "occupancy", value: `${stats.entries} entries / ${stats.leaves} leaves (avg ${occupancy.toFixed(2)})` },
      { label: "entries per level", value: stats.levels || "none" },
      { label: "projection", value: `x/y; z slice ${sliceLabel(sliceState.get(tree) ?? -1)}` },
      { label: "last query", value: describeQuery(query), hint: `${query?.hits.length ?? 0} highlighted` },
    ];
  },
});
