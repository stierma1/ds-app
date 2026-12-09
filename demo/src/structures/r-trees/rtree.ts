/**
 * PHASE 6 — RTree adapter.
 *
 * Draws the REAL MBR hierarchy read from the live instance's protected `root` field.
 */
import { RTree } from "@ds/r-trees/index.ts";
import { arg, defineStructure, optArg } from "../../registry/types.ts";
import type { ParamDescriptor } from "../../registry/types.ts";
import {
  createSpatialChart,
  drawCircles,
  drawQueryBox,
  drawScatter,
  renderSpatialEmpty,
  valueLabel,
} from "../spatial/spatial-viz.ts";
import {
  formatHits,
  formatPoint,
  numberParam,
  parsePoint,
  pointParam,
  trimNumber,
} from "../spatial/shared.ts";
import {
  DIMENSIONS,
  boxParam,
  boundsKey,
  captionFor,
  describeQuery,
  domainOf,
  drawHierarchy,
  entriesParam,
  formatBox,
  geometryStatics,
  hitText,
  jsonParam,
  logicalEntries,
  makeBoxSet,
  markNewNodes,
  measuredHeight,
  parseBox,
  parseBoxEntries,
  recallQuery,
  rememberQuery,
  replayBoxQuery,
  replayNearest,
  replayRange,
  rootOf,
  siblingOverlap,
  treeStats,
} from "./shared.ts";
import type { RQuery } from "./shared.ts";

const SEED_BOXES = 12;
const MAX_ENTRIES = 3;
const INITIAL_QUERY: readonly [number, number, number, number] = [2.6, 2.6, 6.4, 6.4];

const valueParam: ParamDescriptor = {
  name: "value",
  type: "T",
  required: true,
  kind: "value",
  placeholder: 'A, 42, "site-7"',
  description: "Value stored with the rectangle. JSON is parsed; plain text stays a string.",
};

const kParam = numberParam("k", "number", "How many boxes to return.", {
  required: false,
  defaultValue: "1",
  placeholder: "1",
});

const radiusParam = numberParam("radius", "number", "Search radius in data units.", {
  integer: false,
  defaultValue: "2",
  placeholder: "2.5",
});

function hitLabelsOf(query: RQuery | undefined): Set<string> {
  if (query === undefined) return new Set();
  return new Set(
    (query.hits as unknown[]).map((hit) =>
      typeof hit === "object" && hit !== null && "value" in hit
        ? valueLabel((hit as { value: unknown }).value)
        : valueLabel(hit),
    ),
  );
}

export const rtree = defineStructure<RTree<unknown>>({
  meta: {
    id: "rtree",
    name: "RTree",
    module: "r-trees",
    phase: 6,
    family: "Bounding-box hierarchy",
    summary:
      "Guttman's height-balanced tree of minimum bounding rectangles: each node's box covers every entry below it, and queries skip whole subtrees whose box misses the query.",
    useCases:
      "Mostly a baseline: Guttman's R-tree introduced the design, but for dynamic data the R*-tree's insertion heuristics usually give noticeably better queries for a modest extra insert cost, and for static data an STR- or Hilbert-packed tree is better still. The R-tree family is the default for indexing extents rather than points — footprints, map features, CAD parts — because it groups nearby boxes under covering boxes and copes with objects of very different sizes, which point structures such as kd-trees and grids handle poorly. Its weakness is sibling overlap: a query may descend several branches, and the worst case is O(n). Spatial databases expose R-tree-style indexes (PostGIS through GiST, SQLite's R*Tree module) with better heuristics than the plain quadratic split; for real workloads use RStarTree, or at least split: 'rstar'.",
    complexity: [
      { operation: "insert", bound: "O(log n) avg, O(n) worst", note: "least-area-enlargement descent; quadratic split on overflow in this demo" },
      { operation: "delete", bound: "O(log n) avg, O(n) worst", note: "dissolve underfull nodes; reinsert leaf entries, and orphaned subtrees at their own level" },
      { operation: "search (window query)", bound: "O(log n + k) avg, O(n) worst", note: "prunes by MBR intersection; overlapping siblings force extra branches" },
      { operation: "nearest / range", bound: "O(log n) avg, O(n) worst", note: "best-first on box distance" },
      { operation: "build / bulkLoad", bound: "O(n log n)", note: "STR packing of the entries; the tree stays dynamic" },
      { operation: "clear / size / toArray", bound: "O(n) / O(1) / O(n)" },
      { operation: "serialize / validate", bound: "O(n)" },
    ],
    caveats: [
      "Sibling MBRs are allowed to overlap, so a query can visit several subtrees even when few entries match. Overlap is the dominant cost, not height.",
      "R-tree bounds are heuristic: a bad insertion order can produce thin, overlapping boxes and degrade queries toward a linear scan. There is no worst-case guarantee.",
      "The split heuristic matters: quadratic (default, used here), linear (faster to insert, looser boxes), or split: 'rstar' (the R* split without forced reinsertion; RStarTree adds reinsertion and overlap-aware descent).",
      "delete() matches the box exactly (and the value when supplied); duplicate boxes delete the oldest matching entry.",
      "This demo uses maxEntries 3 so splits are visible; the library default is 8, and disk-based indexes use pages holding dozens to hundreds of entries.",
      "Boxes are 2-D in this demo; the library is dimension-generic, but the visualization is not.",
    ],
    tags: ["spatial", "r-tree", "bounding box", "window query", "gis", "spatial database"],
  },

  factory: {
    create: (ctx) => {
      const tree = new RTree<unknown>({ dimensions: DIMENSIONS, maxEntries: MAX_ENTRIES, split: "quadratic" });
      for (const { bounds, label } of makeBoxSet(ctx.seed, SEED_BOXES, { min: 0, max: 10 })) {
        tree.insert(bounds, label);
      }
      // A wide horizontal strip forces a genuinely overlapping sibling MBR, the problem R+ avoids.
      tree.insert(parseBox([1.2, 4.7, 8.8, 5.3]), "SPINE");
      const bounds = parseBox([...INITIAL_QUERY]);
      const hits = tree.search(bounds);
      rememberQuery(tree, {
        kind: "box",
        bounds,
        hits,
        visited: replayBoxQuery(rootOf(tree), bounds),
      });
      return tree;
    },
    initialState:
      "12 seeded rectangles plus one wide horizontal strip inserted into a capacity-3 quadratic R-tree, then search([2.6, 2.6, 6.4, 6.4]) runs so the first paint shows the pruned subtrees.",
  },

  methods: [
    {
      name: "insert",
      signature: "insert(bounds: Bounds, value: T): void",
      doc: "Add a rectangle, choosing the child with the least area enlargement and splitting overfull nodes.",
      params: [boxParam("bounds", "Rectangle to insert."), valueParam],
      invoke: (tree, args) => {
        const result = tree.insert(parseBox(arg(args, 0, "bounds")), arg(args, 1, "value"));
        rememberQuery(tree, undefined);
        return result;
      },
      resultKind: "void",
      mutates: true,
    },
    {
      name: "delete",
      signature: "delete(bounds: Bounds, value?: T): boolean",
      doc: "Remove the oldest entry with exactly this rectangle (optionally only when its value matches).",
      params: [
        boxParam("bounds", "Exact rectangle of the entry to remove."),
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
        const result = tree.delete(parseBox(arg(args, 0, "bounds")), optArg(args, 1));
        rememberQuery(tree, undefined);
        return result;
      },
      resultKind: "boolean",
      mutates: true,
    },
    {
      name: "search",
      signature: "search(bounds: Bounds): T[]",
      doc: "Report every value whose rectangle intersects the query box, in insertion order.",
      params: [boxParam("bounds", "Query window (inclusive).")],
      invoke: (tree, args) => {
        const bounds = parseBox(arg(args, 0, "bounds"));
        const hits = tree.search(bounds);
        rememberQuery(tree, {
          kind: "box",
          bounds,
          hits,
          visited: replayBoxQuery(rootOf(tree), bounds),
        });
        return hits;
      },
      resultKind: "list",
      formatResult: (value) => `${(value as unknown[]).length} hit(s): ${(value as unknown[]).map(valueLabel).join(" · ") || "none"}`,
    },
    {
      name: "nearest",
      signature: "nearest(point: Point, k?: number): NearestResult<T>[]",
      doc: "Return up to k boxes closest to a point, ordered by box distance then insertion order.",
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
          visited: replayNearest(rootOf(tree), point, k),
        });
        return results;
      },
      resultKind: "list",
      formatResult: (value) => formatHits(value),
    },
    {
      name: "range",
      signature: "range(point: Point, radius: number): NearestResult<T>[]",
      doc: "Return every box within radius of a point, ordered by box distance.",
      params: [pointParam("point", "Center of the radius query."), radiusParam],
      invoke: (tree, args) => {
        const point = arg<number[]>(args, 0, "point");
        const radius = arg<number>(args, 1, "radius");
        const results = tree.range(point, radius);
        rememberQuery(tree, {
          kind: "nearest",
          point,
          k: results.length,
          hits: results.map((result) => ({ value: result.value, distance: result.distance })),
          visited: replayRange(rootOf(tree), point, radius),
        });
        return results;
      },
      resultKind: "list",
      formatResult: (value) => formatHits(value),
    },
    {
      name: "bulkLoad",
      signature: "bulkLoad(entries: Iterable<[Bounds, T]>): void",
      doc: "Replace the contents with a Sort-Tile-Recursive packing of the given boxes.",
      params: [entriesParam("entries", "Box/value pairs to pack.")],
      invoke: (tree, args) => {
        const result = tree.bulkLoad(parseBoxEntries(arg(args, 0, "entries")));
        rememberQuery(tree, undefined);
        return result;
      },
      resultKind: "void",
      mutates: true,
    },
    {
      name: "size",
      signature: "get size(): number",
      doc: "Number of live entries (each box counted once).",
      invoke: (tree) => tree.size,
      resultKind: "number",
    },
    {
      name: "height",
      signature: "get height(): number",
      doc: "Number of node levels; zero when empty and one for a root leaf.",
      invoke: (tree) => tree.height,
      resultKind: "number",
    },
    {
      name: "maxEntries",
      signature: "readonly maxEntries: number",
      doc: "Node capacity B — the entry count that triggers a split.",
      invoke: (tree) => tree.maxEntries,
      resultKind: "number",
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
      doc: "Drop every entry and reset the root.",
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
      doc: "Check insertion order, occupancy, subtree containment and equal leaf depth.",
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
      signature: "static deserialize<T>(json: unknown, options?: Partial<RTreeOptions>): RTree<T>",
      doc: "Validate a serialized R-tree record and rebuild it by insertion.",
      params: [
        jsonParam(
          "json",
          '{"type":"RTree","version":1,"dimensions":2,"maxEntries":4,"minEntries":2,"split":"quadratic","entries":[[[1,1,3,3],"A"]]}',
          "Serialized RTree record (string or already-parsed object).",
        ),
      ],
      invoke: (args) => {
        const tree = RTree.deserialize(args[0]);
        rememberQuery(tree, undefined);
        return tree;
      },
      returnsInstance: true,
    },
    ...geometryStatics,
  ],

  visualizer: {
    view: "Nested MBRs + window query",
    note: "Real tree: the rectangles are the live node bounds read from `root`, not a reconstruction. Node depth beyond 5 is capped (the caption says how many nodes are hidden). The visited set is replayed with the library's MBR-intersection prune rule, so a tie exactly on a boundary may visit one extra node.",
    render(host, tree) {
      const root = rootOf(tree);
      const entries = logicalEntries(root);
      const query = recallQuery(tree);
      if (tree.size === 0 || root === null) {
        renderSpatialEmpty(host, "empty R-tree — insert a box or run bulkLoad()");
        return;
      }
      if (entries.length === 0) {
        renderSpatialEmpty(host, "R-tree node entries are not reachable on this instance — cannot draw the real MBRs");
        return;
      }
      const stats = treeStats(root, tree.maxEntries, tree.size);
      const overlap = siblingOverlap(root);
      const hitLabels = hitLabelsOf(query);
      const visited = query === undefined ? undefined : new Set(query.visited);
      const boxes = entries.map((entry) => entry.bounds);
      if (query?.kind === "box") boxes.push(query.bounds);
      const domain = domainOf(root, boxes, query?.kind === "nearest" ? [{ x: query.point[0] as number, y: query.point[1] as number }] : []);

      const chart = createSpatialChart(host, {
        domain,
        points: boxes.flatMap((box) => [
          { x: box.min[0] as number, y: box.min[1] as number },
          { x: box.max[0] as number, y: box.max[1] as number },
        ]),
        caption: captionFor("R-tree · quadratic split", [
          `${tree.size} boxes`,
          `height ${stats.height}`,
          `B=${tree.maxEntries}`,
          `fill ${(stats.fill * 100).toFixed(0)}%`,
          `sibling overlap ${trimNumber(overlap.area)}`,
          describeQuery(query),
        ]),
        minWidth: 560,
      });

      const drawn = drawHierarchy(chart, root, { visited, hitLabels });
      if (query?.kind === "box") {
        drawQueryBox(chart, {
          minX: query.bounds.min[0] as number,
          minY: query.bounds.min[1] as number,
          maxX: query.bounds.max[0] as number,
          maxY: query.bounds.max[1] as number,
          label: `search · ${query.hits.length} hit${query.hits.length === 1 ? "" : "s"}`,
        });
      }
      if (query?.kind === "nearest") {
        const radius = query.hits.length > 0 ? Math.max(...query.hits.map((hit) => hit.distance)) : 0.5;
        drawCircles(chart, [
          { x: query.point[0] as number, y: query.point[1] as number, r: Math.max(radius, 0.3), label: `k=${query.k}`, tone: "hot" },
        ]);
        drawScatter(chart, [{ x: query.point[0] as number, y: query.point[1] as number, label: "q", tone: "hot", radius: 5 }]);
      }
      if (drawn.hiddenNodes > 0) {
        chart.legend([{ label: `${drawn.hiddenNodes} deeper node(s) hidden at depth > 5`, color: "#ffb454", shape: "line" }]);
      }
      chart.legend([
        { label: "node MBR (depth tint)", color: "#8aa0ff", shape: "line" },
        { label: "query window", color: "#ffb454", shape: "dashed" },
        { label: "returned entry", color: "#5ad48a", shape: "dot" },
      ]);
    },
    dispose(host) {
      host.replaceChildren();
    },
  },

  deriveState: (tree) => {
    const root = rootOf(tree);
    const stats = treeStats(root, tree.maxEntries, tree.size);
    const overlap = siblingOverlap(root);
    const query = recallQuery(tree);
    return [
      { label: "size", value: String(tree.size) },
      { label: "height", value: `${stats.height}`, hint: `getter reports ${measuredHeight(root)} max depth` },
      { label: "nodes", value: `${stats.nodes} (${stats.internal} internal, ${stats.leaves} leaves)` },
      { label: "capacity B", value: String(tree.maxEntries), hint: "split when a node holds B+1 items" },
      { label: "fill factor", value: `${(stats.fill * 100).toFixed(0)}%`, hint: "used slots / (nodes × B)" },
      { label: "sibling MBR overlap", value: `${trimNumber(overlap.area)} area · ${overlap.pairs} pair(s)`, hint: "measured; overlap is what hurts pruning" },
      { label: "last query", value: describeQuery(query), hint: query === undefined ? "no query yet" : `${hitText(query.hits.length, tree.size)} · ${query.visited.length} nodes visited` },
      { label: "root MBR", value: formatBox(root?.bounds ?? { min: [0, 0], max: [0, 0] }) },
    ];
  },
});
