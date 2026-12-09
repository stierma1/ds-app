/**
 * PHASE 6 — RStarTree adapter.
 *
 * R* differs from the plain R-tree in how it chooses a subtree and how it splits: overlap
 * enlargement at the leaves, forced reinsertion, then a split that minimises margin and overlap.
 * The drawing highlights nodes that appeared since the previous render (the visible split).
 */
import { RStarTree } from "@ds/r-trees/index.ts";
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
  numberParam,
  pointParam,
  trimNumber,
} from "../spatial/shared.ts";
import {
  DIMENSIONS,
  boxParam,
  captionFor,
  describeQuery,
  domainOf,
  drawHierarchy,
  entriesParam,
  geometryStatics,
  hitText,
  jsonParam,
  lastSplitCount,
  logicalEntries,
  makeBoxSet,
  markNewNodes,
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
  description: "Value stored with the rectangle.",
};

const kParam = numberParam("k", "number", "How many boxes to return.", { required: false, defaultValue: "1", placeholder: "1" });
const radiusParam = numberParam("radius", "number", "Search radius in data units.", { integer: false, defaultValue: "2", placeholder: "2.5" });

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

export const rstarTree = defineStructure<RStarTree<unknown>>({
  meta: {
    id: "rstar-tree",
    name: "RStarTree",
    module: "r-trees",
    phase: 6,
    family: "Optimised bounding-box hierarchy",
    summary:
      "The R*-tree (Beckmann et al., 1990): insertion minimizes overlap enlargement at the leaf level, the first overflow at each level reinserts the 30% of entries farthest from the node center, and splits minimize margin, then overlap, then area.",
    useCases:
      "Default choice for dynamic rectangle (or point) data that is inserted, deleted and queried in an interleaved fashion — it is the variant behind SQLite's R*Tree module and is offered by libspatialindex and Boost.Geometry. Overlap-aware descent, forced reinsertion and a margin-minimizing split give tighter, less overlapping nodes than Guttman's R-tree, which usually cuts the nodes visited per query at a modest extra insert cost. Unlike R+ it stores each entry once, so storage and deletion stay predictable. For data loaded once and queried many times an STR- or Hilbert-packed tree is cheaper to build and typically tighter; rebuild with bulkLoad when a whole batch changes.",
    complexity: [
      { operation: "insert", bound: "O(log n) avg, O(n) worst", note: "overlap-enlargement choice; at most one 30% forced reinsertion per level per insert, then splits" },
      { operation: "delete", bound: "O(log n) avg, O(n) worst", note: "dissolve underfull nodes; reinsert leaf entries, and orphaned subtrees at their own level" },
      { operation: "search (window query)", bound: "O(log n + k) avg, O(n) worst", note: "less overlap than an R-tree, still no worst-case guarantee" },
      { operation: "nearest / range", bound: "O(log n) avg, O(n) worst", note: "best-first on box distance" },
      { operation: "build / bulkLoad", bound: "O(n log n)", note: "STR packing; bypasses the incremental R* heuristics" },
      { operation: "clear / size / toArray", bound: "O(n) / O(1) / O(n)" },
    ],
    caveats: [
      "Forced reinsertion costs CPU and makes insertion harder to predict: the first overflow at each non-root level during one insert reinserts a fixed 30% of that node, and a later overflow at the same level splits.",
      "R* minimises overlap heuristically. It beats an R-tree on most skewed data but still has no worst-case query bound.",
      "bulkLoad() packs with STR and therefore does not demonstrate the R* split heuristics; use insert() to exercise them.",
      "The split history is not logged by the library; this view infers \"newly split\" by diffing the internal nodes of consecutive renders, so the first paint after selection has no highlight.",
      "delete() matches the box exactly (and the value when supplied); underfull nodes are dissolved and their entries or subtrees reinserted at their own level.",
    ],
    tags: ["spatial", "r* tree", "split quality", "reinsert", "window query", "dynamic index"],
  },

  factory: {
    create: (ctx) => {
      const tree = new RStarTree<unknown>({ dimensions: DIMENSIONS, maxEntries: MAX_ENTRIES });
      for (const { bounds, label } of makeBoxSet(ctx.seed, SEED_BOXES, { min: 0, max: 10 })) {
        tree.insert(bounds, label);
      }
      // A wide horizontal strip forces a genuinely overlapping sibling MBR, the problem R+ avoids.
      tree.insert(parseBox([1.2, 4.7, 8.8, 5.3]), "SPINE");
      const bounds = parseBox([...INITIAL_QUERY]);
      const hits = tree.search(bounds);
      rememberQuery(tree, { kind: "box", bounds, hits, visited: replayBoxQuery(rootOf(tree), bounds) });
      markNewNodes(tree, rootOf(tree));
      return tree;
    },
    initialState:
      "12 seeded rectangles plus one wide horizontal strip inserted one by one into a capacity-3 R* tree (overlap-enlargement choice, 30% reinsertion, margin-then-overlap split), then search([2.6, 2.6, 6.4, 6.4]) is run.",
  },

  methods: [
    {
      name: "insert",
      signature: "insert(bounds: Bounds, value: T): void",
      doc: "Insert a rectangle using R* subtree selection, forced reinsertion and split minimisation.",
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
      doc: "Remove the oldest matching entry and condense underfull nodes.",
      params: [
        boxParam("bounds", "Exact rectangle to remove."),
        { name: "value", type: "T", required: false, kind: "value", placeholder: "(optional)", description: "Only remove an entry with this value." },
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
      doc: "Report every value whose rectangle intersects the query box.",
      params: [boxParam("bounds", "Query window (inclusive).")],
      invoke: (tree, args) => {
        const bounds = parseBox(arg(args, 0, "bounds"));
        const hits = tree.search(bounds);
        rememberQuery(tree, { kind: "box", bounds, hits, visited: replayBoxQuery(rootOf(tree), bounds) });
        return hits;
      },
      resultKind: "list",
      formatResult: (value) => `${(value as unknown[]).length} hit(s): ${(value as unknown[]).map(valueLabel).join(" · ") || "none"}`,
    },
    {
      name: "nearest",
      signature: "nearest(point: Point, k?: number): NearestResult<T>[]",
      doc: "Return up to k boxes closest to a point.",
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
      doc: "Return every box within radius of a point.",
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
      doc: "Replace the contents with a packed STR build (bypasses the R* insertion heuristics).",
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
      doc: "Number of live entries.",
      invoke: (tree) => tree.size,
      resultKind: "number",
    },
    {
      name: "height",
      signature: "get height(): number",
      doc: "Number of node levels.",
      invoke: (tree) => tree.height,
      resultKind: "number",
    },
    {
      name: "maxEntries",
      signature: "readonly maxEntries: number",
      doc: "Node capacity B.",
      invoke: (tree) => tree.maxEntries,
      resultKind: "number",
    },
    {
      name: "clear",
      signature: "clear(): void",
      doc: "Drop every entry.",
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
      doc: "Emit the JSON record that static deserialize() reads back.",
      invoke: (tree) => tree.serialize(),
      resultKind: "string",
    },
    {
      name: "validate",
      signature: "validate(): true | string",
      doc: "Check occupancy, subtree containment and equal leaf depth.",
      invoke: (tree) => tree.validate(),
    },
    {
      name: "[Symbol.iterator]()",
      signature: "[Symbol.iterator](): IterableIterator<T>",
      doc: "Iterate a snapshot of the values.",
      invoke: (tree) => tree[Symbol.iterator](),
      resultKind: "iterator",
    },
  ],

  statics: [
    {
      name: "deserialize",
      signature: "static deserialize<T>(json: unknown, options?: Partial<RStarTreeOptions>): RStarTree<T>",
      doc: "Validate a serialized R*-tree record and rebuild it by insertion.",
      params: [jsonParam("json", '{"type":"RStarTree","version":1,"dimensions":2,"maxEntries":4,"entries":[[[1,1,3,3],"A"]]}', "Serialized RStarTree record.")],
      invoke: (args) => {
        const tree = RStarTree.deserialize(args[0]);
        rememberQuery(tree, undefined);
        return tree;
      },
      returnsInstance: true,
    },
    ...geometryStatics,
  ],

  visualizer: {
    view: "Split quality + overlap",
    note: "Real tree: node bounds come from the live `root`. The library does not log splits, so a node is highlighted as \"newly split\" only when its bounds+level appear for the first time relative to the previous render; that is a measured diff of the real nodes, not a simulation. Levels deeper than 5 are capped and counted.",
    render(host, tree) {
      const root = rootOf(tree);
      const entries = logicalEntries(root);
      const query = recallQuery(tree);
      if (tree.size === 0 || root === null) {
        renderSpatialEmpty(host, "empty R*-tree — insert a box or run bulkLoad()");
        return;
      }
      if (entries.length === 0) {
        renderSpatialEmpty(host, "R*-tree node entries are not reachable on this instance");
        return;
      }
      const stats = treeStats(root, tree.maxEntries, tree.size);
      const overlap = siblingOverlap(root);
      const splitNodes = markNewNodes(tree, root);
      const hitLabels = hitLabelsOf(query);
      const visited = query === undefined ? undefined : new Set(query.visited);
      const boxes = entries.map((entry) => entry.bounds);
      if (query?.kind === "box") boxes.push(query.bounds);
      const domain = domainOf(root, boxes);

      const chart = createSpatialChart(host, {
        domain,
        caption: captionFor("R* tree · margin-then-overlap split", [
          `${tree.size} boxes`,
          `height ${stats.height}`,
          `B=${tree.maxEntries}`,
          `fill ${(stats.fill * 100).toFixed(0)}%`,
          `overlap ${trimNumber(overlap.area)}`,
          splitNodes.size > 0 ? `${splitNodes.size} node(s) just split` : undefined,
          describeQuery(query),
        ]),
        minWidth: 560,
      });

      const drawn = drawHierarchy(chart, root, { visited, hitLabels, splitNodes });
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
        drawCircles(chart, [{ x: query.point[0] as number, y: query.point[1] as number, r: Math.max(radius, 0.3), label: `k=${query.k}` }]);
        drawScatter(chart, [{ x: query.point[0] as number, y: query.point[1] as number, label: "q", tone: "hot", radius: 5 }]);
      }
      chart.legend([
        { label: "node MBR (depth tint)", color: "#8aa0ff", shape: "line" },
        { label: "just split (dashed)", color: "#ff6b6b", shape: "line" },
        { label: "query window", color: "#ffb454", shape: "dashed" },
        ...(drawn.hiddenNodes > 0 ? [{ label: `${drawn.hiddenNodes} nodes hidden`, color: "#ffb454", shape: "line" as const }] : []),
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
    const split = lastSplitCount(tree);
    return [
      { label: "size", value: String(tree.size) },
      { label: "height", value: String(stats.height), hint: `getter ${tree.height}` },
      { label: "nodes", value: `${stats.nodes} (${stats.internal} internal, ${stats.leaves} leaves)` },
      { label: "capacity B", value: String(tree.maxEntries), hint: "30% forced reinsertion before a split" },
      { label: "fill factor", value: `${(stats.fill * 100).toFixed(0)}%` },
      { label: "sibling MBR overlap", value: `${trimNumber(overlap.area)} area · ${overlap.pairs} pair(s)`, hint: "R* minimises margin then overlap; measured on live bounds" },
      { label: "last split", value: split > 0 ? `${split} new node(s)` : "none since previous render", hint: "inferred by diffing real internal nodes" },
      { label: "last query", value: describeQuery(query), hint: query === undefined ? "no query yet" : `${hitText(query.hits.length, tree.size)} · ${query.visited.length} nodes visited` },
    ];
  },
});
