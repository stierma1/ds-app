/**
 * PHASE 6 — HilbertRTree adapter.
 *
 * The library stores a Hilbert key (derived from the box center) on every entry and orders
 * subtree selection/splits by that key. The view draws the real MBRs plus the entry centers
 * joined in stored Hilbert-key order — the space-filling-curve ordering that drives the tree.
 */
import { HilbertRTree } from "@ds/r-trees/index.ts";
import { arg, defineStructure, optArg } from "../../registry/types.ts";
import type { ParamDescriptor } from "../../registry/types.ts";
import {
  createSpatialChart,
  drawCircles,
  drawPolyline,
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
  logicalEntries,
  makeBoxSet,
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

export const hilbertRTree = defineStructure<HilbertRTree<unknown>>({
  meta: {
    id: "hilbert-rtree",
    name: "HilbertRTree",
    module: "r-trees",
    phase: 6,
    family: "Space-filling-curve R-tree",
    summary:
      "An R-tree ordered by the Hilbert-curve key of each box's center: every node stores the largest key below it (LHV), insertion follows the keys, and splits cut the Hilbert order. Best as a simple, fast bulk-load order for static data.",
    useCases:
      "Mainly useful as a packing order for static data: sorting by Hilbert key and filling leaves in that order is a simple, fast bulk load with good locality, and the flatbush library and the FlatGeobuf format use exactly such a packed Hilbert R-tree. Dynamic Hilbert R-trees exist (Kamel and Faloutsos), but for frequently updated data the R*-tree is the more common choice. Compared with STR packing, both sort by box centers and build in O(n log n); STR often yields slightly less leaf overlap, while a Hilbert key is a single sortable number that is easy to store, merge and stream. This implementation stays fully dynamic after bulkLoad, but it splits one node into two (no deferred 2-to-3 splitting as in the paper), so heavy incremental insertion behaves much like an ordinary R-tree.",
    complexity: [
      { operation: "insert", bound: "O(log n) amortized avg", note: "descends to the child with the smallest LHV ≥ the new key; a split cuts the Hilbert order, one node into two. Inserts outside the key frame get clamped keys until they reach size/8, then the frame is widened and every key recomputed (O(n log n), amortized)" },
      { operation: "delete", bound: "O(log n) avg", note: "dissolve underfull nodes; reinsert leaf entries, and orphaned subtrees at their own level" },
      { operation: "search (window query)", bound: "O(log n + k) avg, O(n) worst", note: "MBR pruning; Hilbert order keeps child boxes compact" },
      { operation: "nearest / range", bound: "O(log n) avg", note: "best-first on box distance" },
      { operation: "build / bulkLoad", bound: "O(n log n)", note: "frame the box centers, sort by Hilbert key, pack consecutive runs into leaves, then parent levels" },
      { operation: "clear / size / toArray", bound: "O(n) / O(1) / O(n)" },
    ],
    caveats: [
      "The key comes from the box center only, so a huge box is grouped by its center and can end up beside small boxes far from most of its extent.",
      "Incremental insertion after a bulk load is supported but erodes the packing; re-running bulkLoad() is the usual remedy.",
      "Keys come from a 2^32-per-axis grid laid over a key frame — the extent of the box centers after bulkLoad/build/deserialize — so packing quality is the same at any scale or offset (1e9 + x packs like x). Each axis is normalized separately, so axes with very different ranges get equally many cells. Dynamic inserts outside the frame get boundary (clamped) keys until enough accumulate, then the whole tree is rekeyed and repacked; that one insert costs O(n log n).",
      "This demo draws the entry centers in stored Hilbert-key order as a polyline — it is an ordering, not the recursive fractal curve drawn pixel by pixel.",
      "Capacity tuning matters: with B=3 the tree is tall and the curve order is easy to see; the library default is 8 and production indexes use much larger nodes.",
    ],
    tags: ["spatial", "hilbert curve", "space filling curve", "bulk load", "packed r-tree", "static index"],
  },

  factory: {
    create: (ctx) => {
      const tree = new HilbertRTree<unknown>({ dimensions: DIMENSIONS, maxEntries: MAX_ENTRIES });
      for (const { bounds, label } of makeBoxSet(ctx.seed, SEED_BOXES, { min: 0, max: 10 })) {
        tree.insert(bounds, label);
      }
      const bounds = parseBox([...INITIAL_QUERY]);
      const hits = tree.search(bounds);
      rememberQuery(tree, { kind: "box", bounds, hits, visited: replayBoxQuery(rootOf(tree), bounds) });
      return tree;
    },
    initialState:
      "12 seeded rectangles inserted in grid order (not Hilbert order) into a capacity-3 Hilbert R-tree, then search([2.6, 2.6, 6.4, 6.4]); the hot polyline is the stored Hilbert-key order of the entry centers.",
  },

  methods: [
    {
      name: "insert",
      signature: "insert(bounds: Bounds, value: T): void",
      doc: "Insert a rectangle, routing by Hilbert key and splitting along Hilbert order on overflow.",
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
      doc: "Replace the contents by packing entries in Hilbert-key order.",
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
      doc: "Copy the live values in insertion order (not Hilbert order).",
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
      doc: "Check the key frame and every key, LHV monotonicity, occupancy, containment and equal leaf depth.",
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
      signature: "static deserialize<T>(json: unknown, options?: Partial<HilbertRTreeOptions>): HilbertRTree<T>",
      doc: "Validate a serialized Hilbert R-tree record and rebuild it by insertion.",
      params: [jsonParam("json", '{"type":"HilbertRTree","version":1,"dimensions":2,"maxEntries":4,"entries":[[[1,1,3,3],"A"]]}', "Serialized HilbertRTree record.")],
      invoke: (args) => {
        const tree = HilbertRTree.deserialize(args[0]);
        rememberQuery(tree, undefined);
        return tree;
      },
      returnsInstance: true,
    },
    ...geometryStatics,
  ],

  visualizer: {
    view: "Hilbert order + MBRs",
    note: "Real tree: bounds come from the live `root`, and the curve order is the `hilbert` key the library stores on each entry (not recomputed). The polyline joins entry centers in key order — the ordering is real, the curve is drawn as straight chords rather than the fractal itself. Levels deeper than 5 are capped.",
    render(host, tree) {
      const root = rootOf(tree);
      const entries = logicalEntries(root);
      const query = recallQuery(tree);
      if (tree.size === 0 || root === null) {
        renderSpatialEmpty(host, "empty Hilbert R-tree — insert a box or run bulkLoad()");
        return;
      }
      if (entries.length === 0) {
        renderSpatialEmpty(host, "Hilbert R-tree node entries are not reachable on this instance");
        return;
      }
      const stats = treeStats(root, tree.maxEntries, tree.size);
      const ordered = [...entries].sort((a, b) => {
        const ka = a.hilbert ?? 0n;
        const kb = b.hilbert ?? 0n;
        return ka < kb ? -1 : ka > kb ? 1 : 0;
      });
      const path = ordered.map((entry) => ({
        x: ((entry.bounds.min[0] as number) + (entry.bounds.max[0] as number)) / 2,
        y: ((entry.bounds.min[1] as number) + (entry.bounds.max[1] as number)) / 2,
      }));
      const hitLabels = hitLabelsOf(query);
      const visited = query === undefined ? undefined : new Set(query.visited);
      const boxes = entries.map((entry) => entry.bounds);
      if (query?.kind === "box") boxes.push(query.bounds);
      const domain = domainOf(root, boxes);

      const chart = createSpatialChart(host, {
        domain,
        caption: captionFor("Hilbert R-tree · curve order", [
          `${tree.size} boxes`,
          `height ${stats.height}`,
          `B=${tree.maxEntries}`,
          `fill ${(stats.fill * 100).toFixed(0)}%`,
          describeQuery(query),
        ]),
        minWidth: 560,
      });

      const drawn = drawHierarchy(chart, root, { visited, hitLabels, entryLabels: false });
      drawPolyline(chart, { points: path, tone: "hot", opacity: 0.55, dashed: false, label: "Hilbert key order" });
      ordered.forEach((entry, index) => {
        const x = ((entry.bounds.min[0] as number) + (entry.bounds.max[0] as number)) / 2;
        const y = ((entry.bounds.min[1] as number) + (entry.bounds.max[1] as number)) / 2;
        drawScatter(chart, [{ x, y, label: `${index + 1}`, title: `${valueLabel(entry.value)} · Hilbert #${index + 1}`, tone: "hot", radius: 4 }]);
      });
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
        { label: "Hilbert-key order", color: "#ffb454", shape: "line" },
        { label: "node MBR", color: "#8aa0ff", shape: "line" },
        ...(drawn.hiddenNodes > 0 ? [{ label: `${drawn.hiddenNodes} nodes hidden`, color: "#ff6b6b", shape: "line" as const }] : []),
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
    const entries = logicalEntries(root);
    const first = entries.reduce<bigint | null>((min, entry) => {
      const key = entry.hilbert;
      if (key === undefined) return min;
      return min === null || key < min ? key : min;
    }, null);
    return [
      { label: "size", value: String(tree.size) },
      { label: "height", value: String(stats.height), hint: `getter ${tree.height}` },
      { label: "nodes", value: `${stats.nodes} (${stats.internal} internal, ${stats.leaves} leaves)` },
      { label: "capacity B", value: String(tree.maxEntries) },
      { label: "fill factor", value: `${(stats.fill * 100).toFixed(0)}%` },
      { label: "sibling MBR overlap", value: `${trimNumber(overlap.area)} area · ${overlap.pairs} pair(s)` },
      { label: "curve keys", value: first === null ? "unavailable" : `${entries.length} entries keyed`, hint: "64-bit Hilbert key stored on every entry" },
      { label: "last query", value: describeQuery(query), hint: query === undefined ? "no query yet" : `${hitText(query.hits.length, tree.size)} · ${query.visited.length} nodes visited` },
    ];
  },
});
