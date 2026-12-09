/**
 * PHASE 6 — STRTree adapter.
 *
 * A packed, static R-tree: build() sorts entries by x then y, tiles them into full leaves, and
 * packs each level bottom-up. There is no insertion path — insert/delete throw UnsupportedError.
 */
import { STRTree } from "@ds/r-trees/index.ts";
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
  leafNodes,
  leafEntries,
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
const MAX_ENTRIES = 4;
const INITIAL_QUERY: readonly [number, number, number, number] = [2.6, 2.6, 6.4, 6.4];

const valueParam: ParamDescriptor = {
  name: "value",
  type: "T",
  required: true,
  kind: "value",
  placeholder: 'A, 42, "site-7"',
  description: "Value stored with the rectangle. Ignored by insert(), which always throws.",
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

export const strTree = defineStructure<STRTree<unknown>>({
  meta: {
    id: "str-tree",
    name: "STRTree",
    module: "r-trees",
    phase: 6,
    family: "Packed static R-tree",
    summary:
      "A packed, static R-tree built by Sort-Tile-Recursive: sort box centers by x, cut them into vertical slabs of whole leaves, sort each slab by y, then pack leaves and every parent level the same way. Best for data loaded once and queried many times.",
    useCases:
      "Default choice for static rectangle data: built from the full set in O(n log n), it gives near-full nodes and compact, low-overlap leaves, and usually queries better than an R-tree built by repeated insertion (JTS and GEOS, and therefore Shapely, ship an STRtree for this reason). The catch is immutability — insert() and delete() throw UnsupportedError — so any change means a rebuild, which is fine for batch updates and wrong for per-row updates. Compared with Hilbert packing, both sort by box centers and build in O(n log n); STR tiles one axis at a time and often gives slightly less overlap, while a Hilbert key is a single sortable number. For data that changes between queries use an R*-tree.",
    complexity: [
      { operation: "build / bulkLoad", bound: "O(n log n)", note: "sort centers by x, tile into slabs, sort each slab by y, pack each level bottom-up" },
      { operation: "insert", bound: "O(1) throw", note: "UnsupportedError — packed trees are immutable" },
      { operation: "delete", bound: "O(1) throw", note: "UnsupportedError — rebuild with build()" },
      { operation: "search (window query)", bound: "O(log n + k) avg, O(n) worst", note: "near-full packed nodes give tight MBRs" },
      { operation: "nearest / range", bound: "O(log n) avg", note: "best-first on box distance" },
      { operation: "clear / size / toArray", bound: "O(n) / O(1) / O(n)" },
    ],
    caveats: [
      "The tree is read-only: insert() and delete() always throw UnsupportedError, and streaming appends are not supported. Change the data with build()/bulkLoad().",
      "A rebuild invalidates live iterators (they throw ConcurrentModificationError on the next step).",
      "The slab count is fixed at ceil(P^(1/d)) for P leaves regardless of the data's aspect ratio, so very elongated data sets produce elongated leaves.",
      "There is no minEntries option: every non-root node holds between ceil(B/2) and B items (B=4 here; library default 8).",
    ],
    tags: ["spatial", "str", "bulk load", "packed r-tree", "static index"],
  },

  factory: {
    create: (ctx) => {
      const tree = new STRTree<unknown>({ dimensions: DIMENSIONS, maxEntries: MAX_ENTRIES });
      const boxes = makeBoxSet(ctx.seed, SEED_BOXES, { min: 0, max: 10 });
      tree.build(boxes.map(({ bounds, label }) => [bounds, label] as [typeof bounds, string]));
      const bounds = parseBox([...INITIAL_QUERY]);
      const hits = tree.search(bounds);
      rememberQuery(tree, { kind: "box", bounds, hits, visited: replayBoxQuery(rootOf(tree), bounds) });
      return tree;
    },
    initialState:
      "12 seeded rectangles packed bottom-up by Sort-Tile-Recursive into a capacity-4 STR tree (insert/delete are unsupported), then search([2.6, 2.6, 6.4, 6.4]) runs.",
  },

  methods: [
    {
      name: "build",
      signature: "build(entries: Iterable<[Bounds, T]>): void",
      doc: "Replace the contents with a packed STR tree built bottom-up from the given boxes.",
      params: [entriesParam("entries", "Box/value pairs to pack.")],
      invoke: (tree, args) => {
        const result = tree.build(parseBoxEntries(arg(args, 0, "entries")));
        rememberQuery(tree, undefined);
        return result;
      },
      resultKind: "void",
      mutates: true,
    },
    {
      name: "bulkLoad",
      signature: "bulkLoad(entries: Iterable<[Bounds, T]>): void",
      doc: "Alias for build(); packs the entries and replaces the current contents.",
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
      name: "insert",
      signature: "insert(bounds: Bounds, value: T): void",
      doc: "Always throws UnsupportedError: a packed STR tree is static.",
      params: [boxParam("bounds", "Ignored."), valueParam],
      invoke: (tree, args) => tree.insert(parseBox(arg(args, 0, "bounds")), arg(args, 1, "value")),
      resultKind: "void",
      note: "Throws UnsupportedError by design — call build() instead.",
      mutates: true,
    },
    {
      name: "delete",
      signature: "delete(bounds: Bounds, value?: T): boolean",
      doc: "Always throws UnsupportedError: a packed STR tree is static.",
      params: [boxParam("bounds", "Ignored.")],
      invoke: (tree, args) => tree.delete(parseBox(arg(args, 0, "bounds")), optArg(args, 1)),
      resultKind: "boolean",
      note: "Throws UnsupportedError by design — rebuild with build() instead.",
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
      name: "size",
      signature: "get size(): number",
      doc: "Number of packed entries.",
      invoke: (tree) => tree.size,
      resultKind: "number",
    },
    {
      name: "height",
      signature: "get height(): number",
      doc: "Number of node levels (packed trees are perfectly balanced).",
      invoke: (tree) => tree.height,
      resultKind: "number",
    },
    {
      name: "maxEntries",
      signature: "readonly maxEntries: number",
      doc: "Packing capacity B.",
      invoke: (tree) => tree.maxEntries,
      resultKind: "number",
    },
    {
      name: "clear",
      signature: "clear(): void",
      doc: "Discard every entry and the packed tree.",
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
      doc: "Copy the values in build() input order.",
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
      doc: "Check the packed tree: full non-root nodes, containment and equal leaf depth.",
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
      signature: "static deserialize<T>(json: unknown, options?: Partial<STRTreeOptions>): STRTree<T>",
      doc: "Validate a serialized packed record and rebuild the tree.",
      params: [jsonParam("json", '{"type":"STRTree","version":1,"dimensions":2,"maxEntries":4,"entries":[[[1,1,3,3],"A"]]}', "Serialized STRTree record.")],
      invoke: (args) => {
        const tree = STRTree.deserialize(args[0]);
        rememberQuery(tree, undefined);
        return tree;
      },
      returnsInstance: true,
    },
    ...geometryStatics,
  ],

  visualizer: {
    view: "Packed leaves + sort order",
    note: "Real tree: leaf MBRs and the bottom-up packing come from the live `root`. The numbered dots follow leaf traversal order, which is the STR x-then-y sort order (each leaf is a contiguous run of that order, labelled L1…). No insertion history exists — the tree was packed in one pass.",
    render(host, tree) {
      const root = rootOf(tree);
      const entries = logicalEntries(root);
      const query = recallQuery(tree);
      if (tree.size === 0 || root === null) {
        renderSpatialEmpty(host, "empty STR tree — run build() with box/value pairs");
        return;
      }
      if (entries.length === 0) {
        renderSpatialEmpty(host, "STR node entries are not reachable on this instance");
        return;
      }
      const stats = treeStats(root, tree.maxEntries, tree.size);
      const leaves = leafNodes(root);
      const hitLabels = hitLabelsOf(query);
      const visited = query === undefined ? undefined : new Set(query.visited);
      const boxes = entries.map((entry) => entry.bounds);
      if (query?.kind === "box") boxes.push(query.bounds);
      const domain = domainOf(root, boxes);
      const sizes = leaves.map(({ node }) => leafEntries(node).length);
      const filled = sizes.filter((size) => size > 0);

      const chart = createSpatialChart(host, {
        domain,
        caption: captionFor("STR tree · bottom-up packing", [
          `${tree.size} boxes`,
          `${leaves.length} leaves`,
          `leaf fill ${filled.length === 0 ? "—" : `${Math.min(...filled)}–${Math.max(...filled)}/${tree.maxEntries}`}`,
          `height ${stats.height}`,
          describeQuery(query),
        ]),
        minWidth: 560,
      });

      const drawn = drawHierarchy(chart, root, { visited, hitLabels, entryLabels: false });
      // Number entries in packed leaf order; that is exactly the sort STR used.
      let order = 0;
      for (const { node } of leaves) {
        for (const entry of leafEntries(node)) {
          order++;
          const x = ((entry.bounds.min[0] as number) + (entry.bounds.max[0] as number)) / 2;
          const y = ((entry.bounds.min[1] as number) + (entry.bounds.max[1] as number)) / 2;
          drawScatter(chart, [{ x, y, label: `${order}`, title: `${valueLabel(entry.value)} · packed position ${order}`, tone: "normal", radius: 4 }]);
        }
      }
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
        { label: "packed leaf MBR", color: "#8aa0ff", shape: "line" },
        { label: "sort position", color: "#5ad48a", shape: "dot" },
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
    const leaves = leafNodes(root);
    const sizes = leaves.map(({ node }) => leafEntries(node).length);
    const filled = sizes.filter((size) => size > 0);
    return [
      { label: "size", value: String(tree.size) },
      { label: "height", value: String(stats.height), hint: `getter ${tree.height}` },
      { label: "nodes", value: `${stats.nodes} (${stats.internal} internal, ${stats.leaves} leaves)` },
      { label: "capacity B", value: String(tree.maxEntries), hint: "packed bottom-up; insert/delete throw" },
      { label: "leaf fill", value: filled.length === 0 ? "0" : `${Math.min(...filled)}–${Math.max(...filled)} of ${tree.maxEntries}`, hint: "STR fills every leaf except the last" },
      { label: "fill factor", value: `${(stats.fill * 100).toFixed(0)}%`, hint: "used slots / (nodes × B)" },
      { label: "sibling MBR overlap", value: `${trimNumber(overlap.area)} area · ${overlap.pairs} pair(s)` },
      { label: "build", value: "packed · sort x then y", hint: "one bottom-up pass; no insertion history" },
      { label: "last query", value: describeQuery(query), hint: query === undefined ? "no query yet" : `${hitText(query.hits.length, tree.size)} · ${query.visited.length} nodes visited` },
    ];
  },
});
