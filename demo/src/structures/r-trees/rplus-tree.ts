/**
 * PHASE 6 — RPlusTree adapter.
 *
 * R+ splits cut space into disjoint cells and duplicate every box that straddles a cut, so
 * sibling node regions never overlap. The drawing reports the overlap it actually measures.
 */
import { RPlusTree } from "@ds/r-trees/index.ts";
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
  logicalEntries,
  makeBoxSet,
  parseBox,
  parseBoxEntries,
  physicalEntryCount,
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
  description: "Value stored with the rectangle. A duplicated box is stored once logically.",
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
    (query.hits as unknown[]).map((hit) => {
      if (typeof hit === "object" && hit !== null && "value" in hit) {
        return valueLabel((hit as { value: unknown }).value);
      }
      return valueLabel(hit);
    }),
  );
}

export const rplusTree = defineStructure<RPlusTree<unknown>>({
  meta: {
    id: "rplus-tree",
    name: "RPlusTree",
    module: "r-trees",
    phase: 6,
    family: "Overlap-free bounding-box hierarchy",
    summary:
      "An R-tree variant (Sellis, Roussopoulos and Faloutsos) whose child regions tile their parent without overlap; a box that crosses a region boundary is stored as a copy in every leaf whose region it meets.",
    useCases:
      "Niche: rarely used in practice. Disjoint regions mean a point query away from region boundaries follows a single root-to-leaf path, but every box that crosses a cut is duplicated, splits can propagate downward, and deletes must remove every copy and periodically rebuild the tree. Heavily overlapping data defeats it: boxes that share a common point cannot be separated, so such leaves simply stay oversized. For dynamic rectangles an R*-tree (one copy per entry, overlap minimized heuristically) is the usual choice, and for static data an STR- or Hilbert-packed tree; consider R+ only for read-mostly sets of small, mostly disjoint boxes where unique query paths matter.",
    complexity: [
      { operation: "insert", bound: "O(log n) avg, O(n) worst", note: "copies the box into every leaf region it meets; a crossing child is split downward" },
      { operation: "delete", bound: "O(log n) amortized avg, O(n) worst", note: "removes every copy; a rebuild after deletions reach half the entries is amortized in" },
      { operation: "search (window query)", bound: "O(log n + k) avg, O(n) worst", note: "disjoint sibling regions; copies are deduplicated" },
      { operation: "nearest / range", bound: "O(log n) avg, O(n) worst", note: "best-first on box distance" },
      { operation: "build / bulkLoad", bound: "O(n log n) avg", note: "inserts the entries in STR order" },
      { operation: "space", bound: "O(n) to O(n log n)", note: "about 1.5–3 copies per entry at constant density in the test suite" },
      { operation: "clear / size / toArray", bound: "O(n) / O(1) / O(n)" },
      { operation: "serialize / validate", bound: "O(n)" },
    ],
    caveats: [
      "Duplication is the defining cost: one logical box can live in several leaves, so `size` counts logical entries while the number of stored copies can be larger.",
      "Leaves can exceed maxEntries: a cut may copy at most a quarter of a leaf's boxes, and boxes that share a common point can never be separated, so such a leaf stays oversized (insert several boxes covering one spot to see it).",
      "Deleting a box must find and unlink every copy, and the tree is rebuilt from the live entries once deletions since the last rebuild reach half the entries; updates are more expensive than in a plain R-tree.",
      "Disjoint regions may legitimately hold few boxes, so `minEntries` is accepted and reported for interface compatibility but not enforced.",
      "Insertion order still affects how often a box straddles a cut; a pathological order can duplicate a lot.",
      "This demo uses maxEntries 3 (library default 8) so the tree stays legible.",
    ],
    tags: ["spatial", "r+ tree", "no overlap", "duplication", "window query"],
  },

  factory: {
    create: (ctx) => {
      const tree = new RPlusTree<unknown>({ dimensions: DIMENSIONS, maxEntries: MAX_ENTRIES });
      for (const { bounds, label } of makeBoxSet(ctx.seed, SEED_BOXES, { min: 0, max: 10 })) {
        tree.insert(bounds, label);
      }
      // One deliberately wide strip crosses several R+ cells, so duplication is observable.
      tree.insert(parseBox([1.2, 4.7, 8.8, 5.3]), "SPINE");
      const bounds = parseBox([...INITIAL_QUERY]);
      const hits = tree.search(bounds);
      rememberQuery(tree, { kind: "box", bounds, hits, visited: replayBoxQuery(rootOf(tree), bounds) });
      return tree;
    },
    initialState:
      "12 seeded rectangles plus one wide horizontal strip (which necessarily crosses several R+ cells) inserted into a capacity-3 R+ tree, then search([2.6, 2.6, 6.4, 6.4]); the state panel compares logical size with physical leaf copies.",
  },

  methods: [
    {
      name: "insert",
      signature: "insert(bounds: Bounds, value: T): void",
      doc: "Insert a rectangle, storing a copy in every child region it overlaps.",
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
      doc: "Remove the oldest logical entry with exactly this rectangle, including all of its copies.",
      params: [
        boxParam("bounds", "Exact rectangle to remove."),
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
      doc: "Report every logical value whose rectangle intersects the query box, deduplicated.",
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
      doc: "Return up to k logical boxes closest to a point.",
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
      doc: "Return every logical box within radius of a point.",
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
      doc: "Replace the contents by inserting each box with R+ duplication.",
      params: [entriesParam("entries", "Box/value pairs to load.")],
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
      doc: "Number of logical entries (physical leaf copies may be more).",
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
      doc: "Copy the logical values in insertion order.",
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
      doc: "Check entry bookkeeping, disjoint regions, containment and equal leaf depth.",
      invoke: (tree) => tree.validate(),
    },
    {
      name: "[Symbol.iterator]()",
      signature: "[Symbol.iterator](): IterableIterator<T>",
      doc: "Iterate a snapshot of the logical values.",
      invoke: (tree) => tree[Symbol.iterator](),
      resultKind: "iterator",
    },
  ],

  statics: [
    {
      name: "deserialize",
      signature: "static deserialize<T>(json: unknown, options?: Partial<RPlusTreeOptions>): RPlusTree<T>",
      doc: "Validate a serialized R+-tree record and rebuild it by insertion.",
      params: [jsonParam("json", '{"type":"RPlusTree","version":1,"dimensions":2,"maxEntries":4,"entries":[[[1,1,3,3],"A"]]}', "Serialized RPlusTree record.")],
      invoke: (args) => {
        const tree = RPlusTree.deserialize(args[0]);
        rememberQuery(tree, undefined);
        return tree;
      },
      returnsInstance: true,
    },
    ...geometryStatics,
  ],

  visualizer: {
    view: "Disjoint sibling regions",
    note: "Real tree: bounds are the live node MBRs. R+ cuts space into disjoint cells, so sibling MBRs should not overlap — the caption reports the overlap actually measured, not an assumed zero. Deeper levels beyond depth 5 are omitted and counted.",
    render(host, tree) {
      const root = rootOf(tree);
      const entries = logicalEntries(root);
      const query = recallQuery(tree);
      if (tree.size === 0 || root === null) {
        renderSpatialEmpty(host, "empty R+-tree — insert a box or run bulkLoad()");
        return;
      }
      if (entries.length === 0) {
        renderSpatialEmpty(host, "R+-tree node entries are not reachable on this instance");
        return;
      }
      const stats = treeStats(root, tree.maxEntries, tree.size);
      const overlap = siblingOverlap(root);
      const copies = physicalEntryCount(root);
      const hitLabels = hitLabelsOf(query);
      const visited = query === undefined ? undefined : new Set(query.visited);
      const boxes = entries.map((entry) => entry.bounds);
      if (query?.kind === "box") boxes.push(query.bounds);
      const domain = domainOf(root, boxes);

      const chart = createSpatialChart(host, {
        domain,
        caption: captionFor("R+ tree · disjoint regions", [
          `${tree.size} boxes`,
          `${copies} leaf copies`,
          `height ${stats.height}`,
          `B=${tree.maxEntries}`,
          `measured sibling overlap ${trimNumber(overlap.area)}`,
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
          label: `search · ${query.hits.length} logical hit${query.hits.length === 1 ? "" : "s"}`,
        });
      }
      if (query?.kind === "nearest") {
        const radius = query.hits.length > 0 ? Math.max(...query.hits.map((hit) => hit.distance)) : 0.5;
        drawCircles(chart, [{ x: query.point[0] as number, y: query.point[1] as number, r: Math.max(radius, 0.3), label: `k=${query.k}` }]);
        drawScatter(chart, [{ x: query.point[0] as number, y: query.point[1] as number, label: "q", tone: "hot", radius: 5 }]);
      }
      chart.legend([
        { label: "disjoint MBR", color: "#8aa0ff", shape: "line" },
        { label: "query window", color: "#ffb454", shape: "dashed" },
        { label: overlap.area === 0 ? "measured overlap 0" : `overlap ${trimNumber(overlap.area)}`, color: overlap.area === 0 ? "#5ad48a" : "#ff6b6b", shape: "line" },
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
    const copies = physicalEntryCount(root);
    return [
      { label: "size (logical)", value: String(tree.size) },
      { label: "leaf copies", value: String(copies), hint: copies > tree.size ? `${copies - tree.size} duplicate(s) from straddling cuts` : "no duplication in this shape" },
      { label: "height", value: String(stats.height), hint: `getter ${tree.height}` },
      { label: "nodes", value: `${stats.nodes} (${stats.internal} internal, ${stats.leaves} leaves)` },
      { label: "capacity B", value: String(tree.maxEntries) },
      { label: "fill factor", value: `${(stats.fill * 100).toFixed(0)}%`, hint: "no minimum-fill guarantee in R+" },
      { label: "sibling MBR overlap", value: `${trimNumber(overlap.area)} area · ${overlap.pairs} pair(s)`, hint: "measured on the live child bounds" },
      { label: "last query", value: describeQuery(query), hint: query === undefined ? "no query yet" : `${hitText(query.hits.length, tree.size)} · ${query.visited.length} nodes visited` },
    ];
  },
});
