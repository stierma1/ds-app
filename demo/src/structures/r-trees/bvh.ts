/**
 * PHASE 6 — BVH adapter.
 *
 * A binary AABB hierarchy for primitives, not a rectangle index: `build` is top-down (SAH,
 * median) or bottom-up (LBVH), `refit` keeps topology for moving primitives, and `raycast`
 * walks the tree with a slab test. The view replays that walk and dims pruned nodes.
 */
import { BVH } from "@ds/r-trees/index.ts";
import type { Bounds } from "@ds/r-trees/index.ts";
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
  drawRay,
  entriesParam,
  geometryStatics,
  hitText,
  jsonParam,
  logicalEntries,
  makeBoxSet,
  parseBox,
  parseBoxEntries,
  raySegment,
  recallQuery,
  rememberQuery,
  replayBoxQuery,
  replayNearest,
  replayRange,
  replayRay,
  rootOf,
  siblingOverlap,
  treeStats,
} from "./shared.ts";
import type { RQuery } from "./shared.ts";

const SEED_BOXES = 12;
const LEAF_SIZE = 3;
const INITIAL_RAY = {
  origin: [0.4, 6.1] as number[],
  direction: [1, 0.08] as number[],
  maxDistance: 16,
};

const valueParam: ParamDescriptor = {
  name: "value",
  type: "T",
  required: true,
  kind: "value",
  placeholder: 'A, 42, "mesh-9"',
  description: "Value stored with the bounding box.",
};
const kParam = numberParam("k", "number", "How many boxes to return.", { required: false, defaultValue: "1", placeholder: "1" });
const radiusParam = numberParam("radius", "number", "Search radius in data units.", { integer: false, defaultValue: "2", placeholder: "2.5" });
const distanceParam = numberParam("maxDistance", "number", "Maximum ray length.", { integer: false, required: false, defaultValue: "16", placeholder: "16" });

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

function buildSibling(entries: Array<[Bounds, unknown]>): BVH<unknown> {
  const other = new BVH<unknown>({ dimensions: DIMENSIONS, build: "sah", leafSize: LEAF_SIZE });
  other.build(entries);
  return other;
}

export const bvh = defineStructure<BVH<unknown>>({
  meta: {
    id: "bvh",
    name: "BVH",
    module: "r-trees",
    phase: 6,
    family: "Bounding volume hierarchy",
    summary:
      "A binary tree of axis-aligned boxes over primitives, built top-down by the surface-area heuristic or median split, or from sorted Morton codes (LBVH), to minimize traversal cost. Best for ray casting and collision broad phase.",
    useCases:
      "Default choice for ray tracing and for collision broad phase over moving objects: ray tracers such as Embree, OptiX and GPU hardware ray tracing build BVHs over triangles or instances, and physics engines (for example Box2D's dynamic tree) keep an AABB tree for pair tests. Unlike an R-tree it is binary, unbalanced and built to minimize traversal cost rather than to fill nodes, which makes ray and overlap queries fast. When objects move, refit() recomputes the boxes over the same topology in O(n) and a periodic build() restores quality. Incremental insert/delete work but degrade the tree (inserting sorted boxes here builds a near-chain), so for a frequently edited database-style window index use an R*-tree instead.",
    complexity: [
      { operation: "build (SAH, default)", bound: "O(n log n)", note: "16 centroid bins per axis, O(n·d) per level; a plane must keep ≥ 1/32 of a large node on each side (else median split), so depth stays O(log n) even for skewed centroids" },
      { operation: "build (median)", bound: "O(n log n)", note: "linear-time selection of the median centroid on the widest axis, then a stable O(m) partition — no per-node re-sort" },
      { operation: "build (LBVH)", bound: "O(n log n)", note: "comparison sort of BigInt Morton codes, then top-down splits at the highest differing bit" },
      { operation: "refit", bound: "O(n)", note: "recomputes every AABB over the existing topology" },
      { operation: "raycast", bound: "O(log n + k) avg", note: "slab test prunes subtrees; no worst-case guarantee" },
      { operation: "overlaps / selfOverlaps", bound: "O(n + m + p log p) avg, O(n·m) worst", note: "simultaneous descent of both trees; p reported pairs" },
      { operation: "search / nearest / range", bound: "O(log n + k) avg", note: "branch-and-bound over AABBs" },
      { operation: "insert", bound: "O(depth)", note: "least surface-area-growth descent, splits an overflowing leaf; quality degrades until the next build" },
      { operation: "delete", bound: "O(depth) typical, O(n) worst", note: "an emptied leaf's sibling replaces its parent; ancestors are refitted" },
    ],
    caveats: [
      "Moving primitives requires refit() (same topology) or a rebuild: stale ancestor AABBs make rays miss geometry. refit() is O(n) and does not improve a degenerated tree.",
      "Build quality: SAH (default, used here) gives the best trees; median is simpler; LBVH is a sort plus one top-down pass and produces looser trees.",
      "insert() never rebalances: inserting boxes in sorted order builds a near-chain (1,000 sorted boxes reach height ≈ 500), so queries degrade toward a linear scan. Call build() after bulk inserts.",
      "There is no worst-case ray bound — a bad tree with overlapping AABBs degenerates to testing many nodes.",
      "Leaves hold up to leafSize primitives (3 here; library default 4), so a ray that hits one leaf still tests all of its entries.",
      "This view draws 2-D boxes; the library is dimension-generic but the visualization is fixed at two axes.",
    ],
    tags: ["spatial", "bvh", "ray tracing", "collision detection", "broad phase", "sah"],
  },

  factory: {
    create: (ctx) => {
      const tree = new BVH<unknown>({ dimensions: DIMENSIONS, build: "sah", leafSize: LEAF_SIZE });
      const boxes = makeBoxSet(ctx.seed, SEED_BOXES, { min: 0, max: 10 });
      tree.build(boxes.map(({ bounds, label }) => [bounds, label] as [typeof bounds, string]));
      const hits = tree.raycast(INITIAL_RAY.origin, INITIAL_RAY.direction, INITIAL_RAY.maxDistance);
      rememberQuery(tree, {
        kind: "ray",
        origin: INITIAL_RAY.origin,
        direction: INITIAL_RAY.direction,
        maxDistance: INITIAL_RAY.maxDistance,
        hits: hits.map((hit) => ({ value: hit.value, tMin: hit.tMin, tMax: hit.tMax })),
        visited: replayRay(rootOf(tree), INITIAL_RAY.origin, INITIAL_RAY.direction, INITIAL_RAY.maxDistance),
      });
      return tree;
    },
    initialState:
      "12 seeded boxes in 0..10 built into a binary SAH BVH with leafSize 3, then raycast([0.4, 6.1], [1, 0.08], 16) so the first paint shows visited nodes and pruned subtrees.",
  },

  methods: [
    {
      name: "build",
      signature: "build(entries: Iterable<[Bounds, T]>): void",
      doc: "Rebuild the hierarchy from scratch with the configured SAH, median or LBVH strategy.",
      params: [entriesParam("entries", "Box/value pairs to build from.")],
      invoke: (tree, args) => {
        const result = tree.build(parseBoxEntries(arg(args, 0, "entries")));
        rememberQuery(tree, undefined);
        return result;
      },
      resultKind: "void",
      mutates: true,
    },
    {
      name: "refit",
      signature: "refit(entries: Iterable<[Bounds, T]>): void",
      doc: "Keep the current topology and recompute every AABB after primitives move.",
      params: [entriesParam("entries", "New boxes in the same order as the current build.")],
      invoke: (tree, args) => {
        const result = tree.refit(parseBoxEntries(arg(args, 0, "entries")));
        rememberQuery(tree, undefined);
        return result;
      },
      resultKind: "void",
      mutates: true,
    },
    {
      name: "raycast",
      signature: "raycast(origin: Point, direction: Point, maxDistance?: number): RayHit<T>[]",
      doc: "Return every primitive whose box the ray enters within maxDistance, with the entry/exit parameters.",
      params: [
        pointParam("origin", "Ray origin."),
        pointParam("direction", "Ray direction (normalized internally)."),
        distanceParam,
      ],
      invoke: (tree, args) => {
        const origin = arg<number[]>(args, 0, "origin");
        const direction = arg<number[]>(args, 1, "direction");
        const maxDistance = optArg<number>(args, 2) ?? 16;
        const hits = tree.raycast(origin, direction, maxDistance);
        rememberQuery(tree, {
          kind: "ray",
          origin,
          direction,
          maxDistance,
          hits: hits.map((hit) => ({ value: hit.value, tMin: hit.tMin, tMax: hit.tMax })),
          visited: replayRay(rootOf(tree), origin, direction, maxDistance),
        });
        return hits;
      },
      resultKind: "list",
      formatResult: (value) => {
        const hits = value as Array<{ value: unknown; tMin: number; tMax: number }>;
        if (hits.length === 0) return "no ray hits";
        return `${hits.length} hit(s): ${hits.map((hit) => `${valueLabel(hit.value)} t∈[${trimNumber(hit.tMin)}, ${trimNumber(hit.tMax)}]`).join(" · ")}`;
      },
    },
    {
      name: "overlaps",
      signature: "overlaps(other: BVH<T>): Array<[T, T]>",
      doc: "Dual-tree broad-phase: every pair of boxes (one from each hierarchy) that intersect.",
      params: [entriesParam("other", "Boxes of the second BVH to test against.")],
      invoke: (tree, args) => tree.overlaps(buildSibling(parseBoxEntries(arg(args, 0, "other")))),
      resultKind: "list",
      formatResult: (value) => {
        const pairs = value as Array<[unknown, unknown]>;
        return pairs.length === 0 ? "no overlapping pairs" : `${pairs.length} pair(s): ${pairs.map(([a, b]) => `${valueLabel(a)}×${valueLabel(b)}`).join(" · ")}`;
      },
    },
    {
      name: "selfOverlaps",
      signature: "selfOverlaps(): Array<[T, T]>",
      doc: "Report every pair of primitives in this hierarchy whose boxes overlap.",
      invoke: (tree) => tree.selfOverlaps(),
      resultKind: "list",
      formatResult: (value) => {
        const pairs = value as Array<[unknown, unknown]>;
        return pairs.length === 0 ? "no overlapping pairs" : `${pairs.length} pair(s): ${pairs.map(([a, b]) => `${valueLabel(a)}×${valueLabel(b)}`).join(" · ")}`;
      },
    },
    {
      name: "search",
      signature: "search(bounds: Bounds): T[]",
      doc: "Report every primitive whose box intersects a query box.",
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
      doc: "Return up to k primitives closest to a point.",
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
      doc: "Return every primitive within radius of a point.",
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
      name: "insert",
      signature: "insert(bounds: Bounds, value: T): void",
      doc: "Insert one primitive and grow the tree around it.",
      params: [boxParam("bounds", "Primitive bounds."), valueParam],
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
      doc: "Remove the oldest primitive with exactly this box (and value when supplied).",
      params: [
        boxParam("bounds", "Exact bounds to remove."),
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
      name: "size",
      signature: "get size(): number",
      doc: "Number of primitives.",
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
      name: "buildMethod",
      signature: "readonly buildMethod: BVHBuild",
      doc: "Configured construction strategy: sah, median or lbvh.",
      invoke: (tree) => tree.buildMethod,
      resultKind: "string",
    },
    {
      name: "leafSize",
      signature: "readonly leafSize: number",
      doc: "Maximum primitives per leaf.",
      invoke: (tree) => tree.leafSize,
      resultKind: "number",
    },
    {
      name: "clear",
      signature: "clear(): void",
      doc: "Drop every primitive and the tree.",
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
      doc: "Copy the values in insertion order.",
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
      doc: "Check binary structure, leaf size, containment and equal depth.",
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
      signature: "static deserialize<T>(json: unknown, options?: Partial<BVHOptions>): BVH<T>",
      doc: "Validate a serialized BVH record and rebuild it with its recorded strategy.",
      params: [jsonParam("json", '{"type":"BVH","version":1,"dimensions":2,"build":"sah","leafSize":3,"entries":[[[1,1,3,3],"A"]]}', "Serialized BVH record.")],
      invoke: (args) => {
        const tree = BVH.deserialize(args[0]);
        rememberQuery(tree, undefined);
        return tree;
      },
      returnsInstance: true,
    },
    ...geometryStatics,
  ],

  visualizer: {
    view: "AABBs + ray traversal",
    note: "Real tree: binary AABBs come from the live `root`. The visited set is a replay of the slab test over the real nodes (the class keeps a private visit counter but does not expose which nodes it touched), so a ray exactly grazing an edge may differ by one node. Pruned nodes are dimmed; levels deeper than 5 are capped.",
    render(host, tree) {
      const root = rootOf(tree);
      const entries = logicalEntries(root);
      const query = recallQuery(tree);
      if (tree.size === 0 || root === null) {
        renderSpatialEmpty(host, "empty BVH — run build() with primitive boxes");
        return;
      }
      if (entries.length === 0) {
        renderSpatialEmpty(host, "BVH node entries are not reachable on this instance");
        return;
      }
      const stats = treeStats(root, 2, tree.size, tree.leafSize);
      const overlap = siblingOverlap(root);
      const hitLabels = hitLabelsOf(query);
      const visited = query === undefined ? undefined : new Set(query.visited);
      const boxes = entries.map((entry) => entry.bounds);
      if (query?.kind === "box") boxes.push(query.bounds);
      if (query?.kind === "ray") {
        const ox = query.origin[0] as number;
        const oy = query.origin[1] as number;
        boxes.push(parseBox([ox - 0.2, oy - 0.2, ox + 0.2, oy + 0.2]));
      }
      const domain = domainOf(root, boxes);

      const chart = createSpatialChart(host, {
        domain,
        caption: captionFor("BVH · binary SAH", [
          `${tree.size} primitives`,
          `leafSize ${tree.leafSize}`,
          `height ${stats.height}`,
          `${stats.nodes} nodes`,
          query?.kind === "ray" ? `ray visited ${query.visited.length}` : undefined,
          describeQuery(query),
        ]),
        minWidth: 560,
      });

      const drawn = drawHierarchy(chart, root, { visited, hitLabels });
      if (query?.kind === "ray") {
        const segment = raySegment(domain, query.origin, query.direction, query.maxDistance);
        drawRay(chart, segment, `raycast · ${query.hits.length} hit${query.hits.length === 1 ? "" : "s"}`);
        drawScatter(chart, [{ x: query.origin[0] as number, y: query.origin[1] as number, label: "origin", tone: "hot", radius: 5 }]);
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
        { label: "binary AABB (depth tint)", color: "#8aa0ff", shape: "line" },
        { label: "pruned by slab test", color: "#ff6b6b", shape: "line" },
        { label: "ray", color: "#ffb454", shape: "line" },
        ...(drawn.hiddenNodes > 0 ? [{ label: `${drawn.hiddenNodes} nodes hidden`, color: "#ffb454", shape: "line" as const }] : []),
      ]);
    },
    dispose(host) {
      host.replaceChildren();
    },
  },

  deriveState: (tree) => {
    const root = rootOf(tree);
    const stats = treeStats(root, 2, tree.size, tree.leafSize);
    const overlap = siblingOverlap(root);
    const query = recallQuery(tree);
    return [
      { label: "size", value: String(tree.size) },
      { label: "height", value: String(stats.height), hint: `getter ${tree.height}` },
      { label: "nodes", value: `${stats.nodes} (${stats.internal} internal, ${stats.leaves} leaves)` },
      { label: "build", value: tree.buildMethod, hint: "sah / median are top-down; lbvh is bottom-up" },
      { label: "leaf size", value: String(tree.leafSize) },
      { label: "fill factor", value: `${(stats.fill * 100).toFixed(0)}%`, hint: "used child/entry slots / (internal × 2 + leaves × leafSize)" },
      { label: "sibling AABB overlap", value: `${trimNumber(overlap.area)} area · ${overlap.pairs} pair(s)`, hint: "overlap forces a ray to test both children" },
      { label: "last query", value: describeQuery(query), hint: query === undefined ? "no query yet" : `${hitText(query.hits.length, tree.size)} · ${query.visited.length} nodes visited` },
    ];
  },
});
