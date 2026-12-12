/**
 * PHASE 7 — HistoricalRTree adapter.
 *
 * The past, not the future: this R-tree keeps immutable versions, each node anchored at the
 * reference time it was (re)built, and a query is answered from the newest version whose time is
 * at most the query time. The drawing reads the real `_versions` list and the real `_root`
 * nodes, re-expressing every node box from its own anchor with the library's `motionBoxAt`, so
 * changing the slice changes which objects and which nodes are valid.
 */
import { HistoricalRTree, motionBoxAt } from "@ds/spatiotemporal/index.ts";
import type { Bounds } from "@ds/spatiotemporal/index.ts";
import { arg, defineStructure, optArg } from "../../registry/types.ts";
import type { ParamDescriptor } from "../../registry/types.ts";
import {
  createSpatialChart,
  drawPolyline,
  drawQueryBox,
  renderSpatialEmpty,
} from "../spatial/spatial-viz.ts";
import { mulberry32 } from "../spatial/spatial-viz.ts";
import { numberParam, trimNumber } from "../spatial/shared.ts";
import {
  boxesIntersect,
  describeMotionQuery,
  drawBoundsRect,
  drawMotionEntries,
  hitLabels,
  makeMotionScene,
  motionEntries,
  motionHeight,
  moveBoundsParam,
  paddedDomain,
  readBounds,
  readPoint,
  recallQuery,
  recallView,
  rememberQuery,
  rememberView,
  timeParam,
  versionAt,
  versionsOf,
} from "./shared.ts";
import type { MotionNodeView } from "./shared.ts";

const HORIZON = 6;
const MAX_ENTRIES = 3;
const START_TIME = 4;

const idParam: ParamDescriptor = {
  name: "id",
  type: "number",
  required: true,
  kind: "integer",
  default: "13",
  placeholder: "13",
  description: "Integer handle; inserting an already-indexed id throws.",
};

const valueParam: ParamDescriptor = {
  name: "value",
  type: "T",
  required: true,
  kind: "value",
  default: '"h13"',
  placeholder: '"h13" or 42',
  description: "Value recorded with the moving object. JSON is parsed, plain text stays a string.",
};

interface SliceNode {
  node: MotionNodeView;
  depth: number;
  bounds: Bounds;
}

/** Box of a historical node at `time`, re-expressed from the node's own anchor. */
function sliceAt(root: MotionNodeView | null, time: number, limit = 200): SliceNode[] {
  const out: SliceNode[] = [];
  if (root === null) return out;
  const stack: Array<{ node: MotionNodeView; depth: number }> = [{ node: root, depth: 0 }];
  while (stack.length > 0 && out.length < limit) {
    const item = stack.pop() as { node: MotionNodeView; depth: number };
    out.push({ node: item.node, depth: item.depth, bounds: motionBoxAt(item.node.bounds, item.node.anchor, time) });
    if (!item.node.leaf) {
      for (const child of item.node.children ?? []) stack.push({ node: child, depth: item.depth + 1 });
    }
  }
  return out;
}

/** Every anchor used in the version being drawn. */
function anchorsOf(root: MotionNodeView | null): number[] {
  const found = new Set<number>();
  const stack = root ? [root] : [];
  while (stack.length > 0) {
    const node = stack.pop() as MotionNodeView;
    found.add(node.anchor);
    for (const child of node.children ?? []) stack.push(child);
  }
  return [...found].sort((a, b) => a - b);
}

export const historicalRTree = defineStructure<HistoricalRTree<unknown>>({
  meta: {
    id: "historical-r-tree",
    name: "HistoricalRTree",
    module: "spatiotemporal",
    phase: 7,
    family: "Versioned R-tree",
    summary:
      "A partially persistent moving-object R-tree: versions are immutable snapshots, unchanged subtrees are shared, and a query about time t is answered from the newest version created at or before t.",
    useCases:
      "This is the index for questions about the past — \"where was this vehicle at 14:32?\", \"which shipments were in the depot last Tuesday?\" — in fleet telemetry, moving-object databases, and temporal warehouses that need repeatable as-of queries over append-only position logs. It is also the basis for auditing and replay: every write creates a version, so a report can be reproduced against exactly the state that existed then. The trade-off is against the TPR-tree, which predicts forward but cannot answer a query about an earlier instant without extrapolating backwards past updates; the historical R-tree pays by keeping version roots and writing new nodes on every modified path. Against a plain R-tree rebuilt per snapshot it saves time and space because untouched subtrees are shared instead of copied.",
    complexity: [
      { operation: "insert / update / delete", bound: "O(log n) average, O(n) worst", note: "path-copying: modified nodes are rebuilt and anchored at now; untouched subtrees are shared" },
      { operation: "searchAt (any time)", bound: "O(log v + log n + k) average", note: "binary-searches the versions, then a normal window query on that root" },
      { operation: "searchDuring (interval)", bound: "O(log v + w log n + k) average", note: "w = versions whose changed paths meet the query; shared subtrees are visited once for the merged span" },
      { operation: "nearestAt", bound: "O(log v + log n + k log k) average" },
      { operation: "advance", bound: "O(1) amortized", note: "pushes a version record; no positions are rewritten" },
      { operation: "validate / size / now", bound: "O(n) / O(1)" },
    ],
    caveats: [
      "History starts at the first recorded version: objects inserted and updated before the first advance() are not visible to queries about those earlier instants. The page's caption names the version it is drawing.",
      "Node boxes are conservative and re-anchored when a node is rebuilt. A node that was never touched keeps its old anchor, so its box is wider at the slice than a freshly built node's would be.",
      "`searchDuring` walks versions; a query spanning many versions that each touched the queried region costs proportionally more.",
      "No garbage collection: every version root is retained, so memory grows with the number of versions (not with the number of updates, thanks to sharing).",
      "The drawn boxes are real node boxes at the slice; the visited amber highlight is a geometric replay of box/window intersection, not a query trace.",
    ],
    tags: ["spatiotemporal", "history", "versioned", "persistent", "time travel", "moving objects"],
  },
  factory: {
    create(ctx) {
      const tree = new HistoricalRTree<unknown>({
        dimensions: 2,
        maxEntries: MAX_ENTRIES,
        horizon: HORIZON,
      });
      const rand = mulberry32(ctx.seed);
      const scene = makeMotionScene(rand);
      // 8 objects at t=0, eight versions later 4 more at t=2, then a version at t=4. Because the
      // library snapshots on advance(), the t=2.5 slice sees 8 objects and t=4.5 sees 12.
      for (const item of scene.slice(0, 8)) {
        tree.insert(item.id, item.value, item.position, item.velocity);
      }
      tree.advance(2);
      for (const item of scene.slice(8)) {
        tree.insert(item.id, item.value, item.position, item.velocity);
      }
      tree.advance(START_TIME);
      rememberView(tree, { time: START_TIME });
      return tree;
    },
    initialState:
      "12 moving objects written in two batches (8 at t=0, 4 at t=2) over versions at t=0, 2 and 4; maximum capacity 3 so the versioned hierarchy has depth.",
  },
  methods: [
    {
      name: "insert",
      signature: "insert(id, value, position, velocity, time?): void",
      doc: "Write one object into the current version, anchoring its position at `time` (default: now).",
      params: [idParam, valueParam, {
        name: "position",
        type: "Point",
        required: true,
        kind: "json",
        default: "[6, 6]",
        placeholder: "[6, 6]",
        description: "Position at the write time.",
      }, {
        name: "velocity",
        type: "Point",
        required: true,
        kind: "json",
        default: "[0.1, 0]",
        placeholder: "[0.1, 0]",
        description: "Constant velocity from the write time onward.",
      }, timeParam("time", "Write time (>= now).", "4")],
      invoke: (tree, args) => {
        const result = tree.insert(
          arg<number>(args, 0, "id"),
          args[1],
          readPoint(args[2], "position"),
          readPoint(args[3], "velocity"),
          optArg<number>(args, 4),
        );
        rememberQuery(tree, undefined, tree.now);
        return result;
      },
      resultKind: "void",
      mutates: true,
    },
    {
      name: "update",
      signature: "update(id, position, velocity, time?): boolean",
      doc: "Rewrite an object's motion in the current version; false when the id is not live.",
      params: [idParam, {
        name: "position",
        type: "Point",
        required: true,
        kind: "json",
        default: "[2, 2]",
        placeholder: "[2, 2]",
        description: "New position at the write time.",
      }, {
        name: "velocity",
        type: "Point",
        required: true,
        kind: "json",
        default: "[0.3, 0]",
        placeholder: "[0.3, 0]",
        description: "New constant velocity.",
      }, timeParam("time", "Write time (>= now).", "4")],
      invoke: (tree, args) => {
        const result = tree.update(
          arg<number>(args, 0, "id"),
          readPoint(args[1], "position"),
          readPoint(args[2], "velocity"),
          optArg<number>(args, 3),
        );
        rememberQuery(tree, undefined, tree.now);
        return result;
      },
      resultKind: "boolean",
      mutates: true,
    },
    {
      name: "delete",
      signature: "delete(id: number): boolean",
      doc: "Remove an object from the current version; older versions keep it.",
      params: [idParam],
      invoke: (tree, args) => {
        const result = tree.delete(arg<number>(args, 0, "id"));
        rememberQuery(tree, undefined, tree.now);
        return result;
      },
      resultKind: "boolean",
      mutates: true,
    },
    {
      name: "advance",
      signature: "advance(time): void",
      doc: "Move the reference time forward and record a version of the current root.",
      params: [timeParam("time", "New reference time (>= now).", "6")],
      invoke: (tree, args) => {
        const time = arg<number>(args, 0, "time");
        const result = tree.advance(time);
        rememberQuery(tree, undefined, tree.now);
        rememberView(tree, { time });
        return result;
      },
      resultKind: "void",
      mutates: true,
    },
    {
      name: "searchAt",
      signature: "searchAt(bounds, time): T[]",
      doc: "Values whose recorded position is inside the window at `time`, past or future, from the version valid then.",
      params: [moveBoundsParam, timeParam("time", "Query instant; any time at or after the first version.", "3")],
      invoke: (tree, args) => {
        const bounds = readBounds(args[0]);
        const time = arg<number>(args, 1, "time");
        const hits = tree.searchAt(bounds, time);
        const query = { kind: "box" as const, bounds, from: time, to: time, hits };
        rememberQuery(tree, query, tree.now);
        rememberView(tree, { time, query });
        return hits;
      },
      resultKind: "list",
      note: "Try t=3 (the 8-object version) versus t=5 (the 12-object version).",
    },
    {
      name: "searchDuring",
      signature: "searchDuring(bounds, from, to): T[]",
      doc: "Values inside the window at some instant of [from, to], walking every overlapping version.",
      params: [moveBoundsParam, timeParam("from", "Interval start (>= first version).", "0"), timeParam("to", "Interval end.", "6")],
      invoke: (tree, args) => {
        const bounds = readBounds(args[0]);
        const from = arg<number>(args, 1, "from");
        const to = arg<number>(args, 2, "to");
        const hits = tree.searchDuring(bounds, from, to);
        const query = { kind: "during" as const, bounds, from, to, hits };
        rememberQuery(tree, query, tree.now);
        rememberView(tree, { time: from, query });
        return hits;
      },
      resultKind: "list",
    },
    {
      name: "nearestAt",
      signature: "nearestAt(point, time, k?): NearestResult<T>[]",
      doc: "Up to k nearest recorded positions at `time`, best-first.",
      params: [{
        name: "point",
        type: "Point",
        required: true,
        kind: "json",
        default: "[5, 5]",
        placeholder: "[5, 5]",
        description: "Query point at `time`.",
      }, timeParam("time", "Query instant.", "3"), numberParam("k", "number", "How many neighbours.", { required: false, defaultValue: "2", integer: true })],
      invoke: (tree, args) => {
        const point = readPoint(args[0], "point");
        const time = arg<number>(args, 1, "time");
        const k = optArg<number>(args, 2) ?? 1;
        const hits = tree.nearestAt(point, time, k);
        const query = {
          kind: "nearest" as const,
          bounds: { min: point, max: point },
          from: time,
          to: time,
          hits: hits.map((hit) => hit.value),
          point,
          k,
        };
        rememberQuery(tree, query, tree.now);
        rememberView(tree, { time, query });
        return hits;
      },
      resultKind: "json",
    },
    { name: "size", signature: "get size(): number", doc: "Objects live in the current version.", invoke: (tree) => tree.size, resultKind: "number" },
    { name: "now", signature: "get now(): number", doc: "Current reference (write) time.", invoke: (tree) => tree.now, resultKind: "number" },
    { name: "dimensions", signature: "get dimensions(): number", doc: "Number of motion coordinates.", invoke: (tree) => tree.dimensions, resultKind: "number" },
    { name: "horizon", signature: "get horizon(): number", doc: "Configured horizon (used for the conservative node boxes).", invoke: (tree) => tree.horizon, resultKind: "number" },
    { name: "validate", signature: "validate(): true | string", doc: "Check versions, anchors, box containment and the live registry.", invoke: (tree) => tree.validate() },
  ],
  visualizer: {
    view: "Versioned R-tree at a time slice",
    note: "Real versions: the caption names the snapshot selected by the slice, and every rectangle is a node's stored motion box re-expressed from that node's own anchor. Objects absent from that version are not drawn. The amber boxes are a geometric replay of the window prune at the slice, not a recorded query path.",
    render(host, tree) {
      const view = recallView(tree, tree.now);
      const time = view.time;
      const versions = versionsOf(tree);
      const version = versionAt(tree, time);
      if (versions.length === 0 || tree.size === 0) {
        renderSpatialEmpty(host, "empty historical R-tree — insert an object");
        return;
      }
      const root = version?.root ?? null;
      if (root === null) {
        renderSpatialEmpty(host, `no version exists at t=${trimNumber(time)} — history starts at the first advance()`);
        return;
      }
      const entries = motionEntries(root, version?.time ?? tree.now);
      const query = view.query;
      const points = entries.map((entry) => {
        const at = entry.box.min.map((value, axis) => value + (entry.box.minVelocity[axis] as number) * (time - entry.anchor));
        return { x: at[0] as number, y: at[1] as number };
      });
      if (query !== undefined && query.kind !== "nearest") {
        points.push({ x: query.bounds.min[0] as number, y: query.bounds.min[1] as number });
        points.push({ x: query.bounds.max[0] as number, y: query.bounds.max[1] as number });
      }
      if (query?.point !== undefined) points.push({ x: query.point[0] as number, y: query.point[1] as number });
      const chart = createSpatialChart(host, {
        domain: paddedDomain(points),
        points,
        caption: `Historical R-tree · slice t=${trimNumber(time)} · version t=${trimNumber(version?.time ?? 0)} (${version?.size ?? 0} objects) · ${versions.length} version(s): ${versions.map((v) => trimNumber(v.time)).join(", ")} · ${describeMotionQuery(query)}`,
        minWidth: 640,
      });
      const slice = sliceAt(root, time);
      const layer = chart.layer("partition");
      for (const item of [...slice].sort((a, b) => b.depth - a.depth)) {
        if (item.depth > 5) continue;
        const intersects = query !== undefined && query.kind !== "nearest" && boxesIntersect(item.bounds, query.bounds);
        drawBoundsRect(layer, chart, item.bounds, {
          stroke: intersects ? "#ffb454" : "#8aa0ff",
          fill: intersects ? "rgba(255,180,84,0.10)" : "none",
          opacity: intersects ? 0.95 : 0.35 + item.depth * 0.12,
          dash: item.node.leaf ? undefined : "5 3",
          width: intersects ? 2 : 1,
        });
      }
      // Trails from each record's anchor to the slice show how the stored motion is being read.
      for (const entry of entries) {
        const from = { x: entry.box.min[0] as number, y: entry.box.min[1] as number };
        const at = entry.box.min.map((value, axis) => value + (entry.box.minVelocity[axis] as number) * (time - entry.anchor));
        if (time > entry.anchor) {
          drawPolyline(chart, {
            points: [from, { x: at[0] as number, y: at[1] as number }],
            tone: "dim",
            dashed: true,
            opacity: 0.4,
          });
        }
      }
      drawMotionEntries(chart, entries, tree.now, time, { hits: hitLabels(query) });
      if (query !== undefined && query.kind !== "nearest") {
        drawQueryBox(chart, {
          minX: query.bounds.min[0] as number,
          minY: query.bounds.min[1] as number,
          maxX: query.bounds.max[0] as number,
          maxY: query.bounds.max[1] as number,
          label: `query · ${query.hits.length} hit${query.hits.length === 1 ? "" : "s"}`,
        });
      }
      const anchors = anchorsOf(root);
      chart.legend([
        { label: "node box at slice (real)", color: "#8aa0ff", shape: "line" },
        { label: `anchors in this version: ${anchors.map((anchor) => trimNumber(anchor)).join(", ")}`, color: "#93a1b1", shape: "line" },
        { label: "trail from write anchor", color: "#5d6b7a", shape: "dashed" },
        { label: `version ${trimNumber(version?.time ?? 0)}`, color: "#ffb454", shape: "dot" },
      ]);
    },
    dispose(host) {
      host.replaceChildren();
    },
  },
  deriveState: (tree) => {
    const versions = versionsOf(tree);
    const view = recallView(tree, tree.now);
    const version = versionAt(tree, view.time);
    const anchors = anchorsOf(version?.root ?? null);
    const query = recallQuery(tree);
    return [
      { label: "size (current)", value: String(tree.size) },
      { label: "height", value: String(motionHeight(version?.root ?? null)), hint: `B=${MAX_ENTRIES}` },
      { label: "versions", value: String(versions.length), hint: versions.map((entry) => `t=${trimNumber(entry.time)} (${entry.size})`).join(" · ") },
      { label: "slice / version", value: `t=${trimNumber(view.time)} → v${trimNumber(version?.time ?? 0)}`, hint: version === undefined ? "no version at or before the slice" : `${version.size} objects in that snapshot` },
      { label: "version anchors", value: anchors.length === 0 ? "none" : anchors.map((anchor) => trimNumber(anchor)).join(", "), hint: "shared subtrees keep older anchors; touched paths are re-anchored at now" },
      { label: "now / horizon", value: `${trimNumber(tree.now)} / ${trimNumber(tree.horizon)}` },
      { label: "last query", value: describeMotionQuery(query) },
    ];
  },
});
