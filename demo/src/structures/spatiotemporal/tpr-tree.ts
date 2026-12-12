/**
 * PHASE 7 — TPRTree adapter.
 *
 * Draws the REAL time-parameterized hierarchy from the protected `root` field: each node's
 * `bounds` is a motion box, re-expressed at the chosen slice with the library's own
 * `motionBoxAt`. The faded dashed rectangles are the `[t, t+horizon]` envelopes, i.e. the
 * conservative boxes the TPR update problem makes grow over time.
 *
 * The sixteen motion-box helpers of the module are statics on this page (the module's most
 * natural home for them): they are pure functions and print their real return value.
 */
import {
  TPRTree,
  entryMotionBox,
  integratedArea,
  integratedMargin,
  integratedOverlap,
  motionBoxAreaAt,
  motionBoxAt,
  motionBoxContainsOverHorizon,
  motionBoxEnvelope,
  motionBoxOverlapAt,
  motionBoxesEqual,
  motionIntersectsBox,
  partitionMotionItems,
  positionAt,
  splitMinimum,
  unionMotionBoxes,
} from "@ds/spatiotemporal/index.ts";
import type { MotionBox } from "@ds/spatiotemporal/index.ts";
import { arg, defineStructure, optArg } from "../../registry/types.ts";
import type { ParamDescriptor, StaticMethodDescriptor } from "../../registry/types.ts";
import {
  createSpatialChart,
  drawQueryBox,
  renderSpatialEmpty,
  valueLabel,
} from "../spatial/spatial-viz.ts";
import { mulberry32 } from "../spatial/spatial-viz.ts";
import { numberParam, trimNumber } from "../spatial/shared.ts";
import {
  describeMotionQuery,
  drawMotionEntries,
  drawMotionHierarchy,
  entryPositionAt,
  hitLabels,
  makeMotionScene,
  motionBoxParam,
  motionEntries,
  motionHeight,
  moveBoundsParam,
  positionParam,
  paddedDomain,
  readBounds,
  readMotionBox,
  readPoint,
  recallQuery,
  recallView,
  rememberQuery,
  rememberView,
  timeParam,
  tprRootOf,
  velocityParam,
} from "./shared.ts";

const HORIZON = 8;
const MAX_ENTRIES = 3;
const START_TIME = 2;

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
  default: '"m13"',
  placeholder: '"m13" or 42',
  description: "Value carried by the moving object. JSON is parsed, plain text stays a string.",
};

const kParam = numberParam("k", "number", "How many nearest objects to return.", {
  required: false,
  defaultValue: "2",
  placeholder: "2",
  integer: true,
});

const horizonParam = numberParam("horizon", "number", "Prediction horizon in time units.", {
  required: false,
  defaultValue: String(HORIZON),
  placeholder: String(HORIZON),
  integer: false,
});

const anchorParam = numberParam("anchor", "number", "Reference time the box is measured from.", {
  required: false,
  defaultValue: "0",
  placeholder: "0",
  integer: false,
});

function fmt(value: unknown): string {
  if (typeof value === "number") return trimNumber(value);
  if (typeof value === "boolean") return String(value);
  if (value === undefined) return "undefined";
  if (Array.isArray(value)) {
    if (value.length === 0) return "[]";
    if (Array.isArray(value[0])) {
      return `[${value.map((item) => `[${(item as unknown[]).map((n) => (typeof n === "number" ? trimNumber(n) : String(n))).join(", ")}]`).join(", ")}]`;
    }
    return `[${value.map((n) => (typeof n === "number" ? trimNumber(n) : String(n))).join(", ")}]`;
  }
  try {
    return JSON.stringify(value, (_, item: unknown) =>
      typeof item === "number" ? Number(item.toFixed(4)) : item,
    );
  } catch {
    return String(value);
  }
}

export const tprTree = defineStructure<TPRTree<unknown>>({
  meta: {
    id: "tpr-tree",
    name: "TPRTree",
    module: "spatiotemporal",
    phase: 7,
    family: "Time-parameterized R-tree",
    summary:
      "Saltenis, Jensen, Leutenegger and Lopez's TPR-tree: an R-tree whose rectangles move, so a single index answers future window and nearest-neighbour queries on linearly moving objects instead of being rebuilt per timestamp.",
    useCases:
      "TPR-trees are the default index when the query has a time bound and the objects move predictably: fleet and GPS tracking (\"which trucks will be inside this depot in ten minutes?\"), moving-object databases, aircraft and drone traffic, and predictive maintenance windows for vehicles. They also serve time-travel queries in warehouses that append positions with constant-velocity updates. The trade-off is against rebuilding a plain R-tree per snapshot: a per-snapshot rebuild costs O(n log n) at every tick and cannot answer a query about a future instant without extrapolating outside the index, while a TPR-tree degrades gracefully — its boxes are conservative hulls over the horizon, so they are looser than one snapshot's tight MBRs, and the query cost grows as the horizon grows. For pure history (nothing moves after being written) the historical R-tree is cheaper to update; for stored polylines with arbitrary turns, use the 3-D R-tree instead.",
    complexity: [
      { operation: "insert / update / delete", bound: "O(log n) average", note: "descends by integrated area over the horizon, then splits on integrated area" },
      { operation: "searchAt (window at t)", bound: "O(log n + k) average, O(n) worst", note: "prunes by the box at t; boxes are conservative over [now, now+horizon]" },
      { operation: "searchDuring (window × interval)", bound: "O(log n + k) average, O(n) worst", note: "tests the whole motion box against the rectangle × interval" },
      { operation: "nearestAt", bound: "O(log n + k log k) average", note: "best-first with distances at t" },
      { operation: "advance", bound: "O(n)", note: "moves the reference time and recomputes every node box" },
      { operation: "validate / size / now / horizon", bound: "O(n) / O(1)", note: "the getters are constant time" },
    ],
    caveats: [
      "Node boxes are conservative, not tight: they cover every descendant for the whole [now, now+horizon] interval, so they grow as the horizon grows and queries get slower. That is the TPR update problem the visualization's dashed envelopes show.",
      "Times before `now` are rejected by searchAt/searchDuring/nearestAt (the index only predicts forward); call advance() to move the reference time, which also rewrites every position.",
      "A constant velocity is assumed per object; an object that turns must be updated (or modelled as a polyline in ThreeDRTree).",
      "This demo uses maxEntries 3 and a horizon of 8 so splits and box growth are visible; the library default capacity is 8.",
      "The drawn hierarchy is the real node tree; the visited-node highlight is replayed geometrically (boxes intersecting the query at t), not read from a query trace.",
    ],
    tags: ["spatiotemporal", "moving objects", "tpr-tree", "trajectory", "time-parameterized", "gps"],
  },
  factory: {
    create(ctx) {
      const tree = new TPRTree<unknown>({
        dimensions: 2,
        maxEntries: MAX_ENTRIES,
        horizon: HORIZON,
      });
      const rand = mulberry32(ctx.seed);
      for (const item of makeMotionScene(rand)) {
        tree.insert(item.id, item.value, item.position, item.velocity);
      }
      // Move the reference time so the slice is not the insertion instant: boxes have already
      // widened, which is the point of the page.
      tree.advance(START_TIME);
      rememberView(tree, { time: START_TIME });
      return tree;
    },
    initialState:
      "12 moving objects on a jittered 4×3 grid, capacity 3 and horizon 8, reference time advanced to t=2 so the drawn boxes are already wider than the entries.",
  },
  methods: [
    {
      name: "insert",
      signature: "insert(id, value, position, velocity, time?): void",
      doc: "Register one object with a constant velocity; the position is taken at `time` (default: now).",
      params: [idParam, valueParam, positionParam, velocityParam, timeParam("time", "Time at which `position` holds (default: now).", "2")],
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
      doc: "Replace an object's motion; false when the id is not indexed.",
      params: [idParam, positionParam, velocityParam, timeParam("time", "Time at which `position` holds (default: now).", "2")],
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
      doc: "Remove one object by handle; false when it is absent.",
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
      name: "searchAt",
      signature: "searchAt(bounds, time): T[]",
      doc: "Values whose predicted position is inside the window at exactly `time` (must not precede now).",
      params: [moveBoundsParam, timeParam("time", "Query instant, at or after now.", "4")],
      invoke: (tree, args) => {
        const bounds = readBounds(args[0]);
        const time = arg<number>(args, 1, "time");
        const hits = tree.searchAt(bounds, time);
        rememberQuery(tree, { kind: "box", bounds, from: time, to: time, hits }, tree.now);
        rememberView(tree, { time, query: { kind: "box", bounds, from: time, to: time, hits } });
        return hits;
      },
      resultKind: "list",
      note: "Hits are drawn green at the slice; visited boxes turn amber.",
    },
    {
      name: "searchDuring",
      signature: "searchDuring(bounds, from, to): T[]",
      doc: "Values that are inside the window at some instant of the closed interval [from, to].",
      params: [
        moveBoundsParam,
        timeParam("from", "Start of the interval (>= now).", "2"),
        timeParam("to", "End of the interval.", "10"),
      ],
      invoke: (tree, args) => {
        const bounds = readBounds(args[0]);
        const from = arg<number>(args, 1, "from");
        const to = arg<number>(args, 2, "to");
        const hits = tree.searchDuring(bounds, from, to);
        rememberQuery(tree, { kind: "during", bounds, from, to, hits }, tree.now);
        rememberView(tree, { time: from, query: { kind: "during", bounds, from, to, hits } });
        return hits;
      },
      resultKind: "list",
    },
    {
      name: "nearestAt",
      signature: "nearestAt(point, time, k?): NearestResult<T>[]",
      doc: "Up to k nearest objects at `time`, best-first by predicted distance.",
      params: [
        {
          name: "point",
          type: "Point",
          required: true,
          kind: "json",
          default: "[5, 5]",
          placeholder: "[5, 5]",
          description: "Query point at `time`.",
        },
        timeParam("time", "Query instant (>= now).", "4"),
        kParam,
      ],
      invoke: (tree, args) => {
        const point = readPoint(args[0], "point");
        const time = arg<number>(args, 1, "time");
        const k = optArg<number>(args, 2) ?? 1;
        const hits = tree.nearestAt(point, time, k);
        rememberQuery(
          tree,
          { kind: "nearest", bounds: { min: point, max: point }, from: time, to: time, hits: hits.map((hit) => hit.value), point, k },
          tree.now,
        );
        rememberView(tree, {
          time,
          query: { kind: "nearest", bounds: { min: point, max: point }, from: time, to: time, hits: hits.map((hit) => hit.value), point, k },
        });
        return hits;
      },
      resultKind: "json",
    },
    {
      name: "advance",
      signature: "advance(time): void",
      doc: "Move the reference time forward, rewriting every position and recomputing every node box.",
      params: [timeParam("time", "New reference time (>= now; cannot move backwards).", "4")],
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
    { name: "size", signature: "get size(): number", doc: "Number of live moving objects.", invoke: (tree) => tree.size, resultKind: "number" },
    { name: "now", signature: "get now(): number", doc: "Current reference time.", invoke: (tree) => tree.now, resultKind: "number" },
    { name: "dimensions", signature: "get dimensions(): number", doc: "Number of motion coordinates.", invoke: (tree) => tree.dimensions, resultKind: "number" },
    { name: "horizon", signature: "get horizon(): number", doc: "Prediction horizon the boxes are built for.", invoke: (tree) => tree.horizon, resultKind: "number" },
    { name: "validate", signature: "validate(): true | string", doc: "Check the registry, box containment, occupancy and equal leaf depth.", invoke: (tree) => tree.validate() },
  ],
  statics: motionStatics(),
  visualizer: {
    view: "Motion boxes at time t + horizon envelopes",
    note: "Real tree: every rectangle comes from the live `root` node's motion box re-expressed at the slice with the library's motion model. Dashed pale rectangles are the [t, t+horizon] envelopes (the conservative boxes, not data). The amber boxes are the ones a window query at t would visit; that prune set is replayed from the boxes, not recorded by the query.",
    render(host, tree) {
      const root = tprRootOf(tree);
      const view = recallView(tree, tree.now);
      const requested = Math.max(tree.now, view.time);
      const time = Number.isFinite(requested) ? requested : tree.now;
      if (tree.size === 0 || root === null) {
        renderSpatialEmpty(host, "empty TPR-tree — insert a moving object");
        return;
      }
      // TPR records are anchored at the tree's `now`; their records carry no anchor field.
      const entries = motionEntries(root, tree.now);
      const query = view.query;
      const points = entries.flatMap((entry) => {
        const at = entryPositionAt({ position: entry.box.min, velocity: entry.box.minVelocity, anchor: entry.anchor }, time);
        return [{ x: at[0] as number, y: at[1] as number }];
      });
      if (query !== undefined && query.kind !== "nearest") {
        points.push({ x: query.bounds.min[0] as number, y: query.bounds.min[1] as number });
        points.push({ x: query.bounds.max[0] as number, y: query.bounds.max[1] as number });
      }
      if (query?.point !== undefined) points.push({ x: query.point[0] as number, y: query.point[1] as number });
      const chart = createSpatialChart(host, {
        domain: paddedDomain(points),
        points,
        caption: `TPR-tree · t=${trimNumber(time)} of horizon ${trimNumber(tree.now)}–${trimNumber(tree.now + tree.horizon)} · ${tree.size} objects · height ${motionHeight(root)} · B=${MAX_ENTRIES} · ${describeMotionQuery(query)}`,
        minWidth: 620,
      });
      const hits = hitLabels(query);
      const hierarchy = drawMotionHierarchy(chart, root, {
        anchor: tree.now,
        time,
        query: query?.kind === "box" ? query.bounds : query?.kind === "during" ? query.bounds : undefined,
        envelope: { horizon: tree.horizon },
      });
      const entryDraw = drawMotionEntries(chart, entries, tree.now, time, { horizon: tree.horizon, hits });
      if (query?.kind === "box" || query?.kind === "during") {
        drawQueryBox(chart, {
          minX: query.bounds.min[0] as number,
          minY: query.bounds.min[1] as number,
          maxX: query.bounds.max[0] as number,
          maxY: query.bounds.max[1] as number,
          label: `query t=${trimNumber(query.from)}${query.kind === "during" ? `..${trimNumber(query.to)}` : ""} · ${query.hits.length} hit${query.hits.length === 1 ? "" : "s"}`,
        });
      }
      if (query?.point !== undefined) {
        chart.legend([{ label: `nearest k=${query.k ?? 1} at (${trimNumber(query.point[0] as number)}, ${trimNumber(query.point[1] as number)})`, color: "#ffb454", shape: "dot" }]);
      }
      chart.legend([
        { label: "node motion box at t (real)", color: "#8aa0ff", shape: "line" },
        { label: `[t, t+${trimNumber(tree.horizon)}] envelope (conservative)`, color: "#8aa0ff", shape: "dashed" },
        { label: "query prune / window", color: "#ffb454", shape: "dashed" },
        { label: "object at t (+ tail)", color: "#5ad48a", shape: "dot" },
      ]);
      if (hierarchy.hidden > 0) {
        chart.legend([{ label: `${hierarchy.hidden} deeper node(s) hidden at depth > 5`, color: "#ffb454", shape: "line" }]);
      }
      const skipped = hierarchy.skipped + entryDraw.skipped;
      if (skipped > 0) {
        chart.legend([
          {
            label: `${skipped} shape(s) not drawn: non-finite motion geometry at this slice`,
            color: "#ff6b6b",
            shape: "dashed",
          },
        ]);
      }
    },
    dispose(host) {
      host.replaceChildren();
    },
  },
  deriveState: (tree) => {
    const root = tprRootOf(tree);
    const entries = motionEntries(root, tree.now);
    const spread = entries.reduce((max, entry) => {
      const sx = Math.abs((entry.box.minVelocity[0] as number) - (entry.box.maxVelocity[0] as number));
      const sy = Math.abs((entry.box.minVelocity[1] as number) - (entry.box.maxVelocity[1] as number));
      return Math.max(max, sx, sy);
    }, 0);
    const query = recallQuery(tree);
    return [
      { label: "size", value: String(tree.size), hint: "live moving objects" },
      { label: "height", value: String(motionHeight(root)), hint: `capacity B=${MAX_ENTRIES} in this demo` },
      { label: "now", value: trimNumber(tree.now), hint: "reference time; queries before it are rejected" },
      { label: "horizon", value: trimNumber(tree.horizon), hint: "boxes cover [now, now+horizon]" },
      { label: "horizon end", value: trimNumber(tree.now + tree.horizon) },
      { label: "velocity spread", value: trimNumber(spread), hint: "max per-axis width growth per time unit in the drawn boxes" },
      { label: "objects at now", value: entries.slice(0, 4).map((entry) => valueLabel(entry.value)).join(", ") + (entries.length > 4 ? ", …" : "") },
      { label: "last query", value: describeMotionQuery(query), hint: query === undefined ? "searchAt / searchDuring / nearestAt" : `${query.hits.length} hit(s)` },
    ];
  },
});

/** The 16 motion-box helpers, exposed as runnable statics. */
function motionStatics(): StaticMethodDescriptor[] {
  const boxParam = motionBoxParam("box");
  const otherBoxParam = motionBoxParam(
    "other",
    "Second time-parameterized box (same shape).",
  );
  return [
    {
      name: "entryMotionBox",
      signature: "entryMotionBox(position, velocity): MotionBox",
      doc: "Build the motion box of one point object from its position and velocity.",
      params: [positionParam, velocityParam],
      invoke: (args) => entryMotionBox(readPoint(args[0], "position"), readPoint(args[1], "velocity")),
      formatResult: (value) => fmt(value),
    },
    {
      name: "positionAt",
      signature: "positionAt(position, velocity, anchor, time): Point",
      doc: "Linearly extrapolate a position from `anchor` to `time`.",
      params: [positionParam, velocityParam, anchorParam, timeParam("time", "Target time.", "4")],
      invoke: (args) =>
        positionAt(readPoint(args[0], "position"), readPoint(args[1], "velocity"), arg<number>(args, 2, "anchor"), arg<number>(args, 3, "time")),
      formatResult: (value) => fmt(value),
    },
    {
      name: "motionBoxAt",
      signature: "motionBoxAt(box, anchor, time): Bounds",
      doc: "Sides of a motion box at `time`, measured from `anchor`.",
      params: [boxParam, anchorParam, timeParam("time", "Target time.", "4")],
      invoke: (args) => motionBoxAt(readMotionBox(args[0], "box"), arg<number>(args, 1, "anchor"), arg<number>(args, 2, "time")),
      formatResult: (value) => fmt(value),
    },
    {
      name: "motionBoxAreaAt",
      signature: "motionBoxAreaAt(box, anchor, time): number",
      doc: "Hypervolume of the box at `time`.",
      params: [boxParam, anchorParam, timeParam("time", "Target time.", "4")],
      invoke: (args) => motionBoxAreaAt(readMotionBox(args[0], "box"), arg<number>(args, 1, "anchor"), arg<number>(args, 2, "time")),
      formatResult: (value) => fmt(value),
    },
    {
      name: "motionBoxEnvelope",
      signature: "motionBoxEnvelope(box, anchor, from, to): Bounds",
      doc: "Envelope of the box over [from, to]; extremes are at the endpoints because sides are linear.",
      params: [boxParam, anchorParam, timeParam("from", "Interval start.", "2"), timeParam("to", "Interval end.", "10")],
      invoke: (args) =>
        motionBoxEnvelope(
          readMotionBox(args[0], "box"),
          arg<number>(args, 1, "anchor"),
          arg<number>(args, 2, "from"),
          arg<number>(args, 3, "to"),
        ),
      formatResult: (value) => fmt(value),
    },
    {
      name: "unionMotionBoxes",
      signature: "unionMotionBoxes(boxes): MotionBox | undefined",
      doc: "Smallest motion box covering every input box.",
      params: [
        {
          name: "boxes",
          type: "MotionBox[]",
          required: true,
          kind: "json",
          default:
            '[{"min":[1,1],"max":[2,2],"minVelocity":[0,0],"maxVelocity":[1,0]},{"min":[4,1],"max":[5,3],"minVelocity":[-1,0],"maxVelocity":[0,1]}]',
          placeholder: "[{min,max,minVelocity,maxVelocity}, …]",
          description: "Array of motion boxes to union.",
        },
      ],
      invoke: (args) => {
        const raw = arg<unknown[]>(args, 0, "boxes");
        if (!Array.isArray(raw)) throw new TypeError("boxes must be an array");
        return unionMotionBoxes(raw.map((box, index) => readMotionBox(box, `boxes[${index}]`)));
      },
      formatResult: (value) => fmt(value),
    },
    {
      name: "motionBoxOverlapAt",
      signature: "motionBoxOverlapAt(a, b, anchor, time): number",
      doc: "Volume shared by two boxes at `time`; zero when they only touch.",
      params: [boxParam, otherBoxParam, anchorParam, timeParam("time", "Target time.", "4")],
      invoke: (args) =>
        motionBoxOverlapAt(
          readMotionBox(args[0], "box"),
          readMotionBox(args[1], "other"),
          arg<number>(args, 2, "anchor"),
          arg<number>(args, 3, "time"),
        ),
      formatResult: (value) => fmt(value),
    },
    {
      name: "integratedArea",
      signature: "integratedArea(box, horizon): number",
      doc: "Integral of the box volume over [anchor, anchor+horizon]; the TPR insertion score.",
      params: [boxParam, horizonParam],
      invoke: (args) => integratedArea(readMotionBox(args[0], "box"), arg<number>(args, 1, "horizon")),
      formatResult: (value) => fmt(value),
    },
    {
      name: "integratedMargin",
      signature: "integratedMargin(box, horizon): number",
      doc: "Integral of the box margin (sum of side widths) over the horizon.",
      params: [boxParam, horizonParam],
      invoke: (args) => integratedMargin(readMotionBox(args[0], "box"), arg<number>(args, 1, "horizon")),
      formatResult: (value) => fmt(value),
    },
    {
      name: "integratedOverlap",
      signature: "integratedOverlap(a, b, horizon): number",
      doc: "Simpson approximation of the overlap integral; drives the TPR* heuristics.",
      params: [boxParam, otherBoxParam, horizonParam],
      invoke: (args) =>
        integratedOverlap(readMotionBox(args[0], "box"), readMotionBox(args[1], "other"), arg<number>(args, 2, "horizon")),
      formatResult: (value) => fmt(value),
    },
    {
      name: "motionIntersectsBox",
      signature: "motionIntersectsBox(position, velocity, anchor, bounds, from, to, openEnd?): boolean",
      doc: "True when the moving point is inside the static window at some instant of [from, to].",
      params: [
        positionParam,
        velocityParam,
        anchorParam,
        moveBoundsParam,
        timeParam("from", "Interval start.", "2"),
        timeParam("to", "Interval end.", "6"),
        { name: "openEnd", type: "boolean", required: false, kind: "boolean", default: "false", description: "Exclude the closed right endpoint." },
      ],
      invoke: (args) => {
        const openEnd = optArg<boolean>(args, 6) ?? false;
        return motionIntersectsBox(
          readPoint(args[0], "position"),
          readPoint(args[1], "velocity"),
          arg<number>(args, 2, "anchor"),
          readBounds(args[3]),
          arg<number>(args, 4, "from"),
          arg<number>(args, 5, "to"),
          openEnd,
        );
      },
      resultKind: "boolean",
    },
    {
      name: "motionBoxContainsOverHorizon",
      signature: "motionBoxContainsOverHorizon(outer, inner, horizon): boolean",
      doc: "True when `outer` contains `inner` for every time in [anchor, anchor+horizon].",
      params: [boxParam, otherBoxParam, horizonParam],
      invoke: (args) =>
        motionBoxContainsOverHorizon(readMotionBox(args[0], "box"), readMotionBox(args[1], "other"), arg<number>(args, 2, "horizon")),
      resultKind: "boolean",
    },
    {
      name: "motionBoxesEqual",
      signature: "motionBoxesEqual(a, b): boolean",
      doc: "Field-by-field equality of two motion boxes.",
      params: [boxParam, otherBoxParam],
      invoke: (args) => motionBoxesEqual(readMotionBox(args[0], "box"), readMotionBox(args[1], "other")),
      resultKind: "boolean",
    },
    {
      name: "partitionMotionItems",
      signature: "partitionMotionItems(items, boxOf, maxEntries, minEntries, horizon, overlapAware): [U[], U[]]",
      doc: "The library's split: sort candidate orders, then choose the least integrated area (plus the TPR* overlap penalty). Here the items are motion boxes and `boxOf` is the identity.",
      params: [
        {
          name: "items",
          type: "MotionBox[]",
          required: true,
          kind: "json",
          default:
            '[{"min":[1,1],"max":[2,2],"minVelocity":[0,0],"maxVelocity":[1,0]},{"min":[4,1],"max":[5,3],"minVelocity":[-1,0],"maxVelocity":[0,1]},{"min":[2,5],"max":[3,6],"minVelocity":[1,0],"maxVelocity":[1,0]},{"min":[6,4],"max":[7,5],"minVelocity":[0,-1],"maxVelocity":[0,-1]}]',
          placeholder: "[…boxes…]",
          description: "Items to split (motion boxes).",
        },
        numberParam("maxEntries", "number", "Capacity B of the node being split.", { defaultValue: "3", integer: true }),
        numberParam("minEntries", "number", "Minimum occupancy m.", { defaultValue: "1", integer: true }),
        horizonParam,
        { name: "overlapAware", type: "boolean", required: false, kind: "boolean", default: "true", description: "Use the TPR* overlap penalty (true) or plain TPR area (false)." },
      ],
      invoke: (args) => {
        const raw = arg<unknown[]>(args, 0, "items");
        if (!Array.isArray(raw)) throw new TypeError("items must be an array");
        const boxes = raw.map((box, index) => readMotionBox(box, `items[${index}]`));
        const [first, second] = partitionMotionItems(
          boxes,
          (box) => box,
          arg<number>(args, 1, "maxEntries"),
          arg<number>(args, 2, "minEntries"),
          arg<number>(args, 3, "horizon"),
          optArg<boolean>(args, 4) ?? true,
        );
        const indexOf = (box: MotionBox) => boxes.indexOf(box);
        return `group A (${first.length}): [${first.map(indexOf).join(", ")}] · group B (${second.length}): [${second.map(indexOf).join(", ")}]`;
      },
      formatResult: (value) => String(value),
    },
    {
      name: "splitMinimum",
      signature: "splitMinimum(maxEntries, minEntries): number",
      doc: "Smallest group a split may produce while keeping the height logarithmic.",
      params: [
        numberParam("maxEntries", "number", "Node capacity B.", { defaultValue: "3", integer: true }),
        numberParam("minEntries", "number", "Minimum occupancy m.", { defaultValue: "1", integer: true }),
      ],
      invoke: (args) => splitMinimum(arg<number>(args, 0, "maxEntries"), arg<number>(args, 1, "minEntries")),
      resultKind: "number",
    },
    {
      name: "DEFAULT_MAX_ENTRIES",
      signature: "DEFAULT_MAX_ENTRIES: 8",
      doc: "The module's default node capacity (a constant, shown for reference).",
      invoke: () => 8,
      resultKind: "number",
    },
  ];
}
