/**
 * PHASE 7 — ThreeDRTree adapter.
 *
 * Time as a third spatial dimension: every consecutive pair of trajectory samples becomes a box
 * in (x, y, time) inside a plain 3-D R-tree (`_tree`), so this page projects the REAL node bounds
 * onto (x, time) and draws them as rectangles with the time axis running upward. The trajectories
 * are the stored samples; a query window at an instant is a vertical slice, and a query over an
 * interval is a rectangle.
 */
import { ThreeDRTree } from "@ds/spatiotemporal/index.ts";
import type { Bounds } from "@ds/spatiotemporal/index.ts";
import { arg, defineStructure } from "../../registry/types.ts";
import type { ParamDescriptor } from "../../registry/types.ts";
import {
  createSpatialChart,
  drawPolyline,
  drawQueryBox,
  drawScatter,
  renderSpatialEmpty,
  depthColor,
} from "../spatial/spatial-viz.ts";
import { mulberry32 } from "../spatial/spatial-viz.ts";
import { numberParam, trimNumber } from "../spatial/shared.ts";
import {
  boxesIntersect,
  describeMotionQuery,
  makeTrajectories,
  moveBoundsParam,
  paddedDomain,
  readBounds,
  readPoint,
  recallQuery,
  rememberQuery,
  rememberView,
  timeParam,
  trajectoriesOf,
  threeDTreeOf,
  recallView,
} from "./shared.ts";

const MAX_ENTRIES = 3;

const idParam: ParamDescriptor = {
  name: "id",
  type: "number",
  required: true,
  kind: "integer",
  default: "7",
  placeholder: "7",
  description: "Integer trajectory handle; inserting an existing id throws.",
};

const valueParam: ParamDescriptor = {
  name: "value",
  type: "T",
  required: true,
  kind: "value",
  default: '"t7"',
  placeholder: '"t7" or 42',
  description: "Value carried by the trajectory.",
};

const samplesParam: ParamDescriptor = {
  name: "samples",
  type: "Sample[]",
  required: true,
  kind: "json",
  default: '[{"time":0,"position":[1,1]},{"time":2,"position":[4,2]},{"time":4,"position":[6,5]}]',
  placeholder: '[{"time":0,"position":[1,1]}, …]',
  description: "Time-ordered samples; the library sorts them and interpolates linearly between them.",
};

interface ProjectedNode {
  bounds: Bounds;
  depth: number;
  leaf: boolean;
}

/** Read the inner 3-D R-tree's real nodes, projected to (x, time). */
function projectedNodes(tree: object): ProjectedNode[] {
  const inner = threeDTreeOf(tree);
  if (inner === null) return [];
  const root = (inner as { root?: unknown }).root;
  if (root === null || typeof root !== "object") return [];
  const out: ProjectedNode[] = [];
  const stack: Array<{ node: { bounds?: { min?: number[]; max?: number[] }; leaf?: boolean; children?: unknown[] }; depth: number }> = [
    { node: root as { bounds?: { min?: number[]; max?: number[] }; leaf?: boolean; children?: unknown[] }, depth: 0 },
  ];
  while (stack.length > 0 && out.length < 200) {
    const item = stack.pop() as { node: { bounds?: { min?: number[]; max?: number[] }; leaf?: boolean; children?: unknown[] }; depth: number };
    const bounds = item.node.bounds;
    if (bounds?.min === undefined || bounds.max === undefined) continue;
    out.push({
      bounds: {
        min: [bounds.min[0] as number, bounds.min[2] as number],
        max: [bounds.max[0] as number, bounds.max[2] as number],
      },
      depth: item.depth,
      leaf: item.node.leaf === true,
    });
    for (const child of item.node.children ?? []) {
      stack.push({ node: child as typeof item.node, depth: item.depth + 1 });
    }
  }
  return out;
}

function parseSamples(value: unknown): Array<{ time: number; position: number[] }> {
  if (!Array.isArray(value) || value.length === 0) {
    throw new TypeError("samples must be a non-empty array of {time, position}");
  }
  return value.map((sample, index) => {
    const raw = sample as { time?: unknown; position?: unknown };
    if (raw === null || typeof raw !== "object") throw new TypeError(`samples[${index}] must be an object`);
    const time = raw.time;
    if (typeof time !== "number" || !Number.isFinite(time)) throw new TypeError(`samples[${index}].time must be a finite number`);
    return { time, position: readPoint(raw.position, `samples[${index}].position`) };
  });
}

export const threeDRTree = defineStructure<ThreeDRTree<unknown>>({
  meta: {
    id: "three-d-r-tree",
    name: "ThreeDRTree",
    module: "spatiotemporal",
    phase: 7,
    family: "Space–time R-tree",
    summary:
      "An R-tree in which time is just another coordinate: each trajectory segment becomes a 3-D box in (space, time), and a query is a spatial rectangle crossed with a time interval.",
    useCases:
      "The 3-D R-tree fits trajectory data that cannot be reduced to constant velocity — GPS traces that turn, parcel scans through hubs, vessel tracks, and clickstreams with wall-clock stamps. Because time is indexed like space, a time-slice query, a time-interval query and a spatial window are all the same rectangle-intersection operation, which is what makes it popular in trajectory databases and spatio-temporal warehouses. The trade-off is against the TPR-tree: TPR predicts the future from a velocity and answers future-instant queries without touching the data, while this index stores the polyline and therefore answers only the times that were sampled; on the other hand it needs no velocity model and handles arbitrary turns. It is also simpler than a historical R-tree, but it cannot answer as-of queries about a version of the data that has since been edited.",
    complexity: [
      { operation: "insert", bound: "O(s log n) average", note: "s samples become s−1 (or 1) segment boxes in the 3-D R-tree" },
      { operation: "delete", bound: "O(s log n) average", note: "removes every segment box of the trajectory" },
      { operation: "searchAt", bound: "O(log n + k) average, O(n) worst", note: "box query with a degenerate time side, then exact interpolation tests" },
      { operation: "searchDuring", bound: "O(log n + k) average", note: "one 3-D box query over space × time, exact segment test per candidate" },
      { operation: "trajectory", bound: "O(s)", note: "defensive copy of the stored samples" },
      { operation: "validate / size / dimensions", bound: "O(n·s) / O(1)" },
    ],
    caveats: [
      "No position is defined before the first sample or after the last; the index does not extrapolate. A time-slice query outside a trajectory's sampled range misses it.",
      "A segment is a box in (space, time) that contains the whole bounding box of the two endpoints, so a trajectory that doubles back produces overlapping segment boxes and more false candidates; each is then tested exactly.",
      "Time is unscaled: one unit of time is one unit of the time axis. If time and space have very different units, the R-tree's boxes are skewed and pruning suffers — rescale before indexing.",
      "The drawing projects (x, time) because the demo is 2-D in space; the y coordinate is not shown, so two trajectories can look identical while differing in y.",
      "The page's query rectangle is the spatial window crossed with [from, to]; searchAt draws a single time slice instead.",
    ],
    tags: ["spatiotemporal", "trajectory", "3d r-tree", "space-time", "interpolation", "gps"],
  },
  factory: {
    create(ctx) {
      const tree = new ThreeDRTree<unknown>({
        dimensions: 2,
        maxEntries: MAX_ENTRIES,
      });
      const rand = mulberry32(ctx.seed);
      for (const trajectory of makeTrajectories(rand)) {
        tree.insert(trajectory.id, trajectory.value, trajectory.samples);
      }
      rememberView(tree, { time: 2 });
      return tree;
    },
    initialState:
      "6 trajectories of three samples each over t=0..4, split into segment boxes in a capacity-3 3-D R-tree; the (x, time) projection is drawn.",
  },
  methods: [
    {
      name: "insert",
      signature: "insert(id, value, samples): void",
      doc: "Store a trajectory as consecutive segment boxes in (space, time).",
      params: [idParam, valueParam, samplesParam],
      invoke: (tree, args) => {
        const result = tree.insert(arg<number>(args, 0, "id"), args[1], parseSamples(args[2]));
        rememberQuery(tree, undefined, 0);
        return result;
      },
      resultKind: "void",
      mutates: true,
    },
    {
      name: "delete",
      signature: "delete(id: number): boolean",
      doc: "Remove every segment box belonging to a trajectory.",
      params: [idParam],
      invoke: (tree, args) => {
        const result = tree.delete(arg<number>(args, 0, "id"));
        rememberQuery(tree, undefined, 0);
        return result;
      },
      resultKind: "boolean",
      mutates: true,
    },
    {
      name: "searchAt",
      signature: "searchAt(bounds, time): T[]",
      doc: "Trajectories inside the spatial window exactly at `time`; empty when the time is outside the sampled range.",
      params: [moveBoundsParam, timeParam("time", "Query instant.", "2")],
      invoke: (tree, args) => {
        const bounds = readBounds(args[0]);
        const time = arg<number>(args, 1, "time");
        const hits = tree.searchAt(bounds, time);
        const query = { kind: "box" as const, bounds, from: time, to: time, hits };
        rememberQuery(tree, query, 0);
        rememberView(tree, { time, query });
        return hits;
      },
      resultKind: "list",
    },
    {
      name: "searchDuring",
      signature: "searchDuring(bounds, from, to): T[]",
      doc: "Trajectories inside the window at some instant of [from, to].",
      params: [
        moveBoundsParam,
        timeParam("from", "Interval start.", "0"),
        timeParam("to", "Interval end.", "4"),
      ],
      invoke: (tree, args) => {
        const bounds = readBounds(args[0]);
        const from = arg<number>(args, 1, "from");
        const to = arg<number>(args, 2, "to");
        const hits = tree.searchDuring(bounds, from, to);
        const query = { kind: "during" as const, bounds, from, to, hits };
        rememberQuery(tree, query, 0);
        rememberView(tree, { time: from, query });
        return hits;
      },
      resultKind: "list",
    },
    {
      name: "trajectory",
      signature: "trajectory(id): Sample[] | undefined",
      doc: "Defensive copy of the stored samples of one trajectory.",
      params: [idParam],
      invoke: (tree, args) => tree.trajectory(arg<number>(args, 0, "id")),
      resultKind: "json",
    },
    { name: "size", signature: "get size(): number", doc: "Number of stored trajectories.", invoke: (tree) => tree.size, resultKind: "number" },
    { name: "dimensions", signature: "get dimensions(): number", doc: "Spatial coordinate count (the tree itself is one dimension larger).", invoke: (tree) => tree.dimensions, resultKind: "number" },
    { name: "validate", signature: "validate(): true | string", doc: "Check samples, segment boxes and the inner R-tree.", invoke: (tree) => tree.validate() },
  ],
  statics: [],
  visualizer: {
    view: "Space–time projection (x, time) of the 3-D R-tree",
    note: "Real node boxes: `_tree` is a 3-D R-tree, and each rectangle here is a node's (x, time) extent read from it. The y coordinate is projected away. Query rectangle = spatial window × [from, to]; a searchAt slice is drawn as a horizontal line.",
    render(host, tree) {
      const view = recallView(tree, 2);
      const time = view.time;
      const query = view.query;
      const trajectories = trajectoriesOf(tree);
      if (tree.size === 0 || trajectories.length === 0) {
        renderSpatialEmpty(host, "no trajectories — insert a sample polyline");
        return;
      }
      const points: Array<{ x: number; y: number }> = [];
      for (const trajectory of trajectories) {
        for (const sample of trajectory.samples) points.push({ x: sample.position[0] as number, y: sample.time });
      }
      if (query !== undefined && query.kind !== "nearest") {
        points.push({ x: query.bounds.min[0] as number, y: query.from });
        points.push({ x: query.bounds.max[0] as number, y: query.to });
      }
      const chart = createSpatialChart(host, {
        domain: paddedDomain(points),
        points: points.map((point) => ({ x: point.x, y: point.y })),
        caption: `3-D R-tree (space × time) · ${tree.size} trajectories · ${projectedNodes(tree).length} node boxes in the (x, time) projection · slice t=${trimNumber(time)} · ${describeMotionQuery(query)}`,
        minWidth: 640,
      });
      const nodes = projectedNodes(tree);
      const layer = chart.layer("partition");
      for (const node of [...nodes].sort((a, b) => b.depth - a.depth)) {
        if (node.depth > 4) continue;
        const intersects = query !== undefined && query.kind !== "nearest" && boxesIntersect(node.bounds, query.bounds);
        const x = chart.toX(node.bounds.min[0] as number);
        const y = chart.toY(node.bounds.max[1] as number);
        const width = Math.max(1, chart.toX(node.bounds.max[0] as number) - x);
        const height = Math.max(1, chart.toY(node.bounds.min[1] as number) - y);
        const rect = document.createElementNS("http://www.w3.org/2000/svg", "rect");
        rect.setAttribute("x", String(x));
        rect.setAttribute("y", String(y));
        rect.setAttribute("width", String(width));
        rect.setAttribute("height", String(height));
        rect.setAttribute("fill", intersects ? "rgba(255,180,84,0.10)" : "none");
        rect.setAttribute("stroke", intersects ? "#ffb454" : depthColor(node.depth));
        rect.setAttribute("stroke-opacity", String(intersects ? 0.95 : 0.5));
        rect.setAttribute("stroke-width", String(intersects ? 2 : 1));
        if (!node.leaf) rect.setAttribute("stroke-dasharray", "5 3");
        layer.append(rect);
      }
      const hits = new Set((query?.hits ?? []).map((value) => String(value)));
      for (const trajectory of trajectories) {
        const hit = hits.has(String(trajectory.value));
        drawPolyline(chart, {
          points: trajectory.samples.map((sample) => ({ x: sample.position[0] as number, y: sample.time })),
          tone: hit ? "good" : "normal",
          dashed: false,
          opacity: hit ? 1 : 0.55,
          label: hit ? `${String(trajectory.value)}` : undefined,
        });
      }
      for (const trajectory of trajectories) {
        const first = trajectory.samples[0];
        if (first !== undefined) {
          drawScatter(chart, [{
            x: first.position[0] as number,
            y: first.time,
            label: String(trajectory.value),
            tone: hits.has(String(trajectory.value)) ? "good" : "dim",
            radius: 3,
          }]);
        }
      }
      if (query !== undefined && query.kind === "during") {
        drawQueryBox(chart, {
          minX: query.bounds.min[0] as number,
          minY: query.from,
          maxX: query.bounds.max[0] as number,
          maxY: query.to,
          label: `${query.hits.length} trajectory hit${query.hits.length === 1 ? "" : "s"}`,
        });
      }
      if (query !== undefined && query.kind === "box") {
        drawPolyline(chart, {
          points: [
            { x: query.bounds.min[0] as number, y: query.from },
            { x: query.bounds.max[0] as number, y: query.from },
          ],
          tone: "hot",
          dashed: false,
          label: `slice t=${trimNumber(query.from)} · ${query.hits.length} hit${query.hits.length === 1 ? "" : "s"}`,
        });
      }
      chart.legend([
        { label: "node box in (x, time), real", color: "#8aa0ff", shape: "line" },
        { label: "trajectory samples (y projected away)", color: "#93a1b1", shape: "line" },
        { label: "query window / slice", color: "#ffb454", shape: "dashed" },
        { label: "returned trajectory", color: "#5ad48a", shape: "dot" },
      ]);
    },
    dispose(host) {
      host.replaceChildren();
    },
  },
  deriveState: (tree) => {
    const nodes = projectedNodes(tree);
    const trajectories = trajectoriesOf(tree);
    const times = trajectories.flatMap((trajectory) => trajectory.samples.map((sample) => sample.time));
    const segments = trajectories.reduce((total, trajectory) => total + trajectory.boxes.length, 0);
    const query = recallQuery(tree);
    return [
      { label: "size", value: String(tree.size), hint: "trajectories" },
      { label: "segments", value: String(segments), hint: "3-D boxes stored in the inner R-tree" },
      { label: "node boxes", value: String(nodes.length), hint: `capacity B=${MAX_ENTRIES}` },
      { label: "time range", value: times.length === 0 ? "—" : `${trimNumber(Math.min(...times))} … ${trimNumber(Math.max(...times))}` },
      { label: "dimensions", value: `${tree.dimensions} spatial + 1 time`, hint: "time is indexed like a spatial axis" },
      { label: "last query", value: describeMotionQuery(query) },
    ];
  },
});
