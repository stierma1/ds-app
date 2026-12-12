/**
 * PHASE 7 — kinetic convex hull adapter (id `kinetic-convex-hull`).
 *
 * Moving points in the plane; the maintained attribute is the counter-clockwise hull at
 * `now`. Each hull edge carries a certificate against every other point, and consecutive
 * hull triples carry convexity certificates. When one fails the reference implementation
 * recomputes the hull at the event time and rebuilds its certificates — that is stated in
 * the note and the caveats rather than dressed up as an O(log² n) tournament update.
 */
import { KineticConvexHull } from "@ds/kinetic/index.ts";
import { arg, defineStructure } from "../../registry/types.ts";
import type { StructureVisualizer } from "../../registry/types.ts";
import {
  addTimeControls,
  box,
  circle,
  drawTimeline,
  formatTime,
  idParam,
  itemsOf,
  labelOfValue,
  line,
  positionOf,
  setCaption,
  svgEl,
  svgRoot,
  text,
  theme,
  timeParam,
  timeSnapshot,
  trajectoryParam,
  valueParam,
  viewOf,
} from "./shared.ts";

type Hull = KineticConvexHull<string>;

const memory = new WeakMap<object, { kind: string; detail: string }>();

function detailText(instance: Hull): string {
  const note = memory.get(instance);
  return note === undefined ? "no operation yet" : `${note.kind}(${note.detail})`;
}

const visualizer: StructureVisualizer<Hull> = {
  view: "Moving points + hull at time t",
  note:
    "Points, the hull polygon and the certificate count come from the live structure. The hull is rebuilt from scratch whenever a certificate fails (O(nh) certificates), so the drawing shows a real, exact hull rather than a tournament-maintained one.",
  render(host, instance, ctx) {
    const view = viewOf<string>(instance);
    const items = itemsOf<string>(instance);
    const hull = instance.hull();
    const hullSet = new Set(hull);
    const now = instance.now;
    const next = instance.nextEventTime();
    const width = 860;
    const height = 470;
    const svg = svgRoot(host, width, height, { minWidth: width });
    setCaption(
      host,
      `t = ${now.toFixed(3)} · hull ${hull.map((id) => labelOfValue(items.find((item) => item.id === id)?.value ?? id)).join(" → ") || "(empty)"} · next event ${formatTime(next)} · ${instance.processedEvents} processed`,
    );

    text(svg, 20, 22, "kinetic convex hull — exact hull at t", { anchor: "start", size: 11, weight: 600 });
    text(svg, 20, 40, "an edge certificate fails when another point crosses that hull edge; the hull is then rebuilt at the event time", {
      anchor: "start",
      size: 10,
      color: theme.muted,
    });

    const positions = items.map((item) => ({
      id: item.id,
      label: labelOfValue(item.value),
      x: positionOf(item, 0, now),
      y: positionOf(item, 1, now),
    }));
    const xs = positions.map((point) => point.x);
    const ys = positions.map((point) => point.y);
    const minX = Math.min(...xs, -1) - 1;
    const maxX = Math.max(...xs, 1) + 1;
    const minY = Math.min(...ys, -1) - 1;
    const maxY = Math.max(...ys, 1) + 1;
    const plotLeft = 54;
    const plotRight = width - 34;
    const plotTop = 60;
    const plotBottom = 380;
    const toX = (value: number): number => plotLeft + ((value - minX) / Math.max(maxX - minX, 1e-9)) * (plotRight - plotLeft);
    const toY = (value: number): number => plotBottom - ((value - minY) / Math.max(maxY - minY, 1e-9)) * (plotBottom - plotTop);

    for (let tick = Math.ceil(minX); tick <= Math.floor(maxX); tick++) {
      line(svg, toX(tick), plotTop, toX(tick), plotBottom, { stroke: theme.grid });
      text(svg, toX(tick), plotBottom + 14, String(tick), { size: 8, color: theme.faint });
    }
    for (let tick = Math.ceil(minY); tick <= Math.floor(maxY); tick++) {
      line(svg, plotLeft, toY(tick), plotRight, toY(tick), { stroke: theme.grid });
      text(svg, plotLeft - 10, toY(tick), String(tick), { size: 8, color: theme.faint, anchor: "end" });
    }

    // Hull polygon in its maintained (counter-clockwise) order.
    if (hull.length >= 3) {
      const points = hull.map((id) => {
        const found = positions.find((point) => point.id === id);
        return found === undefined ? "0,0" : `${toX(found.x).toFixed(1)},${toY(found.y).toFixed(1)}`;
      });
      const polygon = svgEl("polygon", {
        points: points.join(" "),
        fill: theme.accentSoft,
        stroke: theme.accent,
        "stroke-width": 1.6,
      });
      svg.append(polygon);
    } else if (hull.length === 2) {
      const first = positions.find((point) => point.id === hull[0]);
      const second = positions.find((point) => point.id === hull[1]);
      if (first !== undefined && second !== undefined) {
        line(svg, toX(first.x), toY(first.y), toX(second.x), toY(second.y), { stroke: theme.accent, width: 2 });
      }
    }

    for (const point of positions) {
      const isHull = hullSet.has(point.id);
      circle(svg, toX(point.x), toY(point.y), isHull ? 9 : 6, {
        fill: isHull ? theme.hotSoft : theme.node,
        stroke: isHull ? theme.hot : theme.nodeStroke,
        width: isHull ? 1.8 : 1.2,
      });
      text(svg, toX(point.x), toY(point.y) - 14, point.label, { size: 10, weight: isHull ? 600 : 400 });
    }

    text(svg, 20, plotBottom + 40, `${hull.length} hull vertices · ${instance.pendingEvents} pending certificates · degree ${view._degree}`, {
      anchor: "start",
      size: 10,
      color: theme.muted,
    });
    box(svg, 20, plotBottom + 52, width - 40, 0, {});
    drawTimeline(svg, 60, plotBottom + 70, width - 120, now, next, Number.isFinite(next) ? [{ time: next, label: "next", kind: "next" }] : []);

    addTimeControls(host, instance, now, next, () => visualizer.render(host, instance, ctx));
  },
};

const SEED = [
  { label: "A", x: 0, y: 0, vx: 0.55, vy: 0.2 },
  { label: "B", x: 6, y: 0, vx: -0.15, vy: 0.5 },
  { label: "C", x: 7, y: 5, vx: -0.5, vy: -0.3 },
  { label: "D", x: 3, y: 7, vx: 0.2, vy: -0.6 },
  { label: "E", x: -1, y: 4, vx: 0.6, vy: 0.1 },
  { label: "F", x: 3, y: 3, vx: 0.1, vy: 0.1 },
  { label: "G", x: 5, y: 3.5, vx: -0.4, vy: 0.3 },
];

export const kineticConvexHull = defineStructure<Hull>({
  meta: {
    id: "kinetic-convex-hull",
    name: "KineticConvexHull",
    module: "kinetic",
    phase: 7,
    family: "Kinetic 2-D convex hull",
    summary:
      "Maintains the convex hull of points moving along polynomial trajectories: hull-edge and convexity certificates predict exactly when the hull changes, and each failure rebuilds the hull at that event time.",
    useCases:
      "Kinetic hulls are used where a boundary must stay correct while objects move: crowd and traffic simulation (the footprint of a moving group), robot swarms and collision prediction (the supporting edges tell you which agents can collide first), moving-target tracking in radar or sensor fusion, and screen-space culling of animated point sets. Predicting the next hull event lets a simulation skip frames and still catch every change, instead of recomputing a hull per tick. Against the fully optimized kinetic hull (a tournament over hull edges with O(log² n) updates) this reference implementation keeps O(nh) certificates and recomputes on failure, which is exact but more expensive per event — the trade-off is implementation simplicity and correctness for arbitrary polynomial motion.",
    complexity: [
      { operation: "insert / delete", bound: "O(nh)", note: "rebuilds the hull and all certificates" },
      { operation: "hull", bound: "O(h)", note: "canonical counter-clockwise vertex list at now" },
      { operation: "advance(t)", bound: "O(k · nh)", note: "k certificate failures, each followed by a rebuild" },
      { operation: "nextEventTime", bound: "O(1)", note: "earliest scheduled certificate" },
      { operation: "certificate count", bound: "O(nh)", note: "every hull edge against every point, plus convexity triples" },
      { operation: "space", bound: "O(n + nh)", note: "point registry plus the certificate queue" },
    ],
    caveats: [
      "The hull is only valid at `now`; the next certificate failure invalidates it until advance(t) rebuilds it.",
      "This is the exact reference variant: O(nh) certificates and a full rebuild per event, not the O(log² n) tournament update described in the papers.",
      "Requires dimensions: 2 and points with polynomial trajectories of the configured degree; coincident points are ordered by id for a stable right-limit hull.",
      "Numerical event times are exact right-limit sign changes of polynomial certificates; nearly tangent motion can cluster events and is treated conservatively.",
    ],
    tags: ["kinetic", "convex-hull", "certificates", "geometry", "time"],
  },
  factory: {
    create() {
      const hull = new KineticConvexHull<string>({ dimensions: 2, degree: 1 });
      for (const point of SEED) hull.insert(point.label, [[point.x, point.vx], [point.y, point.vy]]);
      return hull;
    },
    initialState: "Seven moving points A–G around a hexagon with interior points F and G; t starts at 0.",
  },
  methods: [
    {
      name: "insert",
      signature: "insert(value: string, trajectory: [[number, number], [number, number]]): number",
      doc: "Add a moving 2-D point and rebuild the hull and its certificates.",
      params: [valueParam(), trajectoryParam("trajectory", 2)],
      invoke: (hull, args) => {
        const id = hull.insert(arg<string>(args, 0, "value"), arg<number[][]>(args, 1, "trajectory") as unknown as number[][]);
        memory.set(hull, { kind: "insert", detail: `id ${id}` });
        return id;
      },
      resultKind: "number",
      mutates: true,
    },
    {
      name: "delete",
      signature: "delete(id: number): boolean",
      doc: "Remove a point and rebuild the hull.",
      params: [idParam()],
      invoke: (hull, args) => {
        const id = arg<number>(args, 0, "id");
        const removed = hull.delete(id);
        memory.set(hull, { kind: "delete", detail: `id ${id}` });
        return removed;
      },
      resultKind: "boolean",
      mutates: true,
    },
    {
      name: "setTrajectory",
      signature: "setTrajectory(id: number, trajectory: [[number, number], [number, number]]): void",
      doc: "Change a point's motion at the current time and rebuild the certificates.",
      params: [idParam("id", "Object handle returned by insert.", "1"), trajectoryParam("trajectory", 2)],
      invoke: (hull, args) => {
        const id = arg<number>(args, 0, "id");
        hull.setTrajectory(id, arg<number[][]>(args, 1, "trajectory") as unknown as number[][]);
        memory.set(hull, { kind: "setTrajectory", detail: `id ${id}` });
      },
      resultKind: "void",
      mutates: true,
    },
    {
      name: "advance",
      signature: "advance(t: number): number",
      doc: "Process every hull certificate failure in (now, t].",
      params: [timeParam()],
      invoke: (hull, args) => {
        const target = arg<number>(args, 0, "t");
        const applied = hull.advance(target);
        memory.set(hull, { kind: "advance", detail: `${target} → ${applied} hull events` });
        return applied;
      },
      resultKind: "number",
      mutates: true,
    },
    {
      name: "nextEventTime",
      signature: "nextEventTime(): number",
      doc: "Earliest certificate failure, or Infinity.",
      invoke: (hull) => hull.nextEventTime(),
      resultKind: "number",
    },
    {
      name: "hull",
      signature: "hull(): number[]",
      doc: "Hull vertex ids in counter-clockwise order at the current time.",
      invoke: (hull) => hull.hull(),
      resultKind: "list",
    },
    {
      name: "positionAt",
      signature: "positionAt(id: number, t: number): number[]",
      doc: "Evaluate the point's (x, y) at any time.",
      params: [idParam("id", "Object handle returned by insert.", "1"), timeParam("t")],
      invoke: (hull, args) => hull.positionAt(arg<number>(args, 0, "id"), arg<number>(args, 1, "t")),
      resultKind: "list",
    },
    {
      name: "size",
      signature: "size: number",
      doc: "Number of live points.",
      invoke: (hull) => hull.size,
      resultKind: "number",
    },
    {
      name: "pendingEvents",
      signature: "pendingEvents: number",
      doc: "Number of certificates with a finite scheduled failure.",
      invoke: (hull) => hull.pendingEvents,
      resultKind: "number",
    },
    {
      name: "processedEvents",
      signature: "processedEvents: number",
      doc: "Certificate failures applied since construction.",
      invoke: (hull) => hull.processedEvents,
      resultKind: "number",
    },
    {
      name: "validate",
      signature: "validate(): true | string",
      doc: "Recompute the hull at now and check every certificate.",
      invoke: (hull) => hull.validate(),
      resultKind: "boolean",
    },
  ],
  visualizer,
  deriveState(instance) {
    return [
      { label: "points", value: String(instance.size) },
      ...timeSnapshot(instance),
      { label: "hull vertices", value: String(instance.hull().length) },
      { label: "last op", value: detailText(instance) },
    ];
  },
});
