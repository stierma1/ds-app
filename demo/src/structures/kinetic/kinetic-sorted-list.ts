/**
 * PHASE 7 — kinetic sorted list adapter (id `kinetic-sorted-list`).
 *
 * Points move on a line; each adjacent pair carries a certificate that the left one stays at
 * or before the right one. The drawing maps the real `order()` to a number line at `now`,
 * labels every adjacent pair with its recomputed crossing time, and marks the structure's
 * next event. Advancing past an event swaps exactly that pair.
 */
import { KineticSortedList } from "@ds/kinetic/index.ts";
import { arg, defineStructure } from "../../registry/types.ts";
import type { StructureVisualizer } from "../../registry/types.ts";
import {
  addTimeControls,
  box,
  circle,
  crossingTime,
  drawTimeline,
  formatTime,
  idParam,
  itemsOf,
  labelOfValue,
  line,
  positionOf,
  setCaption,
  svgRoot,
  text,
  theme,
  timeParam,
  timeSnapshot,
  trajectoryParam,
  valueParam,
  viewOf,
} from "./shared.ts";

type Sorted = KineticSortedList<string>;

const memory = new WeakMap<object, { kind: string; detail: string }>();

function detailText(instance: Sorted): string {
  const note = memory.get(instance);
  return note === undefined ? "no operation yet" : `${note.kind}(${note.detail})`;
}

const visualizer: StructureVisualizer<Sorted> = {
  view: "Number line at time t + adjacent certificates",
  note:
    "Order is the real `order()` array. The crossing times between adjacent points are recomputed from the linear trajectories; the orange marker is the structure's own nextEventTime(). Reading the order past that time would be stale.",
  render(host, instance, ctx) {
    const view = viewOf<string>(instance);
    const items = new Map(itemsOf<string>(instance).map((item) => [item.id, item]));
    const order = instance.order();
    const now = instance.now;
    const next = instance.nextEventTime();
    const width = 880;
    const height = 340;
    const svg = svgRoot(host, width, height, { minWidth: width });
    setCaption(
      host,
      `t = ${now.toFixed(3)} · sorted order ${order.map((id) => labelOfValue(items.get(id)?.value ?? id)).join(" < ") || "(empty)"} · next event ${formatTime(next)} · ${instance.processedEvents} processed`,
    );

    text(svg, 20, 22, "kinetic sorted list — position at t", { anchor: "start", size: 11, weight: 600 });
    text(svg, 20, 40, "each adjacent pair is a certificate; the pair with the earliest failure is the next event", {
      anchor: "start",
      size: 10,
      color: theme.muted,
    });

    const positions = order.map((id) => {
      const item = items.get(id);
      return { id, x: item === undefined ? 0 : positionOf(item, 0, now) };
    });
    const values = positions.map((entry) => entry.x);
    const min = Math.min(...values, 0) - 1;
    const max = Math.max(...values, 1) + 1;
    const span = Math.max(max - min, 1e-9);
    const toX = (value: number): number => 60 + ((value - min) / span) * (width - 120);
    const axisY = 170;

    line(svg, 40, axisY, width - 40, axisY, { stroke: theme.line, width: 1.6 });
    for (let tick = Math.ceil(min); tick <= Math.floor(max); tick++) {
      line(svg, toX(tick), axisY - 5, toX(tick), axisY + 5, { stroke: theme.faint });
      text(svg, toX(tick), axisY + 20, String(tick), { size: 9, color: theme.faint });
    }

    // Neighbour links with their certificate times.
    for (let index = 0; index + 1 < positions.length; index++) {
      const left = positions[index] as { id: number; x: number };
      const right = positions[index + 1] as { id: number; x: number };
      const leftItem = items.get(left.id);
      const rightItem = items.get(right.id);
      const due = leftItem !== undefined && rightItem !== undefined
        ? crossingTime(leftItem.trajectories[0] ?? [], rightItem.trajectories[0] ?? [], now)
        : Number.POSITIVE_INFINITY;
      const x1 = toX(left.x);
      const x2 = toX(right.x);
      const same = Math.abs(x1 - x2) < 26;
      box(svg, Math.min(x1, x2) - 4, axisY - 34, Math.abs(x2 - x1) + 8, 22, {
        fill: Number.isFinite(due) ? theme.hotSoft : theme.goodSoft,
        stroke: Number.isFinite(due) ? theme.hot : theme.good,
        rx: 3,
      });
      text(svg, (x1 + x2) / 2, axisY - 23, Number.isFinite(due) ? `${due.toFixed(2)}` : "never", {
        size: 8,
        color: theme.text,
      });
      if (same) text(svg, (x1 + x2) / 2, axisY - 48, "tie now", { size: 8, color: theme.muted });
    }

    for (const point of positions) {
      const item = items.get(point.id);
      const isNext = Number.isFinite(next) && point.id === order[0];
      circle(svg, toX(point.x), axisY, 16, {
        fill: isNext ? theme.accentSoft : theme.node,
        stroke: isNext ? theme.accent : theme.nodeStroke,
      });
      text(svg, toX(point.x), axisY - 26, labelOfValue(item?.value ?? point.id), { size: 10, weight: 600 });
      text(svg, toX(point.x), axisY + 38, `${point.x.toFixed(2)}`, { size: 9, color: theme.muted });
      text(svg, toX(point.x), axisY + 54, `#${point.id}`, { size: 8, color: theme.faint });
    }

    const marks: Array<{ time: number; label: string; kind: "next" | "pair" }> = [];
    if (Number.isFinite(next)) marks.push({ time: next, label: "next", kind: "next" });
    for (let index = 0; index + 1 < positions.length; index++) {
      const left = positions[index] as { id: number; x: number };
      const right = positions[index + 1] as { id: number; x: number };
      const leftItem = items.get(left.id);
      const rightItem = items.get(right.id);
      if (leftItem === undefined || rightItem === undefined) continue;
      const due = crossingTime(leftItem.trajectories[0] ?? [], rightItem.trajectories[0] ?? [], now);
      if (Number.isFinite(due)) marks.push({ time: due, label: `${leftItem.id}/${rightItem.id}`, kind: "pair" });
    }
    drawTimeline(svg, 60, 250, width - 120, now, next, marks);

    text(svg, 20, height - 16, `${order.length} objects · degree ${view._degree} · right-limit ties by lowest non-zero derivative, then id`, {
      anchor: "start",
      size: 9,
      color: theme.faint,
    });

    addTimeControls(host, instance, now, next, () => visualizer.render(host, instance, ctx));
  },
};

const SEED = [
  { label: "A", x: 1, v: 0.6 },
  { label: "B", x: 3, v: -0.45 },
  { label: "C", x: 5, v: 0.2 },
  { label: "D", x: 7, v: -0.75 },
  { label: "E", x: 9, v: 0.5 },
  { label: "F", x: 11, v: -0.3 },
];

export const kineticSortedList = defineStructure<Sorted>({
  meta: {
    id: "kinetic-sorted-list",
    name: "KineticSortedList",
    module: "kinetic",
    phase: 7,
    family: "Kinetic adjacent-pair ordering",
    summary:
      "A sorted list over objects whose positions are polynomial functions of time: each adjacent pair carries a certificate giving the instant it would cross, and the earliest failure swaps exactly that pair.",
    useCases:
      "Kinetic sorted lists fit problems where an ordering of continuously moving values must be maintained exactly: sweeping a laser or sweep-line through moving points, tracking the left-to-right order of vehicles on a road for collision warnings, ordering live sensor readings by proximity, and maintaining a schedule whose keys drift linearly. Because a crossing is a known event, the list advances in O(1) certificate updates per swap instead of re-sorting at every tick. Against recomputing the order from scratch at each timestamp, the kinetic version is dramatically cheaper when crossings are rare, but it is only valid until `nextEventTime()`; reading a stale order is the classic bug. Against a kinetic heap, the list gives full order rather than just the extreme, at the cost of O(n) insertion (array shifting).",
    complexity: [
      { operation: "insert", bound: "O(n)", note: "binary search plus array shift; O(1) certificate updates" },
      { operation: "delete", bound: "O(n)", note: "shift and reschedule neighbours" },
      { operation: "order", bound: "O(n)", note: "copy of the maintained order at now" },
      { operation: "advance(t)", bound: "O(k + 1)", note: "k adjacent swaps, each O(1) certificate work" },
      { operation: "nextEventTime", bound: "O(1)", note: "earliest adjacent certificate" },
      { operation: "certificate count", bound: "O(n)", note: "one per adjacent pair; a swap touches at most three" },
      { operation: "space", bound: "O(n)", note: "order array, position map, certificate queue" },
    ],
    caveats: [
      "The order is only valid at `now`: after the next certificate failure the list is stale until advance(t) processes it.",
      "Array insertion/deletion is O(n) despite the O(1) certificate updates — this is a list, not a balanced tree.",
      "Ties are resolved in the right-limit sense: equal positions are ordered by the lowest non-zero derivative, then by ascending id, so identical trajectories never swap.",
      "Trajectories are linear by default (degree 1); higher-degree motion needs a larger configured degree and makes certificate roots correspondingly more expensive.",
    ],
    tags: ["kinetic", "sorted-list", "certificates", "time", "sweep"],
  },
  factory: {
    create() {
      const list = new KineticSortedList<string>({ dimensions: 1, degree: 1 });
      for (const item of SEED) list.insert(item.label, [[item.x, item.v]]);
      return list;
    },
    initialState: "Six points A–F on a line at x = 1…11 with mixed velocities; t starts at 0.",
  },
  methods: [
    {
      name: "insert",
      signature: "insert(value: string, trajectory: [[number, number]]): number",
      doc: "Insert an object at its current position and schedule its two new neighbour certificates.",
      params: [valueParam(), trajectoryParam("trajectory", 1)],
      invoke: (list, args) => {
        const id = list.insert(arg<string>(args, 0, "value"), arg<number[][]>(args, 1, "trajectory") as unknown as number[][]);
        memory.set(list, { kind: "insert", detail: `id ${id}` });
        return id;
      },
      resultKind: "number",
      mutates: true,
    },
    {
      name: "delete",
      signature: "delete(id: number): boolean",
      doc: "Remove an object and join its neighbours under a new certificate.",
      params: [idParam()],
      invoke: (list, args) => {
        const id = arg<number>(args, 0, "id");
        const removed = list.delete(id);
        memory.set(list, { kind: "delete", detail: `id ${id}` });
        return removed;
      },
      resultKind: "boolean",
      mutates: true,
    },
    {
      name: "setTrajectory",
      signature: "setTrajectory(id: number, trajectory: [[number, number]]): void",
      doc: "Change an object's motion at the current time and re-place it in the order.",
      params: [idParam("id", "Object handle returned by insert.", "1"), trajectoryParam("trajectory", 1)],
      invoke: (list, args) => {
        const id = arg<number>(args, 0, "id");
        list.setTrajectory(id, arg<number[][]>(args, 1, "trajectory") as unknown as number[][]);
        memory.set(list, { kind: "setTrajectory", detail: `id ${id}` });
      },
      resultKind: "void",
      mutates: true,
    },
    {
      name: "advance",
      signature: "advance(t: number): number",
      doc: "Apply every crossing in (now, t] and return the number of swaps.",
      params: [timeParam()],
      invoke: (list, args) => {
        const target = arg<number>(args, 0, "t");
        const applied = list.advance(target);
        memory.set(list, { kind: "advance", detail: `${target} → ${applied} swaps` });
        return applied;
      },
      resultKind: "number",
      mutates: true,
    },
    {
      name: "nextEventTime",
      signature: "nextEventTime(): number",
      doc: "Time of the earliest adjacent crossing, or Infinity.",
      invoke: (list) => list.nextEventTime(),
      resultKind: "number",
    },
    {
      name: "order",
      signature: "order(): number[]",
      doc: "Ids in maintained left-to-right order at the current time.",
      invoke: (list) => list.order(),
      resultKind: "list",
    },
    {
      name: "positionAt",
      signature: "positionAt(id: number, t: number): number[]",
      doc: "Evaluate an object's trajectory at any time.",
      params: [idParam("id", "Object handle returned by insert.", "1"), timeParam("t")],
      invoke: (list, args) => list.positionAt(arg<number>(args, 0, "id"), arg<number>(args, 1, "t")),
      resultKind: "list",
    },
    {
      name: "size",
      signature: "size: number",
      doc: "Number of live objects.",
      invoke: (list) => list.size,
      resultKind: "number",
    },
    {
      name: "pendingEvents",
      signature: "pendingEvents: number",
      doc: "Number of adjacent certificates with a finite failure time.",
      invoke: (list) => list.pendingEvents,
      resultKind: "number",
    },
    {
      name: "processedEvents",
      signature: "processedEvents: number",
      doc: "Swaps applied since construction.",
      invoke: (list) => list.processedEvents,
      resultKind: "number",
    },
    {
      name: "validate",
      signature: "validate(): true | string",
      doc: "Check the order and every adjacent certificate.",
      invoke: (list) => list.validate(),
      resultKind: "boolean",
    },
  ],
  visualizer,
  deriveState(instance) {
    return [
      { label: "objects", value: String(instance.size) },
      ...timeSnapshot(instance),
      { label: "order at now", value: instance.order().join(", ") || "empty" },
      { label: "last op", value: detailText(instance) },
    ];
  },
});
