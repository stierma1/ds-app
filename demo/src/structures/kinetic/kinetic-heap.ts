/**
 * PHASE 7 — kinetic heap adapter (id `kinetic-heap`).
 *
 * A binary max-heap whose certificates are the parent/child comparisons along coordinate 0.
 * When a child overtakes its parent the two swap, so the heap is a function of time. The
 * drawing is the real `_heap` array at `now`, plus the recomputed parent/child certificate
 * times on a timeline and the structure's own `nextEventTime()`. Nothing is claimed valid
 * past that time: the caption and State panel say so.
 */
import { KineticHeap } from "@ds/kinetic/index.ts";
import { arg, defineStructure } from "../../registry/types.ts";
import type { StructureVisualizer } from "../../registry/types.ts";
import {
  addTimeControls,
  box,
  circle,
  crossingTime,
  formatTime,
  idParam,
  itemsOf,
  labelOfValue,
  line,
  positionOf,
  text,
  theme,
  timeParam,
  timeSnapshot,
  trajectoryParam,
  valueParam,
  viewOf,
  drawTimeline,
  svgEl,
  svgRoot,
  setCaption,
} from "./shared.ts";

type Heap = KineticHeap<string>;

interface HeapView {
  _heap: number[];
}

const memory = new WeakMap<object, { kind: string; detail: string }>();

function heapArray(instance: Heap): number[] {
  return (instance as unknown as HeapView)._heap;
}

function detailText(instance: Heap): string {
  const note = memory.get(instance);
  return note === undefined ? "no operation yet" : `${note.kind}(${note.detail})`;
}

const visualizer: StructureVisualizer<Heap> = {
  view: "Max-heap tree at time t + certificates",
  note:
    "The tree is the real `_heap` array. Parent/child certificate times on the timeline are recomputed from the linear trajectories (the library publishes only the earliest pending event); the orange marker is the structure's actual nextEventTime().",
  render(host, instance, ctx) {
    const view = viewOf<string>(instance);
    const heap = heapArray(instance);
    const items = new Map(itemsOf<string>(instance).map((item) => [item.id, item]));
    const now = instance.now;
    const next = instance.nextEventTime();
    const max = instance.max();
    const width = 860;
    const depth = heap.length > 0 ? Math.floor(Math.log2(heap.length)) : 0;
    const treeHeight = 70 + (depth + 1) * 66;
    const height = treeHeight + 150;
    const svg = svgRoot(host, width, height, { minWidth: width });
    setCaption(
      host,
      `t = ${now.toFixed(3)} · max ${max === undefined ? "none" : labelOfValue(items.get(max)?.value)} · next event ${formatTime(next)} · ${instance.processedEvents} processed · valid only until the next event`,
    );

    text(svg, 20, 22, "kinetic max-heap (id @ position at t)", { anchor: "start", size: 11, weight: 600 });
    text(svg, 20, 40, "each edge is a parent/child certificate: the child must stay below the parent", {
      anchor: "start",
      size: 10,
      color: theme.muted,
    });

    const positions = heap.map((id, index) => {
      const level = Math.floor(Math.log2(index + 1));
      const inLevel = index - (2 ** level - 1);
      const count = 2 ** level;
      return {
        id,
        level,
        x: 60 + ((inLevel + 0.5) / count) * (width - 120),
        y: 74 + level * 66,
      };
    });

    for (let index = 1; index < heap.length; index++) {
      const parent = positions[(index - 1) >> 1];
      const child = positions[index];
      if (parent === undefined || child === undefined) continue;
      const parentId = heap[(index - 1) >> 1] as number;
      const childId = heap[index] as number;
      const childItem = items.get(childId);
      const parentItem = items.get(parentId);
      const due = childItem !== undefined && parentItem !== undefined
        ? crossingTime(childItem.trajectories[0] ?? [], parentItem.trajectories[0] ?? [], now)
        : Number.POSITIVE_INFINITY;
      line(svg, parent.x, parent.y + 22, child.x, child.y - 22, {
        stroke: Number.isFinite(due) && due === next ? theme.hot : theme.edge,
        width: Number.isFinite(due) && due === next ? 1.8 : 1.1,
      });
      text(svg, (parent.x + child.x) / 2 + 6, (parent.y + child.y) / 2, Number.isFinite(due) ? due.toFixed(2) : "∞", {
        size: 8,
        color: Number.isFinite(due) ? theme.faint : theme.faint,
      });
    }

    for (const point of positions) {
      const item = items.get(point.id);
      const isMax = point.id === max;
      const x = item === undefined ? 0 : positionOf(item, 0, now);
      circle(svg, point.x, point.y, 23, {
        fill: isMax ? theme.hotSoft : theme.node,
        stroke: isMax ? theme.hot : theme.nodeStroke,
        width: isMax ? 1.8 : 1.2,
      });
      text(svg, point.x, point.y - 6, labelOfValue(item?.value ?? point.id), { size: 11, weight: 600 });
      text(svg, point.x, point.y + 9, `@${x.toFixed(2)}`, { size: 8, color: theme.muted });
      text(svg, point.x, point.y + 36, `#${point.id}`, { size: 8, color: theme.faint });
    }

    const marks: Array<{ time: number; label: string; kind: "next" | "pair" }> = [];
    if (Number.isFinite(next)) marks.push({ time: next, label: "next", kind: "next" });
    for (let index = 1; index < heap.length; index++) {
      const childItem = items.get(heap[index] as number);
      const parentItem = items.get(heap[(index - 1) >> 1] as number);
      if (childItem === undefined || parentItem === undefined) continue;
      const due = crossingTime(childItem.trajectories[0] ?? [], parentItem.trajectories[0] ?? [], now);
      if (Number.isFinite(due)) marks.push({ time: due, label: `#${childItem.id}/#${parentItem.id}`, kind: "pair" });
    }
    drawTimeline(svg, 60, treeHeight + 48, width - 120, now, next, marks);

    text(svg, 20, height - 16, `root is the maximum · ${heap.length} objects · degree ${view._degree}`, {
      anchor: "start",
      size: 10,
      color: theme.faint,
    });

    addTimeControls(host, instance, now, next, () => visualizer.render(host, instance, ctx));
  },
};

/** Six moving objects; velocities chosen so several parent/child crossings are positive. */
const SEED = [
  { label: "A", x: 2, v: 1.0 },
  { label: "B", x: 8, v: -0.7 },
  { label: "C", x: 5, v: 0.35 },
  { label: "D", x: 1, v: 0.25 },
  { label: "E", x: 7, v: -0.25 },
  { label: "F", x: 3, v: 0.8 },
];

export const kineticHeap = defineStructure<Heap>({
  meta: {
    id: "kinetic-heap",
    name: "KineticHeap",
    module: "kinetic",
    phase: 7,
    family: "Kinetic certificate-based heap",
    summary:
      "A binary max-heap over objects with polynomial trajectories whose parent/child comparisons are certificates: when a child overtakes its parent at a known time, the two swap and only the affected certificates are rescheduled.",
    useCases:
      "Kinetic heaps are for maintaining a maximum or minimum over continuously changing values without rebuilding: motion databases that track the nearest object to a moving query, collision-prediction broad phases where the closest pair changes continuously, sensor-fusion pipelines ranking live readings, and animation/simulation engines that need the next time-based event. Each certificate gives the exact time at which the ordering can change, so the structure jumps from event to event instead of polling and costs O(log n) per event. Against rebuilding the heap every frame or every timestamp, this is asymptotically better when events are sparse, but it is only correct until the next event time — a stale kinetic heap is simply wrong, which is why `advance` and `nextEventTime` are part of the contract. Against a kinetic tournament tree the heap has the same O(log n) update but different constants and a simpler bracket.",
    complexity: [
      { operation: "insert", bound: "O(log n)", note: "sift up plus certificate refresh" },
      { operation: "delete", bound: "O(log n)", note: "sift down and reschedule affected pairs" },
      { operation: "max", bound: "O(1)", note: "root of the heap" },
      { operation: "advance(t)", bound: "O((k + 1) log n)", note: "k certificate failures applied in (now, t]" },
      { operation: "nextEventTime", bound: "O(1)", note: "earliest scheduled certificate" },
      { operation: "certificate count", bound: "O(n)", note: "one per parent/child edge; each failure updates O(1) certificates" },
      { operation: "space", bound: "O(n)", note: "heap array, id→index map, one certificate per edge" },
    ],
    caveats: [
      "The maintained maximum is only valid at `now`: past `nextEventTime()` the comparison certificates may have failed and the root is stale. Always call advance(t) before reading the attribute at t.",
      "Trajectories must have degree at most the configured maximum (1 by default) and a finite coefficient array per dimension; time cannot move backwards.",
      "Ties are resolved in the right-limit sense by the lowest non-zero derivative, then by id, so equal positions at an instant do not cause event loops.",
      "Event times are exact doubles chosen as the first time the certificate's right-limit sign changes; near-degenerate coefficients can make many events cluster, which is inherent to kinetic structures.",
    ],
    tags: ["kinetic", "heap", "certificates", "time", "events"],
  },
  factory: {
    create() {
      const heap = new KineticHeap<string>({ dimensions: 1, degree: 1 });
      for (const item of SEED) heap.insert(item.label, [[item.x, item.v]]);
      return heap;
    },
    initialState: "Six objects A–F with linear motion (e.g. A: 2 + t, B: 8 − 0.7t); t starts at 0.",
  },
  methods: [
    {
      name: "insert",
      signature: "insert(value: string, trajectory: [[number, number]]): number",
      doc: "Register a moving object and return its handle; the heap must stay valid at the current time.",
      params: [valueParam(), trajectoryParam("trajectory", 1)],
      invoke: (heap, args) => {
        const id = heap.insert(arg<string>(args, 0, "value"), arg<number[][]>(args, 1, "trajectory") as unknown as number[][]);
        memory.set(heap, { kind: "insert", detail: `id ${id}` });
        return id;
      },
      resultKind: "number",
      mutates: true,
    },
    {
      name: "delete",
      signature: "delete(id: number): boolean",
      doc: "Remove an object by handle and repair the affected certificates.",
      params: [idParam()],
      invoke: (heap, args) => {
        const id = arg<number>(args, 0, "id");
        const removed = heap.delete(id);
        memory.set(heap, { kind: "delete", detail: `id ${id}` });
        return removed;
      },
      resultKind: "boolean",
      mutates: true,
    },
    {
      name: "setTrajectory",
      signature: "setTrajectory(id: number, trajectory: [[number, number]]): void",
      doc: "Replace an object's flight plan from the current time and reschedule its certificates.",
      params: [idParam("id", "Object handle returned by insert.", "1"), trajectoryParam("trajectory", 1)],
      invoke: (heap, args) => {
        const id = arg<number>(args, 0, "id");
        heap.setTrajectory(id, arg<number[][]>(args, 1, "trajectory") as unknown as number[][]);
        memory.set(heap, { kind: "setTrajectory", detail: `id ${id}` });
      },
      resultKind: "void",
      mutates: true,
    },
    {
      name: "advance",
      signature: "advance(t: number): number",
      doc: "Process every certificate failure in (now, t] and return how many events were applied.",
      params: [timeParam()],
      invoke: (heap, args) => {
        const target = arg<number>(args, 0, "t");
        const applied = heap.advance(target);
        memory.set(heap, { kind: "advance", detail: `${target} → ${applied} events` });
        return applied;
      },
      resultKind: "number",
      mutates: true,
    },
    {
      name: "nextEventTime",
      signature: "nextEventTime(): number",
      doc: "Earliest scheduled certificate failure, or Infinity when none is pending.",
      invoke: (heap) => heap.nextEventTime(),
      resultKind: "number",
    },
    {
      name: "max",
      signature: "max(): number | undefined",
      doc: "Id of the maximum at the current time (root of the heap).",
      invoke: (heap) => heap.max(),
      resultKind: "scalar",
    },
    {
      name: "positionAt",
      signature: "positionAt(id: number, t: number): number[]",
      doc: "Evaluate an object's trajectory at any time (also in the past).",
      params: [idParam("id", "Object handle returned by insert.", "1"), timeParam("t")],
      invoke: (heap, args) => heap.positionAt(arg<number>(args, 0, "id"), arg<number>(args, 1, "t")),
      resultKind: "list",
    },
    {
      name: "size",
      signature: "size: number",
      doc: "Number of live objects.",
      invoke: (heap) => heap.size,
      resultKind: "number",
    },
    {
      name: "pendingEvents",
      signature: "pendingEvents: number",
      doc: "Number of certificates with a finite scheduled event.",
      invoke: (heap) => heap.pendingEvents,
      resultKind: "number",
    },
    {
      name: "processedEvents",
      signature: "processedEvents: number",
      doc: "Events applied since construction.",
      invoke: (heap) => heap.processedEvents,
      resultKind: "number",
    },
    {
      name: "validate",
      signature: "validate(): true | string",
      doc: "Check the heap order and every certificate against the current time.",
      invoke: (heap) => heap.validate(),
      resultKind: "boolean",
    },
  ],
  visualizer,
  deriveState(instance) {
    return [
      { label: "objects", value: String(instance.size) },
      ...timeSnapshot(instance),
      { label: "max at now", value: String(instance.max() ?? "none") },
      { label: "last op", value: detailText(instance) },
    ];
  },
});
