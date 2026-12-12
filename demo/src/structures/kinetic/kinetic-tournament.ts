/**
 * PHASE 7 — kinetic tournament adapter (id `kinetic-tournament`).
 *
 * A complete binary bracket whose internal nodes hold the winner of their two children and
 * a certificate comparing those winners along coordinate 0. A failure re-plays the affected
 * root-to-leaf path. The drawing is the real `_tree`/`_base` layout with recomputed
 * certificate times; the root is the current maximum, valid only until `nextEventTime()`.
 */
import { KineticTournament } from "@ds/kinetic/index.ts";
import { arg, defineStructure } from "../../registry/types.ts";
import type { StructureVisualizer } from "../../registry/types.ts";
import {
  addTimeControls,
  box,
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

type Tournament = KineticTournament<string>;

interface BracketView {
  _tree: number[];
  _base: number;
  _capacity: number;
}

const memory = new WeakMap<object, { kind: string; detail: string }>();

function detailText(instance: Tournament): string {
  const note = memory.get(instance);
  return note === undefined ? "no operation yet" : `${note.kind}(${note.detail})`;
}

const visualizer: StructureVisualizer<Tournament> = {
  view: "Tournament bracket at time t",
  note:
    "Every bracket node and winner is the real `_tree` array. Certificate times shown next to internal nodes are recomputed from the winners' linear trajectories; the highlighted marker and the State panel use the structure's own nextEventTime().",
  render(host, instance, ctx) {
    const view = viewOf<string>(instance);
    const bracket = instance as unknown as BracketView;
    const tree = bracket._tree;
    const base = bracket._base;
    const depth = Math.max(0, Math.round(Math.log2(Math.max(1, base))));
    const items = new Map(itemsOf<string>(instance).map((item) => [item.id, item]));
    const now = instance.now;
    const next = instance.nextEventTime();
    const winner = instance.max();
    const width = 880;
    const treeHeight = 84 + (depth + 1) * 62;
    const height = treeHeight + 150;
    const svg = svgRoot(host, width, height, { minWidth: width });
    setCaption(
      host,
      `t = ${now.toFixed(3)} · winner ${winner === undefined ? "none" : labelOfValue(items.get(winner)?.value ?? winner)} · next event ${formatTime(next)} · ${instance.processedEvents} processed · bracket of ${base}`,
    );

    text(svg, 20, 22, "kinetic tournament bracket — winner per internal node", { anchor: "start", size: 11, weight: 600 });
    text(svg, 20, 40, "each internal node certifies its two children's winners; a failure replays that root-to-leaf path", {
      anchor: "start",
      size: 10,
      color: theme.muted,
    });

    const xOf = new Map<number, number>();
    const yOf = new Map<number, number>();
    const place = (node: number, level: number): number => {
      const y = 72 + level * 62;
      yOf.set(node, y);
      if (node >= base) {
        const leafIndex = node - base;
        const x = 50 + ((leafIndex + 0.5) / base) * (width - 100);
        xOf.set(node, x);
        return x;
      }
      const left = place(node * 2, level + 1);
      const right = place(node * 2 + 1, level + 1);
      const x = (left + right) / 2;
      xOf.set(node, x);
      return x;
    };
    place(1, 0);

    const pairTime = (node: number): number => {
      if (node * 2 + 1 >= tree.length) return Number.POSITIVE_INFINITY;
      const leftWinner = tree[node * 2] ?? -1;
      const rightWinner = tree[node * 2 + 1] ?? -1;
      const leftItem = items.get(leftWinner);
      const rightItem = items.get(rightWinner);
      if (leftItem === undefined || rightItem === undefined) return Number.POSITIVE_INFINITY;
      return crossingTime(leftItem.trajectories[0] ?? [], rightItem.trajectories[0] ?? [], now);
    };

    for (let node = 1; node < tree.length; node++) {
      if (node * 2 >= tree.length) continue;
      const parentX = xOf.get(node) as number;
      const parentY = yOf.get(node) as number;
      for (const child of [node * 2, node * 2 + 1]) {
        const childX = xOf.get(child) as number;
        const childY = yOf.get(child) as number;
        line(svg, parentX, parentY + 15, childX, childY - 15, {
          stroke: theme.edge,
          width: 1.1,
        });
      }
      const due = pairTime(node);
      if (Number.isFinite(due)) {
        text(svg, parentX + 34, parentY + 2, `${due.toFixed(2)}`, { size: 8, color: theme.faint });
      }
    }

    for (let node = 1; node < tree.length; node++) {
      const id = tree[node] ?? -1;
      const x = xOf.get(node) as number;
      const y = yOf.get(node) as number;
      const isLeaf = node >= base;
      const item = items.get(id);
      const isWinner = node === 1 && id === winner;
      if (id < 0) {
        box(svg, x - 22, y - 15, 44, 30, { fill: "rgba(255,255,255,0.02)", stroke: theme.faint, dashed: true, rx: 4 });
        text(svg, x, y, "—", { size: 9, color: theme.faint });
        continue;
      }
      const toneFill = isWinner ? theme.hotSoft : isLeaf ? theme.node : theme.accentSoft;
      const toneStroke = isWinner ? theme.hot : isLeaf ? theme.nodeStroke : theme.accentLine;
      box(svg, x - 30, y - 16, 60, 32, { fill: toneFill, stroke: toneStroke, rx: 5 });
      text(svg, x, y - 4, labelOfValue(item?.value ?? id), { size: 10, weight: 600 });
      const position = item === undefined ? 0 : positionOf(item, 0, now);
      text(svg, x, y + 8, `@${position.toFixed(1)}`, { size: 7, color: theme.muted });
    }

    const marks: Array<{ time: number; label: string; kind: "next" | "pair" }> = [];
    if (Number.isFinite(next)) marks.push({ time: next, label: "next", kind: "next" });
    for (let node = 1; node * 2 + 1 < tree.length; node++) {
      const due = pairTime(node);
      if (Number.isFinite(due)) marks.push({ time: due, label: `n${node}`, kind: "pair" });
    }
    drawTimeline(svg, 60, treeHeight + 38, width - 120, now, next, marks);

    text(svg, 20, height - 16, `${instance.size} objects · capacity ${bracket._capacity} leaves · degree ${view._degree} · ties by id in the right-limit`, {
      anchor: "start",
      size: 9,
      color: theme.faint,
    });

    addTimeControls(host, instance, now, next, () => visualizer.render(host, instance, ctx));
  },
};

const SEED = [
  { label: "G1", x: 1, v: 0.5 },
  { label: "G2", x: 8, v: -0.4 },
  { label: "G3", x: 4, v: 0.7 },
  { label: "G4", x: 6, v: -0.2 },
  { label: "G5", x: 2, v: 0.3 },
  { label: "G6", x: 9, v: -0.6 },
];

export const kineticTournament = defineStructure<Tournament>({
  meta: {
    id: "kinetic-tournament",
    name: "KineticTournament",
    module: "kinetic",
    phase: 7,
    family: "Kinetic tournament tree",
    summary:
      "A complete binary tournament over moving objects: each internal node certifies the comparison between its children's winners, so a certificate failure re-plays one root-to-leaf path and the root is the maximum at the current time.",
    useCases:
      "Kinetic tournaments answer 'who is winning right now' for continuously changing scores: live leaderboards over drifting ratings, nearest-neighbour and collision broad phases where each object's distance to a moving query is a trajectory, market best-price tracking, and simulation engines that need the next time the leader changes. Because only O(log n) certificates sit on the winner's path, a leadership change costs O(log n) rather than a full scan, and the exact event time lets a scheduler sleep until the next change. Against a kinetic heap the tournament has a fixed bracket (useful when comparisons are expensive or the competitor set is stable) but pays a relayout when the capacity doubles; against recomputing the maximum every tick it is far cheaper when events are sparse, at the cost of being invalid past the next event.",
    complexity: [
      { operation: "insert", bound: "O(log n) amortized", note: "bracket may double and relayout" },
      { operation: "delete", bound: "O(log n) amortized", note: "bracket halves when a quarter full" },
      { operation: "max", bound: "O(1)", note: "root of the bracket" },
      { operation: "advance(t)", bound: "O(k log n)", note: "k certificate failures replayed up their paths" },
      { operation: "nextEventTime", bound: "O(1)", note: "earliest scheduled comparison" },
      { operation: "certificate count", bound: "O(n)", note: "one per internal node; a failure refreshes O(log n)" },
      { operation: "space", bound: "O(n)", note: "complete bracket plus id→leaf map" },
    ],
    caveats: [
      "The winner is only valid at `now`; past nextEventTime() a comparison may have flipped, so advance(t) must be called before reading max().",
      "The bracket is complete, so insertion may relayout the whole tree (O(n)) when capacity doubles; that cost is amortized over insertions.",
      "Ties are resolved in the right-limit sense by the lowest non-zero derivative, then by id, which guarantees a consistent winner at event instants.",
      "All certificates compare coordinate 0 only; multi-dimensional 'best' needs a scalar score per object or a different structure.",
    ],
    tags: ["kinetic", "tournament", "maximum", "certificates", "time"],
  },
  factory: {
    create() {
      const tournament = new KineticTournament<string>({ dimensions: 1, degree: 1 });
      for (const item of SEED) tournament.insert(item.label, [[item.x, item.v]]);
      return tournament;
    },
    initialState: "Six competitors G1–G6 with linear scores; the bracket has 8 leaves and t starts at 0.",
  },
  methods: [
    {
      name: "insert",
      signature: "insert(value: string, trajectory: [[number, number]]): number",
      doc: "Add a competitor and replay its path to the root.",
      params: [valueParam(), trajectoryParam("trajectory", 1)],
      invoke: (tournament, args) => {
        const id = tournament.insert(arg<string>(args, 0, "value"), arg<number[][]>(args, 1, "trajectory") as unknown as number[][]);
        memory.set(tournament, { kind: "insert", detail: `id ${id}` });
        return id;
      },
      resultKind: "number",
      mutates: true,
    },
    {
      name: "delete",
      signature: "delete(id: number): boolean",
      doc: "Remove a competitor and replay the freed path.",
      params: [idParam()],
      invoke: (tournament, args) => {
        const id = arg<number>(args, 0, "id");
        const removed = tournament.delete(id);
        memory.set(tournament, { kind: "delete", detail: `id ${id}` });
        return removed;
      },
      resultKind: "boolean",
      mutates: true,
    },
    {
      name: "setTrajectory",
      signature: "setTrajectory(id: number, trajectory: [[number, number]]): void",
      doc: "Change a competitor's motion and reschedule its path.",
      params: [idParam("id", "Object handle returned by insert.", "1"), trajectoryParam("trajectory", 1)],
      invoke: (tournament, args) => {
        const id = arg<number>(args, 0, "id");
        tournament.setTrajectory(id, arg<number[][]>(args, 1, "trajectory") as unknown as number[][]);
        memory.set(tournament, { kind: "setTrajectory", detail: `id ${id}` });
      },
      resultKind: "void",
      mutates: true,
    },
    {
      name: "advance",
      signature: "advance(t: number): number",
      doc: "Process every comparison failure in (now, t] and return how many changed the winner chain.",
      params: [timeParam()],
      invoke: (tournament, args) => {
        const target = arg<number>(args, 0, "t");
        const applied = tournament.advance(target);
        memory.set(tournament, { kind: "advance", detail: `${target} → ${applied} events` });
        return applied;
      },
      resultKind: "number",
      mutates: true,
    },
    {
      name: "nextEventTime",
      signature: "nextEventTime(): number",
      doc: "Earliest scheduled comparison failure, or Infinity.",
      invoke: (tournament) => tournament.nextEventTime(),
      resultKind: "number",
    },
    {
      name: "max",
      signature: "max(): number | undefined",
      doc: "Id of the current winner at the root.",
      invoke: (tournament) => tournament.max(),
      resultKind: "scalar",
    },
    {
      name: "positionAt",
      signature: "positionAt(id: number, t: number): number[]",
      doc: "Evaluate a competitor's score trajectory at any time.",
      params: [idParam("id", "Object handle returned by insert.", "1"), timeParam("t")],
      invoke: (tournament, args) => tournament.positionAt(arg<number>(args, 0, "id"), arg<number>(args, 1, "t")),
      resultKind: "list",
    },
    {
      name: "size",
      signature: "size: number",
      doc: "Number of live competitors.",
      invoke: (tournament) => tournament.size,
      resultKind: "number",
    },
    {
      name: "pendingEvents",
      signature: "pendingEvents: number",
      doc: "Number of comparisons with a finite scheduled failure.",
      invoke: (tournament) => tournament.pendingEvents,
      resultKind: "number",
    },
    {
      name: "processedEvents",
      signature: "processedEvents: number",
      doc: "Comparison failures applied since construction.",
      invoke: (tournament) => tournament.processedEvents,
      resultKind: "number",
    },
    {
      name: "validate",
      signature: "validate(): true | string",
      doc: "Check the bracket winners and every certificate.",
      invoke: (tournament) => tournament.validate(),
      resultKind: "boolean",
    },
  ],
  visualizer,
  deriveState(instance) {
    return [
      { label: "competitors", value: String(instance.size) },
      ...timeSnapshot(instance),
      { label: "winner at now", value: String(instance.max() ?? "none") },
      { label: "last op", value: detailText(instance) },
    ];
  },
});
