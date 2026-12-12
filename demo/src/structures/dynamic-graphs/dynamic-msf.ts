/**
 * Dynamic minimum spanning forest — link-cut tree over vertex nodes plus one auxiliary node per
 * tree edge, so a path aggregate yields the heaviest edge on a cycle.
 *
 * The page draws the real maintained MSF (read from `_treeEdgeIds`), labels every edge with its
 * weight, and records the before/after forest around each update so the edge swap is visible even
 * when the removed edge is gone from the graph.
 */
import { DynamicMSF } from "@ds/dynamic-graphs/index.ts";
import type { Vertex } from "@ds/graphs/index.ts";
import type { MethodDescriptor, StructureDefinition } from "../../registry/types.ts";
import { arg, defineStructure, optArg } from "../../registry/types.ts";
import {
  appendFoot,
  appendForestLegend,
  appendGrid,
  appendOperationLog,
  applyUpdate,
  drawGraph,
  graphFields,
  lastOperation,
  readEdges,
  readModel,
  type DynamicGraphLike,
  type EdgeRef,
  type ReadEdge,
} from "./shared.ts";

export const MSF_VERTICES: readonly string[] = ["A", "B", "C", "D", "E", "F", "G"];
/**
 * Kruskal order: A–C 1, B–C 2, D–E 2, D–F 2, D–G 3, C–D 5 → MSF weight 15. Deleting C–D forces the
 * only crossing edge B–D 7 in, so the weight becomes 17.
 */
export const MSF_SEED: readonly (readonly [string, string, number])[] = [
  ["A", "C", 1],
  ["B", "C", 2],
  ["A", "B", 4],
  ["C", "D", 5],
  ["D", "E", 2],
  ["D", "F", 2],
  ["D", "G", 3],
  ["F", "G", 6],
  ["B", "D", 7],
];

export type Msf = DynamicMSF;

export function createMsfGraph(): Msf {
  const graph = new DynamicMSF();
  for (const vertex of MSF_VERTICES) graph.addVertex(vertex);
  for (const [from, to, weight] of MSF_SEED) graph.addEdge(from, to, weight);
  return graph;
}

/* -------------------------------------------------------------------------- */
/* Swap tracking                                                               */
/* -------------------------------------------------------------------------- */

export interface MsfSwap {
  before: number;
  after: number;
  added: ReadEdge[];
  removed: ReadEdge[];
  reason: string;
}

const swaps = new WeakMap<object, MsfSwap>();

export function lastSwap(instance: object): MsfSwap | undefined {
  return swaps.get(instance);
}

export function treeIdsOf(graph: object): Set<number> {
  const ids = (graph as unknown as { _treeEdgeIds?: Set<number> })._treeEdgeIds;
  return new Set(ids ?? []);
}

export function forestEdgesOf(graph: object, edges: readonly ReadEdge[]): ReadEdge[] {
  const ids = treeIdsOf(graph);
  return edges.filter((edge) => ids.has(edge.id));
}

/** Run an MSF mutation and capture the forest edge swap it caused. */
export function applyMsfUpdate<T>(
  graph: Msf,
  reason: "insert" | "delete",
  run: () => T,
  describe: (result: T) => { text: string; nodes: readonly Vertex[]; edges: readonly EdgeRef[] },
): T {
  const beforeIds = treeIdsOf(graph);
  const beforeEdges = readEdges(graph);
  const beforeWeight = graph.weight;
  const result = run();
  const afterIds = treeIdsOf(graph);
  const beforeById = new Map(beforeEdges.map((edge) => [edge.id, edge]));
  const live = readEdges(graph);
  const added = live.filter((edge) => afterIds.has(edge.id) && !beforeIds.has(edge.id));
  const removed: ReadEdge[] = [];
  for (const id of beforeIds) {
    if (afterIds.has(id)) continue;
    const edge = beforeById.get(id);
    if (edge !== undefined) removed.push(edge);
  }
  swaps.set(graph, {
    before: beforeWeight,
    after: graph.weight,
    added,
    removed,
    reason,
  });
  const descriptor = describe(result);
  applyUpdate(graph, () => result, () => ({
    kind: reason,
    text: descriptor.text,
    nodes: descriptor.nodes,
    edges: descriptor.edges,
  }));
  return result;
}

function describeSwap(swap: MsfSwap | undefined): string {
  if (swap === undefined) return "";
  const parts: string[] = [];
  for (const edge of swap.added) parts.push(`+ ${edge.from}–${edge.to} (${edge.weight})`);
  for (const edge of swap.removed) parts.push(`− ${edge.from}–${edge.to} (${edge.weight})`);
  if (parts.length === 0) return ` · forest unchanged (${swap.before})`;
  return ` · swap ${parts.join(", ")} · weight ${swap.before} → ${swap.after}`;
}

export const msfMethods: readonly MethodDescriptor<Msf>[] = [
  {
    name: "weight",
    signature: "get weight: number",
    doc: "Total weight of the maintained minimum spanning forest, accumulated exactly.",
    invoke: (graph) => graph.weight,
    resultKind: "number",
  },
  {
    name: "componentCount",
    signature: "get componentCount: number",
    doc: "Number of components in the maintained forest.",
    invoke: (graph) => graph.componentCount,
    resultKind: "number",
  },
  {
    name: "forestEdges",
    signature: "forestEdges(): IterableIterator<Edge>",
    doc: "Snapshot of the current MSF edges in insertion order.",
    invoke: (graph) => graph.forestEdges(),
    resultKind: "iterator",
  },
  {
    name: "inForest",
    signature: "inForest(u: Vertex, v: Vertex): boolean",
    doc: "True when a maintained forest edge joins the endpoints.",
    params: [
      { name: "u", type: "Vertex", required: true, kind: "string", default: "A" },
      { name: "v", type: "Vertex", required: true, kind: "string", default: "C" },
    ],
    invoke: (graph, args) => graph.inForest(arg(args, 0, "u"), arg(args, 1, "v")),
    resultKind: "boolean",
  },
  {
    name: "addEdge",
    signature: "addEdge(from: Vertex, to: Vertex, weight?: number): boolean",
    doc: "Insert an edge; a cheaper crossing edge replaces the heaviest edge on the cycle it closes.",
    params: [
      { name: "from", type: "Vertex", required: true, kind: "string", default: "A" },
      { name: "to", type: "Vertex", required: true, kind: "string", default: "D" },
      { name: "weight", type: "number", required: false, kind: "number", default: "2" },
    ],
    invoke: (graph, args) => {
      const from = arg<string>(args, 0, "from");
      const to = arg<string>(args, 1, "to");
      const weight = optArg<number>(args, 2);
      return applyMsfUpdate(
        graph,
        "insert",
        () => graph.addEdge(from, to, weight),
        (added) => {
          const swap = lastSwap(graph);
          return {
            text: added
              ? `insert ${from}–${to}${weight === undefined ? "" : ` (w ${weight})`}${describeSwap(swap)}`
              : `insert ${from}–${to}: rejected (self-loop)`,
            nodes: [from, to],
            edges: [{ from, to }],
          };
        },
      );
    },
    resultKind: "boolean",
    mutates: true,
  },
  {
    name: "removeEdge",
    signature: "removeEdge(from: Vertex, to: Vertex): boolean",
    doc: "Delete an edge; deleting a forest edge promotes the lightest crossing non-tree edge.",
    params: [
      { name: "from", type: "Vertex", required: true, kind: "string", default: "C" },
      { name: "to", type: "Vertex", required: true, kind: "string", default: "D" },
    ],
    invoke: (graph, args) => {
      const from = arg<string>(args, 0, "from");
      const to = arg<string>(args, 1, "to");
      return applyMsfUpdate(
        graph,
        "delete",
        () => graph.removeEdge(from, to),
        (removed) => {
          const swap = lastSwap(graph);
          return {
            text: removed
              ? `delete ${from}–${to}${describeSwap(swap)}`
              : `delete ${from}–${to}: no such edge`,
            nodes: [from, to],
            edges: [{ from, to }],
          };
        },
      );
    },
    resultKind: "boolean",
    mutates: true,
  },
  {
    name: "hasVertex",
    signature: "hasVertex(vertex: Vertex): boolean",
    doc: "Membership test for a vertex handle.",
    params: [{ name: "vertex", type: "Vertex", required: true, kind: "string", default: "A" }],
    invoke: (graph, args) => graph.hasVertex(arg(args, 0, "vertex")),
    resultKind: "boolean",
  },
  {
    name: "hasEdge",
    signature: "hasEdge(from: Vertex, to: Vertex): boolean",
    doc: "True when a live edge joins the endpoints.",
    params: [
      { name: "from", type: "Vertex", required: true, kind: "string", default: "C" },
      { name: "to", type: "Vertex", required: true, kind: "string", default: "D" },
    ],
    invoke: (graph, args) => graph.hasEdge(arg(args, 0, "from"), arg(args, 1, "to")),
    resultKind: "boolean",
  },
  {
    name: "getEdge",
    signature: "getEdge(from: Vertex, to: Vertex): Edge | undefined",
    doc: "The most recent live edge between the endpoints.",
    params: [
      { name: "from", type: "Vertex", required: true, kind: "string", default: "B" },
      { name: "to", type: "Vertex", required: true, kind: "string", default: "D" },
    ],
    invoke: (graph, args) => graph.getEdge(arg(args, 0, "from"), arg(args, 1, "to")),
    resultKind: "json",
  },
  {
    name: "degree",
    signature: "degree(vertex: Vertex): number",
    doc: "Number of incident live edges.",
    params: [{ name: "vertex", type: "Vertex", required: true, kind: "string", default: "D" }],
    invoke: (graph, args) => graph.degree(arg(args, 0, "vertex")),
    resultKind: "number",
  },
  {
    name: "vertices",
    signature: "vertices(): IterableIterator<Vertex>",
    doc: "Snapshot of every vertex.",
    invoke: (graph) => graph.vertices(),
    resultKind: "iterator",
  },
  {
    name: "edges",
    signature: "edges(): IterableIterator<Edge>",
    doc: "Snapshot of every live edge, forest and non-forest.",
    invoke: (graph) => graph.edges(),
    resultKind: "iterator",
  },
  {
    name: "neighbors",
    signature: "neighbors(vertex: Vertex): IterableIterator<Vertex>",
    doc: "Neighbours of a vertex.",
    params: [{ name: "vertex", type: "Vertex", required: true, kind: "string", default: "D" }],
    invoke: (graph, args) => graph.neighbors(arg(args, 0, "vertex")),
    resultKind: "iterator",
  },
  {
    name: "incidentEdges",
    signature: "incidentEdges(vertex: Vertex): IterableIterator<Edge>",
    doc: "Live edges incident to a vertex.",
    params: [{ name: "vertex", type: "Vertex", required: true, kind: "string", default: "D" }],
    invoke: (graph, args) => graph.incidentEdges(arg(args, 0, "vertex")),
    resultKind: "iterator",
  },
  {
    name: "order",
    signature: "get order: number",
    doc: "Live vertex count.",
    invoke: (graph) => graph.order,
    resultKind: "number",
  },
  {
    name: "size",
    signature: "get size: number",
    doc: "Live edge count.",
    invoke: (graph) => graph.size,
    resultKind: "number",
  },
  {
    name: "validate",
    signature: "validate(): true | string",
    doc: "Checks the forest weight against a fresh Kruskal pass and the forest against the graph.",
    invoke: (graph) => graph.validate(),
    resultKind: "auto",
  },
];

/** Shared MSF visualizer pieces: the drawing and the swap table. */
export function renderMsf(
  host: HTMLElement,
  graph: Msf,
  seed: number,
  title: string,
): void {
  const model = readModel(graph as DynamicGraphLike);
  const forest = forestEdgesOf(graph, model.edges);
  const last = lastOperation(graph);
  const swap = lastSwap(graph);
  const hot: readonly Vertex[] = last?.nodes ?? [];

  drawGraph(host, model, {
    seed,
    caption: `${title} — MSF weight ${graph.weight}, ${forest.length} forest edges over ${model.vertices.length} vertices`,
    forest,
    hotEdges: last?.edges,
    hotVertices: hot,
    dashNonForest: true,
    showWeights: true,
    height: 380,
  });

  const rows: (string | number)[][] = [];
  if (swap === undefined) {
    rows.push(["—", "—", "no update yet", "—"]);
  } else {
    for (const edge of swap.added) {
      rows.push([`${edge.from}–${edge.to}`, edge.weight, "joined the MSF", swap.after]);
    }
    for (const edge of swap.removed) {
      rows.push([`${edge.from}–${edge.to}`, edge.weight, "left the MSF", swap.after]);
    }
    if (rows.length === 0) {
      rows.push(["—", "—", "forest unchanged by this update", swap.after]);
    }
  }
  appendGrid(host, rows, {
    caption:
      swap === undefined
        ? "MSF swap (no update yet)"
        : `MSF swap — ${swap.reason}, weight ${swap.before} → ${swap.after}`,
    headers: ["edge", "weight", "action", "MSF weight after"],
  });
  appendForestLegend(host, {
    forest: "MSF edge (bold, weighted)",
    other: "non-MSF edge (candidate on a future cut)",
  });
  appendOperationLog(host, graph);
  appendFoot(
    host,
    forest.length === model.vertices.length - graph.componentCount
      ? "Invariant: the MSF has n − components edges, so it is a spanning forest."
      : "Invariant broken: the MSF edge count does not equal n − components.",
  );
}

export function msfState(instance: Msf) {
  const model = readModel(instance as DynamicGraphLike);
  const forest = forestEdgesOf(instance, model.edges);
  const swap = lastSwap(instance);
  return graphFields(instance as DynamicGraphLike, model, [
    { label: "MSF weight", value: String(instance.weight) },
    { label: "MSF edges", value: String(forest.length), hint: "real `_treeEdgeIds`" },
    ...(swap === undefined
      ? []
      : [
          {
            label: "last swap",
            value: `${swap.added.map((edge) => `+${edge.from}–${edge.to}`).join(" ")} ${swap.removed
              .map((edge) => `−${edge.from}–${edge.to}`)
              .join(" ")}`.trim() || "none",
            hint: `${swap.before} → ${swap.after}`,
          },
        ]),
  ]);
}

export const dynamicMsf: StructureDefinition<Msf> = defineStructure<Msf>({
  meta: {
    id: "dynamic-msf",
    name: "DynamicMSF",
    module: "dynamic-graphs",
    phase: 7,
    family: "Dynamic minimum spanning forest (link-cut tree)",
    summary:
      "Maintains a minimum spanning forest under edge insertions and deletions: a link-cut tree over vertex and edge nodes answers the heaviest-edge-on-the-cycle query that each insertion needs.",
    useCases:
      "Dynamic MST is the backbone of network design under change: a backbone planner adds and removes links while keeping the cheapest acyclic set, and a cluster-maintenance service links and unlinks machines while minimising cabling cost. It also appears in single-linkage clustering, in dynamic graph algorithms that need a spanning forest certificate, and in graphics or physics where a minimum spanning tree is rebuilt every frame. Each insertion is a single path-maximum query, so adding a cheaper edge swaps out the heaviest edge on the cycle in logarithmic amortized time instead of recomputing Kruskal. The trade-off against a static MST is memory and constant factor: the link-cut tree stores an auxiliary node per tree edge, and a tree-edge deletion still scans the smaller side of the cut for a replacement. If edges only arrive, IncrementalConnectivity plus a static Kruskal rebuild is simpler; if weights never change, a plain MST is faster.",
    complexity: [
      { operation: "addEdge (new component)", bound: "O(log n) amortized", note: "link in the link-cut tree" },
      { operation: "addEdge (cycle)", bound: "O(log n) amortized", note: "path maximum + possible detach/attach" },
      {
        operation: "removeEdge (forest edge)",
        bound: "O(s + log n)",
        note: "s = smaller side of the cut, scanned for the lightest crossing edge",
      },
      { operation: "removeEdge (non-forest)", bound: "O(1)" },
      { operation: "weight", bound: "O(1)", note: "exact floating-point accumulator" },
      { operation: "forestEdges", bound: "O(k log k)", note: "k forest edges, sorted by insertion id" },
      { operation: "inForest", bound: "O(#parallel u–v edges)" },
      { operation: "validate", bound: "O(n + m log m)", note: "compares against a fresh Kruskal pass" },
    ],
    caveats: [
      "Deleting a forest edge may cost O(n) when the cut has a large smaller side; the bound is output-sensitive, not polylogarithmic.",
      "Equal weights are broken by edge id, so the maintained MSF is deterministic but not the only possible one.",
      "Parallel edges are distinct records; inForest checks all of them.",
      "The class keeps `_treeEdgeIds` protected; this page reads it to draw the real MSF rather than reconstructing one.",
    ],
    tags: ["dynamic mst", "minimum spanning forest", "link-cut tree", "edge swap", "weighted"],
    state: "plain",
  },

  factory: {
    create: createMsfGraph,
    initialState:
      "7 vertices, 9 weighted edges. The MSF is A–C 1, B–C 2, D–E 2, D–F 2, D–G 3, C–D 5 (weight 15). Delete C–D: the only crossing edge B–D 7 joins and the weight becomes 17.",
  },

  methods: msfMethods,

  visualizer: {
    view: "MSF (bold) + edge swap",
    note: "Forest edges are the structure's real `_treeEdgeIds`; weights are the stored edge weights. The swap rows are captured by diffing that set around each update, so a deleted edge is still reported even though it can no longer be drawn.",
    render(host, graph, ctx) {
      renderMsf(host, graph, ctx.seed, "DynamicMSF");
    },
  },

  deriveState: msfState,
});
