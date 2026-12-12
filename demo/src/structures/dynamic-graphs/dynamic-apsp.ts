/**
 * Fully dynamic all-pairs shortest paths.
 *
 * Updates retire the distance table and the next query rebuilds every row with Dijkstra, so the
 * page's job is to make that "deferred rebuild" visible: the matrix below is the real maintained
 * table (read through `distance()`), and cells that changed because of the last update are
 * highlighted by diffing a before/after snapshot.
 */
import { DynamicAPSP } from "@ds/dynamic-graphs/index.ts";
import type { Vertex } from "@ds/graphs/index.ts";
import type { StructureDefinition } from "../../registry/types.ts";
import { arg, defineStructure, optArg } from "../../registry/types.ts";
import {
  allPairsDistances,
  appendFoot,
  appendGrid,
  appendOperationLog,
  applyUpdate,
  display,
  drawGraph,
  graphFields,
  lastOperation,
  readModel,
  shortJson,
  type DynamicGraphLike,
  type GraphModel,
} from "./shared.ts";

const VERTICES: readonly string[] = ["A", "B", "C", "D", "E", "F"];
const SEED: readonly (readonly [string, string, number])[] = [
  ["A", "B", 4],
  ["A", "C", 1],
  ["B", "C", 2],
  ["C", "D", 5],
  ["D", "E", 2],
  ["D", "F", 2],
  ["E", "F", 1],
];

type Apsp = DynamicAPSP;

function seedGraph(): Apsp {
  const graph = new DynamicAPSP();
  for (const vertex of VERTICES) graph.addVertex(vertex);
  for (const [from, to, weight] of SEED) graph.addEdge(from, to, weight);
  return graph;
}

interface MatrixDiff {
  before: Map<Vertex, Map<Vertex, number>>;
  cells: Array<readonly [number, number]>;
  caption: string;
  /** The pair whose distance the update changed most visibly. */
  pair?: { u: Vertex; v: Vertex; before: number; after: number };
}

const diffs = new WeakMap<object, MatrixDiff>();

function matrixOf(graph: Apsp): { vertices: Vertex[]; rows: Map<Vertex, Map<Vertex, number>> } {
  const vertices = [...graph.vertices()];
  const rows = new Map<Vertex, Map<Vertex, number>>();
  for (const u of vertices) {
    const row = new Map<Vertex, number>();
    for (const v of vertices) row.set(v, graph.distance(u, v));
    rows.set(u, row);
  }
  return { vertices, rows };
}

/** Snapshot the table, run an update, and diff the two matrices cell by cell. */
function updateMatrix(
  graph: Apsp,
  caption: string,
  run: () => boolean,
  describe: (result: boolean, diff: MatrixDiff) => { text: string; nodes: readonly Vertex[]; edges: readonly { from: Vertex; to: Vertex }[] },
): boolean {
  const before = matrixOf(graph);
  const beforeVertices = before.vertices;
  const beforeEdgeWeights = new Map(
    readModel(graph as DynamicGraphLike).edges.map((edge) => [
      `${String(edge.from)}|${String(edge.to)}`,
      edge.weight,
    ]),
  );
  const result = run();
  const after = matrixOf(graph);
  const cells: Array<readonly [number, number]> = [];
  let bestPair: MatrixDiff["pair"];
  let bestDelta = -1;
  for (let i = 0; i < after.vertices.length; i += 1) {
    for (let j = 0; j < after.vertices.length; j += 1) {
      const u = after.vertices[i];
      const v = after.vertices[j];
      const previous = before.rows.get(u)?.get(v) ?? Infinity;
      const current = after.rows.get(u)?.get(v) ?? Infinity;
      const changed =
        (Number.isFinite(previous) || Number.isFinite(current)) &&
        Math.abs(previous - current) > 1e-9;
      if (!changed) continue;
      cells.push([i, j]);
      const delta = Math.abs(current - previous);
      if (delta > bestDelta && Number.isFinite(current)) {
        bestDelta = delta;
        bestPair = { u, v, before: previous, after: current };
      }
    }
  }
  const diff: MatrixDiff = {
    before: before.rows,
    cells,
    caption: `${caption} — ${cells.length} of ${after.vertices.length ** 2} cells changed`,
    pair: bestPair,
  };
  diffs.set(graph, diff);
  return applyUpdate(graph, () => result, (updated) => {
    const descriptor = describe(updated, diff);
    return { kind: "other", text: descriptor.text, nodes: descriptor.nodes, edges: descriptor.edges };
  });
}

function matrixRows(model: GraphModel, rows: Map<Vertex, Map<Vertex, number>>) {
  return model.vertices.map((u) =>
    model.vertices.map((v) => {
      const value = rows.get(u)?.get(v) ?? Infinity;
      return Number.isFinite(value) ? value : "∞";
    }),
  );
}

export const dynamicApsp: StructureDefinition<Apsp> = defineStructure<Apsp>({
  meta: {
    id: "dynamic-apsp",
    name: "DynamicAPSP",
    module: "dynamic-graphs",
    phase: 7,
    family: "Fully dynamic all-pairs shortest paths (deferred rebuild)",
    summary:
      "All-pairs shortest paths over a graph whose edges change: each update invalidates the distance table, and the next query rebuilds every row with Dijkstra before answering in O(1).",
    useCases:
      "Dynamic all-pairs distances power navigation and routing services where road closures and new links must be reflected in every origin-destination query, and VLSI or network planning tools that repeatedly re-cost a whole matrix after a topology change. They are also used in dynamic betweenness and centrality, where an edge update changes many shortest paths at once. This implementation favours simplicity: a deferred full rebuild is predictable, always correct, and has no complex bookkeeping to corrupt, which is exactly what a reference implementation should do. The trade-off against a truly incremental algorithm (Ramalingam-Reps or a dynamic matrix multiplication structure) is update latency: rebuilding every row costs a full Dijkstra pass, while incremental SSSP only relaxes affected distances. Choose DynamicAPSP when updates are rare relative to batches of queries; choose IncrementalSSSP for a single source with only insertions.",
    complexity: [
      { operation: "addEdge / removeEdge / addVertex", bound: "O(1)", note: "retires the table; no propagation" },
      {
        operation: "first query after an update",
        bound: "O(n · (m log n))",
        note: "every row rebuilt with Dijkstra",
      },
      { operation: "distance", bound: "O(1)", note: "table lookup once the rebuild has happened" },
      { operation: "path", bound: "O(path length)", note: "walks stored predecessors" },
      { operation: "addEdge with a negative weight", bound: "throws TypeError", note: "Dijkstra assumes non-negative edges" },
      { operation: "validate", bound: "O(n · (m log n))", note: "re-derives every row" },
    ],
    caveats: [
      "Updates are lazy: nothing is recomputed until the next distance/path query, so one query can pay the whole rebuild.",
      "Negative weights are rejected outright; the maintained tables are Dijkstra tables.",
      "Deleting an edge can increase distances, which is why a full rebuild is used instead of incremental relaxation.",
      "Unreachable pairs are Infinity and are drawn as ∞ in the matrix.",
    ],
    tags: ["apsp", "shortest paths", "fully dynamic", "distance matrix", "dijkstra"],
    state: "plain",
  },

  factory: {
    create: seedGraph,
    initialState:
      "6 vertices, 7 weighted edges. A–C 1 and B–C 2 put C one hop from A; the D–E–F triangle hangs off C through D. Insert A–D (weight 2) to shorten several rows at once; watch the matrix cells change.",
  },

  methods: [
    {
      name: "distance",
      signature: "distance(u: Vertex, v: Vertex): number",
      doc: "Maintained shortest-path distance, rebuilding all rows first if an update deferred work.",
      params: [
        { name: "u", type: "Vertex", required: true, kind: "string", default: "A" },
        { name: "v", type: "Vertex", required: true, kind: "string", default: "F" },
      ],
      invoke: (graph, args) => graph.distance(arg(args, 0, "u"), arg(args, 1, "v")),
      resultKind: "number",
    },
    {
      name: "path",
      signature: "path(u: Vertex, v: Vertex): Vertex[]",
      doc: "One shortest path, recovered from the stored predecessor table.",
      params: [
        { name: "u", type: "Vertex", required: true, kind: "string", default: "A" },
        { name: "v", type: "Vertex", required: true, kind: "string", default: "F" },
      ],
      invoke: (graph, args) => graph.path(arg(args, 0, "u"), arg(args, 1, "v")),
      resultKind: "list",
    },
    {
      name: "addEdge",
      signature: "addEdge(from: Vertex, to: Vertex, weight?: number): boolean",
      doc: "Insert a non-negative weighted edge and invalidate the distance table.",
      params: [
        { name: "from", type: "Vertex", required: true, kind: "string", default: "A" },
        { name: "to", type: "Vertex", required: true, kind: "string", default: "D" },
        { name: "weight", type: "number", required: false, kind: "number", default: "2" },
      ],
      invoke: (graph, args) => {
        const from = arg<string>(args, 0, "from");
        const to = arg<string>(args, 1, "to");
        const weight = optArg<number>(args, 2);
        return updateMatrix(
          graph,
          `insert ${from}–${to}`,
          () => graph.addEdge(from, to, weight),
          (added, diff) => ({
            text: added
              ? `insert ${from}–${to}${weight === undefined ? "" : ` (w ${weight})`} → ${diff.cells.length} distance cells changed${diff.pair === undefined ? "" : `, e.g. d(${diff.pair.u},${diff.pair.v}): ${display(diff.pair.before)} → ${display(diff.pair.after)}`}`
              : `insert ${from}–${to}: rejected (self-loop)`,
            nodes: [from, to],
            edges: [{ from, to }],
          }),
        );
      },
      resultKind: "boolean",
      mutates: true,
    },
    {
      name: "removeEdge",
      signature: "removeEdge(from: Vertex, to: Vertex): boolean",
      doc: "Delete the newest edge between the endpoints and invalidate the distance table.",
      params: [
        { name: "from", type: "Vertex", required: true, kind: "string", default: "A" },
        { name: "to", type: "Vertex", required: true, kind: "string", default: "C" },
      ],
      invoke: (graph, args) => {
        const from = arg<string>(args, 0, "from");
        const to = arg<string>(args, 1, "to");
        return updateMatrix(
          graph,
          `delete ${from}–${to}`,
          () => graph.removeEdge(from, to),
          (removed, diff) => ({
            text: removed
              ? `delete ${from}–${to} → ${diff.cells.length} distance cells changed${diff.pair === undefined ? "" : `, e.g. d(${diff.pair.u},${diff.pair.v}): ${display(diff.pair.before)} → ${display(diff.pair.after)}`}`
              : `delete ${from}–${to}: no such edge`,
            nodes: [from, to],
            edges: [{ from, to }],
          }),
        );
      },
      resultKind: "boolean",
      mutates: true,
    },
    {
      name: "addVertex",
      signature: "addVertex(vertex: Vertex): boolean",
      doc: "Add an isolated vertex; the table grows with an Infinity row and column.",
      params: [{ name: "vertex", type: "Vertex", required: true, kind: "string", default: "G" }],
      invoke: (graph, args) => {
        const vertex = arg<string>(args, 0, "vertex");
        return updateMatrix(
          graph,
          `add vertex ${vertex}`,
          () => graph.addVertex(vertex),
          (added, diff) => ({
            text: added
              ? `add vertex ${vertex} → ${diff.cells.length} cells changed (new ∞ row/column)`
              : `add vertex ${vertex}: already present`,
            nodes: [vertex],
            edges: [],
          }),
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
        { name: "from", type: "Vertex", required: true, kind: "string", default: "A" },
        { name: "to", type: "Vertex", required: true, kind: "string", default: "B" },
      ],
      invoke: (graph, args) => graph.hasEdge(arg(args, 0, "from"), arg(args, 1, "to")),
      resultKind: "boolean",
    },
    {
      name: "getEdge",
      signature: "getEdge(from: Vertex, to: Vertex): Edge | undefined",
      doc: "The most recent live edge between the endpoints.",
      params: [
        { name: "from", type: "Vertex", required: true, kind: "string", default: "A" },
        { name: "to", type: "Vertex", required: true, kind: "string", default: "B" },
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
      doc: "Snapshot of every live edge.",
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
      doc: "Re-derives every distance row and checks every path against its distance.",
      invoke: (graph) => graph.validate(),
      resultKind: "auto",
    },
  ],

  visualizer: {
    view: "Distance matrix + graph",
    note: "The matrix is read through the real `distance()` table (the first read triggers the deferred Dijkstra rebuild). Highlighted cells differ from a snapshot taken immediately before the last update, so they show the update's true effect.",
    render(host, graph, ctx) {
      const model = readModel(graph as DynamicGraphLike);
      const { vertices, rows } = matrixOf(graph as Apsp);
      const diff = diffs.get(graph);
      const last = lastOperation(graph);

      drawGraph(host, model, {
        seed: ctx.seed,
        caption: `DynamicAPSP — ${model.vertices.length}×${model.vertices.length} distance table, ${model.edges.length} edges (deferred rebuild)`,
        hotEdges: last?.edges,
        hotVertices: last?.nodes,
        showWeights: true,
        height: 330,
      });

      appendGrid(host, matrixRows(model, rows), {
        caption: diff === undefined ? "distance matrix D (∞ = unreachable)" : `distance matrix D — ${diff.caption}`,
        headers: model.vertices.map(String),
        rowHeaders: model.vertices.map(String),
        highlightCells: diff?.cells ?? [],
        maxRows: 20,
      });

      if (diff?.pair !== undefined) {
        appendFoot(
          host,
          `Largest change: d(${diff.pair.u}, ${diff.pair.v}) went ${display(diff.pair.before)} → ${display(diff.pair.after)}; the whole table was rebuilt lazily after the update.`,
        );
      }
      appendOperationLog(host, graph);
      const source = model.vertices[0];
      if (source !== undefined) {
        const far = model.vertices[model.vertices.length - 1];
        appendFoot(
          host,
          `Current row ${String(source)}: ${model.vertices
            .map((v) => `${String(v)}=${Number.isFinite(graph.distance(source, v)) ? graph.distance(source, v) : "∞"}`)
            .join(", ")}. d(${String(source)},${String(far)}) = ${graph.distance(source, far)}.`,
        );
      }
    },
  },

  deriveState(instance) {
    const model = readModel(instance as DynamicGraphLike);
    const diff = diffs.get(instance);
    const reachable = allPairsDistances(model.vertices, model.edges);
    let diameter = 0;
    for (const row of reachable.values()) {
      for (const value of row.values()) {
        if (Number.isFinite(value)) diameter = Math.max(diameter, value);
      }
    }
    return graphFields(instance as DynamicGraphLike, model, [
      { label: "table", value: `${model.vertices.length} × ${model.vertices.length}` },
      { label: "diameter (finite)", value: String(diameter), hint: "recomputed for display" },
      { label: "cells changed by last update", value: String(diff?.cells.length ?? 0) },
    ]);
  },
});

/** Export for the Node harness. */
export { matrixOf as apspMatrix, seedGraph as createApsp };
