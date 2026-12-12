/**
 * Incremental single-source (here: all-pairs) shortest paths.
 *
 * An insertion only lowers distances, so the structure re-relaxes affected rows instead of
 * rebuilding. The page fixes a source, snapshots its distance row before the update, and highlights
 * the vertices that got closer plus the edges that are tight in the new shortest-path tree.
 */
import { IncrementalSSSP } from "@ds/dynamic-graphs/index.ts";
import type { Vertex } from "@ds/graphs/index.ts";
import type { StructureDefinition } from "../../registry/types.ts";
import { arg, defineStructure, optArg } from "../../registry/types.ts";
import {
  appendFoot,
  appendGrid,
  appendOperationLog,
  applyUpdate,
  dijkstraFrom,
  display,
  drawGraph,
  graphFields,
  lastOperation,
  otherEnd,
  readModel,
  type DynamicGraphLike,
  type EdgeRef,
  type ReadEdge,
} from "./shared.ts";

const VERTICES: readonly string[] = ["A", "B", "C", "D", "E", "F"];
/** A is the fixed source; B–E 1 is deliberately absent so inserting it shortens D, E and F. */
const SEED: readonly (readonly [string, string, number])[] = [
  ["A", "B", 4],
  ["B", "C", 1],
  ["A", "C", 2],
  ["C", "D", 5],
  ["D", "E", 2],
  ["E", "F", 5],
  ["F", "D", 3],
];

type Sssp = IncrementalSSSP;

function seedGraph(): Sssp {
  const graph = new IncrementalSSSP();
  for (const vertex of VERTICES) graph.addVertex(vertex);
  for (const [from, to, weight] of SEED) graph.addEdge(from, to, weight);
  return graph;
}

interface RowDiff {
  source: Vertex;
  before: Map<Vertex, number>;
  after: Map<Vertex, number>;
  decreased: Vertex[];
  tight: EdgeRef[];
}

const diffs = new WeakMap<object, RowDiff>();

function rowOf(graph: Sssp, source: Vertex): Map<Vertex, number> {
  const row = new Map<Vertex, number>();
  for (const vertex of graph.vertices()) row.set(vertex, graph.distance(source, vertex));
  return row;
}

/** Edges that are tight with respect to a distance row from `source`. */
function tightEdgesOf(
  vertices: readonly Vertex[],
  edges: readonly ReadEdge[],
  row: Map<Vertex, number>,
): EdgeRef[] {
  const result: EdgeRef[] = [];
  for (const edge of edges) {
    const from = row.get(edge.from) ?? Infinity;
    const to = row.get(edge.to) ?? Infinity;
    if (Number.isFinite(from) && Math.abs(from + edge.weight - to) < 1e-9) {
      result.push({ from: edge.from, to: edge.to });
    } else if (Number.isFinite(to) && Math.abs(to + edge.weight - from) < 1e-9) {
      result.push({ from: edge.to, to: edge.from });
    }
  }
  return result;
}

export const incrementalSssp: StructureDefinition<Sssp> = defineStructure<Sssp>({
  meta: {
    id: "incremental-sssp",
    name: "IncrementalSSSP",
    module: "dynamic-graphs",
    phase: 7,
    family: "Insert-only shortest paths (Ramalingam–Reps relaxation)",
    summary:
      "Shortest paths under edge insertions only: an inserted edge can only decrease distances, so the affected rows are re-relaxed with a priority queue instead of being recomputed.",
    useCases:
      "Incremental shortest paths are the natural fit for live routing and navigation: a new road or transit link arrives and the service needs to know which destinations got closer and by how much. The same pattern serves incremental network planning, where links are only added, and dynamic betweenness approximations that relax distances after each insertion. Because an insertion never invalidates existing shortest paths, work is proportional to the number of distance improvements rather than to the whole graph. The trade-off is that deletions are impossible: the library throws UnsupportedError. Use DynamicAPSP for a fully dynamic table (with a full rebuild per update) or DynamicConnectivity when only reachability matters.",
    complexity: [
      { operation: "addEdge", bound: "O(n + m log n) worst case", note: "relaxes only distances that improve" },
      { operation: "addVertex", bound: "O(n)", note: "extends every stored row with an unreachable entry" },
      { operation: "distance", bound: "O(1)", note: "table lookup" },
      { operation: "path", bound: "O(path length)" },
      { operation: "removeEdge", bound: "unsupported", note: "throws UnsupportedError" },
      { operation: "validate", bound: "O(n · (m log n))", note: "re-derives every row by Dijkstra" },
    ],
    caveats: [
      "Insert-only: deletions would require increases and are rejected with UnsupportedError.",
      "Negative weights are rejected; an insertion that improves a distance is propagated with Dijkstra relaxation.",
      "Rows exist for all vertices, so the class is all-pairs even though the page fixes one source for the drawing.",
      "Distances are maintained lazily relative to the table's own state; a row queried before any update is built on demand.",
    ],
    tags: ["sssp", "shortest paths", "incremental", "insert-only", "relaxation"],
    state: "plain",
  },

  factory: {
    create: seedGraph,
    initialState:
      "6 vertices; source A. Distances from A: C 2, B 3, D 7, E 9, F 10. Insert B–E (weight 1): E becomes 4, D 6 and F 9 — three vertices get closer and the shortest-path tree reroutes.",
  },

  methods: [
    {
      name: "distance",
      signature: "distance(u: Vertex, v: Vertex): number",
      doc: "Maintained shortest-path distance between two vertices.",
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
      doc: "One shortest path, recovered from the stored predecessors.",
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
      doc: "Insert a non-negative edge and relax every distance it improves.",
      params: [
        { name: "from", type: "Vertex", required: true, kind: "string", default: "B" },
        { name: "to", type: "Vertex", required: true, kind: "string", default: "E" },
        { name: "weight", type: "number", required: false, kind: "number", default: "1" },
      ],
      invoke: (graph, args) => {
        const from = arg<string>(args, 0, "from");
        const to = arg<string>(args, 1, "to");
        const weight = optArg<number>(args, 2);
        const source = [...graph.vertices()][0] as Vertex;
        const before = rowOf(graph, source);
        return applyUpdate(
          graph,
          () => graph.addEdge(from, to, weight),
          (added) => {
            const after = rowOf(graph, source);
            const decreased: Vertex[] = [];
            for (const [vertex, value] of after) {
              if (value < (before.get(vertex) ?? Infinity) - 1e-9) decreased.push(vertex);
            }
            const model = readModel(graph as DynamicGraphLike);
            const tight = tightEdgesOf(model.vertices, model.edges, after);
            diffs.set(graph, { source, before, after, decreased, tight });
            return {
              kind: "insert",
              text: added
                ? `insert ${from}–${to}${weight === undefined ? "" : ` (w ${weight})`} → ${decreased.length} distances from ${String(source)} decreased${decreased.length === 0 ? "" : ` (${decreased.map(String).join(", ")})`}`
                : `insert ${from}–${to}: rejected (self-loop)`,
              nodes: [from, to, ...decreased],
              edges: [{ from, to }],
            };
          },
        );
      },
      resultKind: "boolean",
      mutates: true,
    },
    {
      name: "addVertex",
      signature: "addVertex(vertex: Vertex): boolean",
      doc: "Add an isolated vertex; every stored row gains an unreachable entry.",
      params: [{ name: "vertex", type: "Vertex", required: true, kind: "string", default: "G" }],
      invoke: (graph, args) => {
        const vertex = arg<string>(args, 0, "vertex");
        return applyUpdate(
          graph,
          () => graph.addVertex(vertex),
          (added) => ({
            kind: "vertex",
            text: added ? `add vertex ${vertex} → ∞ in every row` : `add vertex ${vertex}: already present`,
            nodes: [vertex],
            edges: [],
          }),
        );
      },
      resultKind: "boolean",
      mutates: true,
    },
    {
      name: "removeEdge",
      signature: "removeEdge(from: Vertex, to: Vertex): boolean",
      doc: "Unsupported: an insertion-only structure cannot handle distances that increase.",
      params: [
        { name: "from", type: "Vertex", required: true, kind: "string", default: "A" },
        { name: "to", type: "Vertex", required: true, kind: "string", default: "B" },
      ],
      invoke: (graph, args) => graph.removeEdge(arg(args, 0, "from"), arg(args, 1, "to")),
      resultKind: "boolean",
      note: "Throws UnsupportedError by design — run it to see the insert-only contract.",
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
        { name: "from", type: "Vertex", required: true, kind: "string", default: "B" },
        { name: "to", type: "Vertex", required: true, kind: "string", default: "E" },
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
      params: [{ name: "vertex", type: "Vertex", required: true, kind: "string", default: "B" }],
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
      params: [{ name: "vertex", type: "Vertex", required: true, kind: "string", default: "B" }],
      invoke: (graph, args) => graph.neighbors(arg(args, 0, "vertex")),
      resultKind: "iterator",
    },
    {
      name: "incidentEdges",
      signature: "incidentEdges(vertex: Vertex): IterableIterator<Edge>",
      doc: "Live edges incident to a vertex.",
      params: [{ name: "vertex", type: "Vertex", required: true, kind: "string", default: "B" }],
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
      doc: "Re-derives every row and checks each stored path achieves its distance.",
      invoke: (graph) => graph.validate(),
      resultKind: "auto",
    },
  ],

  visualizer: {
    view: "Distances from a fixed source",
    note: "Distances are read through the structure's real `distance()` table. The before/after row is snapshotted around the last insertion, and the bold edges are the tight edges of the new shortest-path tree from the fixed source — recomputed from the live edge set, not maintained by the class.",
    render(host, graph, ctx) {
      const model = readModel(graph as DynamicGraphLike);
      const source = (model.vertices[0] ?? "A") as Vertex;
      const after = rowOf(graph as Sssp, source);
      const diff = diffs.get(graph);
      const last = lastOperation(graph);
      const tight =
        diff?.tight ?? tightEdgesOf(model.vertices, model.edges, after);
      const decreased = diff?.decreased ?? [];
      const hot = last?.nodes ?? [];

      drawGraph(host, model, {
        seed: ctx.seed,
        caption: `IncrementalSSSP — distances from ${String(source)}; ${decreased.length} vertices got closer on the last insertion`,
        forest: tight.map((ref) => ({
          id: -1,
          from: ref.from,
          to: ref.to,
          weight: 0,
        })),
        hotVertices: [...new Set([...hot, ...decreased])],
        goodVertices: [source],
        showWeights: true,
        height: 340,
      });

      const rows = model.vertices.map((vertex) => {
        const before = diff?.before.get(vertex) ?? after.get(vertex) ?? Infinity;
        const current = after.get(vertex) ?? Infinity;
        return [
          String(vertex),
          Number.isFinite(before) ? before : "∞",
          Number.isFinite(current) ? current : "∞",
          Number.isFinite(before) && Number.isFinite(current) ? current - before : 0,
        ];
      });
      appendGrid(host, rows, {
        caption: `distances from ${String(source)} before → after the last insertion (∞ = unreachable)`,
        headers: ["vertex", "before", "after", "Δ"],
        rowHeaders: [],
        highlightRows: model.vertices
          .map((vertex, index) => (decreased.includes(vertex) ? index : -1))
          .filter((index) => index >= 0),
      });

      appendOperationLog(host, graph);
      const farthest = model.vertices.reduce(
        (best, vertex) => ((after.get(vertex) ?? Infinity) > (after.get(best) ?? Infinity) ? vertex : best),
        model.vertices[0] ?? source,
      );
      const path = graph.path(source, farthest);
      appendFoot(
        host,
        Number.isFinite(after.get(farthest) ?? Infinity)
          ? `Farthest vertex: ${String(farthest)} at ${after.get(farthest)}; shortest path ${path.map(String).join(" → ")}.`
          : "No vertex is reachable from the source yet.",
      );
    },
  },

  deriveState(instance) {
    const model = readModel(instance as DynamicGraphLike);
    const diff = diffs.get(instance);
    const source = (model.vertices[0] ?? "A") as Vertex;
    const row = rowOf(instance as Sssp, source);
    const reachable = [...row.values()].filter((value) => Number.isFinite(value)).length;
    const reference = dijkstraFrom(model.vertices, model.edges, source);
    let agreement = true;
    for (const vertex of model.vertices) {
      if (Math.abs((row.get(vertex) ?? Infinity) - (reference.get(vertex) ?? Infinity)) > 1e-9) {
        agreement = false;
      }
    }
    return graphFields(instance as DynamicGraphLike, model, [
      { label: "source", value: String(source) },
      { label: "reachable", value: `${reachable} / ${model.vertices.length}` },
      { label: "decreased by last insert", value: String(diff?.decreased.length ?? 0) },
      { label: "matches fresh Dijkstra", value: String(agreement), hint: "independent check for display" },
    ]);
  },
});

/** Export for the Node harness. */
export { seedGraph as createIncrementalSssp, rowOf as distanceRow };
