/**
 * Incremental (insert-only) connectivity — disjoint-set forest behind a dynamic graph.
 *
 * The adapter reads the real graph store for the drawing and recomputes components with BFS,
 * because the union-find registry is internal. The interesting picture is what an insertion does
 * to the partition: two components become one, and the new edge is the only structural change.
 */
import {
  IncrementalConnectivity,
  type IncrementalConnectivity as IncrementalConnectivityType,
} from "@ds/dynamic-graphs/index.ts";
import type { Vertex } from "@ds/graphs/index.ts";
import { arg, defineStructure, optArg } from "../../registry/types.ts";
import type { SnapshotField } from "../../registry/types.ts";
import {
  appendFoot,
  appendForestLegend,
  appendGrid,
  appendOperationLog,
  applyUpdate,
  display,
  drawGraph,
  graphFields,
  lastOperation,
  readModel,
  setText,
  shortJson,
  spanningForestOf,
  type DynamicGraphLike,
} from "./shared.ts";

const VERTICES: readonly string[] = ["A", "B", "C", "D", "E", "F", "G"];
/** Two triangles plus an isolated vertex: three components, two merges available. */
const SEED: readonly (readonly [string, string, number])[] = [
  ["A", "B", 4],
  ["B", "C", 1],
  ["C", "A", 2],
  ["D", "E", 2],
  ["E", "F", 5],
  ["F", "D", 3],
];

function seedGraph(): IncrementalConnectivityType {
  const graph = new IncrementalConnectivity();
  for (const vertex of VERTICES) graph.addVertex(vertex);
  for (const [from, to, weight] of SEED) graph.addEdge(from, to, weight);
  return graph;
}

function method(name: string) {
  return incrementalConnectivity.methods.find((candidate) => candidate.name === name);
}

export const incrementalConnectivity: ReturnType<
  typeof defineStructure<IncrementalConnectivityType>
> = defineStructure<IncrementalConnectivityType>({
  meta: {
    id: "incremental-connectivity",
    name: "IncrementalConnectivity",
    module: "dynamic-graphs",
    phase: 7,
    family: "Insert-only connectivity (disjoint sets)",
    summary:
      "Connectivity under edge insertions only, backed by a union-find that answers component tests and component sizes in inverse-Ackermann amortized time.",
    useCases:
      "Reach for incremental connectivity when a network only grows during the session: links coming up in a telecom or data-centre topology, friendships appearing in a social graph, or clauses being added to a satisfiability instance. Union-find is unbeatable there because each successful merge is nearly O(1), far cheaper than the logarithmic link-cut or Euler-tour machinery a fully dynamic structure needs. It is also the standard offline trick for Kruskal and for incremental cycle detection: process edges in order and stop when the two endpoints are already in one component. The trade-off is absolute: there is no deletion at all, so one link failure forces a rebuild from the surviving edge set. Choose DynamicConnectivity or DecrementalForestConnectivity when edges can disappear, and accept their extra bookkeeping.",
    complexity: [
      { operation: "addVertex", bound: "O(1)", note: "a new singleton set" },
      { operation: "addEdge", bound: "O(α(n)) amortized", note: "union of two sets" },
      { operation: "connected", bound: "O(α(n)) amortized", note: "find with path compression" },
      { operation: "componentSize", bound: "O(α(n)) amortized" },
      { operation: "componentCount", bound: "O(1)", note: "maintained counter" },
      { operation: "removeEdge", bound: "unsupported", note: "throws UnsupportedError" },
      { operation: "validate", bound: "O(n + m)", note: "checks the registry against a fresh model" },
    ],
    caveats: [
      "Insert-only: removeEdge throws UnsupportedError, so a deletion requires rebuilding from the live edges.",
      "Parallel edges and self-loops do not change the partition; self-loops are ignored by the graph store.",
      "componentCount counts vertex sets, so a single isolated vertex is one component.",
      "The union-find forest is internal; the bold forest and component table are recomputed by BFS.",
    ],
    tags: ["union-find", "incremental", "connectivity", "components", "insert-only"],
    state: "plain",
  },

  factory: {
    create: seedGraph,
    initialState:
      "7 vertices in 3 components: {A,B,C} (triangle), {D,E,F} (triangle) and isolated G. Insert C–D to merge the triangles; the union-find does the whole update in near-constant time.",
  },

  methods: [
    {
      name: "componentCount",
      signature: "get componentCount: number",
      doc: "Number of connected components, maintained by the disjoint-set forest.",
      invoke: (graph) => graph.componentCount,
      resultKind: "number",
    },
    {
      name: "connected",
      signature: "connected(u: Vertex, v: Vertex): boolean",
      doc: "True when both vertices are in the same component.",
      params: [
        { name: "u", type: "Vertex", required: true, kind: "string", default: "A" },
        { name: "v", type: "Vertex", required: true, kind: "string", default: "F" },
      ],
      invoke: (graph, args) => graph.connected(arg(args, 0, "u"), arg(args, 1, "v")),
      resultKind: "boolean",
    },
    {
      name: "componentSize",
      signature: "componentSize(v: Vertex): number",
      doc: "Number of vertices in the component containing v.",
      params: [{ name: "v", type: "Vertex", required: true, kind: "string", default: "A" }],
      invoke: (graph, args) => graph.componentSize(arg(args, 0, "v")),
      resultKind: "number",
    },
    {
      name: "addVertex",
      signature: "addVertex(vertex: Vertex): boolean",
      doc: "Add a new singleton component; false when the vertex already exists.",
      params: [{ name: "vertex", type: "Vertex", required: true, kind: "string", default: "H" }],
      invoke: (graph, args) => {
        const vertex = arg<string>(args, 0, "vertex");
        return applyUpdate(
          graph,
          () => graph.addVertex(vertex),
          (added) => ({
            kind: "vertex",
            text: added
              ? `add vertex ${vertex} → ${graph.componentCount} components`
              : `add vertex ${vertex}: already present`,
            nodes: [vertex],
          }),
        );
      },
      resultKind: "boolean",
      mutates: true,
    },
    {
      name: "addEdge",
      signature: "addEdge(from: Vertex, to: Vertex, weight?: number): boolean",
      doc: "Insert an undirected edge, merging the endpoints' components when they differ.",
      params: [
        { name: "from", type: "Vertex", required: true, kind: "string", default: "C" },
        { name: "to", type: "Vertex", required: true, kind: "string", default: "D" },
        { name: "weight", type: "number", required: false, kind: "number", default: "5" },
      ],
      invoke: (graph, args) => {
        const from = arg<string>(args, 0, "from");
        const to = arg<string>(args, 1, "to");
        const weight = optArg<number>(args, 2);
        const before = graph.componentCount;
        return applyUpdate(
          graph,
          () => graph.addEdge(from, to, weight),
          (added) => {
            const merged = before !== graph.componentCount;
            return {
              kind: "insert",
              text: added
                ? `insert ${from}–${to}${weight === undefined ? "" : ` (w ${weight})`} → ${before} → ${graph.componentCount} components${merged ? " (merged)" : " (inside one component)"}`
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
      doc: "The most recently inserted live edge between the endpoints.",
      params: [
        { name: "from", type: "Vertex", required: true, kind: "string", default: "A" },
        { name: "to", type: "Vertex", required: true, kind: "string", default: "B" },
      ],
      invoke: (graph, args) => graph.getEdge(arg(args, 0, "from"), arg(args, 1, "to")),
      resultKind: "json",
    },
    {
      name: "removeEdge",
      signature: "removeEdge(from: Vertex, to: Vertex): boolean",
      doc: "Unsupported: an incremental structure cannot undo a union.",
      params: [
        { name: "from", type: "Vertex", required: true, kind: "string", default: "A" },
        { name: "to", type: "Vertex", required: true, kind: "string", default: "B" },
      ],
      invoke: (graph, args) => graph.removeEdge(arg(args, 0, "from"), arg(args, 1, "to")),
      resultKind: "boolean",
      note: "Throws UnsupportedError by design — run it to see the contract.",
    },
    {
      name: "degree",
      signature: "degree(vertex: Vertex): number",
      doc: "Number of incident live edges, counting parallel edges separately.",
      params: [{ name: "vertex", type: "Vertex", required: true, kind: "string", default: "C" }],
      invoke: (graph, args) => graph.degree(arg(args, 0, "vertex")),
      resultKind: "number",
    },
    {
      name: "vertices",
      signature: "vertices(): IterableIterator<Vertex>",
      doc: "Snapshot of every vertex in insertion order.",
      invoke: (graph) => graph.vertices(),
      resultKind: "iterator",
    },
    {
      name: "edges",
      signature: "edges(): IterableIterator<Edge>",
      doc: "Snapshot of every live edge with its weight.",
      invoke: (graph) => graph.edges(),
      resultKind: "iterator",
    },
    {
      name: "neighbors",
      signature: "neighbors(vertex: Vertex): IterableIterator<Vertex>",
      doc: "Neighbours of a vertex, one entry per parallel edge.",
      params: [{ name: "vertex", type: "Vertex", required: true, kind: "string", default: "C" }],
      invoke: (graph, args) => graph.neighbors(arg(args, 0, "vertex")),
      resultKind: "iterator",
    },
    {
      name: "incidentEdges",
      signature: "incidentEdges(vertex: Vertex): IterableIterator<Edge>",
      doc: "Live edges incident to a vertex.",
      params: [{ name: "vertex", type: "Vertex", required: true, kind: "string", default: "C" }],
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
      doc: "Live edge count, counting parallel edges individually.",
      invoke: (graph) => graph.size,
      resultKind: "number",
    },
    {
      name: "validate",
      signature: "validate(): true | string",
      doc: "Checks the component registry against a freshly computed union-find.",
      invoke: (graph) => graph.validate(),
      resultKind: "auto",
    },
  ],

  visualizer: {
    view: "Components + spanning forest",
    note: "The union-find forest is private. The bold forest is a BFS spanning forest recomputed from the live edge set, and the component table is recomputed by BFS; componentCount is the structure's own O(1) counter.",
    render(host, graph, ctx) {
      const model = readModel(graph as DynamicGraphLike);
      const forest = spanningForestOf(model.vertices, model.edges);
      const last = lastOperation(graph);
      const touched = last?.nodes[0];
      const affected =
        touched !== undefined ? (model.components.groups[model.components.index.get(touched) ?? 0] ?? []) : [];
      const dim = last === undefined ? [] : model.vertices.filter((vertex) => !affected.includes(vertex));

      drawGraph(host, model, {
        seed: ctx.seed,
        caption: `IncrementalConnectivity — ${model.components.count} components, ${forest.length} spanning-forest edges, ${model.edges.length - forest.length} non-tree edges`,
        forest,
        hotEdges: last?.edges,
        hotVertices: affected,
        dimVertices: dim,
        dashNonForest: true,
        showWeights: true,
      });

      const rows = model.components.groups.map((group, index) => [
        `C${index + 1}`,
        group.length,
        setText(group),
      ]);
      const highlightRows =
        touched === undefined ? [] : [model.components.index.get(touched) ?? 0];
      appendGrid(host, rows, {
        caption: "components after the last update (bold = touched by it)",
        headers: ["component", "size", "vertices"],
        highlightRows,
      });

      appendForestLegend(host, { forest: "spanning forest (BFS)", other: "non-tree edge" });
      appendOperationLog(host, graph);
      appendFoot(
        host,
        model.edges.length === 0
          ? "No edges: each vertex is its own component. addEdge merges two components."
          : `Queries: connected(${display(model.vertices[0])}, ${display(model.vertices[model.vertices.length - 1])}) = ${graph.connected(model.vertices[0], model.vertices[model.vertices.length - 1])}.`,
      );
    },
  },

  deriveState(instance) {
    const model = readModel(instance as DynamicGraphLike);
    const largest = model.components.groups.reduce(
      (best, group) => Math.max(best, group.length),
      0,
    );
    const extra: SnapshotField[] = [
      {
        label: "largest component",
        value: String(largest),
        hint: "BFS recomputation, for display only",
      },
      { label: "union-find forest", value: "internal (not exposed)" },
    ];
    const fields = graphFields(instance as DynamicGraphLike, model, extra);
    const last = lastOperation(instance);
    return fields.map((field) =>
      field.label === "last update" && last === undefined ? { ...field, value: "—" } : field,
    );
  },
});

/** Keep the descriptor helper referenced for the UI's method lookup. */
export const incrementalConnectivityMethod = method;
