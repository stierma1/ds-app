/**
 * AdjacencyList — the general-purpose mutable graph.
 *
 * Seeded with a directed, weighted dependency graph (A…H) so traversal, topological
 * order, Dijkstra/A*, flow and 2-SAT all have non-trivial answers on first load.
 */
import { AdjacencyList } from "@ds/graphs/index.ts";
import type { Edge, Graph, Vertex } from "@ds/graphs/index.ts";
import { arg, defineStructure } from "../../registry/types.ts";
import { disposeGraph, htmlEl, renderGrid } from "../../viz/index.ts";
import type { GridValue } from "../../viz/index.ts";
import { algorithmMethods, generatorStatics } from "./algorithms.ts";
import { describeGraph, graphCoreMethods } from "./core.ts";
import {
  DEMO_VERTICES,
  DIRECTED_SEED,
  graphSnapshot,
  makeLiveable,
  renderGraphPanel,
  seedGraph,
  v,
} from "./shared.ts";

/** One row per vertex: the stored out-list (and in-list when directed). */
function adjacencyRows(graph: Graph): { rows: GridValue[][]; headers: string[] } {
  const rows: GridValue[][] = [];
  for (const vertex of graph.vertices()) {
    const outgoing: Edge[] = [];
    const incoming: Edge[] = [];
    for (const edge of graph.incidentEdges(vertex)) {
      if (!graph.directed) {
        outgoing.push(edge);
        continue;
      }
      if (edge.from === vertex) outgoing.push(edge);
      if (edge.to === vertex) incoming.push(edge);
    }
    const format = (edges: readonly Edge[], self: Vertex): string =>
      edges
        .map((edge) =>
          `${v(edge.from === self ? edge.to : edge.from)}(${edge.weight})`,
        )
        .join(" ") || "—";
    rows.push(
      graph.directed
        ? [v(vertex), format(outgoing, vertex), format(incoming, vertex)]
        : [v(vertex), format(outgoing, vertex), String(graph.degree(vertex))],
    );
  }
  return {
    rows,
    headers: graph.directed
      ? ["vertex", "out → (weight)", "in ← (weight)"]
      : ["vertex", "neighbours (weight)", "degree"],
  };
}

export const adjacencyList = defineStructure<AdjacencyList>({
  meta: {
    id: "adjacency-list",
    name: "AdjacencyList",
    module: "graphs",
    phase: 1,
    state: "plain",
    family: "Map-of-maps graph",
    summary:
      "Mutable graph stored as one Map per vertex holding its out- and in-neighbours, giving O(1) edge lookup and O(deg) neighbour iteration with O(V+E) memory.",
    useCases:
      "AdjacencyList is the working graph you reach for when the graph changes: add/remove a vertex or edge, test membership, and walk a neighbourhood — all O(1) or O(deg). That makes it the right home for routing tables under updates, incremental dependency graphs in a build system, and mutable social-network follow graphs where edges arrive continuously. Its cost is constant-factor memory: two Maps per vertex and, in an undirected graph, four Map entries per edge that all point at one shared Edge object. AdjacencyMatrix only beats it when the graph is genuinely dense (E close to V²) or when every question is a hasEdge() test on a small vertex set; CSR is 3–5× smaller and far more cache-friendly, but immutable; EdgeList is smaller still per edge but O(E) for every lookup. Choose the list as the default and switch representation only when a measured access pattern (dense edge tests, read-only analytics, edge-centric sorting) demands it.",
    complexity: [
      { operation: "addVertex / hasVertex", bound: "O(1) expected", note: "Map lookup" },
      { operation: "addEdge / removeEdge", bound: "O(1) expected", note: "up to four Map writes when undirected" },
      { operation: "hasEdge / getEdge", bound: "O(1) expected", note: "the headline advantage over CSR (O(log deg)) and EdgeList (O(E))" },
      { operation: "neighbors / incidentEdges", bound: "O(deg)", note: "eager snapshot array" },
      { operation: "degree / inDegree / outDegree", bound: "O(1)", note: "Map sizes" },
      { operation: "vertices / edges", bound: "O(V) / O(V+E)", note: "edges() dedupes the shared Edge objects" },
      { operation: "bfs / dfs", bound: "O(V+E)", note: "plus one buildAdjacency pass" },
      { operation: "dijkstra / aStar", bound: "O((V+E) log V)" },
      { operation: "bellmanFord", bound: "O(V·E)" },
      { operation: "floydWarshall", bound: "O(V³) time, O(V²) space" },
      { operation: "minimumSpanningTree", bound: "O(E log V)" },
      { operation: "transpose / clone", bound: "O(V+E)" },
    ],
    caveats: [
      "Memory is O(V+E) but heavy: two Maps per vertex, and an undirected edge occupies four Map entries (all sharing one Edge object).",
      "Every iterable is an eager snapshot: neighbors() inside a hot loop allocates each call, though mutating during iteration is safe.",
      "This seeded instance is DIRECTED, so minimumSpanningTree, bridges, articulationPoints and biconnectedComponents throw TypeError until you generate an undirected graph (Statics → cycleGraph, leave “directed” unchecked).",
      "Edge weights must be finite numbers; Dijkstra and A* additionally reject negative weights, and flow treats weights as capacities.",
      "twoSat takes clauses as JSON pairs of 1-based literals, e.g. [[1, 2], [-1, 3]]; negative literals are negated and 0 is rejected.",
      "DFS, topological sort, SCC and the lowlink passes are iterative, so a million-vertex chain cannot overflow the call stack — the textbook recursive versions can.",
    ],
    tags: ["graph", "adjacency list", "mutable", "map", "bfs", "dfs", "dijkstra"],
  },

  factory: {
    create: () => {
      const graph = new AdjacencyList(true);
      seedGraph(graph, DEMO_VERTICES, DIRECTED_SEED);
      return graph;
    },
    initialState:
      "Directed 8-vertex dependency graph: A→B(4), A→C(1), B→D(3), …, F→H(3), G→H(2); every edge carries data.cost = weight.",
  },

  methods: [
    ...graphCoreMethods<AdjacencyList>(),
    ...algorithmMethods<AdjacencyList>(),
  ],

  statics: [
    {
      name: "deserialize",
      signature: "static deserialize(json: unknown): AdjacencyList",
      doc: "Rebuild a list from the JSON record produced by serialize().",
      params: [
        {
          name: "json",
          type: "string | object",
          required: true,
          kind: "json",
          placeholder: '{"type":"AdjacencyList","version":1,"directed":true,"vertices":[]}',
          description: "Serialized AdjacencyList record (string or already-parsed object).",
        },
      ],
      invoke: (args) => makeLiveable(AdjacencyList.deserialize(arg(args, 0, "json"))),
      returnsInstance: true,
      formatResult: (value) => describeGraph(value as Graph),
    },
    ...generatorStatics({
      className: "AdjacencyList",
      create: (directed) => new AdjacencyList(directed),
      defaultDirected: true,
    }),
  ],

  visualizer: {
    view: "Graph + adjacency rows",
    note: "The drawing is the live graph (layered layout when directed, force otherwise). Highlighted vertices/edges, the step strip and the tables are the last algorithm result; run another algorithm or mutate the graph to clear them.",
    render(host, graph, ctx) {
      renderGraphPanel(host, graph, {
        seed: ctx.seed,
        caption: `adjacency list · ${graph.order} vertices · ${graph.size} edges · ${graph.directed ? "directed" : "undirected"}`,
        below(box, live) {
          const { rows, headers } = adjacencyRows(live);
          const gridHost = htmlEl("div");
          box.append(gridHost);
          renderGrid(gridHost, rows, {
            caption: "stored adjacency — one Map per vertex; O(deg) to read a row",
            headers,
            maxRows: 20,
          });
        },
      });
    },
    dispose(host) {
      disposeGraph(host);
    },
  },

  deriveState: (graph) => [
    ...graphSnapshot(graph),
    { label: "backing store", value: "Map<Vertex, {out, in}>", hint: "two Maps per vertex" },
    {
      label: "map entries (edges)",
      value: graph.directed ? String(graph.size * 2) : String(graph.size * 4),
      hint: graph.directed ? "out + in per edge" : "out + in at both ends",
    },
  ],
});
