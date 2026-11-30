/**
 * EdgeList — a flat array of Edge objects plus a vertex Map, with no index at all.
 *
 * Seeded with the same undirected graph as the matrix (triangles, bridges, leaf and
 * isolated vertex) because Kruskal, the lowlink pass and Euler trails are the
 * algorithms that actually suit this representation.
 */
import { EdgeList } from "@ds/graphs/index.ts";
import type { Edge, Graph } from "@ds/graphs/index.ts";
import { arg, defineStructure } from "../../registry/types.ts";
import { disposeGraph, htmlEl, renderGrid } from "../../viz/index.ts";
import type { GridValue } from "../../viz/index.ts";
import { algorithmMethods, generatorStatics } from "./algorithms.ts";
import { describeGraph, graphCoreMethods } from "./core.ts";
import {
  DEMO_VERTICES,
  UNDIRECTED_SEED,
  graphSnapshot,
  lastResult,
  makeLiveable,
  renderGraphPanel,
  seedGraph,
  v,
} from "./shared.ts";

interface EdgeView {
  rows: GridValue[][];
  highlightRows: number[];
}

/** The flat edge array as a table, highlighting the last result's edges. */
function edgeView(graph: Graph): EdgeView {
  const edges = [...graph.edges()];
  const result = lastResult(graph);
  const hot = new Set(
    (result?.edges ?? []).map((edge) => `${String(edge.from)}->${String(edge.to)}`),
  );
  const highlightRows: number[] = [];
  edges.forEach((edge, index) => {
    if (
      hot.has(`${String(edge.from)}->${String(edge.to)}`) ||
      hot.has(`${String(edge.to)}->${String(edge.from)}`)
    ) {
      highlightRows.push(index);
    }
  });
  return {
    rows: edges.map((edge: Edge) => [v(edge.from), v(edge.to), edge.weight]),
    highlightRows,
  };
}

export const edgeList = defineStructure<EdgeList>({
  meta: {
    id: "edge-list",
    name: "EdgeList",
    module: "graphs",
    phase: 1,
    state: "plain",
    family: "Flat edge array",
    summary:
      "Graph stored as one flat array of Edge objects plus a vertex Map — the smallest per-edge overhead and the cheapest edges() copy, at the cost of an O(E) scan for every lookup, neighbour query and degree count.",
    useCases:
      "EdgeList is a staging container, not a working graph: it is what you use when the algorithm is edge-centric and the vertices barely matter. Kruskal reads edges once, sorts them by weight and unions endpoints; CSR.from() consumes the flat edge array without a dedupe pass; a storage or serialization layer that ships edge records around needs no per-vertex structure at all. Bulk-loading is the trap — addEdge scans for duplicates, so building E edges is O(E²) — which makes deserialize() quadratic on large inputs and is why the library itself points you at AdjacencyList for construction. Neighbour queries are O(E) full scans, degree is O(E), and even hasEdge is O(E); a matrix answers the same question in O(1). The trade-off is therefore: smallest memory per edge, best edge-order story (sorting, streaming, replaying a log), worst query story of the four — keep it linear and temporary, then convert.",
    complexity: [
      { operation: "addVertex / hasVertex", bound: "O(1) expected", note: "Map lookup" },
      { operation: "addEdge", bound: "O(E)", note: "scans for a duplicate first → bulk build is O(E²)" },
      { operation: "hasEdge / getEdge", bound: "O(E)", note: "linear scan; the sharp edge of this representation" },
      { operation: "removeEdge", bound: "O(E)", note: "scan + splice" },
      { operation: "neighbors / incidentEdges", bound: "O(E)", note: "scans every edge regardless of degree" },
      { operation: "degree / inDegree / outDegree", bound: "O(E)" },
      { operation: "vertices / edges", bound: "O(V) / O(E)", note: "edges() is a free array copy — the one cheap operation" },
      { operation: "kruskal (MST)", bound: "O(E log E)", note: "the natural consumer of this shape" },
      { operation: "bfs / dfs", bound: "O(V+E)", note: "buildAdjacency hides the O(E) copy" },
      { operation: "dijkstra / aStar", bound: "O((V+E) log V)" },
      { operation: "transpose / clone", bound: "O(E²)", note: "each insert re-scans" },
    ],
    caveats: [
      "Every lookup is O(E): hasEdge, getEdge, neighbors, incidentEdges and all three degree queries scan the whole array.",
      "addEdge is O(E), so bulk-loading E edges is O(E²); transpose, clone and deserialize inherit that bound. Prefer AdjacencyList for construction.",
      "There is no adjacency index, so this is a staging container for Kruskal/CSR.from/storage — not a general-purpose working graph.",
      "This seeded instance is UNDIRECTED, so topologicalSort, edmondsKarp and maxFlow throw TypeError here; generate a directed graph from Statics when you need them.",
      "twoSat takes clauses as JSON pairs of 1-based literals, e.g. [[1, 2], [-1, 3]]; negative literals are negated and 0 is rejected.",
      "DFS, topological sort, SCC and the lowlink passes are iterative, so a million-vertex chain cannot overflow the call stack — the textbook recursive versions can.",
    ],
    tags: ["graph", "edge list", "kruskal", "edge-centric", "storage"],
  },

  factory: {
    create: () => {
      const graph = new EdgeList(false);
      seedGraph(graph, DEMO_VERTICES, UNDIRECTED_SEED);
      return graph;
    },
    initialState:
      "Undirected 8-vertex graph with 8 edges stored in one flat array: A—B(4), B—C(1), C—A(2), C—D(5), D—E(2), D—F(2), F—G(6), G—D(3); H is isolated.",
  },

  methods: [
    ...graphCoreMethods<EdgeList>(),
    ...algorithmMethods<EdgeList>(),
  ],

  statics: [
    {
      name: "deserialize",
      signature: "static deserialize(json: unknown): EdgeList",
      doc: "Rebuild an edge list from the JSON record produced by serialize() — O(E²) because of addEdge.",
      params: [
        {
          name: "json",
          type: "string | object",
          required: true,
          kind: "json",
          placeholder: '{"type":"EdgeList","version":1,"directed":false,"vertices":[]}',
          description: "Serialized EdgeList record.",
        },
      ],
      invoke: (args) => makeLiveable(EdgeList.deserialize(arg(args, 0, "json"))),
      returnsInstance: true,
      formatResult: (value) => describeGraph(value as Graph),
    },
    ...generatorStatics({
      className: "EdgeList",
      create: (directed) => new EdgeList(directed),
      defaultDirected: false,
    }),
  ],

  visualizer: {
    view: "Edge array + graph",
    note: "The table above the drawing is the actual flat edge array in insertion order; highlighted rows and edges are the last algorithm's result. Lookup is a linear scan of exactly this array.",
    render(host, graph, ctx) {
      renderGraphPanel(host, graph, {
        seed: ctx.seed,
        caption: `edge list · ${graph.size} edge records · ${graph.order} vertices · ${graph.directed ? "directed" : "undirected"}`,
        above(box, live) {
          const view = edgeView(live);
          const gridHost = htmlEl("div");
          box.append(gridHost);
          renderGrid(gridHost, view.rows, {
            caption: `edge array — hasEdge/neighbors scan all ${live.size} entries (O(E)); row numbers are insertion order`,
            headers: ["from", "to", "weight"],
            rowHeaders: view.rows.map((_, index) => String(index)),
            highlightRows: view.highlightRows,
            maxRows: 26,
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
    { label: "edge records", value: String(graph.size), hint: "one Edge object per logical edge" },
    { label: "lookup", value: "O(E) linear scan", hint: "no index of any kind" },
    {
      label: "bulk build",
      value: "O(E²)",
      hint: "addEdge scans for duplicates before every push",
    },
  ],
});
