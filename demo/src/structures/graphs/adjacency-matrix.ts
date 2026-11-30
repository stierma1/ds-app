/**
 * AdjacencyMatrix — dense V×V grid of Edge references.
 *
 * Seeded with an undirected, weighted graph (two triangles joined by bridges, one
 * leaf, one isolated vertex) so MST, bridges, articulation points and an Euler trail
 * are all demonstrable; the matrix itself is the teaching point.
 */
import { AdjacencyMatrix } from "@ds/graphs/index.ts";
import type { Graph } from "@ds/graphs/index.ts";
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

const MATRIX_CELL_CAP = 24;

interface MatrixView {
  rows: GridValue[][];
  headers: string[];
  rowHeaders: string[];
  highlightCells: Array<[number, number]>;
  filled: number;
  total: number;
}

/** Rebuild the V×V view through the public contract (the matrix is not introspectable). */
function matrixView(graph: Graph): MatrixView {
  const vertices = [...graph.vertices()];
  const index = new Map(vertices.map((vertex, position) => [vertex, position] as const));
  const rows: GridValue[][] = vertices.map(() => []);
  let filled = 0;
  for (let row = 0; row < vertices.length; row += 1) {
    for (let column = 0; column < vertices.length; column += 1) {
      const edge = graph.getEdge(vertices[row], vertices[column]);
      if (edge !== undefined) filled += 1;
      rows[row].push(edge === undefined ? "·" : edge.weight);
    }
  }
  const result = lastResult(graph);
  const highlightCells: Array<[number, number]> = [];
  for (const edge of result?.edges ?? []) {
    const from = index.get(edge.from);
    const to = index.get(edge.to);
    if (from === undefined || to === undefined) continue;
    highlightCells.push([from, to]);
    if (!graph.directed) highlightCells.push([to, from]);
  }
  return {
    rows,
    headers: vertices.map(v),
    rowHeaders: vertices.map(v),
    highlightCells,
    filled,
    total: vertices.length * vertices.length,
  };
}

export const adjacencyMatrix = defineStructure<AdjacencyMatrix>({
  meta: {
    id: "adjacency-matrix",
    name: "AdjacencyMatrix",
    module: "graphs",
    phase: 1,
    state: "plain",
    family: "Dense V×V matrix",
    summary:
      "Dense V×V array of edge references: O(1) edge insertion, lookup and removal regardless of degree, paid for with O(V²) memory and O(V) neighbour and degree scans.",
    useCases:
      "Reach for AdjacencyMatrix when the graph is dense (E close to V²) or when hasEdge() dominates the workload and the vertex set stays small: exam scheduling, small constraint graphs, Floyd-Warshall-style all-pairs computation, and any algorithm whose inner loop repeatedly asks “is there an edge between these two?”. Because the cell is a direct index rather than a Map lookup, it also wins constant-factor comparisons against AdjacencyList for very hot membership tests. The trade-off is brutal on memory: a 10 000-vertex matrix is 100 million cells, roughly 800 MB of pointers even before any edge objects — for a graph that actually has a few hundred thousand edges, an adjacency list or CSR uses orders of magnitude less. It also degrades iteration: neighbors() and degree() scan a whole row in O(V) even for a degree-1 vertex, and edges() is O(V²), so every algorithm pays that up front. Use it for genuinely dense or very small graphs; otherwise prefer AdjacencyList (mutable) or CSR (read-only analytics).",
    complexity: [
      { operation: "addVertex", bound: "O(V)", note: "pushes a cell onto every existing row" },
      { operation: "removeVertex", bound: "O(V²)", note: "splices a column out of every row" },
      { operation: "addEdge / removeEdge", bound: "O(1)", note: "one (two when undirected) cell writes" },
      { operation: "hasEdge / getEdge", bound: "O(1)", note: "direct cell index; the headline advantage" },
      { operation: "neighbors / outDegree", bound: "O(V)", note: "row scan regardless of degree" },
      { operation: "inDegree", bound: "O(V)", note: "strided column scan when directed" },
      { operation: "degree", bound: "O(V)", note: "row (+ column when directed)" },
      { operation: "vertices / edges", bound: "O(V) / O(V²)", note: "every algorithm pays O(V²) up front" },
      { operation: "memory", bound: "O(V²)", note: "independent of E" },
      { operation: "bfs / dfs", bound: "O(V²+E)", note: "buildAdjacency scans the matrix" },
      { operation: "dijkstra / aStar", bound: "O(V² + (V+E) log V)" },
      { operation: "floydWarshall", bound: "O(V³) time, O(V²) space" },
      { operation: "minimumSpanningTree", bound: "O(V² + E log V)", note: "matrix scan dominates on sparse inputs" },
    ],
    caveats: [
      "O(V²) memory regardless of E: a 10 000-vertex graph is 100 000 000 cells (≈ 800 MB of pointers) even with zero edges.",
      "neighbors(), degree() and inDegree() are O(V) row/column scans; edges() is O(V²), so every algorithm run on a matrix starts with that scan.",
      "addVertex is O(V) and removeVertex is O(V²) because indices shift and rows must be rebuilt.",
      "This seeded instance is UNDIRECTED, so topologicalSort, edmondsKarp and maxFlow throw TypeError until you generate a directed graph (Statics → randomDag, or cycleGraph with “directed” checked).",
      "twoSat takes clauses as JSON pairs of 1-based literals, e.g. [[1, 2], [-1, 3]]; negative literals are negated and 0 is rejected.",
      "DFS, topological sort, SCC and the lowlink passes are iterative, so a million-vertex chain cannot overflow the call stack — the textbook recursive versions can.",
    ],
    tags: ["graph", "adjacency matrix", "dense", "O(V²)", "floyd-warshall"],
  },

  factory: {
    create: () => {
      const graph = new AdjacencyMatrix(false);
      seedGraph(graph, DEMO_VERTICES, UNDIRECTED_SEED);
      return graph;
    },
    initialState:
      "Undirected 8-vertex graph: triangles A-B-C and D-E-F-G, bridges C—D(5) and D—E(2), plus isolated H — 8 edges, cost = weight.",
  },

  methods: [
    ...graphCoreMethods<AdjacencyMatrix>(),
    ...algorithmMethods<AdjacencyMatrix>(),
  ],

  statics: [
    {
      name: "deserialize",
      signature: "static deserialize(json: unknown): AdjacencyMatrix",
      doc: "Rebuild a matrix from the JSON record produced by serialize().",
      params: [
        {
          name: "json",
          type: "string | object",
          required: true,
          kind: "json",
          placeholder: '{"type":"AdjacencyMatrix","version":1,"directed":false,"vertices":[]}',
          description: "Serialized AdjacencyMatrix record.",
        },
      ],
      invoke: (args) => makeLiveable(AdjacencyMatrix.deserialize(arg(args, 0, "json"))),
      returnsInstance: true,
      formatResult: (value) => describeGraph(value as Graph),
    },
    ...generatorStatics({
      className: "AdjacencyMatrix",
      create: (directed) => new AdjacencyMatrix(directed),
      defaultDirected: false,
    }),
  ],

  visualizer: {
    view: "Adjacency matrix + graph",
    note: "The table is the actual V×V matrix (rebuilt through hasEdge for display); filled cells are edges and “·” is empty. Both the table and the drawing track the live graph, and the highlighted cells are the last algorithm's edge result.",
    render(host, graph, ctx) {
      renderGraphPanel(host, graph, {
        seed: ctx.seed,
        caption: `adjacency matrix · ${graph.order} × ${graph.order} = ${graph.order * graph.order} cells for ${graph.size} edges · ${graph.directed ? "directed" : "undirected"}`,
        above(box, live) {
          if (live.order > MATRIX_CELL_CAP) {
            box.append(
              htmlEl("div", {
                className: "viz-caption",
                text: `matrix view hidden above ${MATRIX_CELL_CAP} vertices (${live.order} × ${live.order} = ${live.order * live.order} cells); the drawing below is still the live graph`,
              }),
            );
            return;
          }
          const view = matrixView(live);
          const gridHost = htmlEl("div");
          box.append(gridHost);
          renderGrid(gridHost, view.rows, {
            caption: `adjacency matrix — ${view.filled}/${view.total} cells filled (${((view.filled / Math.max(1, view.total)) * 100).toFixed(0)}%), “·” = no edge, numbers are weights`,
            headers: view.headers,
            rowHeaders: view.rowHeaders,
            highlightCells: view.highlightCells,
            maxRows: 30,
          });
        },
      });
    },
    dispose(host) {
      disposeGraph(host);
    },
  },

  deriveState: (graph) => {
    const cells = graph.order * graph.order;
    const filled = graph.directed ? graph.size : graph.size * 2;
    return [
      ...graphSnapshot(graph),
      { label: "matrix cells", value: `${graph.order}² = ${cells}`, hint: "allocated even when empty" },
      { label: "cells filled", value: `${filled} / ${cells}` },
      {
        label: "pointer bytes",
        value: `≈ ${((cells * 8) / 1024).toFixed(1)} KiB`,
        hint: "one Edge reference per cell, before edge objects",
      },
    ];
  },
});
