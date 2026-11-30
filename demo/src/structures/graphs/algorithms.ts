/**
 * The 19 graph algorithms and the 8 graph generators, described once and attached to
 * every representation.
 *
 * Each algorithm invokes the library's free function with the live graph as the first
 * argument, then records an `AlgorithmResult` (highlighted vertices/edges, ordered
 * step strip, table) so the visualizer can draw the answer instead of a JSON blob.
 */
import {
  aStar,
  articulationPoints,
  bellmanFord,
  biconnectedComponents,
  bipartiteMatching,
  bfs,
  bridges,
  completeBipartiteGraph,
  completeGraph,
  connectedComponents,
  cycleGraph,
  dfs,
  dijkstra,
  edmondsKarp,
  eulerPath,
  floydWarshall,
  gridGraph,
  maxFlow,
  minCostMaxFlow,
  minimumSpanningTree,
  pathGraph,
  randomDag,
  randomGraph,
  starGraph,
  stronglyConnectedComponents,
  topologicalSort,
  twoSat,
} from "@ds/graphs/index.ts";
import type { Edge, Graph, Vertex } from "@ds/graphs/index.ts";
import { arg, optArg } from "../../registry/types.ts";
import type {
  MethodDescriptor,
  ParamDescriptor,
  StaticMethodDescriptor,
} from "../../registry/types.ts";
import { describeGraph } from "./core.ts";
import {
  displayDistance,
  forgetResult,
  makeLiveable,
  pathEdges,
  rememberResult,
  tightEdges,
  totalWeight,
  v,
} from "./shared.ts";
import type { AlgorithmResult, ResultTable } from "./shared.ts";

/* -------------------------------------------------------------------------- */
/* Parameter helpers                                                           */
/* -------------------------------------------------------------------------- */

const vertexNote =
  "Vertex key: a letter like A in the seeded graph, or a number like 0 after generating one.";

const startParam: ParamDescriptor = {
  name: "start",
  type: "Vertex",
  required: true,
  kind: "value",
  placeholder: "A",
  description: `Start vertex. ${vertexNote}`,
};

const sourceParam: ParamDescriptor = {
  name: "source",
  type: "Vertex",
  required: true,
  kind: "value",
  placeholder: "A",
  description: `Source vertex. ${vertexNote}`,
};

const sinkParam: ParamDescriptor = {
  name: "sink",
  type: "Vertex",
  required: true,
  kind: "value",
  placeholder: "H",
  description: `Sink vertex. ${vertexNote}`,
};

const targetParam: ParamDescriptor = {
  name: "target",
  type: "Vertex",
  required: true,
  kind: "value",
  placeholder: "H",
  description: `Target vertex. ${vertexNote}`,
};

const mstAlgorithmParam: ParamDescriptor = {
  name: "algorithm",
  type: '"prim" | "kruskal"',
  required: false,
  kind: "enum",
  default: "prim",
  choices: [
    { label: "prim (lazy heap)", value: "prim" },
    { label: "kruskal (sort + union-find)", value: "kruskal" },
  ],
  description: "Both are O(E log V); Kruskal returns weight-sorted edges.",
};

const flowAlgorithmParam: ParamDescriptor = {
  name: "algorithm",
  type: '"dinic" | "edmonds-karp"',
  required: false,
  kind: "enum",
  default: "dinic",
  choices: [
    { label: "dinic (default, O(V²E))", value: "dinic" },
    { label: "edmonds-karp (O(VE²))", value: "edmonds-karp" },
  ],
  description: "Dinic is faster except on tiny graphs.",
};

const heuristicParam: ParamDescriptor = {
  name: "heuristic",
  type: "(v: Vertex) => number",
  required: false,
  kind: "enum",
  default: "zero",
  choices: [
    { label: "zero — behaves exactly like Dijkstra", value: "zero" },
    { label: "unit — 1 per remaining hop", value: "unit" },
    { label: "letter index — A=0, B=1, … (not admissible)", value: "letter" },
  ],
  description:
    "Must be finite, non-negative and (for the closed set to be safe) consistent. Unit is admissible only while every weight is ≥ 1.",
};

function heuristicFor(choice: string): (vertex: Vertex) => number {
  switch (choice) {
    case "unit":
      return () => 1;
    case "letter":
      return (vertex) =>
        typeof vertex === "number"
          ? Math.abs(vertex)
          : Math.max(0, vertex.toUpperCase().charCodeAt(0) - 65);
    default:
      return () => 0;
  }
}

function asNumberMatrix(value: unknown): number[][] {
  return value as number[][];
}

function asVertexList(value: unknown): Vertex[] {
  if (!Array.isArray(value)) {
    throw new TypeError("left must be a JSON array of vertex keys, e.g. [\"A\", \"C\", \"E\"]");
  }
  return value as Vertex[];
}

/** Validate the JSON clause list before handing it to twoSat for its own validation. */
function asClauses(value: unknown): Array<[number, number]> {
  if (!Array.isArray(value)) {
    throw new TypeError('clauses must be a JSON array of pairs, e.g. [[1, 2], [-1, 3]]');
  }
  return value.map((clause, index) => {
    if (!Array.isArray(clause) || clause.length !== 2) {
      throw new TypeError(`clause ${index} must be a [literal, literal] pair`);
    }
    const [first, second] = clause as unknown[];
    for (const literal of [first, second]) {
      if (typeof literal !== "number" || !Number.isInteger(literal) || literal === 0) {
        throw new TypeError(`clause ${index}: literals must be non-zero integers`);
      }
    }
    return [first as number, second as number];
  });
}

/* -------------------------------------------------------------------------- */
/* Result helpers                                                              */
/* -------------------------------------------------------------------------- */

function finish<T>(graph: Graph, result: AlgorithmResult, value: T): T {
  rememberResult(graph, result);
  return value;
}

function componentsTable(
  caption: string,
  components: readonly (readonly Vertex[])[],
): ResultTable {
  return {
    caption,
    headers: ["#", "vertices", "size"],
    rows: components.map((component, index) => [
      index,
      component.map((vertex) => v(vertex)).join(", "),
      component.length,
    ]),
  };
}

function edgeTable(caption: string, edges: readonly Edge[]): ResultTable {
  return {
    caption,
    headers: ["from", "to", "weight"],
    rows: edges.map((edge) => [v(edge.from), v(edge.to), edge.weight]),
  };
}

function distanceTable(
  graph: Graph,
  distances: ReadonlyMap<Vertex, number>,
  caption: string,
): ResultTable {
  return {
    caption,
    headers: ["vertex", "distance"],
    rows: [...graph.vertices()].map((vertex) => [
      v(vertex),
      displayDistance(distances.get(vertex)),
    ]),
  };
}

function defaultLeft(graph: Graph): Vertex[] {
  return [...graph.vertices()].filter((_, index) => index % 2 === 0);
}

/* -------------------------------------------------------------------------- */
/* Algorithm methods                                                           */
/* -------------------------------------------------------------------------- */

export function algorithmMethods<I extends Graph>(): MethodDescriptor<I>[] {
  const methods: MethodDescriptor<I>[] = [
    {
      name: "bfs",
      signature: "bfs(start: Vertex): Vertex[]",
      doc: "Breadth-first visit order from start (weights ignored, reachable vertices only).",
      params: [startParam],
      invoke: (graph, args) => {
        const start = arg<Vertex>(args, 0, "start");
        const order = bfs(graph, start);
        return finish(
          graph,
          {
            label: "BFS",
            summary: `${order.length} of ${graph.order} vertices reachable from ${v(start)} — the strip is the queue order, one level at a time`,
            nodes: order,
            sequence: order,
            sequenceLabel: "BFS visit order",
            table: {
              caption: "reachable set",
              headers: ["reachable", "unreachable"],
              rows: [[
                order.map(v).join(", ") || "—",
                [...graph.vertices()].filter((vertex) => !order.includes(vertex)).map(v).join(", ") || "—",
              ]],
            },
            footnote: "O(V+E): buildAdjacency once, then one queue pass. Direction follows graph.directed.",
          },
          order,
        );
      },
      resultKind: "list",
    },
    {
      name: "dfs",
      signature: "dfs(start: Vertex): Vertex[]",
      doc: "Depth-first preorder from start, iterative (no call-stack limit).",
      params: [startParam],
      invoke: (graph, args) => {
        const start = arg<Vertex>(args, 0, "start");
        const order = dfs(graph, start);
        return finish(
          graph,
          {
            label: "DFS",
            summary: `${order.length} of ${graph.order} vertices reached from ${v(start)} — preorder (visit before children)`,
            nodes: order,
            sequence: order,
            sequenceLabel: "DFS preorder",
            footnote: "O(V+E), explicit stack, neighbours pushed in reverse so the order matches the recursive version.",
          },
          order,
        );
      },
      resultKind: "list",
    },
    {
      name: "connectedComponents",
      signature: "connectedComponents(): Vertex[][]",
      doc: "Components of the undirected view (weak components when the graph is directed).",
      invoke: (graph) => {
        const components = connectedComponents(graph);
        return finish(
          graph,
          {
            label: "connected components",
            summary: `${components.length} component${components.length === 1 ? "" : "s"} in the ${graph.directed ? "weakly connected" : "undirected"} view`,
            nodes: components.flat(),
            table: componentsTable(
              `components (${graph.directed ? "weak" : "undirected"})`,
              components,
            ),
            footnote: "Direction is ignored, so a directed graph yields weakly connected components.",
          },
          components,
        );
      },
      resultKind: "json",
    },
    {
      name: "topologicalSort",
      signature: "topologicalSort(): Vertex[]",
      doc: "Kahn's algorithm: a linear order with every arc pointing forward; throws RangeError on a cycle.",
      invoke: (graph) => {
        const order = topologicalSort(graph);
        return finish(
          graph,
          {
            label: "topological sort",
            summary: `${order.length} vertices ordered — every arc points forward`,
            nodes: order,
            sequence: order,
            sequenceLabel: "topological order (Kahn)",
            footnote: "Requires a directed graph; ties are broken by vertex insertion order.",
          },
          order,
        );
      },
      resultKind: "list",
      note: "Directed only — throws TypeError on an undirected graph. Generate a directed graph with randomDag/directed in Statics.",
    },
    {
      name: "dijkstra",
      signature: "dijkstra(source: Vertex): Map<Vertex, number>",
      doc: "Single-source non-negative shortest distances (binary heap, lazy deletion).",
      params: [sourceParam],
      invoke: (graph, args) => {
        const source = arg<Vertex>(args, 0, "source");
        const distances = dijkstra(graph, source);
        const reachable = [...distances.entries()].filter(([, distance]) => Number.isFinite(distance));
        const settleOrder = [...distances.entries()]
          .filter(([, distance]) => Number.isFinite(distance))
          .sort((a, b) => a[1] - b[1] || String(a[0]).localeCompare(String(b[0])))
          .map(([vertex]) => vertex);
        const farthest = reachable.reduce(
          (best, [, distance]) => Math.max(best, distance),
          0,
        );
        return finish(
          graph,
          {
            label: "Dijkstra",
            summary: `${reachable.length}/${graph.order} vertices reachable from ${v(source)}; farthest distance ${farthest === 0 ? "0" : String(farthest)}`,
            nodes: settleOrder,
            edges: tightEdges(graph, distances),
            sequence: settleOrder,
            sequenceLabel: "vertices ordered by final distance",
            table: distanceTable(graph, distances, `distances from ${v(source)}`),
            footnote: "O((V+E) log V). Highlighted edges are tight (d[u] + w = d[v]): the shortest-path tree.",
          },
          distances,
        );
      },
      resultKind: "map",
    },
    {
      name: "bellmanFord",
      signature: "bellmanFord(source: Vertex): Map<Vertex, number>",
      doc: "Single-source shortest distances with negative weights; throws RangeError on a reachable negative cycle.",
      params: [sourceParam],
      invoke: (graph, args) => {
        const source = arg<Vertex>(args, 0, "source");
        const distances = bellmanFord(graph, source);
        const reachable = [...distances.entries()].filter(([, distance]) => Number.isFinite(distance));
        return finish(
          graph,
          {
            label: "Bellman-Ford",
            summary: `${reachable.length}/${graph.order} vertices reachable from ${v(source)} — no negative cycle found`,
            nodes: reachable.map(([vertex]) => vertex),
            edges: tightEdges(graph, distances),
            table: distanceTable(graph, distances, `distances from ${v(source)}`),
            footnote: "O(V·E) worst case, early exit when a round changes nothing.",
          },
          distances,
        );
      },
      resultKind: "map",
    },
    {
      name: "floydWarshall",
      signature: "floydWarshall(): number[][]",
      doc: "All-pairs shortest distances as a V×V matrix; negative cycles are not detected.",
      invoke: (graph) => {
        const matrix = floydWarshall(graph);
        const vertices = [...graph.vertices()];
        const labels = vertices.map(v);
        const reachablePairs = matrix.flat().filter((distance) => Number.isFinite(distance)).length;
        return finish(
          graph,
          {
            label: "Floyd-Warshall",
            summary: `${vertices.length}×${vertices.length} = ${vertices.length * vertices.length} distances (${reachablePairs} finite) — every cell is one entry of the answer`,
            table: {
              caption: "all-pairs distance matrix (∞ = unreachable)",
              headers: ["from \\ to", ...labels],
              rowHeaders: labels,
              rows: matrix.map((row) => row.map((distance) => displayDistance(distance))),
            },
            footnote: "O(V³) time, O(V²) space — the same memory shape as the adjacency matrix.",
          },
          matrix,
        );
      },
      formatResult: (value) =>
        asNumberMatrix(value)
          .map((row) => row.map((distance) => displayDistance(distance)).join("\t"))
          .join("\n"),
      resultKind: "json",
    },
    {
      name: "aStar",
      signature: "aStar(source: Vertex, target: Vertex, heuristic?: (v) => number): { distance, path }",
      doc: "Point-to-point shortest path with a heuristic, stopping when target is settled.",
      params: [sourceParam, targetParam, heuristicParam],
      invoke: (graph, args) => {
        const source = arg<Vertex>(args, 0, "source");
        const target = arg<Vertex>(args, 1, "target");
        const choice = optArg<string>(args, 2) ?? "zero";
        const result = aStar(graph, source, target, heuristicFor(choice));
        const found = result.path.length > 0;
        return finish(
          graph,
          {
            label: "A*",
            summary: found
              ? `${v(source)} → ${v(target)} in ${result.distance} over ${result.path.length - 1} edge(s) with heuristic “${choice}”`
              : `${v(target)} is unreachable from ${v(source)} (distance ∞)`,
            nodes: result.path,
            edges: pathEdges(result.path),
            sequence: result.path,
            sequenceLabel: "reconstructed path",
            table: {
              caption: "result",
              headers: ["field", "value"],
              rows: [
                ["distance", displayDistance(result.distance)],
                ["path", result.path.map(v).join(" → ") || "—"],
                ["heuristic", choice],
              ],
            },
            footnote: "A zero heuristic is exactly Dijkstra; a letter-index heuristic can overestimate on weighted graphs and lose optimality.",
          },
          result,
        );
      },
      resultKind: "json",
      formatResult: (value) => {
        const found = value as { distance: number; path: Vertex[] };
        return `${displayDistance(found.distance)}   // ${found.path.map((vertex) => v(vertex)).join(" → ") || "(no path)"}`;
      },
    },
    {
      name: "minimumSpanningTree",
      signature: 'minimumSpanningTree(algorithm?: "prim" | "kruskal"): Edge[]',
      doc: "Minimum spanning forest of an undirected graph; throws TypeError when directed.",
      params: [mstAlgorithmParam],
      invoke: (graph, args) => {
        const algorithm = optArg<string>(args, 0) === "kruskal" ? "kruskal" : "prim";
        const edges = minimumSpanningTree(graph, { algorithm });
        return finish(
          graph,
          {
            label: "minimum spanning tree",
            summary: `${edges.length} edges, total weight ${totalWeight(edges)} (${algorithm})${edges.length < graph.order - 1 ? " — a spanning forest across components" : ""}`,
            edges,
            table: edgeTable(`MST edges (${algorithm}, weight-sorted for Kruskal)`, edges),
            footnote: "O(E log V) either way; Prim avoids the sort, Kruskal returns weight-sorted edges.",
          },
          edges,
        );
      },
      resultKind: "list",
      note: "Undirected only — throws TypeError on a directed graph. Generate an undirected graph in Statics (leave directed unchecked).",
    },
    {
      name: "stronglyConnectedComponents",
      signature: "stronglyConnectedComponents(): Vertex[][]",
      doc: "Tarjan SCC, iterative; on an undirected graph each connected component is one SCC.",
      invoke: (graph) => {
        const components = stronglyConnectedComponents(graph);
        const acyclic = components.every((component) => component.length === 1);
        return finish(
          graph,
          {
            label: "strongly connected components",
            summary: `${components.length} SCC${components.length === 1 ? "" : "s"}${acyclic ? " — all singletons, so the graph is acyclic" : `, largest has ${Math.max(...components.map((component) => component.length))} vertices`}`,
            nodes: components.flat(),
            table: componentsTable("SCCs (emitted sink-first)", components),
            footnote: "O(V+E), iterative Tarjan; components come out in reverse topological order of the condensation.",
          },
          components,
        );
      },
      resultKind: "json",
    },
    {
      name: "bridges",
      signature: "bridges(): Edge[]",
      doc: "Edges whose removal disconnects the graph; throws TypeError when directed.",
      invoke: (graph) => {
        const edges = bridges(graph);
        return finish(
          graph,
          {
            label: "bridges",
            summary: `${edges.length} bridge${edges.length === 1 ? "" : "s"} — removing one increases the component count`,
            edges,
            table: edgeTable("bridges (lowlink pass)", edges),
            footnote: "O(V+E); the parent edge is skipped by Edge identity, not by vertex.",
          },
          edges,
        );
      },
      resultKind: "list",
      note: "Undirected only — throws TypeError on a directed graph.",
    },
    {
      name: "articulationPoints",
      signature: "articulationPoints(): Vertex[]",
      doc: "Cut vertices whose removal disconnects the graph; throws TypeError when directed.",
      invoke: (graph) => {
        const vertices = articulationPoints(graph);
        return finish(
          graph,
          {
            label: "articulation points",
            summary: `${vertices.length} cut vertices${vertices.length === 0 ? " — the graph stays connected without any single vertex" : ""}`,
            nodes: vertices,
            table: {
              caption: "cut vertices",
              headers: ["vertex", "degree"],
              rows: vertices.map((vertex) => [v(vertex), graph.degree(vertex)]),
            },
          },
          vertices,
        );
      },
      resultKind: "list",
      note: "Undirected only — throws TypeError on a directed graph.",
    },
    {
      name: "biconnectedComponents",
      signature: "biconnectedComponents(): Edge[][]",
      doc: "Maximal edge sets with no articulation point; bridges come out as single-edge sets.",
      invoke: (graph) => {
        const components = biconnectedComponents(graph);
        return finish(
          graph,
          {
            label: "biconnected components",
            summary: `${components.length} biconnected edge groups (bridges are size-1 groups)`,
            edges: components.flat(),
            table: {
              caption: "biconnected components",
              headers: ["#", "edges", "size"],
              rows: components.map((component, index) => [
                index,
                component.map((edge) => `${v(edge.from)}—${v(edge.to)}`).join(", "),
                component.length,
              ]),
            },
          },
          components,
        );
      },
      resultKind: "json",
      note: "Undirected only — throws TypeError on a directed graph.",
    },
    {
      name: "eulerPath",
      signature: "eulerPath(): Vertex[] | undefined",
      doc: "Hierholzer trail using every edge once; undefined when degree/connectivity conditions fail.",
      invoke: (graph) => {
        const walk = eulerPath(graph);
        const summary = walk === undefined
          ? "no Euler path — the degree conditions or the connectivity check failed"
          : walk.length === 0
            ? "the graph has no edges, so the walk is empty"
            : `${walk.length - 1} edges walked in one trail (${walk.length} vertices)`;
        return finish(
          graph,
          {
            label: "Euler path",
            summary,
            nodes: walk ?? [],
            edges: walk === undefined ? [] : pathEdges(walk),
            sequence: walk ?? [],
            sequenceLabel: "Euler walk",
            footnote:
              "Undirected: 0 or 2 odd-degree vertices. Directed: at most one +1 and one -1 imbalance, and all non-isolated vertices connected.",
          },
          walk,
        );
      },
      resultKind: "list",
      formatResult: (value) =>
        value === undefined
          ? "undefined   // no Euler path: the degree conditions or the connectivity check failed"
          : `[${(value as Vertex[]).length}]  ${(value as Vertex[]).map((vertex) => v(vertex)).join(" → ")}`,
    },
    {
      name: "edmondsKarp",
      signature: "edmondsKarp(source: Vertex, sink: Vertex): number",
      doc: "Max flow value with the O(V·E²) Edmonds-Karp augmenting-path algorithm.",
      params: [sourceParam, sinkParam],
      invoke: (graph, args) => {
        const source = arg<Vertex>(args, 0, "source");
        const sink = arg<Vertex>(args, 1, "sink");
        const flow = edmondsKarp(graph, source, sink);
        return finish(
          graph,
          {
            label: "Edmonds-Karp max flow",
            summary: `${v(source)} → ${v(sink)} carries ${flow} units of flow (capacity = edge weight)`,
            nodes: [source, sink],
            table: {
              caption: "result",
              headers: ["field", "value"],
              rows: [
                ["source", v(source)],
                ["sink", v(sink)],
                ["max flow", flow],
              ],
            },
            footnote: "O(V·E²); requires a directed graph and non-negative capacities.",
          },
          flow,
        );
      },
      resultKind: "number",
      note: "Directed only — throws TypeError on an undirected graph.",
    },
    {
      name: "maxFlow",
      signature: 'maxFlow(source: Vertex, sink: Vertex, algorithm?: "dinic" | "edmonds-karp"): number',
      doc: "Max flow value, Dinic by default (O(V²E), best on unit-capacity networks).",
      params: [sourceParam, sinkParam, flowAlgorithmParam],
      invoke: (graph, args) => {
        const source = arg<Vertex>(args, 0, "source");
        const sink = arg<Vertex>(args, 1, "sink");
        const algorithm = optArg<string>(args, 2) === "edmonds-karp" ? "edmonds-karp" : "dinic";
        const flow = maxFlow(graph, source, sink, { algorithm });
        return finish(
          graph,
          {
            label: "max flow",
            summary: `${v(source)} → ${v(sink)} carries ${flow} units of flow (${algorithm})`,
            nodes: [source, sink],
            table: {
              caption: "result",
              headers: ["field", "value"],
              rows: [
                ["algorithm", algorithm],
                ["max flow", flow],
              ],
            },
            footnote: "Capacity is the edge weight; requires a directed graph and non-negative capacities.",
          },
          flow,
        );
      },
      resultKind: "number",
      note: "Directed only — throws TypeError on an undirected graph.",
    },
    {
      name: "minCostMaxFlow",
      signature: "minCostMaxFlow(source: Vertex, sink: Vertex): { flow, cost }",
      doc: "Max flow at minimum cost via successive shortest paths with Johnson potentials.",
      params: [sourceParam, sinkParam],
      invoke: (graph, args) => {
        const source = arg<Vertex>(args, 0, "source");
        const sink = arg<Vertex>(args, 1, "sink");
        const result = minCostMaxFlow(graph, source, sink);
        return finish(
          graph,
          {
            label: "min-cost max flow",
            summary: `flow ${result.flow} at total cost ${result.cost} (${v(source)} → ${v(sink)})`,
            nodes: [source, sink],
            table: {
              caption: "result",
              headers: ["field", "value"],
              rows: [
                ["max flow", result.flow],
                ["total cost", result.cost],
              ],
            },
            footnote:
              "Capacity = edge weight; unit cost = edge.data.cost when present (the seeded edges carry cost = weight), else 0.",
          },
          result,
        );
      },
      resultKind: "json",
      formatResult: (value) => {
        const found = value as { flow: number; cost: number };
        return `flow ${found.flow}   // total cost ${found.cost}`;
      },
    },
    {
      name: "bipartiteMatching",
      signature: "bipartiteMatching(left?: Iterable<Vertex>): Edge[]",
      doc: "Hopcroft-Karp maximum matching for the partition given by `left`; direction is ignored.",
      params: [
        {
          name: "left",
          type: "Vertex[]",
          required: false,
          kind: "json",
          default: "alternating vertices",
          placeholder: '["A", "C", "E", "G"]',
          description:
            "JSON array of the left partition; every other vertex is treated as right. Blank = every other vertex in order, which is a starting point, not a guarantee of bipartiteness.",
        },
      ],
      invoke: (graph, args) => {
        const raw = optArg<unknown>(args, 0);
        const left = raw === undefined ? defaultLeft(graph) : asVertexList(raw);
        const edges = bipartiteMatching(graph, left);
        return finish(
          graph,
          {
            label: "bipartite matching",
            summary: `${edges.length} matched pair${edges.length === 1 ? "" : "s"} for left partition [${left.map(v).join(", ")}]`,
            edges,
            sequence: edges.flatMap((edge) => [edge.from, edge.to]),
            sequenceLabel: "matched pairs (left, right)",
            table: {
              caption: "matching",
              headers: ["left", "right"],
              rows: edges.map((edge) => [v(edge.from), v(edge.to)]),
            },
            footnote:
              "O(E·√V). Edges with both endpoints on the same side are silently dropped and bipartiteness is not verified.",
          },
          edges,
        );
      },
      resultKind: "list",
    },
    {
      name: "twoSat",
      signature: "twoSat(clauses: [number, number][], variables: number): boolean[] | undefined",
      doc: "2-SAT by SCC on the implication graph; returns an assignment or undefined when unsatisfiable.",
      params: [
        {
          name: "clauses",
          type: "[number, number][]",
          required: false,
          kind: "json",
          default: "[[1,2],[-1,3],[-2,-3]]",
          placeholder: "[[1,2],[-1,3],[-2,-3]]",
          description:
            "JSON array of clauses; literals are 1-based and a negative literal is negated. Blank = the three-clause demo.",
        },
        {
          name: "variables",
          type: "number",
          required: false,
          kind: "integer",
          default: "3",
          placeholder: "3",
          description: "Variable count (variables are x1 … xn). Blank = 3.",
        },
      ],
      invoke: (_graph, args) => {
        const rawClauses = optArg<unknown>(args, 0);
        const clauses = rawClauses === undefined
          ? [[1, 2], [-1, 3], [-2, -3]] as Array<[number, number]>
          : asClauses(rawClauses);
        const variables = optArg<number>(args, 1) ?? 3;
        const assignment = twoSat(clauses, variables);
        const table: ResultTable = {
          caption: "assignment",
          headers: ["variable", "value"],
          rows: assignment === undefined
            ? []
            : assignment.map((value, index) => [`x${index + 1}`, String(value)]),
        };
        return finish(
          _graph,
          {
            label: "2-SAT",
            summary:
              assignment === undefined
                ? `UNSATISFIABLE — a variable shares an SCC with its negation (${variables} variable(s), ${clauses.length} clause(s))`
                : `satisfiable — ${variables} variable(s), ${clauses.length} clause(s)`,
            table,
            footnote:
              "This algorithm does not read the graph: it builds a 2n-node implication graph from the clauses. Literals are 1-based; negative = negated.",
          },
          assignment,
        );
      },
      resultKind: "json",
      formatResult: (value) =>
        value === undefined
          ? "undefined   // UNSATISFIABLE — a variable shares an SCC with its negation"
          : `[${(value as boolean[]).length}]  ${(value as boolean[]).map((flag, index) => `x${index + 1}=${flag}`).join(", ")}`,
    },
  ];
  // Clear the previous highlight as soon as an algorithm starts, so a failed call
  // (e.g. topologicalSort on an undirected graph) cannot leave a stale result drawn.
  return methods.map((method) => ({
    ...method,
    invoke: (graph, args) => {
      forgetResult(graph);
      return method.invoke(graph, args);
    },
  }));
}

/* -------------------------------------------------------------------------- */
/* Generators (statics)                                                        */
/* -------------------------------------------------------------------------- */

function mulberry32(seed: number): () => number {
  let state = seed >>> 0 || 1;
  return () => {
    state = (state + 0x6d2b79f5) >>> 0;
    let t = state;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

const GENERATOR_SEED = 0x5eed1234;

/** Deterministic weights in 1…9 so generated graphs are legible and reproducible. */
function generatedWeight(from: number, to: number): number {
  return 1 + ((from * 7 + to * 13) % 9);
}

function demoCap(value: number, max: number, label: string): number {
  if (value > max) {
    throw new RangeError(
      `${label} ${value} exceeds the demo cap of ${max}; the page draws at most 80 vertices and a huge generator would freeze the layout`,
    );
  }
  return value;
}

export interface GeneratorStaticOptions {
  /** Name of the representation returned by every generator. */
  className: string;
  /** Build an empty, fillable graph with the requested direction. */
  create: (directed: boolean) => Graph;
  /** Convert the filled source graph into the representation (CSR.from); identity by default. */
  wrap?: (source: Graph) => Graph;
  /** Direction used when the optional `directed` checkbox is left blank. */
  defaultDirected: boolean;
}

function deliver(options: GeneratorStaticOptions, source: Graph): Graph {
  return makeLiveable(options.wrap === undefined ? source : options.wrap(source));
}

function countParam(
  name: string,
  placeholder: string,
  cap: number,
  description: string,
): ParamDescriptor {
  return {
    name,
    type: "number",
    required: true,
    kind: "integer",
    placeholder,
    description: `${description} (0…${cap}, demo cap).`,
  };
}

function orderParam(placeholder = "8", cap = 200): ParamDescriptor {
  return countParam(
    "order",
    placeholder,
    cap,
    "Vertex count; vertices are numbered 0…order-1",
  );
}

function directedParam(defaultDirected: boolean): ParamDescriptor {
  return {
    name: "direction",
    type: '"directed" | "undirected"',
    required: false,
    kind: "enum",
    default: defaultDirected ? "directed" : "undirected",
    choices: [
      { label: "directed", value: "directed" },
      { label: "undirected", value: "undirected" },
    ],
    description: `Direction of the generated graph; leave on “(default)” for the seeded default (${defaultDirected ? "directed" : "undirected"}).`,
  };
}

/** Read the direction enum, falling back to the structure's seeded direction. */
function readDirected(
  args: readonly unknown[],
  index: number,
  fallback: boolean,
): boolean {
  const choice = optArg<string>(args, index);
  if (choice === undefined) return fallback;
  return choice === "directed";
}

const probabilityParam: ParamDescriptor = {
  name: "probability",
  type: "number",
  required: true,
  kind: "number",
  placeholder: "0.35",
  description: "Edge probability in [0, 1]; 0.3–0.5 gives a readable graph.",
};

/**
 * The eight generators, exposed as statics. Each one builds a fresh graph of this
 * representation (CSR is built through `CSR.from`) and is deterministic: weights are
 * a pure function of the endpoints and the random source is a fixed-seed PRNG.
 */
export function generatorStatics(
  options: GeneratorStaticOptions,
): StaticMethodDescriptor[] {
  const directed = directedParam(options.defaultDirected);
  const signature = (name: string, params: string): string =>
    `static ${name}(${params}): ${options.className}`;

  const build = (
    fill: (graph: Graph) => void,
    directedness = options.defaultDirected,
  ): Graph => {
    const source = options.create(directedness);
    fill(source);
    return deliver(options, source);
  };

  return [
    {
      name: "pathGraph",
      signature: signature("pathGraph", "order: number, direction?: 'directed' | 'undirected'"),
      doc: `A single chain 0—1—2—…—order-1 (V-1 edges). Returns a fresh ${options.className}.`,
      params: [orderParam(), directed],
      invoke: (args) => {
        const order = demoCap(arg<number>(args, 0, "order"), 200, "order");
        const isDirected = readDirected(args, 1, options.defaultDirected);
        return build(
          (graph) => pathGraph(order, { graph, weight: generatedWeight }),
          isDirected,
        );
      },
      formatResult: (value) => describeGraph(value as Graph),
      returnsInstance: true,
    },
    {
      name: "cycleGraph",
      signature: signature("cycleGraph", "order: number, direction?: 'directed' | 'undirected'"),
      doc: `A closed ring; order > 2 has one extra edge closing the loop. Returns a fresh ${options.className}.`,
      params: [orderParam(), directed],
      invoke: (args) => {
        const order = demoCap(arg<number>(args, 0, "order"), 200, "order");
        const isDirected = readDirected(args, 1, options.defaultDirected);
        return build(
          (graph) => cycleGraph(order, { graph, weight: generatedWeight }),
          isDirected,
        );
      },
      formatResult: (value) => describeGraph(value as Graph),
      returnsInstance: true,
    },
    {
      name: "starGraph",
      signature: signature("starGraph", "order: number, direction?: 'directed' | 'undirected'"),
      doc: `One hub (vertex 0) joined to every other vertex. Returns a fresh ${options.className}.`,
      params: [orderParam(), directed],
      invoke: (args) => {
        const order = demoCap(arg<number>(args, 0, "order"), 200, "order");
        const isDirected = readDirected(args, 1, options.defaultDirected);
        return build(
          (graph) => starGraph(order, { graph, weight: generatedWeight }),
          isDirected,
        );
      },
      formatResult: (value) => describeGraph(value as Graph),
      returnsInstance: true,
    },
    {
      name: "completeGraph",
      signature: signature("completeGraph", "order: number, direction?: 'directed' | 'undirected'"),
      doc: `Every pair joined; E = V(V-1)/2 undirected or V(V-1) directed. Returns a fresh ${options.className}.`,
      params: [orderParam("6", 40), directed],
      invoke: (args) => {
        const order = demoCap(arg<number>(args, 0, "order"), 40, "order");
        const isDirected = readDirected(args, 1, options.defaultDirected);
        return build(
          (graph) => completeGraph(order, { graph, weight: generatedWeight }),
          isDirected,
        );
      },
      formatResult: (value) => describeGraph(value as Graph),
      returnsInstance: true,
    },
    {
      name: "completeBipartiteGraph",
      signature: signature("completeBipartiteGraph", "left: number, right: number, direction?: 'directed' | 'undirected'"),
      doc: `Every left vertex joined to every right vertex; left vertices are 0…left-1. Returns a fresh ${options.className}.`,
      params: [
        countParam("left", "4", 40, "Left partition size; left vertices are 0…left-1"),
        countParam("right", "3", 40, "Right partition size; right vertices follow the left ones"),
        directed,
      ],
      invoke: (args) => {
        const left = demoCap(arg<number>(args, 0, "left"), 40, "left");
        const right = demoCap(arg<number>(args, 1, "right"), 40, "right");
        if (left * right > 400) {
          throw new RangeError(`left × right = ${left * right} exceeds the demo cap of 400 edges`);
        }
        const isDirected = readDirected(args, 2, options.defaultDirected);
        return build(
          (graph) =>
            completeBipartiteGraph(left, right, { graph, weight: generatedWeight }),
          isDirected,
        );
      },
      formatResult: (value) => describeGraph(value as Graph),
      returnsInstance: true,
    },
    {
      name: "gridGraph",
      signature: signature("gridGraph", "rows: number, columns: number, direction?: 'directed' | 'undirected'"),
      doc: `4-neighbour lattice; vertex id = row * columns + column. Returns a fresh ${options.className}.`,
      params: [
        countParam("rows", "3", 40, "Grid rows"),
        countParam("columns", "3", 40, "Grid columns; vertex id = row * columns + column"),
        directed,
      ],
      invoke: (args) => {
        const rows = demoCap(arg<number>(args, 0, "rows"), 40, "rows");
        const columns = demoCap(arg<number>(args, 1, "columns"), 40, "columns");
        if (rows * columns > 400) {
          throw new RangeError(`rows × columns = ${rows * columns} exceeds the demo cap of 400 vertices`);
        }
        const isDirected = readDirected(args, 2, options.defaultDirected);
        return build(
          (graph) => gridGraph(rows, columns, { graph, weight: generatedWeight }),
          isDirected,
        );
      },
      formatResult: (value) => describeGraph(value as Graph),
      returnsInstance: true,
    },
    {
      name: "randomGraph",
      signature: signature("randomGraph", "order: number, probability: number, direction?: 'directed' | 'undirected'"),
      doc: `Erdős–Rényi G(V, p) with a fixed-seed PRNG, so every reload draws the same graph. Returns a fresh ${options.className}.`,
      params: [orderParam(), probabilityParam, directed],
      invoke: (args) => {
        const order = demoCap(arg<number>(args, 0, "order"), 200, "order");
        const probability = arg<number>(args, 1, "probability");
        const isDirected = readDirected(args, 2, options.defaultDirected);
        return build(
          (graph) =>
            randomGraph(order, probability, {
              graph,
              weight: generatedWeight,
              random: mulberry32(GENERATOR_SEED + order * 31 + Math.round(probability * 1000)),
            }),
          isDirected,
        );
      },
      formatResult: (value) => describeGraph(value as Graph),
      returnsInstance: true,
    },
    {
      name: "randomDag",
      signature: signature("randomDag", "order: number, probability: number"),
      doc: `Directed acyclic graph (always directed): arcs only run from lower to higher index, so 0…V-1 is already a topological order. Returns a fresh ${options.className}.`,
      params: [orderParam(), probabilityParam],
      invoke: (args) => {
        const order = demoCap(arg<number>(args, 0, "order"), 200, "order");
        const probability = arg<number>(args, 1, "probability");
        const source = options.create(true);
        randomDag(order, probability, {
          graph: source,
          weight: generatedWeight,
          random: mulberry32(GENERATOR_SEED + order * 17 + Math.round(probability * 1000)),
        });
        return deliver(options, source);
      },
      formatResult: (value) => describeGraph(value as Graph),
      returnsInstance: true,
    },
  ];
}
