/**
 * Fully dynamic connectivity — a spanning forest in an Euler-tour tree with replacement search.
 *
 * Insertions that join two components become tree edges; deletions of tree edges scan the smaller
 * side of the cut for a crossing non-tree edge. The drawing therefore has three ingredients: the
 * maintained forest (bold), the non-tree edges that are the correctness certificates (dashed), and
 * the component table (recomputed by BFS for display).
 */
import { DynamicConnectivity } from "@ds/dynamic-graphs/index.ts";
import type { Vertex } from "@ds/graphs/index.ts";
import type { StructureDefinition } from "../../registry/types.ts";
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
  setText,
  type DynamicGraphLike,
  type ReadEdge,
} from "./shared.ts";

const VERTICES: readonly string[] = ["A", "B", "C", "D", "E", "F", "G"];
const SEED: readonly (readonly [string, string, number])[] = [
  ["A", "B", 4],
  ["B", "C", 1],
  ["C", "A", 2],
  ["C", "D", 5],
  ["B", "D", 7],
  ["D", "E", 2],
  ["D", "F", 2],
  ["F", "G", 3],
];

type Connectivity = DynamicConnectivity;

function seedGraph(): Connectivity {
  const graph = new DynamicConnectivity();
  for (const vertex of VERTICES) graph.addVertex(vertex);
  for (const [from, to, weight] of SEED) graph.addEdge(from, to, weight);
  return graph;
}

function treeIds(graph: object): Set<number> {
  const ids = (graph as unknown as { _treeEdgeIds?: Set<number> })._treeEdgeIds;
  return new Set(ids ?? []);
}

function forestOf(graph: object, edges: readonly ReadEdge[]): ReadEdge[] {
  const ids = treeIds(graph);
  return edges.filter((edge) => ids.has(edge.id));
}

function edgeBetween(graph: object, from: Vertex, to: Vertex): ReadEdge | undefined {
  return readEdges(graph as DynamicGraphLike).find(
    (edge) =>
      (edge.from === from && edge.to === to) || (edge.from === to && edge.to === from),
  );
}

export const dynamicConnectivity: StructureDefinition<Connectivity> =
  defineStructure<Connectivity>({
    meta: {
      id: "dynamic-connectivity",
      name: "DynamicConnectivity",
      module: "dynamic-graphs",
      phase: 7,
      family: "Fully dynamic connectivity (spanning forest)",
      summary:
        "Connectivity under both insertions and deletions: a spanning forest in an Euler-tour tree answers component queries in O(log n) and repairs itself after a tree-edge cut by scanning the smaller side.",
      useCases:
        "This is the workhorse for network resilience and incremental routing, where links go up and down and the operator keeps asking whether two sites are still connected. It also appears in dynamic minimum-spanning-tree implementations, in union-find-based offline algorithms that need deletions, and in simulations of social-network tie formation and dissolution. Because only tree edges matter for connectivity, an insertion that closes a cycle is stored as a cheap certificate and does no forest work at all. The trade-off against IncrementalConnectivity is real: every query pays a logarithmic Euler-tour walk, and a tree-edge deletion can scan O(s) non-tree edges where s is the smaller side of the cut. If edges never disappear, union-find's inverse-Ackermann bound is strictly better; if they never appear after a build phase, DecrementalForestConnectivity avoids storing insertion machinery.",
      complexity: [
        { operation: "addEdge (different components)", bound: "O(log n) amortized", note: "reroot + link in the Euler-tour tree" },
        { operation: "addEdge (same component)", bound: "O(1)", note: "kept as a non-tree certificate" },
        { operation: "removeEdge (non-tree)", bound: "O(1)" },
        {
          operation: "removeEdge (tree edge)",
          bound: "O(s + log n)",
          note: "s = smaller side of the cut; the scan looks for a crossing edge",
        },
        { operation: "connected", bound: "O(log n) amortized" },
        { operation: "componentSize", bound: "O(log n) amortized" },
        { operation: "componentCount", bound: "O(1)", note: "treeCount of the forest" },
        { operation: "validate", bound: "O(n + m)", note: "replays a union-find over the live edges" },
      ],
      caveats: [
        "Insertions that close a cycle never enter the forest; they are certificates consulted only when a tree edge is cut.",
        "The replacement scan is local to the smaller side, so a worst-case cut on a long path still costs O(n).",
        "The structure only answers connectivity and component size; it does not maintain distances or a minimum spanning forest.",
        "The maintained forest is internal; this page reads `_treeEdgeIds` so the bold edges are the real ones, not a BFS reconstruction.",
      ],
      tags: ["dynamic connectivity", "spanning forest", "euler-tour tree", "replacements", "fully dynamic"],
      state: "plain",
    },

    factory: {
      create: seedGraph,
      initialState:
        "7 vertices, one component. Tree edges come from the insertion order (C–D is a tree edge); B–D and C–A are non-tree certificates. Delete C–D to see B–D promoted, then delete B–D to split the graph.",
    },

    methods: [
      {
        name: "componentCount",
        signature: "get componentCount: number",
        doc: "Number of connected components, from the forest's tree count.",
        invoke: (graph) => graph.componentCount,
        resultKind: "number",
      },
      {
        name: "connected",
        signature: "connected(u: Vertex, v: Vertex): boolean",
        doc: "True when both vertices are in one component of the maintained forest.",
        params: [
          { name: "u", type: "Vertex", required: true, kind: "string", default: "A" },
          { name: "v", type: "Vertex", required: true, kind: "string", default: "G" },
        ],
        invoke: (graph, args) => graph.connected(arg(args, 0, "u"), arg(args, 1, "v")),
        resultKind: "boolean",
      },
      {
        name: "componentSize",
        signature: "componentSize(v: Vertex): number",
        doc: "Number of vertices in v's component, from a tree aggregate.",
        params: [{ name: "v", type: "Vertex", required: true, kind: "string", default: "A" }],
        invoke: (graph, args) => graph.componentSize(arg(args, 0, "v")),
        resultKind: "number",
      },
      {
        name: "addEdge",
        signature: "addEdge(from: Vertex, to: Vertex, weight?: number): boolean",
        doc: "Insert an edge; it becomes a tree edge only when the endpoints are in different components.",
        params: [
          { name: "from", type: "Vertex", required: true, kind: "string", default: "A" },
          { name: "to", type: "Vertex", required: true, kind: "string", default: "G" },
          { name: "weight", type: "number", required: false, kind: "number", default: "4" },
        ],
        invoke: (graph, args) => {
          const from = arg<string>(args, 0, "from");
          const to = arg<string>(args, 1, "to");
          const weight = optArg<number>(args, 2);
          const before = treeIds(graph);
          const beforeCount = graph.componentCount;
          return applyUpdate(
            graph,
            () => graph.addEdge(from, to, weight),
            (added) => {
              if (!added) {
                return {
                  kind: "insert",
                  text: `insert ${from}–${to}: rejected (self-loop)`,
                  nodes: [from, to],
                  edges: [],
                };
              }
              const after = treeIds(graph);
              const becameTree = [...after].some((id) => !before.has(id));
              return {
                kind: "insert",
                text: `insert ${from}–${to}${weight === undefined ? "" : ` (w ${weight})`} → ${beforeCount} → ${graph.componentCount} components${becameTree ? ", tree edge" : ", non-tree certificate"}`,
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
        doc: "Delete an edge; a tree edge is repaired with the lightest crossing non-tree edge.",
        params: [
          { name: "from", type: "Vertex", required: true, kind: "string", default: "C" },
          { name: "to", type: "Vertex", required: true, kind: "string", default: "D" },
        ],
        invoke: (graph, args) => {
          const from = arg<string>(args, 0, "from");
          const to = arg<string>(args, 1, "to");
          const before = treeIds(graph);
          const known = edgeBetween(graph, from, to);
          const beforeCount = graph.componentCount;
          return applyUpdate(
            graph,
            () => graph.removeEdge(from, to),
            (removed) => {
              if (!removed) {
                return {
                  kind: "delete",
                  text: `delete ${from}–${to}: no such edge`,
                  nodes: [from, to],
                  edges: [],
                };
              }
              const after = treeIds(graph);
              const addedId = [...after].find((id) => !before.has(id));
              const replacement = readEdges(graph).find((edge) => edge.id === addedId);
              return {
                kind: "delete",
                text: `delete ${from}–${to}${known === undefined ? "" : ` (${known.weight})`} → ${beforeCount} → ${graph.componentCount} components${
                  replacement === undefined
                    ? ""
                    : ` → replacement ${replacement.from}–${replacement.to} (${replacement.weight})`
                }`,
                nodes: [from, to],
                edges:
                  replacement === undefined
                    ? []
                    : [{ from: replacement.from, to: replacement.to }],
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
        doc: "Snapshot of every live edge, including non-tree certificates.",
        invoke: (graph) => graph.edges(),
        resultKind: "iterator",
      },
      {
        name: "neighbors",
        signature: "neighbors(vertex: Vertex): IterableIterator<Vertex>",
        doc: "Neighbours of a vertex.",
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
        doc: "Live edge count.",
        invoke: (graph) => graph.size,
        resultKind: "number",
      },
      {
        name: "validate",
        signature: "validate(): true | string",
        doc: "Checks graph, forest and component count against a fresh union-find.",
        invoke: (graph) => graph.validate(),
        resultKind: "auto",
      },
    ],

    visualizer: {
      view: "Spanning forest + non-tree certificates",
      note: "The forest is the structure's real `_treeEdgeIds` (read through the instance, since the class keeps it protected). Dashed edges are the non-tree certificates that make deletions recoverable; components are recomputed by BFS for the table only.",
      render(host, graph, ctx) {
        const model = readModel(graph as DynamicGraphLike);
        const forest = forestOf(graph, model.edges);
        const last = lastOperation(graph);
        const [from, to] = [last?.nodes[0], last?.nodes[1]];
        const componentOf = (vertex: Vertex | undefined): Vertex[] =>
          vertex === undefined
            ? []
            : (model.components.groups[model.components.index.get(vertex) ?? -1] ?? []);
        const hot = componentOf(from);
        const good = componentOf(to);
        const affected = new Set([...hot, ...good]);
        const dim = model.vertices.filter((vertex) => !affected.has(vertex));

        drawGraph(host, model, {
          seed: ctx.seed,
          caption: `DynamicConnectivity — ${graph.componentCount} components, ${forest.length} tree edges, ${model.edges.length - forest.length} non-tree certificates`,
          forest,
          hotEdges: last?.edges,
          hotVertices: hot,
          goodVertices: good,
          dimVertices: dim,
          dashNonForest: true,
          showWeights: true,
        });

        const rows = model.components.groups.map((group, index) => [
          `C${index + 1}`,
          group.length,
          setText(group),
        ]);
        appendGrid(host, rows, {
          caption: "components after the last update",
          headers: ["component", "size", "vertices"],
          highlightRows: from === undefined ? [] : [model.components.index.get(from) ?? 0],
        });
        appendForestLegend(host, {
          forest: "tree edges (the spanning forest)",
          other: "non-tree certificate",
        });
        appendOperationLog(host, graph);
        appendFoot(
          host,
          `Invariant: ${forest.length} tree edges = |V| − components = ${model.vertices.length} − ${graph.componentCount}. Cycles are never stored in the forest.`,
        );
      },
    },

    deriveState(instance) {
      const model = readModel(instance as DynamicGraphLike);
      const forest = forestOf(instance, model.edges);
      return graphFields(instance as DynamicGraphLike, model, [
        { label: "tree edges", value: String(forest.length), hint: "real `_treeEdgeIds`" },
        { label: "non-tree certificates", value: String(model.edges.length - forest.length) },
        { label: "invariant", value: forest.length === model.vertices.length - instance.componentCount ? "holds" : "broken" },
      ]);
    },
  });
