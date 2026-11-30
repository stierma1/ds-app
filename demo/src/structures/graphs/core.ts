/**
 * The `Graph`-contract methods, shared by all four representations.
 *
 * One descriptor per public instance method (`addVertex` ... `validate`). The three
 * mutable representations get live mutations; CSR passes `immutableNote`, which turns
 * the four mutators into documented, non-runnable entries instead of buttons that
 * throw `UnsupportedError`.
 */
import type { Edge, Graph, Vertex } from "@ds/graphs/index.ts";
import { arg, optArg } from "../../registry/types.ts";
import type { MethodDescriptor, ParamDescriptor } from "../../registry/types.ts";
import { makeLiveable, mutate } from "./shared.ts";

/* -------------------------------------------------------------------------- */
/* Parameters                                                                  */
/* -------------------------------------------------------------------------- */

export function vertexParam(name: string, description: string): ParamDescriptor {
  return {
    name,
    type: "Vertex",
    required: true,
    kind: "value",
    placeholder: "A",
    description,
  };
}

export function optionalVertexParam(name: string, description: string): ParamDescriptor {
  return {
    name,
    type: "Vertex",
    required: false,
    kind: "value",
    placeholder: "(optional)",
    description,
  };
}

const dataParam: ParamDescriptor = {
  name: "data",
  type: "V",
  required: false,
  kind: "json",
  default: "undefined",
  placeholder: '{"cost": 3}',
  description:
    "Optional payload stored on the vertex/edge. minCostMaxFlow reads data.cost when no cost selector is given.",
};

const weightParam: ParamDescriptor = {
  name: "weight",
  type: "number",
  required: false,
  kind: "number",
  default: "1",
  placeholder: "1",
  description: "Edge weight (default 1). Dijkstra/A* require non-negative weights; flow treats it as capacity.",
};

/* -------------------------------------------------------------------------- */
/* Formatting                                                                  */
/* -------------------------------------------------------------------------- */

/** One-line description of a graph, used by transpose/clone/generator results. */
export function describeGraph(graph: Graph): string {
  const edges = [...graph.edges()];
  const arrow = graph.directed ? "→" : "—";
  const head = edges
    .slice(0, 8)
    .map((edge) => `${String(edge.from)}${arrow}${String(edge.to)}(${edge.weight})`);
  const tail = edges.length > head.length ? `, … +${edges.length - head.length} more` : "";
  return [
    `${graph.directed ? "directed" : "undirected"} graph · V=${graph.order} · E=${graph.size}`,
    head.length > 0 ? `${head.join(", ")}${tail}` : "(no edges)",
  ].join("\n");
}

/** Format an edge iterable as `A→B (4), …`. */
export function formatEdges(
  edges: Iterable<Edge>,
  directed: boolean,
  max = 24,
): string {
  const items = [...edges];
  const arrow = directed ? "→" : "—";
  const head = items
    .slice(0, max)
    .map((edge) => `${String(edge.from)}${arrow}${String(edge.to)} (${edge.weight})`);
  return `${items.length} edge${items.length === 1 ? "" : "s"}\n${head.join(", ")}${items.length > max ? `, … +${items.length - max} more` : ""}`;
}

/** Format a vertex iterable. */
export function formatVertices(vertices: Iterable<Vertex>, max = 60): string {
  const items = [...vertices];
  return `${items.length} vertex${items.length === 1 ? "" : "es"}: ${items
    .slice(0, max)
    .map(String)
    .join(", ")}${items.length > max ? ", …" : ""}`;
}

/* -------------------------------------------------------------------------- */
/* Methods                                                                     */
/* -------------------------------------------------------------------------- */

export interface CoreMethodOptions {
  /**
   * Set for CSR: mutators become `runnable: false` entries carrying this note instead
   * of live buttons that would throw UnsupportedError.
   */
  immutableNote?: string;
}

export function graphCoreMethods<I extends Graph>(
  options: CoreMethodOptions = {},
): MethodDescriptor<I>[] {
  const immutable = options.immutableNote;
  const flags = immutable === undefined
    ? { mutates: true as const }
    : { runnable: false as const, note: immutable };

  return [
    {
      name: "addVertex",
      signature: "addVertex(vertex: Vertex, data?: V): boolean",
      doc: "Add an isolated vertex; returns false when the key already exists.",
      params: [
        vertexParam("vertex", "New vertex key — a string like A or a number like 9."),
        { ...dataParam, name: "data", description: "Optional vertex payload." },
      ],
      invoke: (graph, args) =>
        mutate(graph, () => graph.addVertex(arg(args, 0, "vertex"), optArg(args, 1))),
      resultKind: "boolean",
      ...flags,
    },
    {
      name: "removeVertex",
      signature: "removeVertex(vertex: Vertex): boolean",
      doc: "Remove a vertex and every incident edge; returns false when it is absent.",
      params: [vertexParam("vertex", "Vertex key to remove.")],
      invoke: (graph, args) =>
        mutate(graph, () => graph.removeVertex(arg(args, 0, "vertex"))),
      resultKind: "boolean",
      ...flags,
    },
    {
      name: "hasVertex",
      signature: "hasVertex(vertex: Vertex): boolean",
      doc: "Return true when the key is present.",
      params: [vertexParam("vertex", "Vertex key to test.")],
      invoke: (graph, args) => graph.hasVertex(arg(args, 0, "vertex")),
      resultKind: "boolean",
    },
    {
      name: "addEdge",
      signature: "addEdge(from: Vertex, to: Vertex, weight?: number, data?: E): boolean",
      doc: "Insert an edge (endpoints are auto-created); duplicates return false.",
      params: [
        vertexParam("from", "Tail vertex key."),
        vertexParam("to", "Head vertex key (undirected edges accept either order)."),
        weightParam,
        { ...dataParam, name: "data", description: "Optional edge payload; data.cost feeds min-cost flow." },
      ],
      invoke: (graph, args) =>
        mutate(graph, () =>
          graph.addEdge(
            arg(args, 0, "from"),
            arg(args, 1, "to"),
            optArg(args, 2),
            optArg(args, 3),
          ),
        ),
      resultKind: "boolean",
      ...flags,
    },
    {
      name: "removeEdge",
      signature: "removeEdge(from: Vertex, to: Vertex): boolean",
      doc: "Remove one edge between the two endpoints; returns false when absent.",
      params: [
        vertexParam("from", "Tail vertex key."),
        vertexParam("to", "Head vertex key."),
      ],
      invoke: (graph, args) =>
        mutate(graph, () => graph.removeEdge(arg(args, 0, "from"), arg(args, 1, "to"))),
      resultKind: "boolean",
      ...flags,
    },
    {
      name: "hasEdge",
      signature: "hasEdge(from: Vertex, to: Vertex): boolean",
      doc: "Test for an edge; O(1) here but O(E) in EdgeList and O(log deg) in CSR.",
      params: [
        vertexParam("from", "Tail vertex key."),
        vertexParam("to", "Head vertex key."),
      ],
      invoke: (graph, args) => graph.hasEdge(arg(args, 0, "from"), arg(args, 1, "to")),
      resultKind: "boolean",
    },
    {
      name: "getEdge",
      signature: "getEdge(from: Vertex, to: Vertex): Edge<E> | undefined",
      doc: "Return the stored Edge object (shared by reference, not a copy).",
      params: [
        vertexParam("from", "Tail vertex key."),
        vertexParam("to", "Head vertex key."),
      ],
      invoke: (graph, args) => graph.getEdge(arg(args, 0, "from"), arg(args, 1, "to")),
    },
    {
      name: "neighbors",
      signature: "neighbors(vertex: Vertex): Iterable<Vertex>",
      doc: "Return a snapshot of the out-neighbours — O(deg) here, O(V) in the matrix, O(E) in EdgeList.",
      params: [vertexParam("vertex", "Vertex key whose neighbours to list.")],
      invoke: (graph, args) => graph.neighbors(arg(args, 0, "vertex")),
      resultKind: "iterator",
    },
    {
      name: "incidentEdges",
      signature: "incidentEdges(vertex: Vertex): Iterable<Edge<E>>",
      doc: "Return a snapshot of every edge incident to the vertex.",
      params: [vertexParam("vertex", "Vertex key whose incident edges to list.")],
      invoke: (graph, args) => graph.incidentEdges(arg(args, 0, "vertex")),
      resultKind: "iterator",
      formatResult: (value, graph) => formatEdges(value as Iterable<Edge>, graph.directed),
    },
    {
      name: "vertices",
      signature: "vertices(): Iterable<Vertex>",
      doc: "Return a snapshot of every vertex key, in insertion order.",
      invoke: (graph) => graph.vertices(),
      resultKind: "iterator",
      formatResult: (value) => formatVertices(value as Iterable<Vertex>),
    },
    {
      name: "edges",
      signature: "edges(): Iterable<Edge<E>>",
      doc: "Return a snapshot of every logical edge (undirected edges appear once).",
      invoke: (graph) => graph.edges(),
      resultKind: "iterator",
      formatResult: (value, graph) => formatEdges(value as Iterable<Edge>, graph.directed),
    },
    {
      name: "degree",
      signature: "degree(vertex: Vertex): number",
      doc: "Total incident edges; self-loops count twice in undirected graphs.",
      params: [vertexParam("vertex", "Vertex key to measure.")],
      invoke: (graph, args) => graph.degree(arg(args, 0, "vertex")),
      resultKind: "number",
    },
    {
      name: "inDegree",
      signature: "inDegree(vertex: Vertex): number",
      doc: "Incoming edge count (equals degree for an undirected graph).",
      params: [vertexParam("vertex", "Vertex key to measure.")],
      invoke: (graph, args) => graph.inDegree(arg(args, 0, "vertex")),
      resultKind: "number",
    },
    {
      name: "outDegree",
      signature: "outDegree(vertex: Vertex): number",
      doc: "Outgoing edge count (equals degree for an undirected graph).",
      params: [vertexParam("vertex", "Vertex key to measure.")],
      invoke: (graph, args) => graph.outDegree(arg(args, 0, "vertex")),
      resultKind: "number",
    },
    {
      name: "transpose",
      signature: "transpose(): Graph<V, E>",
      doc: "Return a fresh graph with every arc reversed (an undirected graph is cloned).",
      invoke: (graph) => makeLiveable(graph.transpose()),
      returnsInstance: true,
      formatResult: (value) => `transposed copy\n${describeGraph(value as Graph)}`,
      note: "Returns a new graph of the same representation — use “Use as live instance” to inspect it.",
    },
    {
      name: "clone",
      signature: "clone(): Graph<V, E>",
      doc: "Return a shallow copy (new Edge objects, same payload references).",
      invoke: (graph) => makeLiveable(graph.clone()),
      returnsInstance: true,
      formatResult: (value) => `clone\n${describeGraph(value as Graph)}`,
      note: "Returns a new graph of the same representation — use “Use as live instance” to inspect it.",
    },
    {
      name: "serialize",
      signature: "serialize(): string",
      doc: "Return a versioned JSON record that deserialize() can read back.",
      invoke: (graph) => graph.serialize(),
      resultKind: "string",
    },
    {
      name: "validate",
      signature: "validate(): true | string",
      doc: "Check internal invariants; returns true or a description of the first violation.",
      invoke: (graph) => graph.validate(),
    },
  ];
}
