/**
 * Shared plumbing for the four graph adapters.
 *
 * Everything here stays inside the `graphs/` workstream:
 *  - a per-instance memory of the last algorithm result (highlighted nodes/edges,
 *    an ordered step strip and an optional table), so the visualizer can draw the
 *    result instead of only printing JSON;
 *  - the graph + result render scaffold (graph on top, result panels underneath);
 *  - the deterministic seeded graphs shared by the four representations;
 *  - small helpers used by `core.ts`, `algorithms.ts` and the adapters.
 */
import { connectedComponents } from "@ds/graphs/index.ts";
import type { Graph, Vertex } from "@ds/graphs/index.ts";
import type { SnapshotField } from "../../registry/types.ts";
import {
  cellsFromValues,
  graphFromGraphLike,
  htmlEl,
  renderGraph,
  renderGrid,
  renderLegend,
  renderSequence,
  theme,
} from "../../viz/index.ts";
import type { GridValue, LegendItem } from "../../viz/index.ts";

/* -------------------------------------------------------------------------- */
/* Last algorithm result                                                       */
/* -------------------------------------------------------------------------- */

/** An edge to highlight, in either orientation (the extractor matches both ways). */
export interface EdgeRef {
  from: Vertex;
  to: Vertex;
}

/** A compact table rendered under the graph (distance maps, components, matches...). */
export interface ResultTable {
  caption: string;
  headers?: readonly string[];
  rowHeaders?: readonly string[];
  rows: readonly (readonly GridValue[])[];
  highlightRows?: readonly number[];
  maxRows?: number;
}

/** What the visualizer draws on top of the current graph. */
export interface AlgorithmResult {
  /** Short name shown in the legend/footer, e.g. "Dijkstra". */
  label: string;
  /** One-line plain-language outcome, e.g. "8/8 reachable, farthest H = 11". */
  summary: string;
  /** Vertices to highlight. */
  nodes?: readonly Vertex[];
  /** Edges to highlight (either orientation). */
  edges?: readonly EdgeRef[];
  /** Ordered walk/traversal, rendered as a step strip. */
  sequence?: readonly Vertex[];
  sequenceLabel?: string;
  table?: ResultTable;
  /** Caveat shown under the result, e.g. how costs were read. */
  footnote?: string;
}

const lastResults = new WeakMap<object, AlgorithmResult>();

/** Store the result an algorithm just produced for `instance`. */
export function rememberResult(instance: object, result: AlgorithmResult): void {
  lastResults.set(instance, result);
}

/** Read the stored result (undefined until an algorithm runs on this instance). */
export function lastResult(instance: object): AlgorithmResult | undefined {
  return lastResults.get(instance);
}

/** Drop the stored result — called by every mutation so highlights never go stale. */
export function forgetResult(instance: object): void {
  lastResults.delete(instance);
}

/** Run a mutation and invalidate the previous algorithm highlight in the same step. */
export function mutate<T>(instance: object, action: () => T): T {
  forgetResult(instance);
  return action();
}

/**
 * The shell only renders its "Use as live instance" button for values that expose
 * `toArray()`. Graph representations expose `vertices()` / `edges()` instead, so a
 * returned graph gets a non-enumerable `toArray` alias (vertices, in order) purely
 * to make that button appear. It is not part of the library's `Graph` contract and
 * does not shadow anything.
 */
export function makeLiveable<T extends Graph>(graph: T): T {
  if (typeof (graph as { toArray?: unknown }).toArray === "function") return graph;
  Object.defineProperty(graph, "toArray", {
    value: () => [...graph.vertices()],
    enumerable: false,
    configurable: true,
  });
  return graph;
}

/* -------------------------------------------------------------------------- */
/* Seeded demo graphs                                                          */
/* -------------------------------------------------------------------------- */

export interface SeedEdge {
  from: Vertex;
  to: Vertex;
  weight: number;
}

/** Vertex keys of every seeded graph. Letter keys keep the drawings legible. */
export const DEMO_VERTICES: readonly string[] = ["A", "B", "C", "D", "E", "F", "G", "H"];

/**
 * Directed acyclic "build graph": a source A, a sink H, several parallel routes and
 * a branch. Topological order, Dijkstra, A*, flow, Bellman-Ford and Floyd-Warshall
 * all have non-trivial answers here.
 */
export const DIRECTED_SEED: readonly SeedEdge[] = [
  { from: "A", to: "B", weight: 4 },
  { from: "A", to: "C", weight: 1 },
  { from: "B", to: "D", weight: 3 },
  { from: "B", to: "E", weight: 6 },
  { from: "C", to: "B", weight: 2 },
  { from: "C", to: "D", weight: 5 },
  { from: "C", to: "F", weight: 7 },
  { from: "D", to: "E", weight: 2 },
  { from: "E", to: "F", weight: 1 },
  { from: "E", to: "G", weight: 4 },
  { from: "F", to: "H", weight: 3 },
  { from: "G", to: "H", weight: 2 },
];

/**
 * Undirected "infrastructure graph": two triangles joined by bridges, one leaf and
 * one isolated vertex. Gives Prim/Kruskal a spanning forest, the lowlink pass real
 * bridges/articulation points, two connected components and an Euler trail.
 */
export const UNDIRECTED_SEED: readonly SeedEdge[] = [
  { from: "A", to: "B", weight: 4 },
  { from: "B", to: "C", weight: 1 },
  { from: "C", to: "A", weight: 2 },
  { from: "C", to: "D", weight: 5 },
  { from: "D", to: "E", weight: 2 },
  { from: "D", to: "F", weight: 2 },
  { from: "F", to: "G", weight: 6 },
  { from: "G", to: "D", weight: 3 },
];

/**
 * Fill an empty graph with one of the seeded graphs. Edges carry `data.cost = weight`
 * so `minCostMaxFlow` has a non-zero cost without any demo-side selector.
 */
export function seedGraph(
  graph: Graph,
  vertices: readonly Vertex[],
  edges: readonly SeedEdge[],
): void {
  for (const vertex of vertices) graph.addVertex(vertex);
  for (const edge of edges) {
    graph.addEdge(edge.from, edge.to, edge.weight, { cost: edge.weight });
  }
}

/* -------------------------------------------------------------------------- */
/* Formatting helpers                                                          */
/* -------------------------------------------------------------------------- */

/** Display a vertex key. */
export function v(vertex: Vertex | undefined): string {
  return vertex === undefined ? "—" : String(vertex);
}

/** Display a distance, using ∞ for unreachable vertices. */
export function displayDistance(distance: number | undefined): string {
  if (distance === undefined || !Number.isFinite(distance)) return "∞";
  return String(distance);
}

/** Highlight the edges that are tight w.r.t. a distance map (the shortest-path tree). */
export function tightEdges(
  graph: Graph,
  distances: ReadonlyMap<Vertex, number>,
): EdgeRef[] {
  const result: EdgeRef[] = [];
  for (const edge of graph.edges()) {
    const from = distances.get(edge.from);
    const to = distances.get(edge.to);
    if (from === undefined || to === undefined) continue;
    if (!Number.isFinite(from) || !Number.isFinite(to)) continue;
    if (Math.abs(from + edge.weight - to) < 1e-9) {
      result.push({ from: edge.from, to: edge.to });
    } else if (!graph.directed && Math.abs(to + edge.weight - from) < 1e-9) {
      result.push({ from: edge.to, to: edge.from });
    }
  }
  return result;
}

/** Turn an ordered walk into the edges between consecutive vertices. */
export function pathEdges(path: readonly Vertex[]): EdgeRef[] {
  const edges: EdgeRef[] = [];
  for (let index = 1; index < path.length; index += 1) {
    edges.push({ from: path[index - 1], to: path[index] });
  }
  return edges;
}

/** Total weight of an edge set, for MST/result captions. */
export function totalWeight(edges: readonly { weight: number }[]): number {
  return edges.reduce((sum, edge) => sum + edge.weight, 0);
}

/* -------------------------------------------------------------------------- */
/* Visualization                                                               */
/* -------------------------------------------------------------------------- */

export interface GraphPanelOptions {
  seed: number;
  layout?: "force" | "layered" | "circle";
  /** Vertex cap for the drawing (algorithms still run on the whole graph). */
  maxNodes?: number;
  caption?: string;
  /** Representation-specific view rendered ABOVE the graph (matrix, CSR arrays...). */
  above?: (host: HTMLElement, graph: Graph) => void;
  /** Representation-specific view rendered BELOW the graph (adjacency rows...). */
  below?: (host: HTMLElement, graph: Graph) => void;
}

/**
 * Draw the live graph and, when an algorithm has run, its result: highlighted
 * nodes/edges in the drawing, an ordered step strip, a table and a summary line.
 * `renderGraph` owns `host`, so the extra panels are appended afterwards.
 */
export function renderGraphPanel(
  host: HTMLElement,
  graph: Graph,
  options: GraphPanelOptions,
): void {
  // renderGraph reuses an existing <svg> and leaves sibling panels alone, so the
  // frame must be cleared first or result tables from the previous run would stack.
  // The layout cache is keyed by `host` and survives this, so nodes still animate.
  host.replaceChildren();
  const result = lastResult(graph);
  const maxNodes = options.maxNodes ?? 80;
  const extracted = graphFromGraphLike(graph, {
    maxNodes,
    highlightNodes: result?.nodes ?? [],
    highlightEdges: result?.edges ?? [],
  });
  const layout: "force" | "layered" | "circle" =
    options.layout ??
    (graph.order > 40 ? "circle" : graph.directed ? "layered" : "force");

  // Cap the edge count as well: a dense generated graph would otherwise emit
  // thousands of SVG paths. Algorithms still run on the full graph.
  const MAX_EDGES = 600;
  const hiddenEdges = Math.max(0, extracted.edges.length - MAX_EDGES);
  const drawnEdges = hiddenEdges > 0 ? extracted.edges.slice(0, MAX_EDGES) : extracted.edges;

  renderGraph(host, extracted.nodes, drawnEdges, {
    directed: extracted.directed,
    layout,
    seed: options.seed,
    caption: options.caption,
  });

  if (options.above !== undefined) {
    const box = htmlEl("div");
    host.prepend(box);
    options.above(box, graph);
  }

  if (extracted.truncated || hiddenEdges > 0) {
    const parts: string[] = [];
    if (extracted.truncated) {
      parts.push(`first ${extracted.nodes.length} of ${graph.order} vertices`);
    }
    if (hiddenEdges > 0) {
      parts.push(`${MAX_EDGES} of ${extracted.edges.length} edges`);
    }
    host.append(
      htmlEl("div", {
        className: "viz-caption",
        text: `drawing the ${parts.join(" and ")} — algorithms still use the whole graph, but highlights outside the cap are not drawn`,
      }),
    );
  }

  if (options.below !== undefined) {
    const box = htmlEl("div");
    host.append(box);
    options.below(box, graph);
  }

  if (result !== undefined) appendResult(host, result);
}

/** Render the stored algorithm result under the drawing. */
export function appendResult(host: HTMLElement, result: AlgorithmResult): void {
  if (result.sequence !== undefined && result.sequence.length > 0) {
    const box = htmlEl("div");
    host.append(box);
    renderSequence(box, cellsFromValues(result.sequence), {
      caption: result.sequenceLabel ?? "result order",
      indices: false,
      maxCells: 48,
    });
  }

  if (result.table !== undefined) {
    const { table } = result;
    if (table.rows.length === 0) {
      host.append(
        htmlEl("div", {
          className: "viz-caption",
          text: `${table.caption}: none`,
        }),
      );
    } else {
      const box = htmlEl("div");
      host.append(box);
      renderGrid(box, table.rows, {
        caption: table.caption,
        headers: table.headers,
        rowHeaders: table.rowHeaders,
        highlightRows: table.highlightRows,
        maxRows: table.maxRows ?? 26,
      });
    }
  }

  const legend: LegendItem[] = [];
  if (result.nodes !== undefined && result.nodes.length > 0) {
    legend.push({
      label: `result vertices (${result.nodes.length})`,
      color: theme.hot,
      shape: "dot",
    });
  }
  if (result.edges !== undefined && result.edges.length > 0) {
    legend.push({
      label: `result edges (${result.edges.length})`,
      color: theme.edgeHot,
      shape: "line",
    });
  }
  if (legend.length > 0) {
    const box = htmlEl("div");
    host.append(box);
    renderLegend(box, legend);
  }

  host.append(
    htmlEl("p", { className: "viz-foot" }, [
      htmlEl("span", { className: "viz-foot-label", text: `last algorithm · ${result.label}` }),
      result.summary,
    ]),
  );
  if (result.footnote !== undefined) {
    host.append(htmlEl("div", { className: "viz-caption", text: result.footnote }));
  }
}

/* -------------------------------------------------------------------------- */
/* Derived state                                                               */
/* -------------------------------------------------------------------------- */

/**
 * Metrics every representation shares: order, size, direction, density, max degree
 * and component count. Degree/component passes are skipped above 400 vertices so a
 * generated graph cannot stall the state panel.
 */
export function graphSnapshot(graph: Graph): SnapshotField[] {
  const order = graph.order;
  const size = graph.size;
  const maxPossible = graph.directed ? order * (order - 1) : (order * (order - 1)) / 2;
  const density = maxPossible > 0 ? (size / maxPossible) * 100 : 0;
  const fields: SnapshotField[] = [
    { label: "order |V|", value: String(order) },
    { label: "size |E|", value: String(size) },
    { label: "directed", value: String(graph.directed) },
    {
      label: "density",
      value: `${density.toFixed(1)}%`,
      hint: graph.directed ? "|E| / V(V-1)" : "|E| / (V(V-1)/2)",
    },
  ];

  if (order > 0 && order <= 400) {
    let maxDegree = -1;
    let maxVertex: Vertex = "";
    for (const vertex of graph.vertices()) {
      const degree = graph.degree(vertex);
      if (degree > maxDegree) {
        maxDegree = degree;
        maxVertex = vertex;
      }
    }
    fields.push({ label: "max degree", value: `${maxDegree} (${v(maxVertex)})` });
    fields.push({
      label: "components",
      value: String(connectedComponents(graph).length),
      hint: "connected; weak components when directed",
    });
  } else {
    fields.push({ label: "max degree", value: "—", hint: "skipped above 400 vertices" });
    fields.push({ label: "components", value: "—", hint: "skipped above 400 vertices" });
  }

  const result = lastResult(graph);
  if (result !== undefined) fields.push({ label: "last algorithm", value: result.label });
  return fields;
}
