/**
 * Shared plumbing for the seven dynamic-graph adapters.
 *
 * Dynamic structures are about what changes, so the drawing helper takes the graph model plus a
 * set of "emphasised" edges (the maintained spanning forest / MSF), highlights the last update,
 * and appends the panels that carry the state a picture cannot: component membership, the
 * distance matrix, the before/after edge swap and the operation log.
 *
 * The model is read from the live instances. `_edges` is the library's StoredEdge store (so the
 * adapter sees real edge ids and weights, not a reconstruction); when that internal is absent the
 * helper falls back to `edges()`. Every analytic view (components, spanning forest, MSF, shortest
 * paths) is deliberately recomputed here from the current edge set: those are cheap on the 7-vertex
 * demo graph and let the visualisation act as an independent check on the structure.
 */
import type { Edge, Vertex } from "@ds/graphs/index.ts";
import type { SnapshotField } from "../../registry/types.ts";
import {
  graphFromGraphLike,
  htmlEl,
  renderGraph,
  renderGrid,
  renderLegend,
  renderSequence,
  truncate,
} from "../../viz/index.ts";
import type { GridValue, LegendItem } from "../../viz/index.ts";

/* -------------------------------------------------------------------------- */
/* Model                                                                       */
/* -------------------------------------------------------------------------- */

export interface StoredEdgeLike {
  readonly id: number;
  readonly from: Vertex;
  readonly to: Vertex;
  readonly weight: number;
  active: boolean;
}

/** One live edge with a stable id (parallel edges stay distinct). */
export interface ReadEdge {
  id: number;
  from: Vertex;
  to: Vertex;
  weight: number;
}

export interface DynamicGraphLike {
  readonly order: number;
  readonly size: number;
  vertices(): IterableIterator<Vertex>;
  edges(): IterableIterator<Edge>;
  hasVertex(vertex: Vertex): boolean;
  hasEdge(from: Vertex, to: Vertex): boolean;
  addVertex(vertex: Vertex): boolean;
  addEdge(from: Vertex, to: Vertex, weight?: number): boolean;
  removeEdge(from: Vertex, to: Vertex): boolean;
  degree(vertex: Vertex): number;
  validate(): true | string;
}

export interface Components {
  index: Map<Vertex, number>;
  groups: Vertex[][];
  count: number;
}

export interface GraphModel {
  vertices: Vertex[];
  edges: ReadEdge[];
  components: Components;
}

/** Live edges from the library's edge store, else from `edges()`. Ordered by id. */
export function readEdges(instance: DynamicGraphLike): ReadEdge[] {
  const store = (instance as unknown as { _edges?: Map<number, StoredEdgeLike> })._edges;
  if (store instanceof Map) {
    const result: ReadEdge[] = [];
    for (const record of store.values()) {
      if (!record.active) continue;
      result.push({
        id: record.id,
        from: record.from,
        to: record.to,
        weight: record.weight,
      });
    }
    result.sort((left, right) => left.id - right.id);
    return result;
  }
  const result: ReadEdge[] = [];
  let id = 0;
  for (const edge of instance.edges()) {
    result.push({ id: id++, from: edge.from, to: edge.to, weight: edge.weight });
  }
  return result;
}

/** Undirected adjacency with edge references, one entry per live edge. */
export function adjacencyOf(
  vertices: readonly Vertex[],
  edges: readonly ReadEdge[],
): Map<Vertex, ReadEdge[]> {
  const adjacency = new Map<Vertex, ReadEdge[]>();
  for (const vertex of vertices) adjacency.set(vertex, []);
  for (const edge of edges) {
    adjacency.get(edge.from)?.push(edge);
    adjacency.get(edge.to)?.push(edge);
  }
  return adjacency;
}

export function otherEnd(edge: ReadEdge, vertex: Vertex): Vertex {
  return edge.from === vertex ? edge.to : edge.from;
}

/** Connected components by BFS, in vertex insertion order. */
export function componentsOf(
  vertices: readonly Vertex[],
  edges: readonly ReadEdge[],
): Components {
  const adjacency = adjacencyOf(vertices, edges);
  const index = new Map<Vertex, number>();
  const groups: Vertex[][] = [];
  for (const start of vertices) {
    if (index.has(start)) continue;
    const component: Vertex[] = [];
    const queue: Vertex[] = [start];
    index.set(start, groups.length);
    for (let head = 0; head < queue.length; head += 1) {
      const vertex = queue[head];
      component.push(vertex);
      for (const edge of adjacency.get(vertex) ?? []) {
        const next = otherEnd(edge, vertex);
        if (!index.has(next)) {
          index.set(next, groups.length);
          queue.push(next);
        }
      }
    }
    groups.push(component);
  }
  return { index, groups, count: groups.length };
}

export function readModel(instance: DynamicGraphLike): GraphModel {
  const vertices = [...instance.vertices()];
  const edges = readEdges(instance);
  return { vertices, edges, components: componentsOf(vertices, edges) };
}

/** A spanning forest of the live graph, chosen by BFS (one tree edge per vertex). */
export function spanningForestOf(
  vertices: readonly Vertex[],
  edges: readonly ReadEdge[],
): ReadEdge[] {
  const adjacency = adjacencyOf(vertices, edges);
  const seen = new Set<Vertex>();
  const forest: ReadEdge[] = [];
  for (const start of vertices) {
    if (seen.has(start)) continue;
    seen.add(start);
    const queue: Vertex[] = [start];
    for (let head = 0; head < queue.length; head += 1) {
      const vertex = queue[head];
      for (const edge of adjacency.get(vertex) ?? []) {
        const next = otherEnd(edge, vertex);
        if (seen.has(next)) continue;
        seen.add(next);
        forest.push(edge);
        queue.push(next);
      }
    }
  }
  return forest;
}

/** Kruskal's minimum spanning forest (ties broken by edge id). */
export function minimumSpanningForestOf(
  vertices: readonly Vertex[],
  edges: readonly ReadEdge[],
): { edges: ReadEdge[]; weight: number; count: number } {
  const parent = new Map<Vertex, Vertex>();
  const rank = new Map<Vertex, number>();
  for (const vertex of vertices) {
    parent.set(vertex, vertex);
    rank.set(vertex, 0);
  }
  const find = (start: Vertex): Vertex => {
    let root = start;
    while (parent.get(root) !== root) root = parent.get(root) as Vertex;
    let cursor = start;
    while (parent.get(cursor) !== root) {
      const next = parent.get(cursor) as Vertex;
      parent.set(cursor, root);
      cursor = next;
    }
    return root;
  };
  const union = (left: Vertex, right: Vertex): boolean => {
    const a = find(left);
    const b = find(right);
    if (a === b) return false;
    const rankA = rank.get(a) ?? 0;
    const rankB = rank.get(b) ?? 0;
    if (rankA < rankB) parent.set(a, b);
    else if (rankA > rankB) parent.set(b, a);
    else {
      parent.set(b, a);
      rank.set(a, rankA + 1);
    }
    return true;
  };
  const ordered = [...edges].sort(
    (left, right) => left.weight - right.weight || left.id - right.id,
  );
  const forest: ReadEdge[] = [];
  let weight = 0;
  for (const edge of ordered) {
    if (!union(edge.from, edge.to)) continue;
    forest.push(edge);
    weight += edge.weight;
  }
  return { edges: forest, weight, count: vertices.length - forest.length };
}

/** Dijkstra from one source; non-negative weights only (as the library requires). */
export function dijkstraFrom(
  vertices: readonly Vertex[],
  edges: readonly ReadEdge[],
  source: Vertex,
): Map<Vertex, number> {
  const adjacency = adjacencyOf(vertices, edges);
  const distance = new Map<Vertex, number>();
  for (const vertex of vertices) distance.set(vertex, Infinity);
  if (!distance.has(source)) return distance;
  distance.set(source, 0);
  const done = new Set<Vertex>();
  for (let round = 0; round < vertices.length; round += 1) {
    let best: Vertex | undefined;
    let bestDistance = Infinity;
    for (const vertex of vertices) {
      if (done.has(vertex)) continue;
      const value = distance.get(vertex) as number;
      if (value < bestDistance) {
        best = vertex;
        bestDistance = value;
      }
    }
    if (best === undefined) break;
    done.add(best);
    for (const edge of adjacency.get(best) ?? []) {
      const next = otherEnd(edge, best);
      const candidate = bestDistance + edge.weight;
      if (candidate < (distance.get(next) as number)) distance.set(next, candidate);
    }
  }
  return distance;
}

/** Full distance table, rows in vertex order. */
export function allPairsDistances(
  vertices: readonly Vertex[],
  edges: readonly ReadEdge[],
): Map<Vertex, Map<Vertex, number>> {
  const rows = new Map<Vertex, Map<Vertex, number>>();
  for (const source of vertices) rows.set(source, dijkstraFrom(vertices, edges, source));
  return rows;
}

/* -------------------------------------------------------------------------- */
/* Last update + operation log                                                 */
/* -------------------------------------------------------------------------- */

export interface EdgeRef {
  from: Vertex;
  to: Vertex;
}

export interface UpdateDescriptor {
  /** One line describing what happened, e.g. "delete C–D (5) → replacement B–D (7)". */
  text: string;
  kind?: "insert" | "delete" | "vertex" | "seal" | "other";
  nodes?: readonly Vertex[];
  edges?: readonly EdgeRef[];
}

interface OpEntry {
  text: string;
  kind: string;
  nodes: readonly Vertex[];
  edges: readonly EdgeRef[];
}

const operations = new WeakMap<object, OpEntry[]>();

/** Record an update for the log and for the last-operation highlight. */
export function recordOperation(instance: object, descriptor: UpdateDescriptor): void {
  const history = operations.get(instance) ?? [];
  history.push({
    text: descriptor.text,
    kind: descriptor.kind ?? "other",
    nodes: descriptor.nodes ?? [],
    edges: descriptor.edges ?? [],
  });
  if (history.length > 8) history.splice(0, history.length - 8);
  operations.set(instance, history);
}

/** Run a mutation and record it. The descriptor is built after the call so it can quote results. */
export function applyUpdate<T>(
  instance: object,
  run: () => T,
  describe: (result: T) => UpdateDescriptor,
): T {
  const result = run();
  recordOperation(instance, describe(result));
  return result;
}

/** Operation history, oldest first. */
export function operationLog(instance: object): readonly OpEntry[] {
  return operations.get(instance) ?? [];
}

export function lastOperation(instance: object): OpEntry | undefined {
  const history = operations.get(instance) ?? [];
  return history[history.length - 1];
}

/* -------------------------------------------------------------------------- */
/* Drawing                                                                     */
/* -------------------------------------------------------------------------- */

export interface DrawGraphOptions {
  seed: number;
  caption: string;
  /** Edges drawn bold (the maintained spanning forest / MSF). */
  forest?: readonly ReadEdge[];
  /** Extra edges to draw bold (e.g. the edge just inserted, or a new shortest-path edge). */
  hotEdges?: readonly EdgeRef[];
  /** Vertices to draw hot (the component touched by the last update). */
  hotVertices?: readonly Vertex[];
  /** Vertices to draw good (e.g. an SSSP source). */
  goodVertices?: readonly Vertex[];
  /** Vertices to draw dim (e.g. everything outside the affected component). */
  dimVertices?: readonly Vertex[];
  /** Dash every edge that is not a forest edge (shows the non-tree certificates). */
  dashNonForest?: boolean;
  showWeights?: boolean;
  layout?: "force" | "layered" | "circle";
  height?: number;
}

function edgeKey(from: Vertex, to: Vertex): string {
  return String(from) < String(to)
    ? `${String(from)}\u0000${String(to)}`
    : `${String(to)}\u0000${String(from)}`;
}

function refKeys(refs: readonly EdgeRef[] | undefined): Set<string> {
  const keys = new Set<string>();
  for (const ref of refs ?? []) keys.add(edgeKey(ref.from, ref.to));
  return keys;
}

function forestKeys(edges: readonly ReadEdge[] | undefined): Set<string> {
  const keys = new Set<string>();
  for (const edge of edges ?? []) keys.add(edgeKey(edge.from, edge.to));
  return keys;
}

export function keyOf(from: Vertex, to: Vertex): string {
  return edgeKey(from, to);
}

function toneFor(
  vertex: Vertex,
  hot: ReadonlySet<Vertex>,
  good: ReadonlySet<Vertex>,
  dim: ReadonlySet<Vertex>,
): "hot" | "good" | "dim" | "normal" {
  if (hot.has(vertex)) return "hot";
  if (good.has(vertex)) return "good";
  if (dim.has(vertex)) return "dim";
  return "normal";
}

/**
 * Draw the live graph. Forest edges are bold; when `dashNonForest` is set the remaining edges are
 * dashed, which is the visual certificate that they are not needed for connectivity. The host is
 * cleared first, so repeated renders never stack captions or panels (FIX-3).
 */
export function drawGraph(
  host: HTMLElement,
  model: GraphModel,
  options: DrawGraphOptions,
): void {
  host.replaceChildren();
  const hotVertices = new Set(options.hotVertices ?? []);
  const goodVertices = new Set(options.goodVertices ?? []);
  const dimVertices = new Set(options.dimVertices ?? []);
  const forest = forestKeys(options.forest);
  const hotEdges = refKeys(options.hotEdges);

  const nodes = model.vertices.map((vertex) => ({
    id: String(vertex),
    label: String(vertex),
    tone: toneFor(vertex, hotVertices, goodVertices, dimVertices),
  }));

  const edges = model.edges.map((edge) => {
    const key = edgeKey(edge.from, edge.to);
    const inForest = forest.has(key);
    const hot = hotEdges.has(key);
    return {
      from: String(edge.from),
      to: String(edge.to),
      weight: options.showWeights || edge.weight !== 1 ? edge.weight : undefined,
      highlight: inForest || hot,
      dashed: options.dashNonForest === true && !inForest,
    };
  });

  renderGraph(host, nodes, edges, {
    seed: options.seed,
    layout: options.layout ?? "force",
    height: options.height ?? 360,
    caption: options.caption,
  });
}

/** Append a caption/footnote line to the current drawing. */
export function appendFoot(host: HTMLElement, text: string): void {
  host.append(htmlEl("p", { className: "viz-foot", text }));
}

/** Append a grid panel (component table, distance matrix, swap table...). */
export function appendGrid(
  host: HTMLElement,
  rows: readonly (readonly GridValue[])[],
  options: {
    caption: string;
    headers?: readonly string[];
    rowHeaders?: readonly string[];
    highlightCells?: readonly (readonly [number, number])[];
    highlightRows?: readonly number[];
    maxRows?: number;
  },
): void {
  const box = htmlEl("div");
  host.append(box);
  renderGrid(box, rows, options);
}

/** Append the operation log, oldest first, newest highlighted. */
export function appendOperationLog(host: HTMLElement, instance: object): void {
  const history = operationLog(instance);
  if (history.length === 0) {
    appendFoot(host, "operation log: no updates yet (mutations append a line here)");
    return;
  }
  const box = htmlEl("div");
  host.append(box);
  renderSequence(
    box,
    history.map((entry, index) => ({
      label: entry.text,
      tone: index === history.length - 1 ? ("hot" as const) : ("normal" as const),
    })),
    { caption: "operation log (oldest → newest)", maxCells: 8, indices: false },
  );
}

/** Legend explaining the forest / non-tree / update colours. */
export function appendForestLegend(
  host: HTMLElement,
  labels: { forest: string; other: string },
): void {
  const box = htmlEl("div");
  host.append(box);
  const items: LegendItem[] = [
    { label: labels.forest, color: "#ffb454", shape: "line" },
    { label: labels.other, color: "#4a5a6d", shape: "dashed" },
    { label: "last update", color: "#ffb454", shape: "dot" },
  ];
  renderLegend(box, items);
}

/* -------------------------------------------------------------------------- */
/* Formatting helpers                                                          */
/* -------------------------------------------------------------------------- */

export function display(vertex: Vertex | undefined): string {
  return vertex === undefined ? "—" : String(vertex);
}

/** Compact one-line summary of a vertex list, e.g. "{A, B, C}". */
export function setText(vertices: readonly Vertex[]): string {
  return vertices.length === 0 ? "∅" : `{${vertices.map(String).join(", ")}}`;
}

/** Shorten serialized JSON for the result panel. */
export function shortJson(value: unknown): string {
  return truncate(typeof value === "string" ? value : String(value), 360);
}

/** Shared state rows: live counts plus the last update. */
export function graphFields(
  instance: DynamicGraphLike,
  model: GraphModel,
  extra: readonly SnapshotField[] = [],
): SnapshotField[] {
  const last = lastOperation(instance);
  return [
    { label: "order |V|", value: String(model.vertices.length) },
    { label: "size |E|", value: String(model.edges.length) },
    {
      label: "components",
      value: String(model.components.count),
      hint: "recomputed by BFS from the live edge set",
    },
    ...extra,
    { label: "last update", value: last?.text ?? "—" },
  ];
}

/** True when the graph has a `_sealed` flag set (decremental structure). */
export function isSealed(instance: object): boolean {
  const value = (instance as unknown as { _sealed?: unknown })._sealed;
  return value === true;
}

/** Re-export so adapters can type vertex/edge iterators without another import. */
export type { Edge, Vertex };
export { graphFromGraphLike };
