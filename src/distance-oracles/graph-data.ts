import { MinHeap } from "../graphs/shared.ts";
import type { Edge, Graph, Vertex } from "../graphs/types.ts";

/** Internal adjacency entry in index space. */
export interface IndexedArc {
  to: number;
  weight: number;
  edge: Edge;
}

/** One logical (undirected) edge in index space, with the original edge object. */
export interface IndexedEdge {
  from: number;
  to: number;
  weight: number;
  edge: Edge;
}

/** Index-space view of an undirected, non-negatively weighted graph. */
export interface IndexedGraph {
  readonly vertices: Vertex[];
  readonly index: Map<Vertex, number>;
  readonly adj: IndexedArc[][];
  readonly edges: IndexedEdge[];
  readonly n: number;
}

/**
 * Builds the index-space view used by every structure in this module.
 * Rejects directed graphs and negative or non-finite weights with RangeError.
 * Self-loops are ignored: they never change a shortest path or a spanner.
 */
export function buildIndexedGraph(graph: Graph): IndexedGraph {
  if (graph.directed) {
    throw new RangeError("distance oracles require an undirected graph");
  }
  const vertices = [...graph.vertices()];
  const index = new Map<Vertex, number>();
  for (let i = 0; i < vertices.length; i++) {
    index.set(vertices[i], i);
  }
  const adj: IndexedArc[][] = vertices.map(() => []);
  const edges: IndexedEdge[] = [];
  for (const edge of graph.edges()) {
    const from = index.get(edge.from);
    const to = index.get(edge.to);
    if (from === undefined || to === undefined) {
      throw new TypeError("edge endpoint is not a vertex");
    }
    const weight = edge.weight;
    if (typeof weight !== "number" || !Number.isFinite(weight)) {
      throw new RangeError("distance oracles require finite edge weights");
    }
    if (weight < 0) {
      throw new RangeError("distance oracles require non-negative edge weights");
    }
    if (from === to) {
      continue;
    }
    edges.push({ from, to, weight, edge });
    adj[from].push({ to, weight, edge });
    adj[to].push({ to: from, weight, edge });
  }
  return { vertices, index, adj, edges, n: vertices.length };
}

/** O(1): index of `vertex`, or RangeError when it is missing. */
export function vertexIndex(
  graph: IndexedGraph,
  vertex: Vertex,
  name = "vertex",
): number {
  const index = graph.index.get(vertex);
  if (index === undefined) {
    throw new RangeError(`${name} is not in the graph`);
  }
  return index;
}

export interface DijkstraResult {
  distance: Float64Array;
  parent: Int32Array;
}

/**
 * Single-source Dijkstra over the index-space graph. `limit` stops expansion
 * at the first settled vertex with distance `>= limit`; distances below the
 * limit are final. Parent pointers form a shortest-path tree rooted at
 * `source` (`-1` for the root and unreachable vertices).
 */
export function dijkstra(
  graph: IndexedGraph,
  source: number,
  limit = Number.POSITIVE_INFINITY,
): DijkstraResult {
  const distance = new Float64Array(graph.n);
  distance.fill(Number.POSITIVE_INFINITY);
  const parent = new Int32Array(graph.n);
  parent.fill(-1);
  distance[source] = 0;
  const heap = new MinHeap<{ vertex: number; distance: number }>((a, b) => {
    if (a.distance !== b.distance) {
      return a.distance - b.distance;
    }
    return a.vertex - b.vertex;
  });
  heap.push({ vertex: source, distance: 0 });
  while (!heap.isEmpty()) {
    const current = heap.pop()!;
    if (current.distance !== distance[current.vertex]) {
      continue;
    }
    if (current.distance >= limit) {
      break;
    }
    for (const arc of graph.adj[current.vertex]) {
      const next = current.distance + arc.weight;
      if (next < distance[arc.to]) {
        distance[arc.to] = next;
        parent[arc.to] = current.vertex;
        heap.push({ vertex: arc.to, distance: next });
      }
    }
  }
  return { distance, parent };
}

/**
 * Thorup-Zwick cluster growth from `source`: a Dijkstra that only settles
 * vertices `v` with `d(source, v) < limit[v]` (no bound when `limit` is
 * undefined) and reports each one through `visit`. Clusters are closed under
 * shortest-path prefixes, so pruned relaxation still yields exact distances.
 * State is kept in a Map, so the cost is O(s log s) for `s` relaxations inside
 * the cluster, independent of `n`.
 */
export function clusterDijkstra(
  graph: IndexedGraph,
  source: number,
  limit: Float64Array | undefined,
  visit: (vertex: number, distance: number) => void,
): void {
  if (limit !== undefined && !(0 < limit[source])) {
    return;
  }
  const distance = new Map<number, number>();
  const settled = new Set<number>();
  distance.set(source, 0);
  const heap = new MinHeap<{ vertex: number; distance: number }>((a, b) => {
    if (a.distance !== b.distance) {
      return a.distance - b.distance;
    }
    return a.vertex - b.vertex;
  });
  heap.push({ vertex: source, distance: 0 });
  while (!heap.isEmpty()) {
    const current = heap.pop()!;
    if (settled.has(current.vertex)) {
      continue;
    }
    settled.add(current.vertex);
    visit(current.vertex, current.distance);
    for (const arc of graph.adj[current.vertex]) {
      const next = current.distance + arc.weight;
      // A sum that overflows to Infinity is treated as unreachable, matching
      // `dijkstra`, so no bunch ever stores a non-finite distance.
      if (next === Number.POSITIVE_INFINITY) {
        continue;
      }
      if (limit !== undefined && !(next < limit[arc.to])) {
        continue;
      }
      const known = distance.get(arc.to);
      if (known === undefined || next < known) {
        distance.set(arc.to, next);
        heap.push({ vertex: arc.to, distance: next });
      }
    }
  }
}

export interface MultiSourceResult {
  distance: Float64Array;
  center: Int32Array;
  parent: Int32Array;
}

/**
 * Multi-source Dijkstra seeded with every vertex in `sources` at distance 0.
 * Ties are broken by the smallest source index, which keeps the nearest
 * center (and therefore the oracle) reproducible.
 */
export function multiSourceDijkstra(
  graph: IndexedGraph,
  sources: readonly number[],
): MultiSourceResult {
  const distance = new Float64Array(graph.n);
  distance.fill(Number.POSITIVE_INFINITY);
  const center = new Int32Array(graph.n);
  center.fill(-1);
  const parent = new Int32Array(graph.n);
  parent.fill(-1);
  const heap = new MinHeap<{ vertex: number; distance: number; center: number }>(
    (a, b) => {
      if (a.distance !== b.distance) {
        return a.distance - b.distance;
      }
      if (a.center !== b.center) {
        return a.center - b.center;
      }
      return a.vertex - b.vertex;
    },
  );
  for (const source of sources) {
    if (distance[source] !== 0) {
      distance[source] = 0;
      center[source] = source;
      heap.push({ vertex: source, distance: 0, center: source });
    }
  }
  while (!heap.isEmpty()) {
    const current = heap.pop()!;
    if (current.distance !== distance[current.vertex]) {
      continue;
    }
    for (const arc of graph.adj[current.vertex]) {
      const next = current.distance + arc.weight;
      const currentCenter = center[current.vertex];
      if (
        next < distance[arc.to] ||
        (next === distance[arc.to] && currentCenter < center[arc.to])
      ) {
        distance[arc.to] = next;
        center[arc.to] = currentCenter;
        parent[arc.to] = current.vertex;
        heap.push({ vertex: arc.to, distance: next, center: currentCenter });
      }
    }
  }
  return { distance, center, parent };
}

/** O(n + m): connected-component ids in BFS order. */
export function connectedComponentsOf(
  adjacency: readonly (readonly { to: number }[])[],
  n: number,
): number[] {
  const component = new Array<number>(n).fill(-1);
  let next = 0;
  const queue: number[] = [];
  for (let start = 0; start < n; start++) {
    if (component[start] !== -1) {
      continue;
    }
    component[start] = next;
    queue.length = 0;
    queue.push(start);
    for (let head = 0; head < queue.length; head++) {
      const vertex = queue[head];
      for (const arc of adjacency[vertex]) {
        if (component[arc.to] === -1) {
          component[arc.to] = next;
          queue.push(arc.to);
        }
      }
    }
    next++;
  }
  return component;
}

/** O(n + m): connected-component ids in BFS order. */
export function connectedComponents(graph: IndexedGraph): number[] {
  return connectedComponentsOf(graph.adj, graph.n);
}

/** O(path length): reconstructs `source -> target` from parent pointers. */
export function reconstructPath(
  parent: Int32Array,
  source: number,
  target: number,
): number[] {
  if (source === target) {
    return [source];
  }
  if (parent[target] === -1) {
    return [];
  }
  const path: number[] = [];
  let current = target;
  while (current !== -1) {
    path.push(current);
    if (current === source) {
      break;
    }
    current = parent[current];
  }
  if (path[path.length - 1] !== source) {
    return [];
  }
  path.reverse();
  return path;
}

/** O(1): finite-number distance equality with a small relative tolerance. */
export function nearlyEqual(a: number, b: number): boolean {
  if (a === b) {
    return true;
  }
  if (!Number.isFinite(a) || !Number.isFinite(b)) {
    return false;
  }
  const scale = Math.max(1, Math.abs(a), Math.abs(b));
  return Math.abs(a - b) <= 1e-9 * scale;
}

/** O(E): total weight of a walk given in index space. */
export function walkWeight(graph: IndexedGraph, walk: readonly number[]): number {
  let total = 0;
  for (let i = 0; i + 1 < walk.length; i++) {
    const from = walk[i];
    const to = walk[i + 1];
    let best = Number.POSITIVE_INFINITY;
    for (const arc of graph.adj[from]) {
      if (arc.to === to && arc.weight < best) {
        best = arc.weight;
      }
    }
    total += best;
  }
  return total;
}
