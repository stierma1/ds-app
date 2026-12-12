import { resolveRandomSource } from "../core/index.ts";
import { MinHeap } from "../graphs/shared.ts";
import type { Edge, Graph } from "../graphs/types.ts";
import { buildIndexedGraph, connectedComponentsOf } from "./graph-data.ts";
import type { IndexedEdge } from "./graph-data.ts";
import type { SpannerOptions } from "./types.ts";

interface WeightedArc {
  to: number;
  weight: number;
}

function spannerDistance(
  adjacency: readonly WeightedArc[][],
  source: number,
  target: number,
): number {
  const distance = new Float64Array(adjacency.length);
  distance.fill(Number.POSITIVE_INFINITY);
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
    if (current.vertex === target) {
      return current.distance;
    }
    for (const arc of adjacency[current.vertex]) {
      const next = current.distance + arc.weight;
      if (next < distance[arc.to]) {
        distance[arc.to] = next;
        heap.push({ vertex: arc.to, distance: next });
      }
    }
  }
  return distance[target];
}

/**
 * Althoefer greedy spanner. Edges are considered in non-decreasing weight and
 * kept when the current spanner distance between their endpoints exceeds
 * `(2k - 1)` times the edge weight. Optimal size, O(m) Dijkstra runs.
 */
function greedySpanner(
  edges: readonly IndexedEdge[],
  n: number,
  k: number,
): IndexedEdge[] {
  const stretch = 2 * k - 1;
  const order = edges.map((edge, index) => ({ edge, index }));
  order.sort((a, b) => {
    if (a.edge.weight !== b.edge.weight) {
      return a.edge.weight - b.edge.weight;
    }
    return a.index - b.index;
  });
  const adjacency: WeightedArc[][] = Array.from({ length: n }, () => []);
  const kept = new Set<number>();
  for (const { edge, index } of order) {
    const current = spannerDistance(adjacency, edge.from, edge.to);
    // An unreachable pair is always kept: when (2k - 1) w overflows to
    // Infinity, `Infinity > Infinity` would otherwise drop a bridge.
    if (current === Number.POSITIVE_INFINITY || current > stretch * edge.weight) {
      kept.add(index);
      adjacency[edge.from].push({ to: edge.to, weight: edge.weight });
      adjacency[edge.to].push({ to: edge.from, weight: edge.weight });
    }
  }
  return edges.filter((_, index) => kept.has(index));
}

interface ClusterEdge {
  edgeIndex: number;
  weight: number;
}

/**
 * Baswana-Sen spanner. Forms clusters of increasing radius over `k - 1`
 * raising rounds, sampling each cluster with probability `n^{-1/k}` and
 * attaching every other vertex to its nearest sampled cluster. The final
 * vertex-cluster joining round keeps one least-weight edge per adjacent
 * cluster. Expected O(k m) time and O(k n^{1+1/k}) edges.
 */
function baswanaSenSpanner(
  edges: readonly IndexedEdge[],
  n: number,
  k: number,
  rng: ReturnType<typeof resolveRandomSource>,
): IndexedEdge[] {
  if (k <= 1) {
    return edges.slice();
  }
  const m = edges.length;
  const remaining = new Uint8Array(m);
  remaining.fill(1);
  const incident: number[][] = Array.from({ length: n }, () => []);
  const componentAdjacency: { to: number }[][] = Array.from(
    { length: n },
    () => [],
  );
  for (let index = 0; index < m; index++) {
    const edge = edges[index];
    incident[edge.from].push(index);
    incident[edge.to].push(index);
    componentAdjacency[edge.from].push({ to: edge.to });
    componentAdjacency[edge.to].push({ to: edge.from });
  }
  const component = connectedComponentsOf(componentAdjacency, n);

  const clusterOf = new Int32Array(n);
  const memberOf = new Map<number, number[]>();
  const alive = new Uint8Array(n);
  for (let vertex = 0; vertex < n; vertex++) {
    clusterOf[vertex] = vertex;
    memberOf.set(vertex, [vertex]);
    alive[vertex] = 1;
  }
  let centers: number[] = [];
  for (let vertex = 0; vertex < n; vertex++) {
    centers.push(vertex);
  }
  const probability = Math.pow(Math.max(1, n), -1 / k);
  const kept = new Set<number>();

  for (let round = 1; round < k; round++) {
    const previousCluster = clusterOf.slice();
    const sampled = new Set<number>();
    for (const center of centers) {
      if (rng.next() < probability) {
        sampled.add(center);
      }
    }
    // Keep at least one sampled cluster in every connected component.
    const covered = new Set<number>();
    for (const center of sampled) {
      covered.add(component[center]);
    }
    for (const center of centers) {
      if (covered.has(component[center])) {
        continue;
      }
      sampled.add(center);
      covered.add(component[center]);
    }

    const nextCluster = new Int32Array(n);
    nextCluster.fill(-1);
    const nextMembers = new Map<number, number[]>();
    const nextAlive = new Uint8Array(n);

    // Vertices already in a sampled cluster carry their whole cluster over.
    for (const center of sampled) {
      const members = memberOf.get(center) as number[];
      nextMembers.set(center, members.slice());
      for (const vertex of members) {
        nextCluster[vertex] = center;
        nextAlive[vertex] = 1;
      }
    }

    for (let vertex = 0; vertex < n; vertex++) {
      if (alive[vertex] === 0) {
        continue;
      }
      if (sampled.has(previousCluster[vertex])) {
        continue;
      }
      const best = new Map<number, ClusterEdge>();
      const byCluster = new Map<number, number[]>();
      for (const edgeIndex of incident[vertex]) {
        if (remaining[edgeIndex] === 0) {
          continue;
        }
        const edge = edges[edgeIndex];
        const other = edge.from === vertex ? edge.to : edge.from;
        if (alive[other] === 0) {
          continue;
        }
        const cluster = previousCluster[other];
        let list = byCluster.get(cluster);
        if (list === undefined) {
          list = [];
          byCluster.set(cluster, list);
        }
        list.push(edgeIndex);
        const current = best.get(cluster);
        if (current === undefined || edge.weight < current.weight) {
          best.set(cluster, { edgeIndex, weight: edge.weight });
        }
      }

      let star = -1;
      let starWeight = Number.POSITIVE_INFINITY;
      for (const [cluster, choice] of best) {
        if (sampled.has(cluster) && choice.weight < starWeight) {
          star = cluster;
          starWeight = choice.weight;
        }
      }

      if (star === -1) {
        for (const [cluster, choice] of best) {
          kept.add(choice.edgeIndex);
          for (const edgeIndex of byCluster.get(cluster) as number[]) {
            remaining[edgeIndex] = 0;
          }
        }
        nextAlive[vertex] = 0;
        continue;
      }

      const starChoice = best.get(star) as ClusterEdge;
      kept.add(starChoice.edgeIndex);
      for (const edgeIndex of byCluster.get(star) as number[]) {
        remaining[edgeIndex] = 0;
      }
      for (const [cluster, choice] of best) {
        if (cluster === star || choice.weight >= starWeight) {
          continue;
        }
        kept.add(choice.edgeIndex);
        for (const edgeIndex of byCluster.get(cluster) as number[]) {
          remaining[edgeIndex] = 0;
        }
      }
      nextCluster[vertex] = star;
      nextAlive[vertex] = 1;
      (nextMembers.get(star) as number[]).push(vertex);
    }

    // Remove intra-cluster edges of the new clustering.
    for (let index = 0; index < m; index++) {
      if (remaining[index] === 0) {
        continue;
      }
      const edge = edges[index];
      if (
        nextAlive[edge.from] === 1 &&
        nextAlive[edge.to] === 1 &&
        nextCluster[edge.from] === nextCluster[edge.to]
      ) {
        remaining[index] = 0;
      }
    }

    clusterOf.set(nextCluster);
    alive.set(nextAlive);
    memberOf.clear();
    for (const [center, members] of nextMembers) {
      memberOf.set(center, members);
    }
    centers = [...sampled];
  }

  // Final vertex-cluster joining: one least-weight edge per adjacent cluster.
  for (let vertex = 0; vertex < n; vertex++) {
    if (alive[vertex] === 0) {
      continue;
    }
    const best = new Map<number, ClusterEdge>();
    for (const edgeIndex of incident[vertex]) {
      if (remaining[edgeIndex] === 0) {
        continue;
      }
      const edge = edges[edgeIndex];
      const other = edge.from === vertex ? edge.to : edge.from;
      const cluster = clusterOf[other];
      if (cluster < 0 || cluster === clusterOf[vertex]) {
        continue;
      }
      const current = best.get(cluster);
      if (current === undefined || edge.weight < current.weight) {
        best.set(cluster, { edgeIndex, weight: edge.weight });
      }
      remaining[edgeIndex] = 0;
    }
    for (const choice of best.values()) {
      kept.add(choice.edgeIndex);
    }
  }

  return edges.filter((_, index) => kept.has(index));
}

/**
 * Builds a `(2k - 1)`-spanner of an undirected, non-negatively weighted graph
 * and returns the kept edges. Both algorithms return original `Edge` objects.
 */
export function buildSpanner(
  graph: Graph,
  k: number,
  options?: SpannerOptions,
): Edge[] {
  if (!Number.isInteger(k) || k < 1) {
    throw new RangeError("k must be a positive integer");
  }
  const indexed = buildIndexedGraph(graph);
  const algorithm = options?.algorithm ?? "greedy";
  if (algorithm !== "greedy" && algorithm !== "baswana-sen") {
    throw new RangeError("algorithm must be 'greedy' or 'baswana-sen'");
  }
  if (k === 1) {
    return indexed.edges.map((edge) => edge.edge);
  }
  const rng = resolveRandomSource(options?.rng);
  const kept = algorithm === "greedy"
    ? greedySpanner(indexed.edges, indexed.n, k)
    : baswanaSenSpanner(indexed.edges, indexed.n, k, rng);
  return kept.map((edge) => edge.edge);
}
