import type { Graph } from "../graphs/index.ts";

import { PQTree } from "./pq-tree.ts";

/**
 * Recognizes interval graphs.
 *
 * A graph is an interval graph exactly when it is chordal and its maximal
 * cliques can be ordered so that the cliques containing each vertex are
 * consecutive. Maximum cardinality search finds an elimination order in
 * O(V + E); the Tarjan-Yannakakis test rejects non-chordal graphs, and for a
 * chordal graph the same order yields its at most `V` maximal cliques
 * (Fulkerson-Gross). The clique matrix is then tested for the
 * consecutive-ones property with one PQ-tree reduction per distinct vertex
 * row that spans at least two (and not all) cliques. The graph is treated as
 * undirected; self-loops and parallel edges are ignored.
 */
export function isIntervalGraph(graph: Graph): boolean {
  const vertices = [...graph.vertices()];
  const count = vertices.length;
  if (count === 0) {
    return true;
  }
  const index = new Map<unknown, number>();
  for (let position = 0; position < count; position++) {
    index.set(vertices[position], position);
  }

  // Simple undirected adjacency in CSR form.
  const pairs: number[] = [];
  for (const edge of graph.edges()) {
    const from = index.get(edge.from);
    const to = index.get(edge.to);
    if (from === undefined || to === undefined || from === to) {
      continue;
    }
    pairs.push(from, to);
  }
  const degree = new Int32Array(count + 1);
  for (let at = 0; at < pairs.length; at++) {
    const vertex = pairs[at] as number;
    degree[vertex + 1] = (degree[vertex + 1] as number) + 1;
  }
  const offsets = new Int32Array(count + 1);
  for (let vertex = 0; vertex < count; vertex++) {
    offsets[vertex + 1] = (offsets[vertex] as number) + (degree[vertex + 1] as number);
  }
  const fill = offsets.slice(0, count);
  const raw = new Int32Array(pairs.length);
  for (let at = 0; at < pairs.length; at += 2) {
    const a = pairs[at] as number;
    const b = pairs[at + 1] as number;
    raw[fill[a] as number] = b;
    fill[a] = (fill[a] as number) + 1;
    raw[fill[b] as number] = a;
    fill[b] = (fill[b] as number) + 1;
  }
  // Drop parallel edges.
  const stamp = new Int32Array(count).fill(-1);
  const adjacencyStart = new Int32Array(count + 1);
  const adjacency: number[] = [];
  for (let vertex = 0; vertex < count; vertex++) {
    adjacencyStart[vertex] = adjacency.length;
    for (let at = offsets[vertex] as number; at < (offsets[vertex + 1] as number); at++) {
      const neighbour = raw[at] as number;
      if (stamp[neighbour] !== vertex) {
        stamp[neighbour] = vertex;
        adjacency.push(neighbour);
      }
    }
  }
  adjacencyStart[count] = adjacency.length;

  // Maximum cardinality search with bucket lists: O(V + E).
  const order = new Int32Array(count); // order[i] = i-th visited vertex
  const position = new Int32Array(count).fill(-1); // visit index
  const label = new Int32Array(count);
  const bucketHead = new Int32Array(count + 1).fill(-1);
  const nextInBucket = new Int32Array(count).fill(-1);
  const prevInBucket = new Int32Array(count).fill(-1);
  const unlink = (vertex: number): void => {
    const before = prevInBucket[vertex] as number;
    const after = nextInBucket[vertex] as number;
    if (before >= 0) {
      nextInBucket[before] = after;
    } else {
      bucketHead[label[vertex] as number] = after;
    }
    if (after >= 0) {
      prevInBucket[after] = before;
    }
  };
  const link = (vertex: number): void => {
    const bucket = label[vertex] as number;
    const head = bucketHead[bucket] as number;
    prevInBucket[vertex] = -1;
    nextInBucket[vertex] = head;
    if (head >= 0) {
      prevInBucket[head] = vertex;
    }
    bucketHead[bucket] = vertex;
  };
  for (let vertex = count - 1; vertex >= 0; vertex--) {
    link(vertex);
  }
  let best = 0;
  for (let step = 0; step < count; step++) {
    while (best > 0 && bucketHead[best] === -1) {
      best--;
    }
    const vertex = bucketHead[best] as number;
    unlink(vertex);
    position[vertex] = step;
    order[step] = vertex;
    for (let at = adjacencyStart[vertex] as number; at < (adjacencyStart[vertex + 1] as number); at++) {
      const neighbour = adjacency[at] as number;
      if (position[neighbour] === -1) {
        unlink(neighbour);
        label[neighbour] = (label[neighbour] as number) + 1;
        link(neighbour);
        if ((label[neighbour] as number) > best) {
          best = label[neighbour] as number;
        }
      }
    }
  }

  // X(v): neighbours visited before v. follow(v): the latest of them. The
  // reverse visit order is a perfect elimination order exactly when
  // X(v) \ {follow(v)} ⊆ X(follow(v)) for every v (Tarjan-Yannakakis).
  const earlierCount = new Int32Array(count);
  const follow = new Int32Array(count).fill(-1);
  for (let vertex = 0; vertex < count; vertex++) {
    let latest = -1;
    let earlier = 0;
    for (let at = adjacencyStart[vertex] as number; at < (adjacencyStart[vertex + 1] as number); at++) {
      const neighbour = adjacency[at] as number;
      if ((position[neighbour] as number) < (position[vertex] as number)) {
        earlier++;
        if (latest < 0 || (position[neighbour] as number) > (position[latest] as number)) {
          latest = neighbour;
        }
      }
    }
    earlierCount[vertex] = earlier;
    follow[vertex] = latest;
  }
  // Group the checks by follow(v) so each X(p) is marked once.
  const requestHead = new Int32Array(count).fill(-1);
  const requestNext = new Int32Array(count).fill(-1);
  for (let vertex = 0; vertex < count; vertex++) {
    const parent = follow[vertex] as number;
    if (parent >= 0) {
      requestNext[vertex] = requestHead[parent] as number;
      requestHead[parent] = vertex;
    }
  }
  const mark = new Int32Array(count).fill(-1);
  for (let parent = 0; parent < count; parent++) {
    if (requestHead[parent] === -1) {
      continue;
    }
    for (let at = adjacencyStart[parent] as number; at < (adjacencyStart[parent + 1] as number); at++) {
      const neighbour = adjacency[at] as number;
      if ((position[neighbour] as number) < (position[parent] as number)) {
        mark[neighbour] = parent;
      }
    }
    for (let vertex = requestHead[parent] as number; vertex >= 0; vertex = requestNext[vertex] as number) {
      for (let at = adjacencyStart[vertex] as number; at < (adjacencyStart[vertex + 1] as number); at++) {
        const neighbour = adjacency[at] as number;
        if (
          neighbour !== parent &&
          (position[neighbour] as number) < (position[vertex] as number) &&
          mark[neighbour] !== parent
        ) {
          return false; // not chordal, hence not an interval graph
        }
      }
    }
  }

  // Candidate cliques C(v) = {v} ∪ X(v). C(p) is not maximal exactly when
  // some v with follow(v) = p has |X(v)| = |X(p)| + 1 (then C(v) ⊋ C(p)).
  const dominated = new Uint8Array(count);
  for (let vertex = 0; vertex < count; vertex++) {
    const parent = follow[vertex] as number;
    if (parent >= 0 && earlierCount[vertex] === (earlierCount[parent] as number) + 1) {
      dominated[parent] = 1;
    }
  }
  const cliqueOf = new Int32Array(count).fill(-1);
  let cliques = 0;
  for (let vertex = 0; vertex < count; vertex++) {
    if (dominated[vertex] === 0) {
      cliqueOf[vertex] = cliques++;
    }
  }

  // Clique matrix rows: the cliques containing each vertex. Vertex u lies in
  // C(v) for v = u and for every later-visited neighbour v of u. Clique ids
  // grow with v, so every row comes out sorted.
  const rows: number[][] = Array.from({ length: count }, () => []);
  for (let vertex = 0; vertex < count; vertex++) {
    const clique = cliqueOf[vertex] as number;
    if (clique < 0) {
      continue;
    }
    (rows[vertex] as number[]).push(clique);
    for (let at = adjacencyStart[vertex] as number; at < (adjacencyStart[vertex + 1] as number); at++) {
      const neighbour = adjacency[at] as number;
      if ((position[neighbour] as number) < (position[vertex] as number)) {
        (rows[neighbour] as number[]).push(clique);
      }
    }
  }

  // A row with at most one clique, or with every clique, never constrains the
  // order, and identical rows give identical reductions.
  const tree = new PQTree(cliques);
  const reduced = new Set<string>();
  for (const row of rows) {
    if (row.length <= 1 || row.length === cliques) {
      continue;
    }
    const key = row.join(",");
    if (reduced.has(key)) {
      continue;
    }
    reduced.add(key);
    if (!tree.reduce(row)) {
      return false;
    }
  }
  return true;
}
