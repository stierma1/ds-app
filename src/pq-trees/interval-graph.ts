import type { Graph } from "../graphs/index.ts";

import { hasConsecutiveOnes } from "./consecutive-ones.ts";

/**
 * Recognizes interval graphs.
 *
 * A graph is an interval graph exactly when its maximal cliques can be ordered
 * so that the cliques containing each vertex are consecutive. An interval
 * graph has at most one maximal clique per vertex, so the enumeration stops as
 * soon as that bound is exceeded. The graph is treated as undirected.
 */
export function isIntervalGraph(graph: Graph): boolean {
  const vertices = [...graph.vertices()];
  const count = vertices.length;
  if (count === 0) {
    return true;
  }
  const index = new Map<string | number, number>();
  for (let position = 0; position < count; position++) {
    index.set(vertices[position] as string | number, position);
  }
  const adjacency: Array<Set<number>> = Array.from(
    { length: count },
    () => new Set<number>(),
  );
  for (const edge of graph.edges()) {
    const from = index.get(edge.from);
    const to = index.get(edge.to);
    if (from === undefined || to === undefined || from === to) {
      continue;
    }
    adjacency[from].add(to);
    adjacency[to].add(from);
  }

  const cliques: number[][] = [];
  let overflow = false;
  const limit = count;

  const expand = (
    chosen: Set<number>,
    candidates: Set<number>,
    excluded: Set<number>,
  ): void => {
    if (overflow) {
      return;
    }
    if (candidates.size === 0 && excluded.size === 0) {
      cliques.push([...chosen]);
      if (cliques.length > limit) {
        overflow = true;
      }
      return;
    }

    let pivot = -1;
    let best = -1;
    for (const vertex of candidates) {
      const neighbours = adjacency[vertex] as Set<number>;
      let score = 0;
      for (const other of candidates) {
        if (neighbours.has(other)) {
          score++;
        }
      }
      if (score > best) {
        best = score;
        pivot = vertex;
      }
    }
    for (const vertex of excluded) {
      const neighbours = adjacency[vertex] as Set<number>;
      let score = 0;
      for (const other of candidates) {
        if (neighbours.has(other)) {
          score++;
        }
      }
      if (score > best) {
        best = score;
        pivot = vertex;
      }
    }

    const pivotNeighbours = pivot >= 0 ? (adjacency[pivot] as Set<number>) : null;
    for (const vertex of [...candidates]) {
      if (pivotNeighbours !== null && pivotNeighbours.has(vertex)) {
        continue;
      }
      const neighbours = adjacency[vertex] as Set<number>;
      const nextCandidates = new Set<number>();
      for (const other of candidates) {
        if (neighbours.has(other)) {
          nextCandidates.add(other);
        }
      }
      const nextExcluded = new Set<number>();
      for (const other of excluded) {
        if (neighbours.has(other)) {
          nextExcluded.add(other);
        }
      }
      chosen.add(vertex);
      expand(chosen, nextCandidates, nextExcluded);
      chosen.delete(vertex);
      candidates.delete(vertex);
      excluded.add(vertex);
      if (overflow) {
        return;
      }
    }
  };

  expand(
    new Set<number>(),
    new Set<number>(Array.from({ length: count }, (_, vertex) => vertex)),
    new Set<number>(),
  );
  if (overflow) {
    return false;
  }

  // The clique matrix has one row per vertex (the maximal cliques that contain
  // it) and one column per maximal clique. Its consecutive-ones order is the
  // required ordering of the maximal cliques.
  const rows: number[][] = Array.from({ length: count }, () => []);
  for (let clique = 0; clique < cliques.length; clique++) {
    for (const vertex of cliques[clique] as number[]) {
      (rows[vertex] as number[]).push(clique);
    }
  }
  return hasConsecutiveOnes(rows, cliques.length) !== undefined;
}
