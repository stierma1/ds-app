/**
 * Workstream W1 — graphs.
 *
 * Four representations of the shared `Graph` contract, each carrying the same 19
 * algorithm methods and 8 generator statics:
 *   AdjacencyList   (directed seed)   — general-purpose mutable graph
 *   AdjacencyMatrix (undirected seed) — dense V×V, O(1) edge tests
 *   EdgeList        (undirected seed) — flat edge array for Kruskal/storage
 *   CSR             (directed seed)   — immutable compressed rows for analytics
 *
 * Algorithm results are highlighted on the drawing and explained by a step strip
 * and/or table underneath (see shared.ts).
 */
import type { StructureGroup } from "../../registry/types.ts";
import { adjacencyList } from "./adjacency-list.ts";
import { adjacencyMatrix } from "./adjacency-matrix.ts";
import { csr } from "./csr.ts";
import { edgeList } from "./edge-list.ts";

export const group: StructureGroup = {
  module: "graphs",
  phase: 1,
  title: "Graphs",
  blurb:
    "Adjacency list/matrix, edge list and CSR, plus traversal, shortest-path, flow, matching, SAT and connectivity algorithms.",
  owner: "W1",
  structures: [adjacencyList, adjacencyMatrix, edgeList, csr],
};
