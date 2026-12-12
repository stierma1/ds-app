/**
 * PHASE 7 — shared plumbing for the distance-oracle pages.
 *
 * Both oracles preprocess an undirected, non-negatively weighted graph, so both pages draw
 * the same seeded 9-vertex graph and compare the oracle's estimate with an exact Dijkstra
 * computed here. The exact distances make the teaching point checkable: landmark bounds must
 * bracket the truth, and Thorup–Zwick's estimate must satisfy its 2k − 1 stretch.
 */
import { AdjacencyList } from "@ds/graphs/index.ts";
import type { Edge, Vertex } from "@ds/graphs/index.ts";
import type { ParamDescriptor } from "../../registry/types.ts";
import { setCaption, svgEl, svgRoot, theme } from "../../viz/index.ts";

export { setCaption, svgEl, svgRoot, theme };

export interface SeedEdge {
  from: string;
  to: string;
  weight: number;
}

export interface SeedGraph {
  graph: AdjacencyList;
  vertices: string[];
  edges: SeedEdge[];
}

export const VERTICES = ["A", "B", "C", "D", "E", "F", "G", "H", "I"] as const;

/** A connected 9-vertex graph with varied weights, used by both oracle pages. */
export const EDGES: readonly SeedEdge[] = [
  { from: "A", to: "B", weight: 2 },
  { from: "A", to: "D", weight: 6 },
  { from: "B", to: "C", weight: 3 },
  { from: "B", to: "E", weight: 1 },
  { from: "C", to: "F", weight: 4 },
  { from: "D", to: "E", weight: 2 },
  { from: "D", to: "G", weight: 5 },
  { from: "E", to: "F", weight: 2 },
  { from: "E", to: "H", weight: 3 },
  { from: "F", to: "I", weight: 2 },
  { from: "G", to: "H", weight: 1 },
  { from: "H", to: "I", weight: 3 },
];

export function seedGraph(): SeedGraph {
  const graph = new AdjacencyList();
  for (const vertex of VERTICES) graph.addVertex(vertex);
  for (const edge of EDGES) graph.addEdge(edge.from, edge.to, edge.weight);
  return { graph, vertices: [...VERTICES], edges: EDGES.map((edge) => ({ ...edge })) };
}

/** Plain Dijkstra over a vertex/edge list; O(V² + E) is plenty for nine vertices. */
export function dijkstraFrom(vertices: readonly string[], edges: readonly SeedEdge[], source: string): Map<string, number> {
  const distance = new Map<string, number>();
  for (const vertex of vertices) distance.set(vertex, Number.POSITIVE_INFINITY);
  distance.set(source, 0);
  const settled = new Set<string>();
  for (;;) {
    let current: string | undefined;
    let best = Number.POSITIVE_INFINITY;
    for (const vertex of vertices) {
      if (settled.has(vertex)) continue;
      const value = distance.get(vertex) ?? Number.POSITIVE_INFINITY;
      if (value < best) {
        best = value;
        current = vertex;
      }
    }
    if (current === undefined || !Number.isFinite(best)) break;
    settled.add(current);
    for (const edge of edges) {
      const other = edge.from === current ? edge.to : edge.to === current ? edge.from : undefined;
      if (other === undefined || settled.has(other)) continue;
      const candidate = best + edge.weight;
      if (candidate < (distance.get(other) ?? Number.POSITIVE_INFINITY)) distance.set(other, candidate);
    }
  }
  return distance;
}

export function exactDistance(vertices: readonly string[], edges: readonly SeedEdge[], u: string, v: string): number {
  return dijkstraFrom(vertices, edges, u).get(v) ?? Number.POSITIVE_INFINITY;
}

/** All-pairs exact distances, used for observed-stretch reporting. */
export function allPairs(vertices: readonly string[], edges: readonly SeedEdge[]): Map<string, Map<string, number>> {
  const table = new Map<string, Map<string, number>>();
  for (const vertex of vertices) table.set(vertex, dijkstraFrom(vertices, edges, vertex));
  return table;
}

/** Vertex input: accepts a name or an index into the seeded vertex list. */
export function vertexParam(name: string, description: string, fallback: string): ParamDescriptor {
  return {
    name,
    type: "vertex",
    required: true,
    kind: "string",
    default: fallback,
    placeholder: fallback,
    description,
    parse: (raw) => {
      const trimmed = raw.trim();
      if (/^\d+$/.test(trimmed)) {
        const index = Number(trimmed);
        if (index >= 0 && index < VERTICES.length) return VERTICES[index];
        throw new RangeError(`vertex index must be in [0, ${VERTICES.length})`);
      }
      if (!VERTICES.includes(trimmed as (typeof VERTICES)[number])) {
        throw new TypeError(`vertex must be one of ${VERTICES.join(", ")}`);
      }
      return trimmed;
    },
  };
}

/** Landmark list input, e.g. "A, E, I". */
export function landmarksParam(): ParamDescriptor {
  return {
    name: "landmarks",
    type: "vertex[]",
    required: true,
    kind: "string",
    default: "A, E, I",
    placeholder: "A, E, I",
    description: "Comma-separated landmark vertices (duplicates are ignored).",
    parse: (raw) =>
      raw
        .split(/[,\s]+/)
        .filter(Boolean)
        .map((token) => {
          if (!VERTICES.includes(token as (typeof VERTICES)[number])) {
            throw new TypeError(`landmark must be one of ${VERTICES.join(", ")}`);
          }
          return token;
        }),
  };
}

/** Integer input with a default for the k parameter. */
export function integerParam(name: string, description: string, fallback: string): ParamDescriptor {
  return {
    name,
    type: "integer",
    required: true,
    kind: "integer",
    default: fallback,
    placeholder: fallback,
    description,
  };
}

export function edgeKey(edge: { from: Vertex; to: Vertex }): string {
  const a = String(edge.from);
  const b = String(edge.to);
  return a < b ? `${a}\u0000${b}` : `${b}\u0000${a}`;
}

export function edgeLabel(edge: Edge): string {
  return `${edge.from}–${edge.to} (${edge.weight})`;
}
