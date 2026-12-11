import type { Edge, Vertex } from "../graphs/types.ts";

/**
 * Edge record exported by every dynamic graph. Edges are undirected and stored
 * one object at a time; parallel edges are allowed, so two calls with the same
 * endpoints produce two distinct records.
 */
export type DynamicEdge = Edge;

/**
 * Common surface of an undirected graph whose edge set changes over time.
 * Like the Part 3 representations it exposes `order`, `size`, and `validate()`
 * directly and is deliberately not a `Container`.
 */
export interface DynamicGraph {
  readonly order: number;
  readonly size: number;
  addVertex(vertex: Vertex): boolean;
  hasVertex(vertex: Vertex): boolean;
  addEdge(from: Vertex, to: Vertex, weight?: number): boolean;
  removeEdge(from: Vertex, to: Vertex): boolean;
  hasEdge(from: Vertex, to: Vertex): boolean;
  vertices(): IterableIterator<Vertex>;
  edges(): IterableIterator<DynamicEdge>;
  validate(): true | string;
}

/** Connectivity structure over a changing undirected graph. */
export interface DynamicConnectivity extends DynamicGraph {
  readonly componentCount: number;
  connected(u: Vertex, v: Vertex): boolean;
  componentSize(v: Vertex): number;
}

/** Minimum-spanning-forest structure over a changing weighted undirected graph. */
export interface DynamicMSF extends DynamicGraph {
  readonly weight: number;
  forestEdges(): IterableIterator<DynamicEdge>;
  inForest(u: Vertex, v: Vertex): boolean;
}

/** All-pairs shortest-path structure over a changing weighted undirected graph. */
export interface DynamicShortestPaths extends DynamicGraph {
  distance(u: Vertex, v: Vertex): number;
  path(u: Vertex, v: Vertex): Vertex[];
}

/** Optional bulk seed accepted by every dynamic graph constructor. */
export interface DynamicGraphSeed {
  vertices?: Iterable<Vertex>;
  /** `[u, v]` pairs or `[u, v, weight]` triples. */
  edges?: Iterable<
    readonly [Vertex, Vertex] | readonly [Vertex, Vertex, number]
  >;
}
