import type { RandomSource } from "../core/index.ts";
import type { Edge, Graph, Vertex } from "../graphs/types.ts";

/** Options shared by the Thorup-Zwick and landmark oracles. */
export interface OracleOptions {
  /** Stretch parameter; the multiplicative stretch is `2 * k - 1`. */
  k: number;
  /** Random source or integer seed used for center sampling. */
  rng?: RandomSource | number;
}

/**
 * Static distance oracle over a weighted undirected graph. It is not a
 * `Container`: it stores preprocessed center data, not a collection.
 *
 * `distance` returns an estimate `d'` with `d <= d' <= stretch * d`, where `d`
 * is the exact shortest-path distance. `path` returns a walk of length `d'`.
 * Unreachable pairs return `Infinity` and an empty path.
 */
export interface DistanceOracle {
  /** Multiplicative stretch bound (`Infinity` for landmark bounds). */
  readonly stretch: number;
  /** Number of vertices in the source graph. */
  readonly order: number;
  /** Stored (vertex, center) pairs. */
  readonly spaceEstimate: number;
  /** Estimated distance between `u` and `v`. */
  distance(u: Vertex, v: Vertex): number;
  /** Walk whose total weight equals `distance(u, v)`. */
  path(u: Vertex, v: Vertex): Vertex[];
  /** Checks stored bunches and, on small graphs, recomputed distances. */
  validate(): true | string;
}

/** Options for `buildSpanner`. */
export interface SpannerOptions {
  /** Spanner construction. Default: `"greedy"`. */
  algorithm?: "greedy" | "baswana-sen";
  /** Random source or integer seed used by Baswana-Sen cluster sampling. */
  rng?: RandomSource | number;
}

/** Input accepted by every builder in this module. */
export type SpannerGraph = Graph<unknown, unknown>;
export type SpannerEdge = Edge<unknown>;
