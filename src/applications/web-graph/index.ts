import type {
  BowTieResult,
  HitsOptions,
  HitsResult,
  PageRankOptions,
  PageRankResult,
} from "./types.ts";
import { WebGraph } from "./web-graph.ts";

export {
  assertPageId,
  assertWebGraphOrder,
  WebGraph,
  WebGraph as DynamicWebGraphSolver,
  WebGraph as WebGraphSolver,
} from "./web-graph.ts";
export { CrawlFrontier } from "./crawl.ts";

/** Standalone PageRank entry point; delegates to {@link WebGraph.pageRank}. */
export function pageRank(
  graph: WebGraph,
  options: PageRankOptions = {},
): PageRankResult {
  return graph.pageRank(options);
}

/** Standalone HITS entry point; delegates to {@link WebGraph.hits}. */
export function hits(graph: WebGraph, options: HitsOptions = {}): HitsResult {
  return graph.hits(options);
}

/** Standalone bow-tie entry point; delegates to {@link WebGraph.bowTie}. */
export function bowTie(graph: WebGraph): BowTieResult {
  return graph.bowTie();
}

export type {
  BowTieCategory,
  BowTieResult,
  CrawlOptions,
  HitsOptions,
  HitsPage,
  HitsResult,
  PageId,
  PageRankOptions,
  PageRankResult,
  RankedPage,
  WebGraphDeserializeOptions,
  WebGraphEdgeInput,
  WebGraphOptions,
  WebGraphOrder,
} from "./types.ts";
