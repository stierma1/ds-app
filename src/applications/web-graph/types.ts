/** External page key. Numeric keys are dense-friendly IDs; strings are typically URLs. */
export type PageId = string | number;

/**
 * Order used when assigning dense internal page numbers.
 * - `"insertion"`: pages keep first-seen order.
 * - `"url"`: pages are sorted by their string form (lexicographic URL order).
 * - `"sorted"`: numeric keys ascending, then strings lexicographically.
 */
export type WebGraphOrder = "insertion" | "url" | "sorted";

/** An edge accepted by {@link WebGraph.fromEdgeList}: a pair or an object. */
export type WebGraphEdgeInput =
  | readonly [PageId, PageId]
  | { readonly from: PageId; readonly to: PageId };

/** Construction options for {@link WebGraph}. */
export interface WebGraphOptions {
  /** Internal dense page numbering; defaults to `"insertion"`. */
  order?: WebGraphOrder;
  /** Pages that exist even if they have no incident links. */
  pages?: Iterable<PageId>;
  /**
   * Maximum number of buffered delta entries before an automatic merge into the
   * compressed base. Defaults to 4096. May be `Infinity` to disable automatic
   * merges, in which case `flush()` must be called explicitly.
   */
  deltaLimit?: number;
  /** Whether buffered updates merge automatically at `deltaLimit`; defaults to true. */
  autoMerge?: boolean;
}

/** Options accepted by {@link WebGraph.deserialize}; may override runtime options. */
export interface WebGraphDeserializeOptions {
  order?: WebGraphOrder;
  deltaLimit?: number;
  autoMerge?: boolean;
}

/** Page-rank options. */
export interface PageRankOptions {
  /** Damping factor in `[0, 1)`, default `0.85`. */
  damping?: number;
  /** L1 convergence threshold, default `1e-9`. */
  tolerance?: number;
  /** Iteration cap, default `100`. */
  maxIterations?: number;
  /** Previous result or rank vector to warm-start the power iteration. */
  warmStart?: PageRankResult | ArrayLike<number> | ReadonlyMap<PageId, number>;
}

/** One ranked page entry returned by {@link PageRankResult.top}. */
export interface RankedPage {
  readonly page: PageId;
  readonly rank: number;
}

/** Result of a PageRank solve. `ranks` is indexed by internal page number. */
export interface PageRankResult {
  readonly ranks: Float64Array;
  readonly iterations: number;
  readonly converged: boolean;
  readonly residual: number;
  rankOf(page: PageId): number | undefined;
  top(k?: number): RankedPage[];
}

/** HITS options. */
export interface HitsOptions {
  /** Convergence threshold on the L1 change of both vectors, default `1e-9`. */
  tolerance?: number;
  /** Iteration cap, default `100`. */
  maxIterations?: number;
  /** Optional query seed pages used to build a focused subgraph. */
  seeds?: Iterable<PageId>;
  /** Include seed in- and out-neighbors when `seeds` is given; default `true`. */
  expand?: boolean;
  /** Previous HITS result or score vectors to warm-start the iteration. */
  warmStart?: HitsResult | {
    readonly authorities: ArrayLike<number>;
    readonly hubs: ArrayLike<number>;
  };
}

/** One HITS-scored page entry returned by the result's `top*` helpers. */
export interface HitsPage {
  readonly page: PageId;
  readonly score: number;
}

/** Result of a HITS solve. Vectors are indexed by internal page number. */
export interface HitsResult {
  readonly authorities: Float64Array;
  readonly hubs: Float64Array;
  readonly iterations: number;
  readonly converged: boolean;
  readonly residual: number;
  /** Number of pages active in the solved subgraph. */
  readonly activeCount: number;
  authorityOf(page: PageId): number | undefined;
  hubOf(page: PageId): number | undefined;
  topAuthorities(k?: number): HitsPage[];
  topHubs(k?: number): HitsPage[];
}

/** Standard bow-tie roles for pages in a directed web graph. */
export type BowTieCategory = "core" | "in" | "out" | "tubes" | "tendrils";

/** Result of the bow-tie decomposition. */
export interface BowTieResult {
  /** Members of the largest strongly connected component. */
  readonly core: PageId[];
  readonly sccCount: number;
  readonly counts: Record<BowTieCategory, number>;
  categoryOf(page: PageId): BowTieCategory | undefined;
  pages(category: BowTieCategory): PageId[];
  toMap(): Map<PageId, BowTieCategory>;
}

/** Crawl frontier options. */
export interface CrawlOptions {
  /** Bloom filter bit count; defaults to the filter's default. */
  bits?: number;
  /** Bloom filter hash count; defaults to the filter's default. */
  hashes?: number;
  /** Bloom filter seed. */
  seed?: number;
  /** Optional rank snapshot; defaults to the graph's latest or a fresh PageRank solve. */
  scores?: PageRankResult | ReadonlyMap<PageId, number>;
}
