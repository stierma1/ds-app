import type { Bounds, Point, RandomSource } from "../../core/index.ts";
import type { Metric } from "../../spatial/index.ts";

/** An item identifier accepted by the frequent-itemset miners. */
export type FrequentItem = string | number;

/** One frequent itemset reported by {@link apriori} or {@link fpGrowth}. */
export interface FrequentItemset {
  /** Items sorted by canonical item order (numbers before strings, then natural order). */
  readonly items: readonly FrequentItem[];
  /** Number of transactions containing every item in the itemset. */
  readonly count: number;
  /** Relative support `count / transactionCount` in `[0, 1]`. */
  readonly support: number;
}

/** Shared options for {@link apriori} and {@link fpGrowth}. */
export interface FrequentItemsetOptions {
  /**
   * Minimum support ratio in `(0, 1]`; an itemset is frequent when its count is at least
   * `ceil(minSupport * transactionCount)`. Defaults to `0.1`. Ignored when `minCount` is given.
   */
  minSupport?: number;
  /** Minimum absolute transaction count; positive integer. Overrides `minSupport` when given. */
  minCount?: number;
  /** Largest itemset size to mine; positive integer. Defaults to `Infinity`. */
  maxLength?: number;
}

/** Options for {@link apriori}. */
export interface AprioriOptions extends FrequentItemsetOptions {
  /** Branch count of each internal hash-tree node; defaults to 8 and must be at least 2. */
  branchFactor?: number;
}

/** Options for {@link fpGrowth}. */
export interface FpGrowthOptions extends FrequentItemsetOptions {}

/** A point accepted by the clustering algorithms. */
export type DataMiningPoint = readonly number[];

/** Empty-cluster policy for {@link kMeans}. */
export type KMeansEmptyClusterPolicy = "farthest" | "keep";

/** Options for {@link kMeans}. */
export interface KMeansOptions {
  /** Number of clusters; required unless `centers` or `initialCenters` is supplied. */
  k?: number;
  /** Explicit initial centers; their count is `k`. */
  centers?: readonly DataMiningPoint[];
  /** Alias for `centers`. */
  initialCenters?: readonly DataMiningPoint[];
  /** Seed for k-means++ initialization; ignored when initial centers are supplied. */
  seed?: number;
  /** Seeded random source for k-means++; overrides `seed`. */
  rng?: RandomSource;
  /** Maximum assignment/update iterations; defaults to 100 and must be positive. */
  maxIterations?: number;
  /** Stop when the largest center coordinate shift is at most this value; defaults to `1e-6`. */
  tolerance?: number;
  /** How to seed a cluster that receives no points; defaults to `"farthest"`. */
  emptyCluster?: KMeansEmptyClusterPolicy;
  /** Leaf capacity of the filtering kd-tree; defaults to 16. */
  leafSize?: number;
}

/** Result of {@link kMeans}. */
export interface KMeansResult {
  /** Final centers, one vector of length `dimensions` per cluster. */
  readonly centers: number[][];
  /** Cluster id in `0..k-1` for every input point, in input order. */
  readonly labels: number[];
  /** Number of assignment/update iterations performed. */
  readonly iterations: number;
  /** Sum of squared distances from each point to its assigned center. */
  readonly inertia: number;
  /** True when the center-shift stopping rule or `maxIterations` was reached with convergence. */
  readonly converged: boolean;
  /** Number of clusters. */
  readonly k: number;
  /** Point dimensionality. */
  readonly dimensions: number;
}

/** Options for {@link dbscan}. */
export interface DbscanOptions {
  /** Neighbourhood radius; defaults to `0.5` and must be non-negative and finite. */
  eps?: number;
  /** Minimum neighbourhood size (including the point itself) for a core point; defaults to 4. */
  minPts?: number;
  /** Distance metric passed to the Part 15 kd-tree; defaults to Euclidean distance. */
  metric?: Metric;
}

/** Result of {@link dbscan} and {@link dbscanBoxes}. */
export interface DbscanResult {
  /** Cluster label per input point: `0..clusterCount-1`, or `-1` for noise. */
  readonly labels: number[];
  /** Point indices grouped by cluster, clusters numbered in discovery order. */
  readonly clusters: number[][];
  /** Indices of noise points, ascending. */
  readonly noise: number[];
  /** Indices of core points, ascending. */
  readonly corePoints: number[];
  readonly clusterCount: number;
  readonly noiseCount: number;
  readonly eps: number;
  readonly minPts: number;
}

/** Options for {@link dbscanBoxes}, which clusters axis-aligned boxes by minimum box distance. */
export interface DbscanBoxesOptions {
  /** Maximum box-to-box distance for neighbours; defaults to `0` (touching/overlapping boxes). */
  eps?: number;
  /** Minimum neighbourhood size including the box itself; defaults to 4. */
  minPts?: number;
  /** Dimensionality of the boxes; inferred from the first box when omitted. */
  dimensions?: number;
  /** Maximum entries per R-tree node; defaults to 8. */
  maxEntries?: number;
}

/** Linkage rule for {@link agglomerativeClustering}. */
export type AgglomerativeLinkage = "single" | "complete" | "average" | "ward";

/** Algorithm used by {@link agglomerativeClustering}. */
export type AgglomerativeAlgorithm =
  | "heap"
  | "nn-chain"
  | "nearest-neighbor-chain"
  | "auto";

/** Options for {@link agglomerativeClustering}. */
export interface AgglomerativeOptions {
  /** Linkage rule; defaults to `"average"`. */
  linkage?: AgglomerativeLinkage;
  /** Stop when this many clusters remain; must be in `1..n`. */
  k?: number;
  /** Stop merging pairs whose linkage distance exceeds this non-negative threshold. */
  distanceThreshold?: number;
  /** Merge-queue or nearest-neighbor-chain implementation; defaults to `"auto"`. */
  algorithm?: AgglomerativeAlgorithm;
  /** Distance metric for the initial point distances; defaults to Euclidean distance. */
  metric?: Metric;
}

/** One merge in the agglomerative dendrogram. Leaf ids are `0..n-1`; merged ids are `n..`. */
export interface AgglomerativeMerge {
  /** Id of the newly created cluster (`n`, `n + 1`, ... in merge order). */
  readonly id: number;
  /** Id of the first merged cluster (the smaller id of the pair). */
  readonly left: number;
  /** Id of the second merged cluster. */
  readonly right: number;
  /** Linkage distance between `left` and `right`. */
  readonly distance: number;
  /** Number of original points in the merged cluster. */
  readonly size: number;
  readonly leftSize: number;
  readonly rightSize: number;
}

/** Result of {@link agglomerativeClustering}. */
export interface AgglomerativeResult {
  /** Cluster label per input point, renumbered `0..clusterCount-1` by smallest member index. */
  readonly labels: number[];
  /** Point indices grouped by final cluster, ascending within each cluster. */
  readonly clusters: number[][];
  /** Merges performed, in algorithm execution order. */
  readonly merges: AgglomerativeMerge[];
  /** Number of clusters after cutting. */
  readonly clusterCount: number;
  readonly linkage: AgglomerativeLinkage;
  readonly algorithm: "heap" | "nn-chain";
}

/** Similarity family used by {@link LshIndex} and {@link localitySensitiveHashing}. */
export type LshMetric = "cosine" | "euclidean" | "jaccard";

/** One feature of a Jaccard set. */
export type LshFeature = string | number;

/** One item inserted into an LSH index. */
export interface LshItem<T = unknown> {
  readonly key: T;
  /** Numeric vector for `"cosine"` and `"euclidean"` similarity. */
  readonly vector?: readonly number[];
  /** Feature collection for `"jaccard"` similarity. */
  readonly features?: Iterable<LshFeature>;
  /** Alias for `features`. */
  readonly set?: Iterable<LshFeature>;
}

/** Options for {@link LshIndex}, {@link localitySensitiveHashing}, and helpers. */
export interface LshOptions {
  /** Similarity family; defaults to `"cosine"`. */
  similarity?: LshMetric;
  /** Number of hash tables (bands); defaults to 20. */
  bands?: number;
  /** Hash values per band; defaults to 5. */
  rows?: number;
  /** Seed for the hash family; defaults to `0x51ed270b`. */
  seed?: number;
  /** Seeded random source; overrides `seed` for generated hyperplanes/projections. */
  rng?: RandomSource;
  /** Vector dimensionality; inferred from the first numeric vector when omitted. */
  dimensions?: number;
  /** Bucket width for `"euclidean"` p-stable projections; defaults to 1 and must be positive. */
  bucketWidth?: number;
}

/** One candidate pair reported by {@link localitySensitiveHashing}. */
export interface LshPair<T> {
  readonly a: T;
  readonly b: T;
  /** Number of bands in which both signatures collided (at least 1). */
  readonly bandMatches: number;
  /** Exact cosine or Jaccard similarity when computed. */
  readonly similarity?: number;
  /** Exact Euclidean distance when computed for `"euclidean"` similarity. */
  readonly distance?: number;
}

/** Options for pair search helpers built over {@link LshIndex}. */
export interface LshSearchOptions extends LshOptions {
  /** Compute exact similarity/distance for each candidate pair; defaults to `true`. */
  verify?: boolean;
  /** Minimum exact similarity for cosine/Jaccard pairs. */
  minSimilarity?: number;
  /** Maximum exact Euclidean distance for Euclidean pairs. */
  maxDistance?: number;
}

/** Dataset kinds managed by {@link DataMiningSolver}. */
export type DataMiningDatasetKind = "transactions" | "points" | "vectors";

/** One named dataset entry yielded by {@link DataMiningSolver}. */
export interface DataMiningEntry {
  readonly id: string;
  readonly kind: DataMiningDatasetKind;
  readonly size: number;
}

/** Options for {@link DataMiningSolver.frequentItemsets}. */
export interface DataMiningFrequentItemsetOptions extends FrequentItemsetOptions {
  /** Algorithm to run; defaults to `"fp-growth"`. */
  algorithm?: "apriori" | "fp-growth";
  /** Hash-tree branch factor when `algorithm` is `"apriori"`; defaults to 8. */
  branchFactor?: number;
}

/** A named data-mining dataset accepted by {@link DataMiningSolver.add}. */
export type DataMiningDatasetInput =
  | {
    readonly kind: "transactions";
    readonly transactions: Iterable<Iterable<FrequentItem>>;
  }
  | {
    readonly kind: "points";
    readonly points: Iterable<DataMiningPoint>;
  }
  | {
    readonly kind: "vectors";
    readonly items: Iterable<LshItem>;
  };

/** Re-exported geometry aliases used in application-level signatures. */
export type DataMiningBounds = Bounds;
export type DataMiningVectorPoint = Point;
