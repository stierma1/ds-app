# applications/data-mining — data-mining solver

A stateful data-mining solver for the A12 application: frequent-itemset mining (Apriori with a
hash tree and FP-growth), k-means with kd-tree filtering, DBSCAN for points and extended boxes,
agglomerative clustering (merge queue and nearest-neighbor chain), and locality-sensitive hashing
for cosine, Euclidean, and Jaccard similarity. It composes the library's trie, list, spatial,
R-tree, union-find, heap, hashing, and seeded-PRNG structures.

```js
import {
  DataMiningSolver,
  apriori,
  fpGrowth,
  kMeans,
  dbscan,
  localitySensitiveHashing,
} from 'ds-app/applications/data-mining';

const transactions = [[1, 2, 3], [1, 2], [2, 3], [1, 3], [1, 2, 3]];
fpGrowth(transactions, { minSupport: 0.4 });   // [{ items, count, support }]
apriori(transactions, { minSupport: 0.4 });    // same itemsets through the hash tree

const km = kMeans(points, { k: 8, seed: 1 });  // { centers, labels, iterations, inertia, ... }
const db = dbscan(points, { eps: 0.3, minPts: 10 }); // { labels, clusters, noise, ... }

const solver = new DataMiningSolver();
solver.addTransactions('baskets', transactions);
solver.addPoints('blobs', points);
solver.frequentItemsets('baskets', { minSupport: 0.4 });
solver.kMeans('blobs', { k: 8, seed: 1 });
solver.dbscan('blobs', { eps: 0.3, minPts: 10 });
solver.validate();                             // true
```

## Contract

### Frequent itemsets

Items are `string | number` values (`FrequentItem`). Transactions are iterables of items; each
transaction is normalized to a sorted, duplicate-free array and `-0` becomes `0`. Empty
transactions are retained because they count toward the support denominator. The canonical item
order places numbers before strings, numbers numerically, and strings by UTF-16 code units.

`FrequentItemset` is `{ items, count, support }`, where `items` are in canonical order, `count` is
the number of transactions containing every item, and `support` is `count / transactionCount`.
Returned itemsets are sorted by size and then lexicographically by canonical item order.

Shared options (`FrequentItemsetOptions`):

- `minSupport?: number` — support ratio in `(0, 1]`, default `0.1`. An itemset is frequent when its
  count is at least `max(1, ceil(minSupport * transactionCount))` (with a tiny floating slack).
  Ignored when `minCount` is supplied.
- `minCount?: number` — absolute positive count; overrides `minSupport`.
- `maxLength?: number` — positive integer maximum itemset size, default `Infinity`.

`apriori(transactions, options?)` accepts `AprioriOptions` (shared options plus `branchFactor`,
default `8`, at least `2`). It enumerates candidates level by level, storing size-`k` candidates
in a hash tree whose internal nodes hash item `depth` into `branchFactor` buckets and whose leaves
hold candidate lists. Counting a transaction walks only reachable buckets and stamps leaves so each
candidate is checked once per transaction. Prefix joins and downward-closure pruning use a Part 8
`HashMap`.

`fpGrowth(transactions, options?)` accepts `FpGrowthOptions` (shared options only). It builds an
FP-tree over items sorted by descending frequency. Path prefixes are indexed by a Part 22
`StandardTrie<FPTreeNode>`, and every occurrence of an item is linked from a Part 1
`SinglyLinkedList` header list. Mining reads conditional pattern bases from those links, builds
conditional FP-trees, and enumerates single-path trees directly. Both miners return identical
itemsets.

Input errors: non-iterable transactions, string transactions, non-string/non-finite items, and
invalid options throw `TypeError`/`RangeError`. Empty input returns `[]`.

### k-means

`kMeans(points, options?)` accepts `KMeansOptions`:

- `k?: number` — required positive integer unless `centers` or `initialCenters` is supplied.
  Must not exceed the number of points.
- `centers?: readonly DataMiningPoint[]`, `initialCenters?: readonly DataMiningPoint[]` — explicit
  initial centers; their count is `k`. Supplying both throws `TypeError`.
- `seed?: number`, `rng?: RandomSource` — seeded PRNG (Part core `SeededRandom`) or custom
  `next()` source for k-means++ initialization. `rng` overrides `seed`. Initialization is
  deterministic for a fixed seed.
- `maxIterations?: number` — positive integer, default `100`.
- `tolerance?: number` — non-negative center-shift threshold (Euclidean shift, default `1e-6`).
- `emptyCluster?: "farthest" | "keep"` — default `"farthest"`; an empty cluster takes the point
  farthest from its assigned center, or keeps its previous center under `"keep"`.
- `leafSize?: number` — filtering kd-tree leaf capacity, default `16`.

`KMeansResult` is `{ centers, labels, iterations, inertia, converged, k, dimensions }`. `labels`
assigns each point to a center index, ties breaking toward the lowest index. `inertia` is the sum
of squared distances from each point to its final center. Empty input returns zeroed empty fields
when `k` is omitted; a positive `k` exceeding zero points throws `RangeError`.

Points are validated as equal-dimension non-empty arrays of finite numbers. `dimensions` is 0 for
empty input.

### DBSCAN

`dbscan(points, options?)` accepts `DbscanOptions`:

- `eps?: number` — non-negative neighbourhood radius, default `0.5`.
- `minPts?: number` — positive integer, default `4`; neighbourhoods include the point itself.
- `metric?: Metric` — optional Part 15 metric; defaults to Euclidean distance.

`DbscanResult` is `{ labels, clusters, noise, corePoints, clusterCount, noiseCount, eps, minPts }`.
`labels[i]` is a cluster id `0..clusterCount-1` or `-1` for noise. `clusters` holds point indices
grouped by cluster in discovery order, ascending within each cluster; `noise` and `corePoints` hold
ascending point indices. Points are expanded in ascending index order with a FIFO queue so border
points join the first core component that reaches them. Core-point components are also assembled
with a Part 24 `UnionFind`.

`dbscanBoxes(boxes, options?)` runs the same clustering over axis-aligned `Bounds` objects. Two
boxes are neighbours when their minimum Euclidean box-to-box distance is at most `eps` (default
`0`, so touching or overlapping boxes are neighbours). A Part 20 `RTree` answers each neighbourhood
query by searching the box expanded by `eps` and filtering with exact box distance. Options are
`eps`, `minPts`, `dimensions` (inferred from the first box when omitted), and `maxEntries`
(default `8`). Results have the same shape with box indices in place of point indices.

### Agglomerative clustering

`agglomerativeClustering(points, options?)` accepts `AgglomerativeOptions`:

- `linkage?: "single" | "complete" | "average" | "ward"` — default `"average"`. Ward uses the
  Lance-Williams squared-distance update on Euclidean dissimilarity.
- `k?: number` — stop when this many clusters remain (`1..n`).
- `distanceThreshold?: number` — stop before merging a pair whose linkage distance exceeds this
  non-negative threshold (`Infinity` allowed). If both `k` and a threshold are supplied, stopping
  occurs when either condition is met.
- `algorithm?: "heap" | "nn-chain" | "nearest-neighbor-chain" | "auto"` — default `"auto"`.
  `"auto"` uses the heap under 64 points and the nearest-neighbor chain at or above 64.
  `"nearest-neighbor-chain"` is an alias for `"nn-chain"`.
- `metric?: Metric` — initial point distance function, Euclidean by default; must return finite
  non-negative numbers.

`AgglomerativeResult` is `{ labels, clusters, merges, clusterCount, linkage, algorithm }`. Leaf ids
are `0..n-1`; each merge creates an id `n, n+1, ...` and reports
`{ id, left, right, distance, size, leftSize, rightSize }`. `labels` and `clusters` describe the
cut after applying `k`/`distanceThreshold`. Empty input returns empty results, single-point input
returns label `0` and no merges.

### Locality-sensitive hashing

`LshIndex<T>` extends `ContainerBase<T>`; its items are keys `T`. Options (`LshOptions`):

- `similarity?: "cosine" | "euclidean" | "jaccard"` — default `"cosine"`.
- `bands?: number` — hash tables, default `20`, positive integer.
- `rows?: number` — slots per band, default `5`, positive integer; signature length is
  `bands * rows`.
- `seed?: number` — seed for generated hyperplanes/projections and minhash functions, default
  `0x51ed270b`. `rng?: RandomSource` overrides generated randomness with a custom source.
- `dimensions?: number` — vector dimensionality; inferred from the first numeric vector otherwise
  and fixed for the index lifetime.
- `bucketWidth?: number` — positive Euclidean p-stable bucket width `w`, default `1`.

`insert(key, input)` accepts a numeric vector for cosine/Euclidean or an iterable of
`string | number` features for Jaccard; `insertItem({ key, vector?, features?, set? })` accepts an
`LshItem`. Duplicate keys and dimension mismatches throw `RangeError`; wrong input types throw
`TypeError`. `query(input)` returns keys sharing at least one band bucket in insertion order,
`candidatePairs()` returns unique `[keyA, keyB]` pairs in insertion order, and `matchingBands(a, b)`
counts colliding bands. `exactSimilarity(a, b)` returns cosine similarity, Jaccard similarity, or
`1 / (1 + Euclidean distance)`; `exactDistance(a, b)` returns Euclidean distance or
`1 - similarity`.

Container surface: `size`, `isEmpty()`, `toArray()`, `keysSnapshot()`, snapshot iteration, `clear()`,
`validate()`, `serialize()`, and `LshIndex.deserialize(json)`. A custom `rng` makes a numeric index
unserializable (`UnsupportedError`); seeded indexes round-trip deterministically.

`localitySensitiveHashing(items, options?)` (`lshPairs` alias) builds an index from `LshItem`s,
collects candidate pairs, and returns `LshPair<T>[]` with `{ a, b, bandMatches, similarity?,
distance? }`. `LshSearchOptions` adds `verify` (default `true`), `minSimilarity` (filters
`similarity`), and `maxDistance` (filters `distance`). `lshCandidatePairs(items, options?)` returns
only candidate pairs.

### `DataMiningSolver` (aliases `DataMiningIndex`, `MiningSolver`)

Extends `ContainerBase<DataMiningEntry>` where an entry is `{ id, kind, size }` and `size` is the
dataset count. Datasets are named by non-empty strings:

| Member | Semantics |
|--------|-----------|
| `add(id, dataset)`, `addTransactions`, `addPoints`, `addVectors` | Insert a named dataset (`dataset` is `{ kind, transactions }`, `{ kind, points }`, or `{ kind, items }`); duplicate ids throw `RangeError`. Each add validates and defensively copies its data. |
| `setTransactions`, `setPoints`, `setVectors` | Replace an existing dataset (or add it), bumping its version and invalidating all cached analyses. |
| `get(id)`, `has(id)`, `delete(id)` / `remove(id)`, `datasetKind(id)`, `ids()`, `toArray()`, iteration, `clear()` | Dataset lookup and container surface. Iteration is a fail-fast snapshot. |
| `getTransactions(id)`, `getPoints(id)`, `getVectors(id)` | Defensive copies of stored data; wrong-kind or unknown ids throw `TypeError`/`RangeError`. |
| `frequentItemsets(id, options?)` | Runs `fpGrowth` or `apriori` per `options.algorithm` (default `"fp-growth"`); accepts shared options plus `algorithm` and `branchFactor`. |
| `apriori(id, options?)`, `fpGrowth(id, options?)` | Direct miners over a transaction dataset. |
| `kMeans(id, options)`, `dbscan(id, options?)`, `agglomerative(id, options?)` | Analyses over a point dataset. |
| `similarPairs(id, options?)`, `buildLshIndex(id, options?)` | LSH pair search or a fresh `LshIndex` over a vector dataset. Vector items must provide unique keys and a vector or feature list. |
| `validate()`, `serialize()`, `DataMiningSolver.deserialize(json)` | Shape, version, cache metadata checks; JSON round trip of datasets and options only (analyses are not serialized). |

Analysis results are cached per dataset version and canonicalized option key. Options containing
functions or custom random sources bypass the cache. Replacing a dataset invalidates its caches.

## Solver performance

`N` transactions, `L` average transaction length, `n` points/boxes, `d` dimensions, `k` centers,
`m` itemsets output, `L_s = bands · rows` signature length, `C` candidate pairs, `F` features per
set.

| Operation | Time | Notes |
|-----------|------|-------|
| `apriori` | O(passes · N · L + candidates · visited hash-tree nodes + candidates · k²) | One scan per itemset level; hash tree visits only reachable buckets; `HashMap` pruning |
| `fpGrowth` | O(N · L) build, output-sensitive mining | Conditional trees and path walks only over frequent labels; single-path trees enumerated directly |
| `kMeans` | O(n log n · d) build, per iteration O(visited kd-nodes · k · d + leaf work); worst O(n · k · d) | Filtering prunes centers by box bounds and assigns whole subtrees from cached sums |
| `dbscan` | O(n log n + Σ neighbourhood sizes) expected, O(n²) worst | Part 15 `KdTree` radius queries; custom metric falls back to linear scans |
| `dbscanBoxes` | Expected O(n log n + candidates per query), O(n²) worst | Part 20 `RTree` search on boxes expanded by `eps`, exact distance filter |
| `agglomerative` heap | O(n² · d + n² log n) | Part 6 `BinaryHeap` with lazy deletion; O(n²) distance table |
| `agglomerative` NN-chain | O(n² · d + n²) | Distance table O(n²) space; nearest cache refreshed on merges |
| `LshIndex.insert` / `query` | O(L_s · d + bands) or O(L_s · F + bands) | Signature plus one Part 8 `HashMap` insert/lookup per band |
| `LshIndex.candidatePairs` | O(bands · bucket pairs) | Deduplicated and sorted by insertion index |
| `localitySensitiveHashing` | O(n · (L_s · d or F) + C · (d or F)) | Verification computes exact cosine/Jaccard/Euclidean similarity |
| `DataMiningSolver.validate` | O(total dataset size + cache metadata) | Checks records, versions, and cache entries |
| Space | O(arrays for datasets + n² for agglomerative + n · L_s for LSH) | Analyses are cached per dataset version |

## Algorithms

- **Apriori hash tree.** Size-1 frequent itemsets come from one pass over Part 8 `HashMap` counts.
  Each level joins frequent `(k − 1)`-itemsets sharing a `(k − 2)` prefix and checks all
  `(k − 1)`-subsets against a `HashMap` index. Candidates live in a hash tree keyed by dense item
  ids; counting walks only subtrees reachable from a transaction's sorted items and stamps leaves
  per transaction to count each candidate at most once.
- **FP-growth.** Transactions are filtered to frequent items, ordered by descending frequency, and
  inserted into a prefix trie backed by Part 22 `StandardTrie` path keys. A Part 1
  `SinglyLinkedList` per item links its occurrences. Each mined item reads its conditional pattern
  base by walking parent links, constructs a conditional tree filtered by the same minimum count,
  and recurses. An unbranched tree is enumerated as all path subsets, using the deepest node's
  count as each subset's support.
- **k-means filtering.** Points are indexed once in a balanced kd-tree with bounding boxes,
  coordinate sums, squared-norm sums, and counts. Each assignment pass visits a node with the
  surviving candidate centers. A center is pruned when another center's maximum squared distance
  to the node's box is below that center's minimum squared distance to the box; one remaining
  candidate assigns the entire subtree from cached sums and counts. Leaves scan exact nearest
  centers with lowest-index tie-breaking. k-means++ chooses seeded starting centers by squared
  distance; empty clusters use the farthest-point re-seed or keep policy.
- **DBSCAN.** `KdTree.range` returns each point's `eps` neighbourhood; points with at least
  `minPts` neighbours are core. Core points expand in ascending order with a FIFO queue, border
  points take the first reaching cluster, and core components are also unioned in Part 24
  `UnionFind`. `dbscanBoxes` uses an `RTree` search on expanded boxes followed by exact
  box-to-box distance.
- **Agglomerative clustering.** Pairwise distances fill a compact triangular table. The heap
  implementation inserts all pairs into a `BinaryHeap` and discards stale entries lazily; each
  merge applies the Lance-Williams update for the chosen linkage and pushes new pairs. The
  nearest-neighbor chain follows cached nearest neighbors to mutual nearest pairs, updates the
  distance table in O(n) per merge, and cuts the resulting merge tree by descending distance with
  downward closure to honor `k` and `distanceThreshold`.
- **Locality-sensitive hashing.** Cosine uses seeded Gaussian hyperplanes and sign bits; Euclidean
  uses p-stable Gaussian projections with uniform offsets and floor division by `bucketWidth`;
  Jaccard uses seeded minhash minima over hashed feature sets. Signatures are split into `bands`
  slices of `rows` slots, each inserted into its own `HashMap` bucket; colliding keys are candidate
  pairs, then verified with exact cosine/Jaccard/Euclidean calculations when enabled.

## Validation and benchmarks

- `tests/unit/data-mining.test.ts` differential-tests Apriori and FP-growth against brute-force
  subset enumeration on random and mixed-item transactions; compares k-means filtering with naive
  Lloyd for identical centers and stopping rules, including k-means++ determinism and empty-cluster
  policies; compares DBSCAN and box DBSCAN with naive implementations; compares heap agglomerative
  results with a naive closest-pair reference and nearest-neighbor chain with the heap across
  linkages and cuts; checks LSH index queries, candidate pairs, exact similarity, validation, and
  serialization; and exercises `DataMiningSolver` caching, dataset replacement, validation,
  serialization, and error paths.
- `npm run benchmark:data-mining` (default 2,000 transactions / 120 items, 3,000 points, 300
  agglomerative points, 500 vectors) reports timings against naive Lloyd, naive DBSCAN scan, and
  all-pairs baselines, with transaction, point, agglomerative, and vector counts as arguments.
  `npm run build` discovers `applications/data-mining` automatically and emits its subpath build
  and declarations.
