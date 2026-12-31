# A19 — Image Matching

**Module:** `ds-app/applications/image-matching` · **Status:** proposed, not implemented ·
**Builds on:** Part 41 (vision: `Raster`, `ScaleSpacePyramid`, `slidingExtremum2D`, `KeypointSet`, `DescriptorMatrix`, `BinaryDescriptorSet`, `describeKeypoints`, the `DescriptorIndex<T>` family, `VocabularyTree`, `HoughAccumulator`), Part 39 (numeric: `LUFactorization`, `SVDFactorization`, `QRFactorization`, `DenseMatrix`), Part 24 (sets: `BitSet`), Part 6 (heaps: `BinaryHeap`), Part 8 (hash tables: `HashMap`), Core (`ContainerBase`, `SeededRandom`, serialization, error types)

## Use case

Given a query image and a set of candidate images, rank the candidates by how
well they match the query. Unlike a plain nearest-descriptor lookup, a match
result answers three questions:

- **Which** images in the set look at the same scene or object, ordered from
  best to worst;
- **how strong** each match is, as a comparable score with an inspectable
  breakdown;
- **where** the query appears in the candidate, as a homography or similarity
  transform supported by geometrically consistent feature matches.

Typical uses are duplicate and near-duplicate detection, reverse image search
over a local library, visual place recognition, artwork and screenshot
matching, album deduplication, and ranking candidate frames in a vision
pipeline. The dataset may range from a handful of images matched exhaustively
to a library of thousands where descriptor retrieval pre-selects candidates.

This application shows how the Part 41 structures compose into an end-to-end
query engine:

- scale-space pyramids and `KeypointSet` for detection;
- `describeKeypoints` for orientation assignment and SIFT/RootSIFT or
  BRIEF/ORB descriptors;
- the `DescriptorIndex` family for ratio-test nearest-neighbour matching;
- `VocabularyTree` for tf-idf candidate retrieval over an image library;
- `HoughAccumulator` for similarity-transform voting on image matches;
- `Raster` for coordinate spaces, grayscale conversion, and downscaling.

## Problem

Given a query image `Q` as a `Raster`, a library of `m` named images
`{(id_i, I_i)}`, and options:

1. Extract up to `n` keypoints and one descriptor per oriented keypoint for
   every image. Descriptors are RootSIFT by default, with SIFT, BRIEF, and ORB
   selectable.
2. Select which library images to compare in full. Small libraries are
   matched exhaustively; large ones are pre-filtered by a `VocabularyTree`,
   keeping the top `C` candidates by tf-idf retrieval score.
3. For each candidate, match descriptors from the query using a
   `DescriptorIndex`, keep matches that pass a ratio test, and optionally
   require a mutual (cross-check) agreement. Optionally reject matches whose
   orientation or scale is inconsistent.
4. Verify geometric consistency with a robust model: a homography for general
   viewpoint changes, a similarity transform for rotation/scale/translation, or
   `HoughAccumulator` voting over similarity parameters for fast near-duplicate
   detection. Count the inliers and measure their spatial coverage and
   residual error.
5. Score each candidate from the verification evidence and return the top-k
   candidates in descending match quality, with the score breakdown, the
   recovered transform, and the inlier correspondence.
6. Support incremental library maintenance: add images or precomputed
   signatures, remove images, rebuild the retrieval index, validate the
   container state, and serialize it.

The implementation must:

- be deterministic for a fixed seed, including ranking ties;
- validate inputs and reject malformed signatures and options with `TypeError`
  or `RangeError`;
- keep memory proportional to the stored signatures (`O(Σ f_i·d)`) and one
  query image, not to the stored source rasters (`O(Σ N_i)`);
- never mutate input rasters or signatures;
- report match-quality components and per-stage timing, while keeping the
  ranking independent of the timings;
- not import other application modules; A19 implements its own detection loop
  from Part 41 primitives and reuses `describeKeypoints` for description.

## How it is solved

### 1. Feature extraction and image signatures

Every image becomes an `ImageSignature` holding an oriented `KeypointSet` and
an aligned descriptor set (`DescriptorMatrix` for SIFT/RootSIFT, or
`BinaryDescriptorSet` for BRIEF/ORB). Extraction proceeds as follows.

1. **Preprocess with `Raster`.** Convert a colour image to one float32 channel
   with `Raster.toGray()` and `convert('float32')`. If the longer side exceeds
   `maxDimension` (default 1024), downscale the image with
   `Raster.resize(..., { interpolation: 'area' })` so feature extraction cost
   is bounded. All keypoint coordinates and returned transforms are in the
   signature's (possibly downscaled) pixel space; the signature records its
   `width` and `height` so a caller can map back to the original raster. The
   input raster is never modified.
2. **Build a `ScaleSpacePyramid`** with the configured `ScaleSpaceOptions`
   (defaults: `s = 3`, `σ₀ = 1.6`, first octave upsampled) and its DoG stack.
3. **Detect DoG extremum candidates.** A candidate is a sample that is larger
   or smaller than all 26 neighbours in the `3 × 3 × 3` space-scale
   neighbourhood. The spatial part runs once per DoG level:
   `slidingExtremum2D` computes the 3 × 3 max and min rasters at O(N) per
   level, and the scale comparison then uses the two adjacent levels'
   extremum rasters.
4. **Refine and reject candidates.** Each candidate is refined by fitting a
   3-D quadratic with a 3 × 3 solve from Part 39 `LUFactorization` for up to
   five iterations. Candidates are rejected when
   `|D(x̂)| < contrastThreshold / s` (default contrast threshold 0.04) or when
   the edge test `tr(H)² / det(H) ≥ (r + 1)² / r` fails with `r = 10`.
5. **Store and cap in a `KeypointSet`.** Survivors are stored in input-image
   coordinates with their absolute `σ`. When more than `maxKeypoints`
   (default 2000) survive, `adaptiveSuppress` spreads keypoints across the
   image, or `gridSuppress` when requested, and `topK` trims the set to the
   cap.
6. **Describe with `describeKeypoints`.** Orientation assignment and
   descriptor extraction come from Part 41’s `describeKeypoints`, using the
   already-built pyramid. Defaults are `kind: 'rootsift'` (128-D float
   descriptors), with `kind: 'sift'`, `'orb'`, and `'brief'` selectable through
   `DescribeOptions`. The returned oriented keypoints are stored in the
   signature so they stay row-aligned with the descriptors.

The pyramid is discarded after description unless the caller requests it to be
kept. A constant or nearly blank image produces a valid signature with zero
keypoints and zero descriptor rows; it matches nothing and is reported as
unverified with quality `0`.

### 2. Candidate retrieval over the library

For small libraries the query is compared with every stored image. For larger
libraries A19 uses a Part 41 `VocabularyTree` to avoid evaluating every
candidate pair in full:

- **Training.** The first query that needs retrieval trains the tree lazily
  from a deterministic sample of the library's descriptors (default branching
  10, depth 6, up to 100,000 sampled descriptors, selected with
  `SeededRandom`). The metric is `'l2'` for float descriptors and
  `'hamming'` for binary ones. `train` and `addImage` are delegated to
  `VocabularyTree`; the tree's k-means seeding uses the configured seed.
- **Library maintenance.** Each signature with at least one descriptor is
  added with its image id. Adding or removing an image marks the tree dirty;
  it is updated lazily on the next query (`addImage`/`removeImage` on the
  tree), and a full `rebuildVocabulary()` is available to retrain after many
  changes. Images with no descriptors are skipped by the tree.
- **Query.** The query's descriptors are passed to
  `VocabularyTree.query(descriptors, candidates)`, which returns candidate
  ids in descending tf-idf score. That score is only a pruning hint: it never
  enters the final match-quality score, and it is not exposed as the ranking.
- **Selection mode.** `retrieval: 'auto'` (default) uses exhaustive matching
  when the library has at most `candidates` images (default 64), when the
  vocabulary is empty, or when the query has no descriptors. Otherwise it
  uses the vocabulary tree. `'exhaustive'` forces all images; `'vocabulary'`
  forces the tree for libraries above `candidates`.
- **Recall safeguard.** When the vocabulary returns fewer candidate ids than
  requested (for example, a newly added image not yet in a dirty tree), the
  missing candidates are filled deterministically from insertion order so the
  number of evaluated images still equals `min(candidates, librarySize)`. If
  a library image is skipped only because its retrieval rank is below the
  cut-off, that is the documented trade-off of prefiltering and is covered by
  the recall benchmark.

### 3. Descriptor matching

Each image’s descriptors can be searched through a Part 41 `DescriptorIndex`.
A19 keeps two sides:

- **Target indexes.** A candidate image's index is built lazily on first use
  and cached on its library entry, so repeated queries do not rebuild it. It
  is discarded when the image is removed.
- **Query index.** One index is built for the query’s descriptors per
  `match` call and reused for every candidate. It serves both the reverse
  (mutual) check and, if desired, symmetric matching.

Defaults follow the descriptor type:

- float descriptors (`sift`, `rootsift`): `HNSWIndex`;
- binary descriptors (`brief`, `orb`): `MultiIndexHash`.

`RandomizedKdForest`, `IVFPQIndex` (after training), and
`LinearDescriptorIndex` are selectable for float descriptors.
`LinearDescriptorIndex` is the exact baseline, and `budget` is forwarded to
the index on every query. Approximate indexes keep their documented recall
behaviour; A19 reports distance-evaluation counts from `stats()`.

Matching a query against one candidate:

1. **Forward k-NN.** `knnBatch` on the candidate's index with `k: 2` yields
   each query descriptor's two nearest target descriptors. A match is kept
   only when `d₁ < ratio · d₂` (default `ratio = 0.8`); matches with fewer
   than two live neighbours are discarded. The stored ratio is `d₁ / d₂`.
2. **Mutual check (optional, default on).** For each forward match, the
   candidate descriptor's nearest query neighbour is found through the query
   index. The match survives only if that neighbour is the original query
   descriptor. Forward maps are kept in a Part 8 `HashMap` keyed by index
   pair so the check is O(1) per candidate match.
3. **Orientation/scale consistency (optional, default off).** When `consistent`
   is enabled, a match is rejected if the keypoints' orientation difference,
   wrapped to `(−π, π]`, exceeds `maxAngleDelta` (default π/6) or if the ratio
   of target to query scale lies outside `[1/maxScaleRatio, maxScaleRatio]`
   (default 2). This is useful for strict instance matching and noisy for
   wide-baseline scenes.
4. **Match set.** Survivors are stored as a `MatchSet`: parallel typed arrays
   `(queryIndex, targetIndex, distance, ratio)` sorted by ratio ascending,
   with ties broken by `(queryIndex, targetIndex)`. The sort is deterministic
   and gives RANSAC and Hough voting a stable ordering of the strongest
   putative matches.

### 4. Geometric verification

A pile of descriptor matches is not enough: repeated textures and unrelated
images can produce many pairwise-similar descriptors that are not spatially
consistent. Verification fits a geometric model to the match set and keeps
only inliers.

Four modes are available (`verify.method`):

- **`homography` (default).** A 4-point DLT RANSAC. Each minimal sample of
  four matches is Hartley-normalized (centroid at the origin, mean distance
  `√2`), the `8 × 9` system is solved with Part 39 `SVDFactorization`, and
  the model is scored by symmetric transfer error in pixels. Degenerate
  samples with three nearly collinear points are rejected before fitting.
- **`similarity`.** A 2-point RANSAC for `(s, θ, tₓ, t_y)`, with a closed-form
  minimal solve and a QR least-squares refit on the inliers.
- **`hough`.** A Part 41 `HoughAccumulator` votes on the four similarity
  parameters `(tₓ, t_y, log s, θ)`. Each putative match derives a candidate
  transform from its two keypoints' positions, scales, and oriented
  descriptors’ keypoint scales and angles:
  `s = σ_t/σ_q`, `θ = θ_t − θ_q`, `t = p_t − s·R_θ·p_q`. Every match casts one
  weighted vote; `peaks({ k, threshold, suppressionRadius })` returns the
  strongest modes. Each mode is scored against the whole match set, and the
  best is refit by least squares. Defaults use a `[64, 64, 32, 36]` grid for
  `(tₓ, t_y, log s, θ)`, well under the accumulator's 2²⁶-bin limit. This mode
  is the fast path for exact and near-duplicate matching and doubles as a
  proposal generator when RANSAC would otherwise need many iterations.
- **`none`.** Fast screen without geometry. `inliers` equals the match count,
  coverage is computed over matched query keypoints, the residual is `0`, and
  no transform is returned. `verified` requires `minInliers` matches.

For the RANSAC modes:

- **Sampling and stopping.** Samples are drawn uniformly with a seeded PRNG;
  a Part 24 `BitSet` tracks each model's inliers and compares candidates by
  popcount. Iterations adapt as
  `N = log(1 − p) / log(1 − ε^m)` with `confidence = 0.999` and observed
  inlier ratio `ε`, capped by `maxIterations` (default 4000).
- **Residuals and refit.** A match is an inlier when its squared reprojection
  error in pixels is at most `threshold²` (default 3 px for homography, 2 px
  for similarity and Hough). After a new best model, the model is refit on
  all inliers with a normalized DLT (homography) or QR least squares
  (similarity), keeping the sweep only if the inlier count improves.
- **Output.** The transform is returned as a 3 × 3 row-major `Float64Array`
  in the two signatures' pixel spaces, along with the matched index pairs that
  are inliers. `residualRms` is the root-mean-square symmetric transfer error
  over the inliers.

### 5. Match-quality score and ranking

Verification evidence is combined into one score in `[0, 1]`. Let:

- `c` be the number of inliers,
- `r = c / m` be the inlier ratio over mutual-check survivors `m`,
- `cov` be the spatial coverage: the fraction of occupied `G × G` query grid
  cells (default `G = 8`) that contain at least one inlier; only cells that
  contain at least one query keypoint count in the denominator,
- `e` be `residualRms`, and `τ` the verification threshold in pixels.

Then

```text
saturation = c / (c + k0)              // k0 = 8
fit        = 1 / (1 + e / τ)           // 1 for a perfect fit, 0 as e → ∞
quality    = saturation · r · cov^0.5 · fit
```

A candidate is `verified` when `c ≥ minInliers` (default 8) and
`r ≥ minInlierRatio` (default 0.1); otherwise its `quality` is forced to `0`.
The score rewards stronger evidence (`c`), cleaner matches (`r`), support
spread across the query (`cov`), and tight geometry (`fit`), and stays bounded
so a verbose candidate cannot outrank a correct one just by having more
keypoints. The full breakdown (`inliers`, `matches`, `ratioMatches`,
`mutualMatches`, `inlierRatio`, `coverage`, `residualRms`, `quality`) is
returned in every `ImageMatch`; callers who want a different ranking can sort
on that breakdown without re-running matching.

Ranking order is deterministic:

1. `verified` candidates before unverified ones;
2. `quality` descending;
3. `inliers` descending, then `mutualMatches` descending;
4. `id` in lexicographic order.

The top-k results (default `k = 10`) are selected with a Part 6 `BinaryHeap`.
Candidates below `minQuality` (default `0`) are excluded before the top-k
selection; if fewer than `topK` verified candidates pass, the remaining
verified results are returned without padding with unverified ones unless the
caller asks for the full library. `id` tie-breaking makes the same query and
library produce the same order regardless of insertion order or timings.

### 6. ImageMatcher container and caching

`ImageMatcher` extends `ContainerBase<ImageSignature>` and owns the library:

- **Entries.** Each id maps to its `ImageSignature`, its lazily built
  `DescriptorIndex` cache, and the extraction options used. Ids are unique;
  adding an existing id replaces that entry and invalidates its cached index
  and the vocabulary.
- **Matching.** `match(image, options)` extracts a signature for the query and
  ranks the library. `matchById(id, options)` uses a stored signature as the
  query and excludes it from the candidate set. `compare(a, b, options)`
  returns one `ImageMatch` for two stored ids. All three validate their
  inputs; options merge per call over the matcher defaults.
- **Caching.** Signatures, per-image descriptor indexes, and the vocabulary
  tree are cached. Pairwise match results are not cached: a query recomputes
  matching and verification so that changing options never returns stale
  scores, while the expensive feature extraction and index builds are reused.
  Removing an image discards its signature and index and marks the vocabulary
  dirty.
- **Automatic vs explicit vocabulary.** A vocabulary is only trained when a
  query actually needs prefiltering. `rebuildVocabulary()` forces a retrain
  with the current library and seed.
- **Validation.** `validate()` checks the id table, unique ids, non-empty
  signatures, descriptor row count equal to keypoint count, descriptor
  dimensions/kinds matching the signature kind, finite keypoint values in the
  recorded image bounds, finite descriptors, cached indexes whose dimension,
  kind, and metric match their entries, and a trained vocabulary whenever a
  clean non-empty one is held. It returns `true` or a message naming the first
  inconsistency.
- **Serialization.** `serialize()` stores the matcher options, every
  `ImageSignature` (id, size, kind, keypoints, descriptors), and the
  vocabulary tree when present (its own serialization includes the codebook
  and postings). Source rasters and cached per-image indexes are not stored;
  indexes are rebuilt lazily after deserialization. `deserialize` validates
  the shape and rebuilds the container. Ranking results are preserved across a
  round trip for the same seed and options.

### 7. Determinism, errors, and limits

- All randomness — pyramid-independent BRIEF patterns, index construction,
  vocabulary k-means seeding, RANSAC sampling — comes from the seeded
  `SeededRandom`/`seed` options; default seed is `0`. Two runs with the same
  inputs, insertion order, and seed produce identical matches, transforms, and
  rankings.
- Timings in `stats` are informational; they are not inputs to ranking.
- Wrong types (a non-`Raster` image, a signature whose descriptor set does not
  match its kind), mismatched shapes, and unknown option values throw
  `TypeError`; out-of-domain numbers (non-positive dimensions, `ratio` outside
  `(0, 1]`, negative keypoint caps, invalid `topK`/`candidates`, threshold
  grid sizes, `minInlierRatio` outside `[0, 1]`) throw `RangeError`. `topK: 0`
  is valid and returns an empty result list.
- The default memory footprint is one query pyramid while extracting, the
  query signature and index during matching, and the library's signatures and
  cached indexes. Dense per-image rasters are never retained, so storing
  libraries of high-resolution images remains dominated by `Σ f_i·d`.

## Planned API

```ts
import type {
  Raster, KeypointSet, DescriptorMatrix, BinaryDescriptorSet,
  DescriptorKind, DescribeOptions, ScaleSpaceOptions,
} from 'ds-app/vision';

export type MatcherDescriptor = DescriptorMatrix | BinaryDescriptorSet;

export interface FeatureOptions {
  maxDimension?: number;                 // default 1024; longer side is downscaled
  maxKeypoints?: number;                 // default 2000
  contrastThreshold?: number;            // default 0.04 (divided by s internally)
  edgeThreshold?: number;                // default 10
  suppression?: 'none' | 'grid' | 'adaptive'; // default 'adaptive'
  kind?: DescriptorKind;                 // default 'rootsift'
  seed?: number;                         // default 0
  pyramid?: ScaleSpaceOptions;
  describe?: DescribeOptions;            // forwarded to describeKeypoints
}

export interface ImageSignature {
  readonly id: string;
  readonly width: number;                // pixel space of keypoints and transforms
  readonly height: number;
  readonly kind: DescriptorKind;
  readonly keypoints: KeypointSet;       // oriented, row-aligned with descriptors
  readonly descriptors: MatcherDescriptor;
}

export interface MatchOptions {
  index?: 'hnsw' | 'kd-forest' | 'ivfpq' | 'linear' | 'mih'; // default 'hnsw' | 'mih'
  ratio?: number;                        // default 0.8
  crossCheck?: boolean;                  // default true
  consistent?: boolean;                  // orientation/scale prefilter, default false
  maxAngleDelta?: number;                // radians, default Math.PI / 6
  maxScaleRatio?: number;                // default 2
  budget?: number;                       // forwarded to DescriptorIndex.knn
  seed?: number;                         // default 0
}

export interface VerifyOptions {
  method?: 'homography' | 'similarity' | 'hough' | 'none'; // default 'homography'
  threshold?: number;                    // pixels, default 3 (homography), 2 otherwise
  confidence?: number;                   // default 0.999
  maxIterations?: number;                // default 4000
  minInliers?: number;                   // default 8
  minInlierRatio?: number;               // default 0.1
  coverageGrid?: number;                 // G, default 8
  houghBins?: [number, number, number, number]; // tx, ty, log s, theta; default [64, 64, 32, 36]
  seed?: number;                         // default 0
}

export interface QueryOptions extends FeatureOptions, MatchOptions, VerifyOptions {
  topK?: number;                         // default 10
  candidates?: number;                   // vocabulary prefilter size; 0 = exhaustive; default 64
  retrieval?: 'auto' | 'vocabulary' | 'exhaustive'; // default 'auto'
  minQuality?: number;                   // default 0
  vocabulary?: { branching?: number; depth?: number; iterations?: number; sample?: number };
}

export interface MatchScore {
  quality: number;                       // [0, 1]
  inliers: number;
  matches: number;                       // mutual-check survivors
  ratioMatches: number;                  // ratio-test survivors
  mutualMatches: number;
  inlierRatio: number;                   // inliers / matches (0 if matches = 0)
  coverage: number;                      // [0, 1]
  residualRms: number;                   // pixels, Infinity when no transform
}

export interface ImageMatch {
  id: string;
  verified: boolean;
  score: MatchScore;
  transform?: Float64Array;              // 3 x 3 row-major; absent for method 'none'
  model?: 'homography' | 'similarity';
  inlierPairs?: { query: Int32Array; target: Int32Array }; // matched keypoint indices
}

export interface QueryStats {
  retrieval: 'exhaustive' | 'vocabulary';
  librarySize: number;
  candidatesEvaluated: number;
  queryKeypoints: number;
  distanceEvaluations: number;           // summed from index stats() deltas
  featureMs: number;
  matchMs: number;
  verifyMs: number;
  rankMs: number;
}

export interface QueryResult {
  matches: ImageMatch[];                 // top-k, in ranked order
  stats: QueryStats;
}

export function extractImageSignature(
  image: Raster,
  options?: FeatureOptions & { id?: string },
): ImageSignature;

export function compareSignatures(
  query: ImageSignature,
  target: ImageSignature,
  options?: MatchOptions & VerifyOptions,
): ImageMatch;

export function rankSignatures(
  query: ImageSignature,
  library: Iterable<ImageSignature>,
  options?: QueryOptions,
): QueryResult;

export class ImageMatcher extends ContainerBase<ImageSignature> {
  constructor(options?: {
    features?: FeatureOptions;
    vocabulary?: QueryOptions['vocabulary'];
    seed?: number;
  });

  addImage(id: string, image: Raster, options?: FeatureOptions): this;
  addSignature(signature: ImageSignature): this;
  removeImage(id: string): boolean;
  hasImage(id: string): boolean;
  signature(id: string): ImageSignature | undefined;

  match(image: Raster, options?: QueryOptions): QueryResult;
  matchById(id: string, options?: QueryOptions): QueryResult; // excludes id itself
  compare(a: string, b: string, options?: MatchOptions & VerifyOptions): ImageMatch;
  rebuildVocabulary(options?: { seed?: number }): void;

  validate(): true | string;
  serialize(): string;
  static deserialize(json: unknown): ImageMatcher;
}
```

All inputs are validated. Signatures hold owned copies of keypoints and
descriptors unless they were constructed internally during extraction.
Transforms map coordinates in the query signature's space to the candidate
signature's space; callers can rescale using each signature's `width`/`height`
relative to its original raster. `QueryStats` timings are informational and
excluded from serialization.

## Structures used

| Part | Structure | Role |
|------|-----------|------|
| 41 | `Raster` | Pixel storage, grayscale conversion, area downscaling, sampling support for transforms |
| 41 | `ScaleSpacePyramid` | DoG stack, sigma bookkeeping, level maps for detection and description |
| 41 / 1 | `slidingExtremum2D` | 3 × 3 spatial max/min rasters for the 26-neighbour DoG extremum test |
| 41 | `KeypointSet` | Columnar keypoints, `adaptiveSuppress`/`gridSuppress`, `topK`, oriented copies |
| 41 | `DescriptorMatrix`, `BinaryDescriptorSet` | Float and packed binary descriptor storage, normalization, distances |
| 41 | `describeKeypoints` | Orientation assignment plus SIFT/RootSIFT or BRIEF/ORB descriptors |
| 41 | `DescriptorIndex<T>` family (`HNSWIndex`, `RandomizedKdForest`, `IVFPQIndex`, `LinearDescriptorIndex`, `MultiIndexHash`) | k = 2 nearest-neighbour search, mutual check, exact baseline and approximate candidates |
| 41 | `VocabularyTree` | tf-idf candidate retrieval and library image index |
| 41 | `HoughAccumulator` | 4-D similarity voting over `(tx, ty, log s, θ)` for geometric verification |
| 39 | `SVDFactorization`, `QRFactorization`, `LUFactorization`, `DenseMatrix` | DLT homography, similarity refit, 3-D keypoint refinement |
| 24 | `BitSet` | RANSAC inlier sets and popcount comparison |
| 6 | `BinaryHeap` | Top-k ranking and Hough peak selection |
| 8 | `HashMap` | Library id table, forward→reverse match map, index caches |
| Core | `ContainerBase`, `SeededRandom`, serialization, error types | Container contract, determinism, JSON round trips |

## Complexity summary

Symbols: `N = W·H` pixels, `m` library images, `f` keypoints per image,
`f_i` keypoints in image `i`, `d` descriptor dimensions or bits, `n` query
keypoints, `C` candidates evaluated, `P` putative matches per pair, `I` RANSAC
iterations, `B` Hough bins, `k` results requested.

| Stage | Cost | Notes |
|-------|------|-------|
| Preprocess | O(N) | Grayscale conversion and optional area resize |
| Feature extraction per image | O(N·s·σ₀ + N·s + f·σ²) | Pyramid, extremum detection, refinement, description; signature is O(f·d) |
| Vocabulary training | O(iterations · n_sample · branching · depth · d) | Part 41 hierarchical k-means; lazy and seeded |
| Vocabulary query | O(n · branching · depth · d + touched postings + m log C) | Returns top `C` candidate ids; final score ignores tf-idf |
| Per-image index build | HNSW: O(f log f · M · ef_c · d) expected; linear: O(f·d) | Built lazily once per library image and cached |
| Query index build | O(n log n · M · ef_c · d) expected; binary MIH expected O(n·m) | Once per query, reused for cross-checks |
| Pair matching (k = 2) | HNSW: O(n log f · M · ef_s · d) expected; exact linear: O(n·f·d) | ×2 with cross-check; MIH expected sublinear, worst O(n·f·d/w) |
| Ratio and mutual filtering | O(P) | HashMap cross-check O(1) per match |
| Hough verification | O(P + B + peaks · P) | Voting plus peak scoring; B bounded by 2²⁶ bins |
| Homography / similarity RANSAC | O(I · P + refit) | `I` adapts to inlier ratio; BitSet popcounts |
| Coverage and score | O(P + G²) | Fixed query grid `G × G` |
| Ranking | O(C log k) or O(C log C) if all returned | Deterministic tie-break |
| Query total | O(feature extraction + index build + C · (match + verify) + rank) | `C = m` for exhaustive, `min(candidates, m)` for vocabulary |
| Memory | O(Σ f_i·d + index overhead + N + n·d) | Source rasters are not retained; query pyramid transient |

## Example

```js
import { Raster } from 'ds-app/vision';
import { ImageMatcher } from 'ds-app/applications/image-matching';

const matcher = new ImageMatcher({
  features: { kind: 'rootsift', maxKeypoints: 2000 },
  vocabulary: { branching: 10, depth: 6 },
});

for (const { id, image } of library) {
  matcher.addImage(id, image);
}

const query = Raster.from(640, 480, queryGray, { type: 'uint8' });
const { matches, stats } = matcher.match(query, {
  topK: 5,
  ratio: 0.8,
  crossCheck: true,
  method: 'homography',
  retrieval: 'auto',
});

for (const match of matches) {
  console.log(
    match.id,
    match.verified,
    match.score.quality.toFixed(3),
    match.score.inliers,
    match.score.coverage.toFixed(2),
  );
}
stats.candidatesEvaluated;      // images fully compared
matcher.validate();             // true

// Compare a stored image against the rest without re-extracting it:
const similar = matcher.matchById('cat-17', { topK: 5 });

// Near-duplicate fast path:
const nearDup = matcher.match(query, { method: 'hough', topK: 3 });
```

## Validation and benchmark data

Tests use synthetic data generated from a seed, so no third-party images are
shipped:

- **Procedural textured scenes.** A seeded texture generator produces base
  images with varied frequency content and layout. Ground-truth copies are
  made by applying known homographies and similarities: rotation, 0.5–2×
  scale, translation, crop/occlusion, blur, additive noise, and gain/offset
  changes. A second set of independently seeded base images supplies
  distractors. Because the true transformation and the intended top-1 order
  are known, ranking accuracy and geometric accuracy can both be measured.
- **Ranking metrics.** Top-1 accuracy, mean reciprocal rank (MRR), Recall@k,
  and nDCG against the ground-truth relevance order. On the controlled
  synthetic library, every transformed copy must outrank every unrelated
  distractor, and an unrelated query must return no verified matches at the
  default thresholds.
- **Geometric metrics.** Corner error of the recovered homography/similarity
  in pixels for noise-free and noisy matches, inlier detection rates at
  controlled outlier rates (30%, 50%, 70%), and ranking stability as
  `residualRms` degrades.
- **Retrieval metrics.** Candidate recall@C and end-to-end ranking accuracy of
  `VocabularyTree` prefiltering against exhaustive search on libraries of
  10–1000 images, including the latency saving.

`tests/unit/image-matching.test.ts` (planned) also checks:

- feature extraction determinism for a fixed seed and signature invariants
  (row alignment, kinds, bounds, finite values);
- ratio and mutual-check results against a naive O(n·f) reference on tiny
  descriptor sets, and approximate indexes against `LinearDescriptorIndex`
  recall floors;
- RANSAC homography/similarity recovery to 1e-9 on noise-free correspondences,
  degeneracy rejection, and adaptive iteration counts;
- `HoughAccumulator` voting finds a planted similarity transform and agrees
  with the RANSAC similarity mode on synthetic matches;
- ranking order, tie-breaking, `topK` edge cases (`0`, larger than library),
  and `minQuality` filtering;
- vocabulary training, incremental add/remove invalidation, candidate
  fallback for empty/descriptorless images, `rebuildVocabulary`;
- container caching and invalidation, `validate()`, serialization round trips
  that preserve rankings, and malformed inputs (wrong types, non-finite
  signatures, mismatched descriptor kinds, out-of-range options).

`npm run benchmark:image-matching` (planned) reports per-stage timing for a
640 × 480 query against libraries of 10, 100, and 1000 images:

- feature extraction and signature throughput;
- per-index matching recall, precision, and latency against the linear exact
  baseline for float and binary descriptors;
- exhaustive versus vocabulary prefilter recall@C and total query latency;
- homography/similarity RANSAC versus Hough verification time across outlier
  rates and near-duplicate versus wide-baseline mixes;
- memory of stored signatures and cached indexes per image;
- optional local evaluation sets (for example Oxford/Paris buildings) if the
  user passes `--dataset <dir>`; they are not redistributed with the package.
