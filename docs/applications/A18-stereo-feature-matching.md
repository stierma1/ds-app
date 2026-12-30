# A18 — Stereo Vision and Feature Matching

**Module:** `ds-app/applications/stereo-vision` · **Status:** proposed, not implemented ·
**Builds on:** Part 41 (vision), Part 42 (reconstruction: `fivePointEssential`, `sevenPointFundamental`, `PinholeCamera`, `PointCloud`, `TSDFVolume`, `icp`), Part 39 (numeric: `SVDFactorization`, `QRFactorization`, `CholeskyFactorization`, `DenseMatrix`), Part 15 (spatial: `KdTree`, `SpatialHash`), Part 24 (sets: `UnionFind`, `BitSet`), Part 6 (heaps: `BinaryHeap`), Part 8 (hash tables), Part 17 (`SparseTable2D`, `FenwickTree2D`), A11 (image: connected-component labelling)

## Use case

Two photographs of the same scene, taken from different positions, contain
enough information to recover the cameras' relative motion and the depth of
every visible point. The pipeline that does this underlies many systems:

- panorama stitching;
- visual odometry for robots and drones;
- structure-from-motion and photogrammetry;
- augmented-reality tracking;
- depth sensing in stereo camera rigs and driver-assistance systems.

It has two halves:

1. **Sparse matching.** Find distinctive points (keypoints) in each image,
   describe their surroundings, match the descriptions between images, and
   estimate the geometry (homography, fundamental, or essential matrix) that
   explains the matches while rejecting outliers.
2. **Dense stereo.** Use that geometry to rectify the pair, so that
   corresponding points lie on the same row, then compute a disparity for every
   pixel. Disparity converts to depth with `Z = f·B / d`.

This application shows how the library's structures make each stage efficient:

- scale-space pyramids for detection;
- approximate nearest-neighbour indexes for matching;
- SVD-based minimal solvers inside RANSAC;
- summed-area tables and census bit vectors for matching costs;
- cost volumes with semi-global aggregation;
- grid graph cuts and belief propagation as alternative optimizers;
- Schur-complement bundle adjustment for refinement.

## Problem

Given two greyscale or colour images `I_L` and `I_R` (as `Raster`s), and
optionally camera intrinsics `K_L` and `K_R`:

1. Detect up to `n` scale- and rotation-invariant keypoints per image, and
   compute a 128-D float descriptor (SIFT-style) or a 256-bit binary descriptor
   (BRIEF/ORB-style) for each.
2. Match descriptors between the images using the ratio test and an optional
   mutual (cross) check, with an approximate index that can be tuned for recall
   and speed.
3. Robustly estimate one of these, using RANSAC variants:
   - a homography `H` for planar scenes or pure rotation;
   - a fundamental matrix `F` for uncalibrated general scenes;
   - an essential matrix `E` and relative pose `(R, t)` for calibrated
     cameras.
4. Optionally refine the pose and triangulated points by two-view bundle
   adjustment.
5. Rectify the pair. Calibrated pairs use the Fusiello–Trucco–Verri method;
   uncalibrated pairs use Hartley's method from `F`.
6. Compute a dense disparity map with:
   - block matching (SAD/ZNCC) as the baseline;
   - census plus semi-global matching (SGM) as the default;
   - graph-cut (α-expansion) or loopy belief propagation for comparison.
7. Post-process the disparity: left/right consistency, sub-pixel refinement,
   speckle removal, and hole filling. Then convert it to depth or a point cloud.
8. Optionally, with more than two views, fuse the depth maps of several pairs
   into one truncated signed-distance volume and extract a mesh.

The implementation must:

- be deterministic for a fixed seed;
- validate its inputs;
- keep memory proportional to `W·H·D` for dense stereo and `n·d` for matching;
- report the quality and timing of each stage.

## How it is solved

### 1. Detection on a difference-of-Gaussians pyramid

The image is converted to `float32` and a Part 41 `ScaleSpacePyramid` is built
(defaults: `s = 3`, `σ₀ = 1.6`, first octave upsampled). Candidate keypoints
are the samples that are larger or smaller than all 26 neighbours in the
`3 × 3 × 3` DoG neighbourhood (space × scale).

The spatial part of that test runs once per DoG level:

- `slidingExtremum2D` (3 × 3 max and min) computes a spatial-maximum and
  spatial-minimum raster for each level, at O(N) per level;
- a sample is a candidate only if it equals one of those rasters, and the scale
  comparison then needs only the two adjacent levels' extremum rasters.

Each candidate is refined by fitting a 3-D quadratic, which needs one 3 × 3
solve with Part 39 `LUFactorization`, for up to five iterations. Candidates are
rejected if:

- `|D(x̂)| < 0.03 / s`;
- or they lie on an edge, tested with the principal-curvature ratio
  `tr(H)² / det(H) ≥ (r + 1)² / r` with `r = 10`.

The survivors go into a Part 41 `KeypointSet` in input-image coordinates,
with absolute σ from the pyramid. When a cap `n` is given, `gridSuppress`
(Part 15 `SpatialHash`) or `adaptiveSuppress` (Part 15 `KdTree`) spreads
keypoints evenly across the image before `topK` (Part 6 `BinaryHeap`) trims to
`n`.

### 2. Orientation and description

Part 41's `describeKeypoints` implements this stage: orientation assignment
followed by SIFT/RootSIFT float descriptors or BRIEF/ORB binary descriptors,
aligned with the returned oriented `KeypointSet`. A18 composes it with detection
and re-exports its `DescribeOptions`/`describeKeypoints`. Gradients of each
Gaussian level are computed once and cached per level.

- **Orientation.** Each keypoint gets one or more orientations from a 36-bin
  gradient-orientation histogram. The window is Gaussian-weighted with
  `σ = 1.5·scale`, the histogram is smoothed, and every peak within 80% of the
  maximum produces an oriented copy of the keypoint. Each peak's angle is
  refined with a parabola fit.
- **SIFT-style float descriptor.** A `4 × 4` grid of 8-bin orientation
  histograms is taken in the rotated, scale-normalized window, with trilinear
  interpolation. That gives 128 values, which are normalized to L2, clamped at
  0.2, and renormalized. RootSIFT is an option.
- **BRIEF/ORB binary descriptors.** 256 point-pair intensity comparisons are
  made on a Gaussian-smoothed level, rotated by the keypoint orientation.
  BRIEF draws seeded pairs; ORB uses a fixed 256-pair rBRIEF pattern. The
  comparisons are written straight into a Part 41 `BinaryDescriptorSet`, eight
  words per descriptor.

### 3. Matching

Float descriptors are indexed in a Part 41 `DescriptorIndex`. The default is
`HNSWIndex`. The other choices are `RandomizedKdForest`, `IVFPQIndex` for very
large sets, and `LinearDescriptorIndex` as the exact baseline. Binary
descriptors use `MultiIndexHash`, which is exact in Hamming space.

`knnBatch(…, { k: 2 })` returns each query's two nearest neighbours.

- **Ratio test.** A match is kept when `d₁ < ρ·d₂`, with `ρ = 0.8` by
  default.
- **Mutual check (optional).** The reverse query must return the original point.
  The forward matches are kept in a Part 8 `HashMap`, so this check costs
  O(1) per match.
- **Multi-image retrieval.** For more than two views, a Part 41
  `VocabularyTree` pre-selects candidate pairs before full matching.

Matching statistics are reported per stage: candidates, survivors of the ratio
test, and survivors of the mutual check, plus distance evaluations from
`DescriptorIndex.stats()`.

### 4. Robust geometry with RANSAC

A generic `Ransac<M>` framework drives a `ModelEstimator<M>` interface:

```ts
interface ModelEstimator<M> {
  readonly sampleSize: number;
  fit(sample: Int32Array, matches: MatchSet): M[];      // minimal solver, 0+ models
  residual(model: M, match: number): number;            // squared error in pixels²
  refit?(inliers: Int32Array, matches: MatchSet): M | undefined; // non-minimal least squares
  degenerate?(sample: Int32Array, matches: MatchSet): boolean;
}
```

The framework has four parts:

- **Sampling.** Uniform sampling (`'ransac'`), or PROSAC (`'prosac'`), which
  draws from progressively larger sets of matches ordered by ratio-test
  quality.
- **Inlier sets.** Inlier sets are Part 24 `BitSet`s. The best set so far is
  kept and compared by popcount.
- **Stopping rule.** The iteration bound adapts as
  `N = log(1 − p) / log(1 − ε^m)`, with confidence `p = 0.999` and observed
  inlier ratio `ε`, capped by `maxIterations`.
- **Local optimization (LO-RANSAC).** On each new best model, the estimator
  re-fits on its inliers (`refit`) and repeats while the inlier count improves.

The estimators below use Hartley normalization (centroid at the origin, mean
distance `√2`). The SVD and QR steps use Part 39 `SVDFactorization` and
`QRFactorization`.

| Estimator | Minimal solver | Residual | Refit |
|-----------|----------------|----------|-------|
| Homography | 4-point DLT, SVD of the 8 × 9 system | Symmetric transfer error | DLT on all inliers |
| Fundamental | Part 42 `sevenPointFundamental` (cubic in `α`, up to 3 models) | Sampson distance | Normalized 8-point with rank-2 enforcement (SVD) |
| Essential | Part 42 `fivePointEssential` (Nistér, up to 10 models; Sturm-sequence path by default) | Sampson distance in normalized coordinates | 8-point on calibrated rays, with singular values projected to `(1, 1, 0)` |

Using the five-point minimal solver for the essential matrix, rather than the
eight-point method, cuts the RANSAC iterations needed at 50% inliers and 99.9%
confidence from about 1,765 to about 218. Every hypothesis among the up to ten
returned models is scored, and the eight-point method remains the non-minimal
refit inside LO-RANSAC.

Degenerate samples are rejected before fitting: collinear points for a
homography, or nearly coincident points. Pose recovery from `E` uses Part 42
`decomposeEssential` to get the four `(R, t)` candidates. Then
`selectPoseByCheirality` triangulates the inliers by linear DLT (Part 42
`triangulate`) and keeps the candidate with the most points in front of both
cameras. The pose is returned as a Part 41 `SE3`, with `t` at
unit length.

### 5. Two-view bundle adjustment (optional)

The parameters are the right camera pose (5 degrees of freedom: an `SE3` update
with the translation constrained to unit norm) and the 3-D points of the
inliers. Each Levenberg–Marquardt iteration:

1. builds the reprojection Jacobian in a Part 41 `BlockSparseMatrix`, with
   2 × 6 camera blocks and 2 × 3 point blocks;
2. forms `JᵀJ` and `Jᵀr`;
3. solves the damped system with `SchurComplementSolver`, which eliminates the
   points and leaves a 6 × 6 dense reduced system;
4. updates the pose on the manifold with `SE3.exp(δ)·T` and the points
   additively;
5. accepts or rejects the step by the gain ratio, adjusting the damping
   `λ`.

Robust Huber weighting down-weights the remaining outliers.

### 6. Rectification

- **Calibrated (Fusiello–Trucco–Verri).** Given `K_L`, `K_R`, and `(R, t)`,
  both cameras are rotated to a common orientation whose x-axis is the baseline.
  The new intrinsics are shared, which yields rectifying homographies `H_L` and
  `H_R`.
- **Uncalibrated (Hartley).** The right epipole is mapped to infinity with a
  homography that is as close to rigid as possible near the image centre. The
  matching left homography minimizes the horizontal disparity of the inliers,
  which is a 3-parameter linear least-squares problem solved with
  `QRFactorization`.

Each image is warped by inverse mapping with `Raster.sample` (bilinear, border
`'constant'`), and a validity mask records pixels that map outside the source.
The vertical error after rectification is reported as the RMS of `y_L − y_R`
over the inliers.

### 7. Matching costs

Costs are written straight into a Part 41 `CostVolume`
(`(y·W + x)·D + d` layout, `uint16` by default).

- **SAD / SSD block matching.** Each disparity's absolute- or squared-difference
  image is box-summed with a `SummedAreaTable` over a `(2r + 1)²` window. The
  window sum costs O(1) per pixel, so the whole volume is O(N·D) whatever the
  window size.
- **ZNCC.** Local means and variances come from `SummedAreaTable`s with
  `squared: true` on both images, and cross terms from one table per disparity
  over `I_L(x)·I_R(x − d)`. ZNCC is robust to gain and offset changes.
- **Census (default).** A 7 × 9 census transform packs each pixel's
  neighbourhood comparisons into 63 bits (two 32-bit words). The cost is the
  Hamming distance through the Part 24 popcount, at O(1) per pixel and
  disparity. A 5 × 5 variant fits in one word.

### 8. Disparity optimization

- **Semi-global matching (default).**
  `CostVolume.aggregate({ P1, P2, paths: 8, adaptiveP2 })` runs the SGM
  recurrence along eight directions, then
  `winnerTakesAll({ subpixel, uniqueness })` picks each pixel's disparity.
  `adaptiveP2` uses the left image's gradient magnitude, which preserves depth
  discontinuities at intensity edges.
- **Graph cuts (comparison).** A Part 41 `GridMRF` uses the census volume as
  its unary term and a truncated-linear pairwise term.
  `alphaExpansion()` then runs one `GridMaxFlow` solve per label per cycle,
  reusing the search trees between expansions.
- **Belief propagation (comparison).** `GridMRF.beliefPropagation({ levels: 4 })`
  runs coarse-to-fine min-sum BP with O(L) message updates.

### 9. Post-processing and depth

- **Left/right consistency.** A right disparity map is computed from
  `CostVolume.rightView()` aggregated the same way. A pixel is invalid when
  `|d_L(x) − d_R(x − d_L(x))| > 1`.
- **Speckle removal.** 4-connected regions of similar disparity
  (`|Δd| ≤ 1`) are labelled. Regions smaller than `speckleSize` pixels are
  invalidated. Labelling reuses A11's two-pass connected-component labelling,
  with a Part 24 `UnionFind` merging equivalent provisional labels.
- **Hole filling.** Each invalid pixel takes the smaller (farther) of the
  nearest valid disparities to its left and right on the same row. These are
  found by one sweep in each direction per row.
- **Median filter.** A 3 × 3 median filter smooths remaining noise.
- **Confidence map (optional).** A per-pixel confidence is computed from the
  ratio of the best to the second-best aggregated cost. A `SparseTable2D` over
  that map then answers rectangle "worst confidence" queries for region
  rejection in O(1).
- **Depth.** Depth is `Z = f·B / d`. A Part 42 `PointCloud` is produced by
  `PointCloud.fromDepth`, using the rectified `PinholeCamera` and the pose that
  undoes the left rectifying rotation (`R_Lᵀ`), so the points are in the
  original left camera's frame. Colours are optional.

### 10. Multi-pair depth fusion (optional)

When the solver holds more than two views, each rectified pair gives a depth
map in its left camera's frame. `fuse(pairs, options)` merges them into one
surface:

1. **Initial poses.** Chain each pair's relative `SE3` from the geometry stage
   to place every left camera in the first camera's frame. Pairs whose
   translation scale is unknown (essential-matrix poses have `‖t‖ = 1`) take
   their scale from a known stereo baseline. Without one, `fuse` throws
   `RangeError`.
2. **Refinement.** Refine each pose by point-to-plane `icp` (Part 42) of its
   downsampled `PointCloud` against a `RegistrationTarget` of the cloud fused
   so far, with a coarse-to-fine schedule.
3. **Integration.** Integrate every depth map into a Part 42 `TSDFVolume` at
   its refined pose, with `voxelSize` defaulting to the median depth's
   disparity-quantization step.
4. **Extraction.** Extract a watertight-where-observed `TriangleMesh` by
   marching cubes, and optionally the zero-crossing `PointCloud`.

Stereo depth noise grows with `Z²`. Integration therefore uses
`weighting: 'depth-squared'`, and pixels that failed the left/right check are
already `NaN` and are skipped.

### StereoVisionSolver

`StereoVisionSolver` extends `ContainerBase` and stores named views in a Part 8
`HashMap`. Each view holds:

- the source raster and optional intrinsics;
- its keypoints and descriptors, computed lazily and cached;
- its pyramid, which can be discarded after description to save memory.

Pairs of views can be matched, related geometrically, rectified, and processed
into disparity maps. Each stage's result is cached by pair id and invalidated
when a view changes.

- `validate()` checks the view table, cached shapes, the consistency of every
  cached geometry (inlier count against a re-evaluation of the residuals), and
  each cached disparity raster's shape.
- `serialize()` stores the views (rasters, intrinsics, and options) and the
  cached geometries. Pyramids, cost volumes, and indexes are rebuilt on demand.

## Planned API

```ts
export type CameraIntrinsics = PinholeIntrinsics;   // Part 42

export interface DetectOptions {
  maxKeypoints?: number;              // default 4000
  contrastThreshold?: number;         // default 0.04 (divided by s internally)
  edgeThreshold?: number;             // r, default 10
  suppression?: 'none' | 'grid' | 'adaptive';  // default 'adaptive'
  pyramid?: ScaleSpaceOptions;
}

// DescribeOptions and describeKeypoints are provided by Part 41 and re-exported here.

export interface MatchOptions {
  index?: 'hnsw' | 'kd-forest' | 'ivfpq' | 'linear' | 'mih';  // default 'hnsw' (float) / 'mih' (binary)
  ratio?: number;                     // default 0.8
  crossCheck?: boolean;               // default true
  budget?: number;
  seed?: number;
}

export interface GeometryOptions {
  model: 'homography' | 'fundamental' | 'essential';
  sampler?: 'ransac' | 'prosac';      // default 'prosac'
  threshold?: number;                 // pixels, default 1.5 (homography 3)
  confidence?: number;                // default 0.999
  maxIterations?: number;             // default 10000
  localOptimization?: boolean;        // default true
  seed?: number;
}

export interface StereoOptions {
  method?: 'block-sad' | 'block-zncc' | 'sgm' | 'graph-cut' | 'belief-propagation'; // default 'sgm'
  minDisparity?: number;              // default 0
  disparities?: number;               // default 64, rounded up to a multiple of 16
  cost?: 'census' | 'sad' | 'zncc';   // default 'census'
  window?: number;                    // block size / census width, default 7
  P1?: number; P2?: number;           // SGM penalties, defaults 10 and 120 for census
  paths?: 4 | 8 | 16;                 // default 8
  uniqueness?: number;                // default 0.1
  leftRightCheck?: boolean;           // default true
  speckleSize?: number;               // default 100; 0 disables
  fillHoles?: boolean;                // default false
}

export function detectKeypoints(image: Raster, options?: DetectOptions): KeypointSet;
// describeKeypoints(image, keypoints, options?: DescribeOptions) is Part 41's API.
export function matchDescriptors(a: DescriptorMatrix | BinaryDescriptorSet,
                                 b: DescriptorMatrix | BinaryDescriptorSet,
                                 options?: MatchOptions): MatchSet;
export function estimateGeometry(matches: MatchSet, a: KeypointSet, b: KeypointSet,
                                 options: GeometryOptions & { intrinsics?: [CameraIntrinsics, CameraIntrinsics] }):
  GeometryResult;     // model, inliers (BitSet), inlierRatio, iterations, residual RMS, pose?: SE3
export function rectify(left: Raster, right: Raster, geometry: GeometryResult,
                        options?: { intrinsics?: [CameraIntrinsics, CameraIntrinsics] }): RectifiedPair;
export function computeDisparity(left: Raster, right: Raster, options?: StereoOptions): DisparityResult;
                      // disparity: Raster (float32, NaN invalid), confidence?: Raster, stats
export function disparityToDepth(disparity: Raster, focalLength: number, baseline: number): Raster;
export function disparityToPointCloud(disparity: Raster, rectified: RectifiedPair,
                                      options?: { color?: Raster; stride?: number }): PointCloud;   // Part 42
export function censusTransform(image: Raster, width?: number, height?: number): CensusImage;
export function bundleAdjustTwoView(geometry: GeometryResult, a: KeypointSet, b: KeypointSet,
                                    options?: { iterations?: number; huber?: number }): GeometryResult;

export class StereoVisionSolver extends ContainerBase<StereoView> {
  addView(id: string, image: Raster, intrinsics?: CameraIntrinsics): this;
  removeView(id: string): boolean;
  features(id: string, options?: DetectOptions & DescribeOptions): { keypoints: KeypointSet; descriptors: DescriptorMatrix | BinaryDescriptorSet };
  match(a: string, b: string, options?: MatchOptions): MatchSet;
  geometry(a: string, b: string, options: GeometryOptions): GeometryResult;
  disparity(a: string, b: string, options?: StereoOptions): DisparityResult;
  retrieve(id: string, k: number): { id: string; score: number }[];   // VocabularyTree over all views
  fuse(pairs: ReadonlyArray<readonly [string, string]>, options?: {
    voxelSize?: number; truncation?: number; baseline?: number; refine?: boolean;   // refine: icp, default true
  }): { mesh: TriangleMesh; volume: TSDFVolume; poses: Map<string, SE3> };
}
```

All inputs are validated, with `TypeError` for wrong shapes and types and
`RangeError` for out-of-domain values. Image pairs given to `computeDisparity`
must already be rectified and the same size. `MatchSet` stores
`(queryIndex, trainIndex, distance, ratio)` as parallel typed arrays, sorted by
`ratio` ascending, which is the order PROSAC needs.

## Structures used

| Part | Structure | Role |
|------|-----------|------|
| 41 | `Raster`, `SeparableKernel` | Pixel storage, views, sampling for warps; Gaussian and derivative filters |
| 41 | `ScaleSpacePyramid` | DoG detection, orientation and descriptor sampling levels |
| 41 / 1 | `slidingExtremum2D` | 3 × 3 spatial extremum rasters for the 26-neighbour test |
| 41 | `KeypointSet`, `DescriptorMatrix`, `BinaryDescriptorSet` | Columnar features and packed descriptors |
| 41 | `HNSWIndex`, `RandomizedKdForest`, `IVFPQIndex`, `MultiIndexHash`, `LinearDescriptorIndex` | k = 2 matching for the ratio test; exact baselines |
| 41 | `VocabularyTree` | View retrieval and pair pre-selection |
| 41 | `SummedAreaTable` | O(1) window sums for SAD/SSD/ZNCC costs |
| 41 | `CostVolume` | Matching costs, SGM aggregation, WTA, right-view derivation |
| 41 | `GridMRF`, `GridMaxFlow` | BP and α-expansion graph-cut stereo |
| 41 / 17 | `SparseTable2D` | O(1) rectangle confidence queries |
| 41 | `SO3`, `SE3` | Relative pose, manifold updates in bundle adjustment |
| 42 | `fivePointEssential`, `sevenPointFundamental`, `decomposeEssential`, `selectPoseByCheirality`, `triangulate` | Minimal RANSAC solvers and pose recovery |
| 42 | `PinholeCamera`, `PointCloud` | Shared intrinsics; point clouds from disparity |
| 42 | `TSDFVolume`, `RegistrationTarget`/`icp`, `TriangleMesh` | Optional multi-pair depth fusion and meshing |
| 41 | `BlockSparseMatrix`, `SchurComplementSolver` | Two-view bundle-adjustment normal equations |
| 39 | `SVDFactorization`, `QRFactorization`, `LUFactorization`, `DenseMatrix` | DLT / 7- and 8-point solvers, rank enforcement, rectification least squares, keypoint refinement |
| 24 | `BitSet` (popcount), `UnionFind` | RANSAC inlier sets, census Hamming costs; speckle labelling |
| 15 | `SpatialHash`, `KdTree` | Grid and adaptive keypoint suppression |
| 6 | `BinaryHeap` | Top-K keypoints |
| 8 | `HashMap` | View table, cross-check lookups, cached pair results |
| A11 | Two-pass connected-component labelling | Speckle filtering of disparity regions |
| Core | `ContainerBase`, `SeededRandom`, serialization, error types | Container contract, determinism, JSON round trip |

## Complexity summary

`N = W·H`, `D` disparities, `n` keypoints per image, `d` descriptor
dimension, `s` scales per octave, `I` RANSAC iterations, `p` SGM paths.

| Stage | Cost | Notes |
|-------|------|-------|
| Pyramid build | O(N·s·σ₀) × 16/3 | Upsampled first octave |
| Extremum detection | O(N·s) | `slidingExtremum2D` per DoG level plus a constant-time scale test |
| Refinement and orientation | O(candidates + n·σ²) | 3 × 3 solve per candidate; Gaussian window per keypoint |
| Description | O(n·σ²) | Fixed 16 × 16 cells scaled by σ |
| Index build (HNSW) | O(n·log n·M·ef_c·d) expected | `RandomizedKdForest`: O(T·n log n) |
| Matching (k = 2) | O(n·log n·M·ef_s·d) expected | ×2 with cross-check; exact linear O(n²·d) |
| RANSAC | O(I·(fit + n)) | `fit` is O(1) for fixed sample sizes; `I` adapts to the inlier ratio |
| Bundle adjustment (per iteration) | O(n) | Each point block costs O(1); the reduced system is 6 × 6 |
| Rectification warp | O(N) | Bilinear sampling |
| Census transform | O(N·w_c·h_c) | 63 comparisons per pixel for 7 × 9 |
| Cost volume | O(N·D) | SAD/ZNCC with SAT: O(N·D) whatever the window size |
| SGM aggregation | O(p·N·D) | O(W·D) rolling buffer per path direction |
| WTA, LR check, speckle, median | O(N·D) + O(N·α(N)) | Union-find labelling |
| Graph-cut stereo | O(cycles·D) max-flow solves | Near-linear per solve in practice |
| BP stereo | O(iterations·N·D) per level | ×4/3 for coarse-to-fine |
| Depth fusion (per pair) | O(N·μ/voxel + b_v·B³) integrate + O(I·N log N) ICP | Part 42 `TSDFVolume` and `icp` costs |
| Memory (dense) | O(N·D) | `uint16` volume: 2·N·D bytes; ~40 MB at 640 × 480 × 64 plus the aggregated volume |

## Example

```js
import { Raster } from 'ds-app/vision';
import {
  StereoVisionSolver,
  computeDisparity,
  disparityToDepth,
} from 'ds-app/applications/stereo-vision';

const left = Raster.from(640, 480, leftGray, { type: 'uint8' });
const right = Raster.from(640, 480, rightGray, { type: 'uint8' });
const K = { fx: 700, fy: 700, cx: 320, cy: 240 };

const solver = new StereoVisionSolver();
solver.addView('left', left, K).addView('right', right, K);

const matches = solver.match('left', 'right', { ratio: 0.8, crossCheck: true });
const geometry = solver.geometry('left', 'right', { model: 'essential', seed: 1 });
geometry.inlierRatio;          // e.g. 0.72
geometry.pose.translation;     // unit-length baseline direction

const result = solver.disparity('left', 'right', {
  method: 'sgm', disparities: 64, cost: 'census', P1: 10, P2: 120,
});
const depth = disparityToDepth(result.disparity, K.fx, 0.12 /* metres */);
solver.validate();             // true

// Already-rectified pairs can skip the sparse stage entirely:
computeDisparity(left, right, { method: 'block-zncc', window: 9 }).disparity;
```

## Validation and benchmark data

Tests use synthetic data generated from a seed, so no third-party images are
shipped:

- **Random-dot stereograms** with known piecewise-planar disparity, including
  slanted planes and occlusion boundaries, for the disparity stages. The metrics
  are bad-1.0 and bad-2.0 rates (the percentage of valid pixels with error
  above 1 or 2 px), end-point error, and density after left/right checks.
  Census + SGM must reach bad-2.0 below 5% on the standard synthetic scene.
- **Procedural textures warped by known homographies and similarity
  transforms**, for repeatability and matching. These cover rotation, a 0.5–2×
  scale range, blur, additive noise, and gain/offset changes. Keypoint
  repeatability is tested against a reference DoG detector written directly
  with `SeparableKernel` blurs.
- **Synthetic two-camera scenes** (random 3-D points, known `K`, `R`, `t`, and a
  controlled outlier rate), for the RANSAC estimators and bundle adjustment.
  The estimated `H`, `F`, and `E` are compared with ground truth up to scale,
  rotation and translation-direction errors are checked, and bundle adjustment
  must not increase the reprojection RMS.

`tests/unit/stereo-vision.test.ts` (planned) also checks:

- minimal solvers on noise-free data, to within 1e-9, and five-point versus
  eight-point RANSAC iteration counts at matched confidence;
- fusion of synthetic multi-pair scenes, where the extracted mesh is within
  two voxels (RMS) of the ground-truth surface;
- degeneracy rejection;
- PROSAC and RANSAC determinism for a fixed seed;
- rectification vertical error below 0.5 px on synthetic calibrated pairs;
- census Hamming costs against a naive bit count;
- SGM against a direct reference on tiny volumes;
- solver caching and invalidation, validation, serialization round trips, and
  malformed inputs.

`npm run benchmark:stereo-vision` (planned) reports per-stage timing for
640 × 480 and 1280 × 720 pairs. It covers:

- detection and description throughput;
- matching recall, precision, and latency for each `DescriptorIndex` against the
  linear baseline;
- RANSAC iterations and runtime at outlier rates of 30%, 50%, and 70%;
- SGM throughput for D = 64 and 128 and 4, 8, and 16 paths;
- a comparison of the accuracy and time of SGM, graph cuts, and BP on the
  synthetic scenes.

If the user downloads them separately, the benchmark can also read the
Middlebury stereo datasets (PFM ground truth) from a local directory, passed as
`--middlebury <dir>`. They are not redistributed with the package.
