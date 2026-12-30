# Part 41 — Vision: raster, scale-space, descriptor, and stereo data structures

**Status:** proposed · **Proposed module:** `ds-app/vision` · **Builds on:**
`core`, `numeric` (Part 39), `lists` (Part 1), `heaps` (Part 6), `spatial`
(Part 15), `interval-trees` (Part 17), `sets` (Part 24), `graphs` (Part 3) ·
**First consumer:** [A18 — Stereo Vision and Feature Matching](../applications/A18-stereo-feature-matching.md)

This is a proposed extension beyond the Handbook's 38 structure parts and the
Part 39/40 numeric and calculus modules. It is not an image-processing library
or an OpenCV replacement. The aim is a small, dependency-free set of data
structures that computer-vision algorithms repeatedly need and that the library
does not have: dense typed rasters, window-query structures over them, Gaussian
scale space, keypoint and descriptor storage, approximate nearest-neighbour
indexes for high-dimensional descriptors, stereo cost volumes, grid
optimization graphs, and rigid-motion types. Each structure is justified by more
than one use, has an explicit cost contract, and composes with the existing
library.

The library already covers a lot of what vision code needs. Exact k-d, ball,
cover, and vantage-point trees (Part 15) work for low-dimensional points. Dense,
sparse, and banded matrices and their LU/QR/SVD/Cholesky/eigen decompositions
(Part 39) cover homographies, fundamental matrices, and triangulation. Part 39
also has 1-D FFT and convolution plans. Part 3 has Dinic max-flow, Part 24 has
union-find and bit sets, and Part 18 has octrees. What is missing is the layer
between the pixel buffer and those structures. Vision code needs a strided
multi-channel image, a way to answer window queries in O(1), a multi-scale
representation, and nearest-neighbour search that still works at 128
dimensions. It also needs grid-shaped graphs and cost volumes sized for the
images being processed.

## Scope

**In scope for the module**

- **Raster layer.** `Raster`: a typed, strided, multi-channel 2-D buffer with
  zero-copy region-of-interest and channel views, border modes, and
  nearest/bilinear/bicubic sampling.
- **Window queries.** `SummedAreaTable` (plus a squared table) for O(1) box sums,
  means, and variances. Three structures folded into existing parts and
  re-exported here: `FenwickTree2D` (dynamic prefix sums), `SparseTable2D`
  (static O(1) 2-D range min/max), and `MonotonicWindow` with
  `slidingExtremum2D` (O(1)-per-pixel sliding min/max that does not depend on
  the window size).
- **Spectral and filtering.** `FFTPlan2D`, folded into Part 39, and
  `SeparableKernel` (Gaussian, box, and derivative kernels).
- **Scale space.** `ScaleSpacePyramid` (octaves × levels of progressively
  blurred images) and its difference-of-Gaussians (DoG) stack, with coordinate
  maps between pyramid levels and the base image.
- **Features.** `KeypointSet` (structure-of-arrays keypoint storage with top-K
  and spatial suppression), `DescriptorMatrix` (fixed-dimension float
  descriptors), and `BinaryDescriptorSet` (packed bit descriptors with Hamming
  distance). `describeKeypoints` assigns orientations and computes SIFT or
  RootSIFT 128-D float descriptors and BRIEF/ORB binary descriptors from
  those containers.
- **Descriptor indexes.** One `DescriptorIndex<T>` contract with
  `LinearDescriptorIndex` (the exact baseline), `RandomizedKdForest`
  (FLANN-style, best-bin-first search), `HNSWIndex` (hierarchical navigable
  small-world graph), `IVFPQIndex` (inverted file plus product quantization), and
  `MultiIndexHash` (exact Hamming k-NN for binary descriptors). Also
  `VocabularyTree`, a hierarchical k-means tree over descriptors with a tf-idf
  inverted file for image retrieval.
- **Stereo and grid optimization.**
  - `CostVolume`: a `W × H × D` matching-cost volume with path aggregation
    buffers for semi-global matching (SGM).
  - `GridMaxFlow`: Boykov–Kolmogorov max-flow on an implicit 4- or 8-connected
    grid, with incremental re-solve.
  - `GridMRF`: a grid Markov random field with min-sum loopy belief
    propagation.
  - `HoughAccumulator`: a dense N-dimensional voting grid with peak extraction.
- **Geometry and optimization.**
  - `SO3` and `SE3`: immutable rotation and rigid-motion types with exp/log
    maps.
  - `BlockSparseMatrix` and `SchurComplementSolver`: the reduced camera system
    used by bundle adjustment.
- `validate()` on every structure, plus deterministic JSON serialization with
  the core `{ type, version, ... }` envelope.

**Out of scope for this part**

- Pipelines and algorithms that use only one application. DoG extremum
  detection and refinement, census transforms, RANSAC, rectification, SGM,
  triangulation, and two-view bundle adjustment live in
  [A18](../applications/A18-stereo-feature-matching.md). Descriptor extraction
  from keypoints is a reusable Part 41 building block and lives here.
- Image codecs (PNG/JPEG decoding), colour management, and camera drivers.
  Callers supply pixel arrays.
- Dense 3-D reconstruction structures (TSDF voxel hashing, point clouds with
  normals, ICP, and marching-cubes meshes) and minimal pose solvers (the
  five-point essential solver). These are proposed separately as
  [Part 42 — Reconstruction](./42-reconstruction.md).
- GPU or WebAssembly kernels. Everything is plain typed-array JavaScript; the
  contracts only fix layouts so that such kernels could be added later.
- Learned features and neural matchers.

## Placement

The library's rule is that a structure that is not in the book is folded into
the part it extends, not given a part of its own. Four of the proposed
structures extend an existing part directly and live there:

| Structure | Home module | Why there |
|-----------|-------------|-----------|
| `FenwickTree2D` | `ds-app/interval-trees` (Part 17) | The 2-D form of the Part 17 `FenwickTree`, with the same group-operation contract |
| `SparseTable2D` | `ds-app/interval-trees` (Part 17) | The 2-D form of the Part 17 sparse-table RMQ |
| `FFTPlan2D` | `ds-app/numeric` (Part 39) | Row/column composition of Part 39 `FFTPlan`, with the same normalization and serialization rules |
| `MonotonicWindow` | `ds-app/lists` (Part 1) | A monotone deque on top of `ArrayDeque` |

These four are specified in [Part 41's contract](../api/41-vision.md#extensions-to-existing-parts)
so that the vision contract is in one place. Their home part documents carry a
pointer to it, and `ds-app/vision` re-exports them. Everything else is
image-shaped (it takes or returns a `Raster`, keypoints, or descriptors) and has
no natural home in an existing part, so it gets the new `ds-app/vision` module.

## Structures and their uses

Each structure below has at least two uses inside or alongside A18. The list
gives the reuse case that justifies making it a library structure rather than
application code.

### Raster

The only image types today are A11's binary and label images, which store bits
and integers. Every other item in this part needs real-valued, multi-channel
pixels with a stride, so that a crop or a single channel is a view and not a
copy. The layout follows Part 39's `DenseMatrixView`: a backing typed array plus
`offset`, `rowStride`, and `pixelStride`. It is used by every later structure,
by A18, and by A11 if that module later grows greyscale morphology.

### Summed-area table

One O(W·H) pass gives the sum over any axis-aligned box in four lookups. Uses:

- box filters of any size at constant cost;
- the local mean and variance in zero-mean normalized cross-correlation (ZNCC)
  block matching;
- Haar-like and SURF-style box features;
- adaptive thresholding.

A squared table gives variances. Sums are accumulated in `Float64Array` so that
8-bit and 16-bit images do not overflow and float images keep precision.

### FenwickTree2D and SparseTable2D

These are the 2-D forms of two Part 17 helpers that already exist in 1-D:

- `FenwickTree2D` answers prefix-sum queries while pixels are being updated, for
  example incremental occupancy maps or accumulating disparity confidence.
- `SparseTable2D` answers static 2-D range min/max in O(1) after an
  O(W·H·log W·log H) build. Uses: arbitrary-rectangle extremum queries for
  non-maximum suppression, and the min/max envelope in census-style
  normalization.

### MonotonicWindow and slidingExtremum2D

A monotone deque gives the sliding-window minimum or maximum in O(1) amortized
per element. The van Herk / Gil–Werman two-pass method gives the same result in
at most three comparisons per element, whatever the window size. Run separably
over rows and then columns, it gives greyscale erosion and dilation, local-maximum
masks for keypoint suppression, and the min/max filters used by
semi-global-matching post-processing. A11's binary morphology is the bit-packed
special case.

### FFTPlan2D and SeparableKernel

Large-kernel correlation (template matching, phase correlation for image
registration) needs a 2-D FFT. Part 39 has `FFTPlan`, `RealFFTPlan`, and 1-D
convolution only. `FFTPlan2D` runs 1-D plans over rows and columns, with the
same arbitrary-length support. Small Gaussian kernels are cheaper as two 1-D
passes, so `SeparableKernel` owns Gaussian, box, Sobel, and Scharr kernels and
their separable application with border handling. The scale-space pyramid and
gradient computation both use it.

### ScaleSpacePyramid

This is the multi-scale representation from Lowe's DoG detector. It has `O`
octaves of `s + 3` Gaussian levels at `σ_k = σ₀ · 2^{k/s}`, and `s + 2` DoG
levels; each octave halves the resolution. Making it a structure rather than a
function means the levels, their absolute σ, and the maps between octave
coordinates and image coordinates are stored once. Detection, orientation
assignment, and descriptor sampling then read the same levels. The total cost is
the geometric sum of the octaves, about 4/3 of the base level, or 16/3 when the
first octave is upsampled. Other uses: Laplacian/Harris-Laplace detectors,
coarse-to-fine optical flow and stereo, and image-pyramid display.

### KeypointSet, DescriptorMatrix, BinaryDescriptorSet

Thousands of keypoints are stored as columns (`Float32Array` for `x`, `y`,
`scale`, `orientation`, `response`; `Int16Array` for `octave` and `layer`)
rather than as objects. That keeps memory and GC pressure predictable, and lets
a descriptor row be a `subarray` view. Operations shared by detectors:

- top-K by response, through a Part 6 `BinaryHeap`;
- per-cell suppression through a Part 15 `SpatialHash`;
- adaptive non-maximal suppression (ANMS) through a Part 15 `KdTree`.

Binary descriptors pack 256 bits into eight 32-bit words, and Hamming distance
reuses Part 24's popcount. `describeKeypoints` turns keypoints into oriented
copies and rows of either container: a rotated, scale-normalized 4 × 4 × 8 SIFT
histogram (optionally RootSIFT) or BRIEF/ORB intensity comparisons. Detection
refinement and the rest of the matching pipeline stay in A18.

### Descriptor indexes

At 128 dimensions, an exact Part 15 k-d tree visits nearly every leaf, and
Part 21's (1 + ε) guarantees cost exponentially more as the dimension grows.
Vision matching wants high recall at a fixed budget, not a worst-case ratio, so
these indexes share a contract that reports recall and budget honestly:

| Index | Strength | Exact mode |
|-------|----------|------------|
| `LinearDescriptorIndex` | Baseline; best for fewer than about 10⁴ items | Always |
| `RandomizedKdForest` | Fast to build, works well for SIFT-like float descriptors, tunable `checks` budget | `checks = Infinity` |
| `HNSWIndex` | State-of-the-art recall/latency, supports incremental insert | Not guaranteed; `efSearch ≥ size` is exact in practice and is tested as such |
| `IVFPQIndex` | Memory: 16–32 bytes per descriptor; scales to millions | `nprobe = nlist` with full re-ranking |
| `MultiIndexHash` | Exact Hamming k-NN for binary descriptors, sublinear in practice | Always |

`VocabularyTree` reuses A12's k-means idea hierarchically and Part 10's
inverted-index scoring. It supports retrieval (find the views most similar to a
query view) and pair pre-selection before full matching.

### CostVolume

Stereo matching stores a cost for every pixel and every candidate disparity.
`CostVolume` fixes the layout with disparity innermost (`(y·W + x)·D + d`), so
that one pixel's cost curve is contiguous. It supplies:

- the eight-direction SGM path recurrence
  `L_r(p,d) = C(p,d) + min(L_r(p−r,d), L_r(p−r,d±1)+P1, min_k L_r(p−r,k)+P2) − min_k L_r(p−r,k)`;
- winner-take-all selection with parabolic sub-pixel refinement;
- left/right volume derivation for consistency checks.

Costs can be stored as `Uint16Array` (the usual SGM choice) or `Float32Array`.
Other uses: multi-view plane sweep, and as the unary term of `GridMRF`.

### GridMaxFlow

Part 3's `maxFlow` is general (Dinic or Edmonds–Karp) and rebuilds its residual
graph on every call. Graph cuts on images have millions of vertices with a fixed
grid adjacency, and they repeatedly re-solve with slightly different terminal
weights (α-expansion, interactive segmentation). Boykov–Kolmogorov keeps
source and sink search trees between augmentations and is much faster on such
graphs in practice. Grid adjacency is implicit (neighbour offsets), so it uses
O(V) memory with no edge objects. Uses: graph-cut stereo, α-expansion over
`GridMRF` energies, binary segmentation, and seam finding for panorama
stitching.

### GridMRF

A labelling energy on a grid has a unary term from a `CostVolume` or a raster
and a pairwise term (Potts, truncated linear, or truncated quadratic). Min-sum
loopy belief propagation uses Felzenszwalb–Huttenlocher's O(L) message update
for those pairwise families, the same lower-envelope idea as A11's distance
transform. It also supports a multiscale (coarse-to-fine) schedule and reports
the energy of a labelling. Uses: BP stereo, denoising, and an energy model that
`GridMaxFlow` α-expansion can minimize for comparison.

### HoughAccumulator

A dense N-dimensional voting grid with bounds per axis, weighted votes, and
non-maximum-suppressed peak extraction through a Part 6 heap. Uses: line and
circle detection, generalized Hough for shape detection, and voting-based pose
clustering before RANSAC.

### SO3 and SE3

Quaternions exist only inside A8 (`applications/collision/math.ts`). Vision
needs rotations and rigid motions as first-class values:

- composition, inversion, and action on points;
- exp/log maps between the Lie algebra (`ω ∈ ℝ³`, `ξ ∈ ℝ⁶`) and the group,
  with small-angle series so that `log(exp(ξ)) = ξ` holds near the identity;
- conversion from 3 × 3 matrices, projected onto SO(3) with Part 39 SVD;
- geodesic interpolation.

Bundle adjustment, PnP refinement, and relative-pose recovery all update poses
on the manifold. A8 could later use these types instead of its private helpers.

### BlockSparseMatrix and SchurComplementSolver

Bundle adjustment's normal equations have 6 × 6 camera blocks, 3 × 3 point
blocks, and one off-diagonal block per observation. Part 39's CSR/CSC matrices
store that pattern but lose the block structure. `BlockSparseMatrix` keeps
fixed block sizes per block row and column, and converts to Part 39
`SparseMatrix` when needed. `SchurComplementSolver` eliminates the
block-diagonal point system to form the reduced camera system
`S = B − E C⁻¹ Eᵀ`, solves it with Part 39 `CholeskyFactorization` (dense) or
`ConjugateGradient` (sparse, block-Jacobi preconditioned), and back-substitutes
for the points. Levenberg–Marquardt damping is applied to the diagonal blocks
before elimination. Uses: two-view and multi-view bundle adjustment, and any
"many small independent blocks plus a small coupled block" least-squares problem,
such as SLAM pose graphs with landmarks.

## Contract principles

- **Fixed-shape numeric buffers are not `Container`s.** `Raster`,
  `SummedAreaTable`, `SparseTable2D`, `CostVolume`, `GridMRF`, `GridMaxFlow`,
  `HoughAccumulator`, `BlockSparseMatrix`, `SO3`, and `SE3` follow the Part 39
  matrix convention: `serialize()`, static `deserialize`, and `validate()`, but
  no `size`, iterator, or `clear()`. Structures that hold a variable number of
  items (`KeypointSet`, the descriptor sets, every `DescriptorIndex`,
  `VocabularyTree`) extend `ContainerBase`.
- **Layouts are part of the contract.** Raster strides, cost-volume ordering,
  descriptor row-major packing, and binary-word bit order are documented and
  stable, so typed arrays can be shared with workers or future WASM kernels
  without copying.
- **Approximation is reported, not hidden.** Approximate descriptor indexes take
  an explicit budget, have a documented exact setting, and are tested for recall
  against `LinearDescriptorIndex`, not against a worst-case ratio they do not
  provide.
- **Determinism.** Every randomized build (forest split dimensions, HNSW levels,
  k-means seeding) takes a `seed` or `RandomSource` and is reproducible for a
  fixed seed and insertion order.

## Delivery order

1. `Raster`, `SeparableKernel`, `SummedAreaTable`, `MonotonicWindow` /
   `slidingExtremum2D`. Everything else depends on these.
2. `ScaleSpacePyramid`, `KeypointSet`, `DescriptorMatrix`, `BinaryDescriptorSet`,
   and `describeKeypoints` (orientation assignment, SIFT/RootSIFT, BRIEF, and
   ORB).
3. `LinearDescriptorIndex`, `RandomizedKdForest`, `MultiIndexHash`, then
   `HNSWIndex` (implemented). A18's matching stage can ship after step 3.
4. `CostVolume`, `SO3`/`SE3`. A18's SGM stereo can ship after step 4.
5. `FenwickTree2D`, `SparseTable2D`, `FFTPlan2D`, `HoughAccumulator`.
6. `GridMaxFlow`, `GridMRF`, `IVFPQIndex`, `VocabularyTree` (the latter two
   implemented), `BlockSparseMatrix`/`SchurComplementSolver`. These give A18's
   optional graph-cut/BP comparison and bundle adjustment.

## Testing plan

- **Differential tests against naive references.**
  - Summed-area, Fenwick, and sparse-table queries against brute-force window
    loops.
  - `slidingExtremum2D` against a direct window scan, for odd, even, and
    larger-than-image windows and every border mode.
  - `FFTPlan2D` against a direct O((WH)²) DFT on small sizes, including prime
    sizes.
  - `GridMaxFlow` against Part 3 `maxFlow` on the same graph.
  - `GridMRF` BP messages against a brute-force O(L²) update.
  - `SchurComplementSolver` against a dense solve of the full system.
- **Recall tests.** Every approximate `DescriptorIndex` is compared with
  `LinearDescriptorIndex` on seeded clustered 128-D data. Each must reach its
  documented exact mode exactly, and must meet a recall floor at its default
  budget.
- **Numeric identities.**
  - `exp(log(R)) = R` and `log(exp(ω)) = ω`, including near zero and near π.
  - SE3 composition associativity.
  - Pyramid σ bookkeeping against direct Gaussian blurs of the base image.
- **Structural corruption.** `validate()` must detect a wrong stride, an
  inconsistent SAT entry, a broken HNSW neighbour list, a flow above capacity,
  and a non-orthonormal rotation.
- **Benchmarks.** `npm run benchmark:vision`:
  - box-filter and Gaussian throughput;
  - pyramid build on 640 × 480 and 1920 × 1080;
  - descriptor-index build, query latency, and recall@1 and @10 at 10⁴, 10⁵,
    and 10⁶ descriptors;
  - SGM aggregation throughput;
  - `GridMaxFlow` versus Part 3 `maxFlow` on segmentation grids.
