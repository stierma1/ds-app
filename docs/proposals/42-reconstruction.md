# Part 42 — Reconstruction: point clouds, voxel volumes, meshes, registration, and minimal pose solvers

**Status:** proposed · **Proposed module:** `ds-app/reconstruction` ·
**Builds on:** Part 41 (vision: `Raster`, `SO3`, `SE3`), Part 39 (numeric:
`SVDFactorization`, `SymmetricEigen`, `CholeskyFactorization`,
`LUFactorization`, `SturmSequence`, `SchurDecomposition`, `SparseMatrix`,
`ConjugateGradient`), Part 15 (spatial: `KdTree`), Part 8 (hash tables),
Part 24 (sets: `UnionFind`, `BitSet`), Part 3 (graphs:
`minimumSpanningTree`), Part 6 (heaps: `BinaryHeap`) · **Consumers:**
[A18](../applications/A18-stereo-feature-matching.md) (five-point essential
estimation, depth fusion), with A6 (graphics) and A8 (collision) as later
users of its meshes

This proposal extends the [Part 41 vision layer](./41-vision.md) from 2-D images
to 3-D geometry. Part 41 deferred dense reconstruction because it had no
consumer yet. A18 now produces depth maps and point clouds, and those need a
place to go. Separately, A18's essential-matrix estimator used a non-minimal
8-point solver; RANSAC needs the minimal five-point solver to keep its iteration
count low.

The scope is the small set of data structures that every dense-reconstruction
pipeline (KinectFusion, multi-view stereo fusion, scan registration) is built
from:

- an attribute-carrying point cloud;
- dense and sparse (hashed) voxel grids;
- a truncated signed-distance volume;
- indexed and half-edge triangle meshes;
- a reusable registration target for ICP;
- minimal relative-pose solvers.

As with Part 41, the aim is not a full reconstruction suite. There is no
global SLAM back end, no Poisson surface reconstruction, and no texture
atlasing.

## Scope

**In scope for the module**

- **Cameras.** `PinholeCamera`: intrinsics with projection, back-projection,
  and depth-raster conversion, shared by Parts 41/42 and A18.
- **Point clouds.** `PointCloud` stores positions with optional normals,
  colours, and scalar attributes in structure-of-arrays form. Its operations:
  - rigid transform and bounds;
  - voxel-grid downsampling;
  - k-NN and radius normal estimation by PCA;
  - normal orientation, toward a viewpoint or consistently along a minimum
    spanning tree;
  - statistical and radius outlier removal;
  - construction from depth rasters.
- **Voxel grids.**
  - `DenseVoxelGrid<T>`: a bounded 3-D array of typed channels.
  - `VoxelBlockHash`: sparse voxel hashing in `B³` blocks (default `8³`) with
    O(1) expected block lookup, block allocation along camera rays, iteration
    over allocated blocks, and least-recently-integrated eviction.
  - `VoxelTraversal`: Amanatides–Woo 3-D DDA ray traversal over either grid.
- **Signed-distance fusion.** `TSDFVolume` on a `VoxelBlockHash`, with:
  - weighted running-average integration of depth (and colour) rasters at a
    given pose;
  - space carving;
  - raycasting to predicted depth, normal, and colour rasters;
  - zero-crossing point extraction and mesh extraction.
- **Meshes.**
  - `TriangleMesh`: an indexed face set with typed arrays, normals, colours,
    welding, and connected components.
  - `HalfEdgeMesh`: manifold topology with one-ring traversal, boundary loops,
    Euler characteristic, and edge flip, split, and collapse with link-condition
    checks.
  - `marchingCubes`: an isosurface over dense grids and voxel-block hashes,
    using the crack-free modified lookup table.
  - Laplacian and cotangent smoothing, through Part 39 sparse matrices.
- **Registration.** `RegistrationTarget` holds a pre-built Part 15 `KdTree`,
  plus normals and optional curvature. `icp` supports:
  - point-to-point alignment (Umeyama, through SVD);
  - point-to-plane alignment (linearized 6 × 6 normal equations, through
    Cholesky);
  - robust kernels, trimming, and distance and normal-angle rejection;
  - coarse-to-fine schedules.

  `projectiveIcp` performs frame-to-model registration against
  `TSDFVolume.raycast` output, in O(pixels) per iteration with no k-d tree.
- **Minimal pose solvers.**
  - `fivePointEssential`: Nistér's five-point solver, returning up to ten
    essential matrices. It takes a Sturm-sequence path (the default) or an
    action-matrix eigen path.
  - `decomposeEssential` and `selectPoseByCheirality`.
  - `sevenPointFundamental`, moved here from A18 so that every minimal
    relative-pose solver shares one contract.
- `validate()` on every structure, and deterministic JSON serialization with the
  core `{ type, version, ... }` envelope.

**Out of scope**

- Global optimization: pose-graph SLAM, loop-closure detection, and multi-view
  bundle adjustment beyond A18's two-view case. Part 41's
  `BlockSparseMatrix`/`SchurComplementSolver` already supply the linear algebra
  for these, so a later application can add them without new structures.
- Poisson and screened-Poisson reconstruction, ball pivoting, and other
  implicit-function meshing beyond TSDF marching cubes.
- Remeshing, parameterization, texture atlases, and level-of-detail hierarchies.
  A6's `EditableMesh` already does subdivision and quadric decimation, and it
  will accept `TriangleMesh` input.
- File formats beyond a minimal ASCII/binary PLY reader and writer for point
  clouds and meshes, which the tests and benchmarks need.
- Other minimal solvers (P3P, PnP, generalized-camera solvers). The
  `MinimalSolver` contract below is designed so that they can be added later.

## Placement

None of these structures is a direct form of an existing part. The closest
neighbours relate to them as follows:

| Neighbour | Why it is not the home |
|-----------|------------------------|
| Part 18 `Octree` | A point index (insert/delete/nearest over stored points). Voxel grids store a dense value per cell and are addressed by integer coordinates, not searched by distance. `VoxelBlockHash` is the hash-addressed alternative the literature uses for exactly this reason. |
| Part 16 PSLG | A planar straight-line graph in 2-D, with faces of arbitrary degree. `HalfEdgeMesh` is a 2-manifold triangle surface embedded in 3-D, with different invariants (link condition, orientation consistency). |
| A6 `EditableMesh` | Application code; immutable-return mesh editing without topology queries. `TriangleMesh` and `HalfEdgeMesh` are the library structures, and A6 keeps its algorithms, with conversion in both directions. |
| A8 math helpers / Part 41 `SE3` | Reused as is; no new pose types. |

The five-point solver is a polynomial-system solver rather than a data
structure. It lives here, not in A18, for two reasons. It needs a shared
`MinimalSolver` contract that later solvers (P3P, PnP) will implement, and
its core reuses Part 39's `SturmSequence` and `SchurDecomposition` in a way that
belongs in the library rather than in application code.

## Structures and their uses

### PinholeCamera

The intrinsics `fx, fy, cx, cy, skew`, with `project`, `unproject(x, y, z)`,
the 3 × 3 matrix and its inverse, and scaling for pyramid levels. Depth
integration, raycasting, projective ICP, point clouds from depth, A18
rectification, and triangulation all use these same few formulas. A18's
`CameraIntrinsics` becomes an alias of `PinholeIntrinsics`.

### PointCloud

Points are stored in columns (`Float32Array` positions in groups of three, plus
optional normals and `Uint8Array` RGB). This matches `KeypointSet` in Part 41
and keeps clouds of 10⁶–10⁷ points practical. Uses:

- A18 point clouds from disparity;
- TSDF zero-crossing extraction;
- ICP sources and targets;
- downsampling before registration;
- normal estimation for point-to-plane ICP and for meshing;
- outlier filtering of stereo noise.

Normal estimation is a 3 × 3 covariance per point, followed by a
smallest-eigenvector step (Part 39 `SymmetricEigen`). Consistent orientation
builds a k-NN Riemannian graph (Part 15 `KdTree` neighbours, weight
`1 − |n_i·n_j|`), takes its minimum spanning tree with Part 3
`minimumSpanningTree`, and propagates the orientation from a seed (Hoppe et al.).

### DenseVoxelGrid and VoxelBlockHash

A dense grid is the simplest volume: an index of `(z·Y + y)·X + x`, one typed
array per channel. It costs O(X·Y·Z) memory whatever is occupied. Room-scale
TSDFs at 5 mm resolution do not fit, so `VoxelBlockHash` allocates only the
`8³` blocks near observed surfaces. This is voxel hashing (Nießner et al.):
packed block coordinates are the keys of a Part 8 `HashMap`, and the voxels of
each block are contiguous. Uses: TSDF storage, occupancy and probabilistic
mapping, sparse feature volumes, and broad-phase collision voxels for A8.
`VoxelTraversal` (Amanatides–Woo) enumerates the voxels or blocks a ray crosses
in order. It is used for block allocation during integration, for raycasting,
and for line-of-sight queries.

### TSDFVolume

Each voxel stores a truncated signed distance `D`, a weight `W`, and optionally
a colour. Integrating a depth frame at pose `T` works as follows:

1. Allocate the blocks within the truncation band of every back-projected depth
   sample, along each ray with `VoxelTraversal`.
2. For each voxel in the allocated blocks that are visible in the frame,
   project it into the depth raster.
3. Compute `sdf = depth − z_voxel`. When `sdf ≥ −μ`, update the voxel:
   `D ← (W·D + w·min(1, sdf/μ)) / (W + w)` and `W ← min(W + w, W_max)`.

Raycasting marches each pixel's ray, block by block and then voxel by voxel,
until it finds a sign change of trilinearly interpolated `D`, and reports depth,
the normal (the gradient of `D` by central differences), and colour. Uses:
KinectFusion-style RGB-D fusion, fusing A18 stereo depth maps from several
views, model-prediction rasters for projective ICP, and meshes by marching
cubes.

### TriangleMesh, HalfEdgeMesh, marchingCubes

`TriangleMesh` is the exchange format: `Float32Array` positions,
`Uint32Array` indices, and optional per-vertex normals and colours. It offers
area-weighted normals, vertex welding by quantized position (Part 8
`HashMap`), connected components (Part 24 `UnionFind`), bounds, and a PLY
reader and writer.

`HalfEdgeMesh` adds topology. Each half-edge has `twin`, `next`, `vertex`,
and `face` index arrays. On top of that it provides one-ring iteration, boundary
detection, an orientability check, the Euler characteristic, and local
operators: edge flip, split, and collapse, each checking the link condition so
that the mesh stays manifold. Uses:

- cleaning marching-cubes output;
- cotangent-Laplacian smoothing, with the operator assembled into a Part 39
  `SparseMatrix` and solved implicitly by `ConjugateGradient`;
- hole detection for TSDF gaps;
- a source for A6 decimation and subdivision.

`marchingCubes` runs on a `DenseVoxelGrid` channel or a `TSDFVolume`.
Edge-crossing vertices are shared through a hash keyed by
`(voxel, axis)`, so the output is welded by construction. The lookup table is
the modified table of Montani, Scateni, and Scopigno, which resolves face
ambiguities consistently and produces crack-free surfaces. Voxels whose weight
is below `minWeight` are skipped, so unobserved space generates no triangles.

### RegistrationTarget and ICP

ICP repeats three steps: match each source point to the closest target point,
solve for the rigid motion that minimizes the residual, and apply it. Most of
the cost is in the nearest-neighbour queries, so `RegistrationTarget` builds
the target `KdTree` and normals once and is reused across frames and
coarse-to-fine levels.

- **Point-to-point.** Closed-form Umeyama/Kabsch alignment with a Part 39
  `SVDFactorization` of the 3 × 3 cross-covariance, with the reflection
  correction.
- **Point-to-plane.** Linearized around the current pose. It accumulates a
  6 × 6 `JᵀWJ` and solves it with `CholeskyFactorization`, updating the pose by
  `SE3.exp(δ)`.
- **Robustness.** Huber, Tukey, or Cauchy weights, a trimmed fraction,
  maximum-distance and normal-angle rejection, and reciprocal-correspondence
  checks.
- **`projectiveIcp`.** Replaces k-NN with projective data association: each
  source pixel looks up the raycast prediction at its projected location.
  Iterations cost O(pixels) on raster pyramids. This is the KinectFusion
  tracking loop.

Uses: scan alignment, frame-to-model tracking against `TSDFVolume`, aligning
A18 point clouds from different stereo pairs, and refining a coarse pose from
RANSAC.

### Five-point essential solver

Given five correspondences between calibrated, normalized image rays, it
returns every essential matrix consistent with them, at most ten real ones.
The method follows Nistér (2004) with Stewénius's elimination:

1. Stack the epipolar constraints `x'ᵀ E x = 0` into a 5 × 9 matrix. Its
   four-dimensional right null space (from a Part 39 `SVDFactorization`) gives
   `E = x·X + y·Y + z·Z + W`.
2. Substitute into the cubic constraints `det(E) = 0` and
   `2·E·Eᵀ·E − tr(E·Eᵀ)·E = 0`, giving ten equations in the 20 monomials of
   degree ≤ 3 in `(x, y, z)`.
3. Reduce the 10 × 20 coefficient matrix by Gauss–Jordan elimination with
   partial pivoting (Part 39 `LUFactorization` routines).
4. Solve, by one of two methods:
   - **`'sturm'` (default):** form the 3 × 3 matrix of polynomials in `z`,
     expand its determinant into a degree-10 polynomial (Part 39
     `Polynomial`), and isolate and refine its real roots with
     `SturmSequence`. This counts real roots with a guarantee, and no root is
     lost to eigenvalue rounding.
   - **`'action-matrix'`:** form the 10 × 10 action matrix of multiplication
     by `x` in the quotient ring, and take its real eigenvalues and
     eigenvectors through Part 39 `SchurDecomposition`. This is faster and is
     the usual choice in practice.
5. Back-substitute `x` and `y`, assemble each `E`, and normalize it to
   `‖E‖_F = √2`.

`decomposeEssential` produces the four `(R, ±t)` candidates from the SVD of
`E`. `selectPoseByCheirality` triangulates the correspondences and keeps the
candidate that puts the most points in front of both cameras. A18's essential
RANSAC uses the five-point solver as its minimal solver. That cuts the samples
needed at 50% inliers and 99.9% confidence from about 1,765 (eight-point) to
about 218. A18 keeps the eight-point method for its non-minimal refit.

## Contract principles

- **Container shape.** Following Part 41, fixed-shape volumes and meshes are
  not `Container`s. `DenseVoxelGrid`, `TriangleMesh`, `HalfEdgeMesh`, and
  `PinholeCamera` implement `Serializable` and `validate()`. Variable-size
  stores extend `ContainerBase`: `PointCloud` (points), `VoxelBlockHash`
  (allocated blocks), and `TSDFVolume` (allocated blocks).
- **Metric units and frames are explicit.** Positions are in the caller's unit,
  which should be consistent (metres are recommended). Poses are `SE3`
  world-from-camera transforms (`p_world = T·p_camera`) everywhere in this part.
  Cameras look along `+z`, with `x` right and `y` down, matching the `Raster`
  pixel convention.
- **Solvers report, they do not throw, on numerical failure.** `icp` and
  `fivePointEssential` return status records (`converged`, `maxIterations`,
  `degenerate`, `breakdown`), like Part 39 iterative solvers. Malformed input
  still throws.
- **Determinism.** Hash iteration in `VoxelBlockHash` is reported in sorted
  block-key order wherever results are user-visible (mesh extraction, point
  extraction, serialization), so outputs do not depend on hash layout.

## Delivery order

1. `PinholeCamera`, `PointCloud` (without orientation), and the PLY reader and
   writer.
2. `fivePointEssential`, `decomposeEssential`, `selectPoseByCheirality`, and
   `sevenPointFundamental`. A18 switches its essential estimator after this
   step.
3. `RegistrationTarget`, point-to-point and point-to-plane `icp`, and normal
   estimation and orientation.
4. `DenseVoxelGrid`, `VoxelTraversal`, `TriangleMesh`, and `marchingCubes` on
   dense grids.
5. `VoxelBlockHash`, `TSDFVolume` (integrate, raycast, extract), and
   `projectiveIcp`. A18's optional depth-fusion stage ships after this step.
6. `HalfEdgeMesh`, local operators, and Laplacian/cotangent smoothing.

## Testing plan

- **Five-point solver.**
  - On random noise-free configurations (seeded), the true `E` is among the
    returned solutions to within 1e-8 (up to scale and sign) in at least 99.9%
    of trials.
  - Every returned `E` satisfies the five epipolar constraints and both cubic
    constraints to within 1e-9.
  - The `'sturm'` and `'action-matrix'` paths return the same real solution
    set.
  - Degenerate inputs (coincident points, all points on a line) return
    `status: 'degenerate'`.
- **Pose decomposition.** Of the four candidates, exactly one passes the
  cheirality test on synthetic scenes, and it equals the ground truth.
- **ICP.**
  - It recovers known `SE3` perturbations (up to about 15° and 10% of scene
    extent) on synthetic surfaces (sphere, box, a terrain height field).
  - Point-to-plane converges in fewer iterations than point-to-point.
  - Trimmed and robust variants tolerate 30% outliers.
  - `projectiveIcp` matches k-NN ICP on raycast synthetic frames.
- **TSDF.**
  - Integrating the analytic depth of a sphere from 20 views gives a
    marching-cubes surface with RMS distance below one voxel to the true
    sphere.
  - Raycast depth matches analytic depth to within half a voxel.
  - Unobserved blocks are never allocated, and space carving clears a removed
    object.
- **Meshes.**
  - Marching cubes on analytic fields (sphere, torus, gyroid) is watertight
    (every edge has two faces), manifold, and has the expected Euler
    characteristic: 2 for a sphere, 0 for a torus.
  - Half-edge invariants hold after random sequences of flips, splits, and
    collapses that respect the link condition.
  - Welding and components are checked against a brute-force reference.
- **Point clouds.**
  - Normal estimation on analytic surfaces is within 1° of the true normal on
    noise-free samples.
  - MST orientation agrees with the outward normal on closed surfaces.
  - Voxel downsampling is checked against a naive per-voxel reduction.
- **Corruption.** `validate()` detects a twin mismatch, an index out of range,
  an orphan block, a weight above `W_max`, non-finite positions, and a
  non-unit normal.
- **Benchmarks.** `npm run benchmark:reconstruction`:
  - TSDF integration and raycast throughput at 640 × 480 and 5 mm and 1 cm
    voxels;
  - marching-cubes triangles per second;
  - ICP iterations and time for 10⁴–10⁶ points, k-NN versus projective;
  - five-point solver time per call for both paths, and essential RANSAC
    iterations compared with eight-point RANSAC.
