# Part 42 — Reconstruction: point clouds, voxel volumes, meshes, registration, and minimal pose solvers

**Module:** `ds-app/reconstruction` · **Source:** `src/reconstruction/` ·
**Status:** implemented: `PinholeCamera`, `PointCloud`, `readPly`, and
`writePly` (point-cloud and mesh PLY), the voxel grids (`DenseVoxelGrid`,
`VoxelBlockHash`, `traverseVoxels`), `TSDFVolume` (including surface extraction
through `TriangleMesh`), `TriangleMesh`, `HalfEdgeMesh`, `marchingCubes`,
`smoothMesh`, registration (`RegistrationTarget`, `icp`, `projectiveIcp`,
`alignPoints`), and the minimal pose solvers (`MinimalSolver`,
`fivePointEssential`, `sevenPointFundamental`, `decomposeEssential`,
`selectPoseByCheirality`, `triangulate`). The design notes are in
[`docs/proposals/42-reconstruction.md`](../proposals/42-reconstruction.md).

## Scope

- cameras: `PinholeCamera`;
- point clouds: `PointCloud`;
- voxel grids: `DenseVoxelGrid`, `VoxelBlockHash`, `VoxelTraversal`;
- signed-distance fusion: `TSDFVolume`;
- meshes: `TriangleMesh`, `HalfEdgeMesh`, `marchingCubes`, `smoothMesh`;
- registration: `RegistrationTarget`, `icp`, `projectiveIcp`;
- minimal pose solvers: the `MinimalSolver` contract, `fivePointEssential`,
  `sevenPointFundamental`, `decomposeEssential`, `selectPoseByCheirality`,
  `triangulate`;
- PLY I/O: `readPly` and `writePly`.

Symbols used in complexity tables:

| Symbol | Meaning |
|--------|---------|
| `n` | Points in a cloud, or mesh vertices |
| `f` | Mesh faces |
| `k` | Neighbours per point |
| `P` | Pixels in a depth raster |
| `B` | Voxels per block edge (block holds `B³` voxels) |
| `b` | Allocated voxel blocks |
| `b_v` | Blocks visible in a frame |
| `X, Y, Z` | Dense grid dimensions; `V = X·Y·Z` |
| `μ` | TSDF truncation distance |
| `I` | Iterations |

## Common rules

```ts
import type { Raster, SE3, SO3 } from 'ds-app/vision';

export type Vec3 = readonly [number, number, number];
```

- **Frames.** Cameras look along `+z`, with `x` right and `y` down, matching
  Part 41 `Raster` pixel coordinates. A camera pose is an `SE3`
  world-from-camera transform, so `p_world = pose.apply(p_camera)`. Every
  pose-taking member in this part uses that convention.
- **Units.** Positions, depths, voxel sizes, and truncation distances share the
  caller's unit; metres are recommended. Depth rasters hold metric depth along
  `z`, not ray length. A depth of `0`, `NaN`, or anything outside
  `[minDepth, maxDepth]` is invalid and ignored.
- **Validation.** Indices are integers (`TypeError` otherwise) and in range
  (`RangeError` otherwise). Positions, normals, and parameters must be finite.
  Normals stored by a structure are unit length to within `1e-6`.
- **Container shape.** These types follow the Part 41 convention: they
  implement `Serializable`, static `deserialize`, and `validate()`, but are not
  `Container`s:
  - `PinholeCamera`, `DenseVoxelGrid`, `TriangleMesh`, and `HalfEdgeMesh`;
  - `RegistrationTarget`, which is not serialized either; rebuild it from its
    cloud.

  `PointCloud` (points), `VoxelBlockHash`, and `TSDFVolume` (allocated
  blocks) extend `ContainerBase`.
- **Status records.** Solvers report numerical failure in a `status` field and
  do not throw:

  ```ts
  export type SolverStatus =
    | 'converged' | 'maxIterations' | 'degenerate' | 'breakdown';
  ```

- **Determinism.** Every user-visible enumeration of hashed blocks (iteration,
  extraction, serialization) is in ascending packed block-key order. Randomized
  steps take `seed` or `random`.

## PinholeCamera

```ts
export interface PinholeIntrinsics {
  fx: number; fy: number; cx: number; cy: number; skew?: number;   // skew default 0
}

export class PinholeCamera implements Serializable {
  constructor(intrinsics: PinholeIntrinsics, size?: { width: number; height: number });
  readonly fx: number; readonly fy: number; readonly cx: number; readonly cy: number;
  readonly skew: number;
  readonly width: number | undefined; readonly height: number | undefined;
  project(point: Vec3): [x: number, y: number] | undefined;        // undefined if z ≤ 0
  unproject(x: number, y: number, depth: number): [number, number, number];
  ray(x: number, y: number): [number, number, number];             // unit direction
  matrix(): Float64Array;                                          // K, 3 × 3 row-major
  inverseMatrix(): Float64Array;
  normalize(x: number, y: number): [number, number];               // K⁻¹·[x y 1], z dropped
  scaled(factor: number): PinholeCamera;                           // pyramid level; centres follow Raster.toImage convention
  contains(x: number, y: number): boolean;                         // requires size
  validate(): true | string;
  serialize(): string;
  static deserialize(json: unknown): PinholeCamera;
}
```

All members are O(1). `fx` and `fy` must be positive. `scaled(s)` maps
`f → s·f` and `c → (c + 0.5)·s − 0.5`. A18's `CameraIntrinsics` is an alias of
`PinholeIntrinsics`.

## PointCloud

```ts
export interface PointCloudOptions { capacity?: number; normals?: boolean; colors?: boolean; attributes?: readonly string[] }

export interface PointRecord { position: Vec3; normal?: Vec3; color?: readonly [number, number, number]; attributes?: Record<string, number> }

export class PointCloud extends ContainerBase<PointRecord> {
  constructor(options?: PointCloudOptions);
  static fromArrays(positions: Float32Array, extras?: { normals?: Float32Array; colors?: Uint8Array; copy?: boolean }): PointCloud;
  static fromDepth(depth: Raster, camera: PinholeCamera,
                   options?: { pose?: SE3; color?: Raster; stride?: number; minDepth?: number; maxDepth?: number }): PointCloud;

  readonly positions: Float32Array;           // xyz interleaved, length ≥ 3·size
  readonly normals: Float32Array | undefined;
  readonly colors: Uint8Array | undefined;    // rgb interleaved
  attribute(name: string): Float32Array;
  readonly hasNormals: boolean; readonly hasColors: boolean;

  push(point: PointRecord): number;
  get(index: number): PointRecord;
  position(index: number): [number, number, number];
  select(indices: ArrayLike<number>): PointCloud;
  concat(other: PointCloud): PointCloud;

  transform(pose: SE3): PointCloud;           // rotates normals too
  bounds(): { min: Vec3; max: Vec3 } | undefined;
  centroid(): Vec3 | undefined;
  voxelDownsample(voxelSize: number, options?: { reduce?: 'centroid' | 'first' | 'closest-to-centroid' }): PointCloud;
  estimateNormals(options: { k?: number; radius?: number; index?: KdTree<number> }): this;
  orientNormals(options: { toward: Vec3 } | { mst: { k?: number; seed?: number } }): this;
  removeStatisticalOutliers(options?: { k?: number; stdRatio?: number }): { cloud: PointCloud; kept: Int32Array };
  removeRadiusOutliers(radius: number, minNeighbours: number): { cloud: PointCloud; kept: Int32Array };
  buildIndex(): KdTree<number>;               // Part 15 KdTree over positions, values = indices
}
```

| Operation | Cost |
|-----------|------|
| `push` | Amortized O(1) |
| `get`, `position` | O(1) |
| `fromDepth` | O(P / stride²) |
| `select`, `concat`, `transform`, `bounds`, `centroid` | O(n) |
| `voxelDownsample` | Expected O(n), using a Part 8 `HashMap` keyed by packed voxel coordinates; output order is ascending voxel key |
| `buildIndex` | O(n log n) |
| `estimateNormals` | O(n log n + n·k log k) with a built index, plus O(n) 3 × 3 eigenproblems (Part 39 `SymmetricEigen`) |
| `orientNormals` toward a point | O(n) |
| `orientNormals` by MST | O(n·k log(n·k)), using Part 3 `minimumSpanningTree` on the k-NN Riemannian graph |
| `removeStatisticalOutliers` | O(n log n + n·k log k) |
| `removeRadiusOutliers` | O(n log n + Σ neighbours) |

- Columns grow by doubling, so views of `positions`, `normals`, and
  `colors` are invalidated by `push`.
- `estimateNormals` takes the eigenvector of the smallest eigenvalue of the
  neighbourhood covariance. Points with fewer than three neighbours, or with a
  rank-deficient covariance (collinear neighbours), get the normal
  `[0, 0, 0]` and are reported by `validate()` only if they are later used
  where a normal is required. Initial orientation is arbitrary.
- MST orientation (Hoppe et al.) builds the symmetric k-NN graph with edge
  weight `1 − |n_i · n_j|` and finds its minimum spanning tree with Part 3
  `minimumSpanningTree`. It then seeds the point with the largest `z`, with
  its normal pointing toward `+z`, and flips normals along the tree wherever
  `n_parent · n_child < 0`. Disconnected components are seeded separately in
  the same way.
- `removeStatisticalOutliers` keeps the points whose mean k-NN distance is at
  most `mean + stdRatio·std` over the cloud (defaults: `k = 20`,
  `stdRatio = 2`).
- Iteration yields `PointRecord`s in index order. Serialization stores the
  columns truncated to `size`.

## Voxel grids

### DenseVoxelGrid

```ts
export type VoxelChannelType = 'uint8' | 'uint16' | 'float32' | 'float64';

export class DenseVoxelGrid implements Serializable {
  constructor(options: {
    dimensions: readonly [number, number, number];           // X, Y, Z
    voxelSize: number;
    origin?: Vec3;                                           // world position of voxel (0,0,0)'s centre
    channels: Readonly<Record<string, VoxelChannelType>>;
    fill?: Readonly<Record<string, number>>;
  });
  readonly dimensions: readonly [number, number, number];
  readonly voxelSize: number;
  readonly origin: Vec3;
  channel(name: string): Float32Array | Float64Array | Uint8Array | Uint16Array;
  index(x: number, y: number, z: number): number;            // (z·Y + y)·X + x
  get(name: string, x: number, y: number, z: number): number;
  set(name: string, x: number, y: number, z: number, value: number): void;
  sample(name: string, world: Vec3): number | undefined;     // trilinear; undefined outside
  worldToVoxel(world: Vec3): [number, number, number];       // continuous coordinates
  voxelToWorld(x: number, y: number, z: number): [number, number, number];
  validate(): true | string;
  serialize(): string;
  static deserialize(json: unknown): DenseVoxelGrid;
}
```

`get`, `set`, `index`, `sample`, and the coordinate maps are O(1). Space is
O(V) per channel. Grids with `V > 2³⁰` throw `RangeError`.

### VoxelBlockHash

```ts
export interface VoxelBlock {
  readonly key: number;                         // packed (bx, by, bz), 21 signed bits each, as a safe integer
  readonly coordinates: readonly [number, number, number];
  readonly lastTouched: number;                 // integration counter
  channel(name: string): Float32Array | Uint8Array | Uint16Array;  // B³ voxels, (z·B + y)·B + x
}

export class VoxelBlockHash extends ContainerBase<VoxelBlock> {
  constructor(options: {
    voxelSize: number;
    blockSize?: number;                         // B, default 8, power of two
    channels: Readonly<Record<string, VoxelChannelType>>;
    fill?: Readonly<Record<string, number>>;
    maxBlocks?: number;                         // default Infinity
  });
  readonly voxelSize: number;
  readonly blockSize: number;
  blockKey(bx: number, by: number, bz: number): number;
  blockOf(world: Vec3): [number, number, number];
  get(bx: number, by: number, bz: number): VoxelBlock | undefined;
  allocate(bx: number, by: number, bz: number): VoxelBlock;   // returns the existing block if present
  free(bx: number, by: number, bz: number): boolean;
  touch(block: VoxelBlock, counter: number): void;
  evictOlderThan(counter: number): number;                    // returns blocks freed
  voxel(name: string, world: Vec3): number | undefined;       // nearest voxel; undefined if unallocated
  sample(name: string, world: Vec3): number | undefined;      // trilinear across block borders; undefined if any corner unallocated
  blocksInBox(min: Vec3, max: Vec3): VoxelBlock[];             // ascending key
}
```

| Operation | Cost |
|-----------|------|
| `get`, `allocate`, `free`, `voxel` | Expected O(1) (Part 8 `HashMap`); `allocate` also O(B³) to initialize the block |
| `sample` | Expected O(1) (at most 8 block lookups) |
| `blocksInBox` | O(min(b, m) + r log r) for `m` blocks in the box and `r` results — scans the smaller of the allocated set and the box range, then sorts |
| `evictOlderThan` | O(b) |
| Iteration | O(b log b) (sorted by key on first iteration after a change; cached) |
| Space | O(b·B³) per channel |

- Block coordinates must lie in `[−2²⁰, 2²⁰)`, otherwise `RangeError`.
  Allocating past `maxBlocks` throws `RangeError` unless the caller evicts
  first. `TSDFVolume` evicts automatically, as documented below.
- Voxel `(vx, vy, vz)` (a global integer index) lives in block
  `(vx >> log₂B, …)` at local offset `vx & (B − 1)`. The world centre of
  global voxel `v` is `(v + 0.5)·voxelSize`.
- `size` is the number of allocated blocks. Iteration is in ascending key order.

### VoxelTraversal

```ts
export function* traverseVoxels(origin: Vec3, direction: Vec3, options: {
  voxelSize: number; maxDistance: number; minDistance?: number;
}): Generator<{ voxel: [number, number, number]; tEnter: number; tExit: number }>;
```

Amanatides–Woo 3-D DDA. It yields every voxel the segment
`origin + t·direction` crosses, for `t ∈ [minDistance, maxDistance]`, in
increasing `t`, at O(1) per voxel. `direction` need not be unit length;
`t` is measured in units of `‖direction‖`. Where the segment passes exactly
through an edge or corner, the voxels are yielded in the fixed axis order
x, y, z. Calling it with `voxelSize = voxelSize·B` traverses blocks.

## TSDFVolume

```ts
export interface TSDFOptions {
  voxelSize: number;
  truncation?: number;           // μ, default 4·voxelSize
  blockSize?: number;            // default 8
  maxWeight?: number;            // W_max, default 64
  colors?: boolean;              // default false
  maxBlocks?: number;            // evicts least-recently integrated blocks beyond this
  weighting?: 'constant' | 'depth-squared';  // per-sample w: 1, or 1/z² normalized at 1 m; default 'constant'
}

export class TSDFVolume extends ContainerBase<VoxelBlock> {
  constructor(options: TSDFOptions);
  readonly blocks: VoxelBlockHash;    // channels: tsdf (float32), weight (float32), r/g/b (uint8) when colors
  readonly truncation: number;
  readonly frames: number;

  integrate(depth: Raster, camera: PinholeCamera, pose: SE3,
            options?: { color?: Raster; minDepth?: number; maxDepth?: number; carve?: boolean }): IntegrationReport;
  raycast(camera: PinholeCamera, pose: SE3, size: { width: number; height: number },
          options?: { minDepth?: number; maxDepth?: number; step?: number }):
    { depth: Raster; normals: Raster; color?: Raster; hits: number };
  sdf(world: Vec3): number | undefined;          // trilinear, observed voxels only
  gradient(world: Vec3): Vec3 | undefined;       // central differences
  extractPoints(options?: { minWeight?: number }): PointCloud;    // zero crossings with normals
  extractMesh(options?: { minWeight?: number; weld?: boolean }): TriangleMesh;
  prune(minWeight?: number): number;             // frees blocks whose voxels all have weight < minWeight
}

export interface IntegrationReport {
  readonly allocatedBlocks: number;    // newly allocated
  readonly visibleBlocks: number;      // b_v
  readonly updatedVoxels: number;
  readonly evictedBlocks: number;
}
```

| Operation | Cost |
|-----------|------|
| `integrate` | O(P · μ / voxelSize) for allocation (block traversal of each ray's truncation band) + O(b_v·B³) voxel updates |
| `raycast` | O(pixels · (range / (block step) + μ / voxel step)); block-skipping through unallocated space |
| `sdf`, `gradient` | Expected O(1) |
| `extractPoints`, `extractMesh` | O(b·B³) + output |
| `prune` | O(b·B³) |
| Space | O(b·B³) · (8 bytes, + 3 with colours) |

Integration semantics:

- **Allocation.** For each valid depth pixel at depth `z`, allocate every
  block crossed by the camera ray over `[z − μ, z + μ]`. With `carve: true`
  the range is `[minDepth, z + μ]`, so free space is also allocated and can
  be cleared.
- **Update.** For each voxel of each visible block (a block is visible if any
  of its corners projects inside the raster and in front of the camera):
  1. Project the voxel centre and look up the nearest-pixel depth `z_m`.
  2. Let `η = z_m − z_v`. Skip the voxel when `z_m` is invalid or
     `η < −μ`.
  3. Update `D ← (W·D + w·min(1, η/μ)) / (W + w)` and
     `W ← min(W + w, W_max)`. Colour, if present, is averaged with the same
     weights.
- `sdf` returns the distance in world units (`D·μ`). It returns `undefined`
  unless all eight interpolation corners are allocated and have `W > 0`.
- **Raycast.** Each ray starts at `minDepth` and steps by
  `step` (default `0.8·μ`) while the blocks ahead are allocated, skipping a
  whole block when one is not. Inside the band it steps one voxel at a time
  until `D` changes sign from positive to negative. The surface is placed by
  linear interpolation between the last two samples, and the normal is the
  normalized `gradient`. Misses report depth `NaN` and normal `[0, 0, 0]`.
  Rays that meet negative `D` before any positive value (the camera is inside
  the surface) are misses.
- **Eviction.** When `maxBlocks` is set and allocation would exceed it, the
  least-recently integrated blocks that are not visible in the current frame
  are evicted first. If every block is visible, integration throws
  `RangeError` and nothing is modified for that frame.
- `extractMesh` runs `marchingCubes` on the TSDF at iso-level 0, skipping
  cubes that have any corner with `W < minWeight` (default the smallest
  positive weight). `extractPoints` emits one point per zero-crossing edge,
  with the normal from `gradient`.
- Serialization stores options, the frame counter, and the allocated blocks in
  ascending key order. `validate()` checks:
  - that every `|D| ≤ 1`;
  - that every `0 ≤ W ≤ W_max`;
  - that every voxel with weight 0 has `D = 1`, the fill value;
  - the block-key consistency of the hash.

## Meshes

### TriangleMesh

```ts
export class TriangleMesh implements Serializable {
  constructor(options: { positions: Float32Array | ArrayLike<number>; indices: Uint32Array | ArrayLike<number>;
                         normals?: Float32Array; colors?: Uint8Array; copy?: boolean });
  static fromEditableMesh(mesh: EditableMeshData): TriangleMesh;      // A6 interop
  toEditableMesh(): EditableMeshData;

  readonly positions: Float32Array;   // 3·vertexCount
  readonly indices: Uint32Array;      // 3·faceCount, counter-clockwise = outward
  readonly normals: Float32Array | undefined;
  readonly colors: Uint8Array | undefined;
  readonly vertexCount: number;
  readonly faceCount: number;

  computeNormals(weighting?: 'area' | 'angle'): this;
  weld(tolerance?: number): TriangleMesh;             // merge vertices within tolerance (quantized hash)
  removeDegenerate(areaEpsilon?: number): TriangleMesh;
  components(): { count: number; faceLabels: Int32Array };
  bounds(): { min: Vec3; max: Vec3 } | undefined;
  area(): number;
  volume(): number;                                   // signed; meaningful for closed meshes
  transform(pose: SE3): TriangleMesh;
  isWatertight(): boolean;                            // every undirected edge has exactly two faces
  toHalfEdge(): HalfEdgeMesh;
  validate(): true | string;
  serialize(): string;
  static deserialize(json: unknown): TriangleMesh;
}
```

| Operation | Cost |
|-----------|------|
| `computeNormals`, `area`, `volume`, `bounds`, `transform` | O(n + f) |
| `weld` | Expected O(n + f), with a Part 8 `HashMap` over quantized positions; neighbouring quanta are checked so that the tolerance is exact |
| `removeDegenerate` | O(n + f) |
| `components` | O(f·α(f)), with Part 24 `UnionFind` over shared vertices |
| `isWatertight` | Expected O(f), using an edge hash |
| `toHalfEdge` | Expected O(n + f) |

`weld(tolerance)` merges every vertex into the earliest vertex within
`tolerance` (Chebyshev distance). Merging is transitive within a connected
cluster, and attributes come from the earliest vertex. Faces that become
degenerate are removed.

### HalfEdgeMesh

```ts
export class HalfEdgeMesh implements Serializable {
  static fromTriangles(positions: ArrayLike<number>, indices: ArrayLike<number>): HalfEdgeMesh;
  readonly vertexCount: number;       // live vertices
  readonly faceCount: number;
  readonly halfEdgeCount: number;

  // half-edge arrays (−1 = none): live entries only are meaningful
  twin(h: number): number;
  next(h: number): number;
  prev(h: number): number;
  origin(h: number): number;
  face(h: number): number;            // −1 for boundary half-edges
  outgoing(v: number): number;        // a boundary half-edge if v is on the boundary
  position(v: number): [number, number, number];
  setPosition(v: number, position: Vec3): void;

  vertexRing(v: number): IterableIterator<number>;     // neighbouring vertices, counter-clockwise
  faceVertices(f: number): [number, number, number];
  isBoundaryVertex(v: number): boolean;
  isBoundaryEdge(h: number): boolean;
  boundaryLoops(): number[][];                          // vertex cycles
  valence(v: number): number;
  eulerCharacteristic(): number;                        // V − E + F
  genus(): number | undefined;                          // for closed, connected, orientable meshes

  canFlip(h: number): boolean;
  flip(h: number): void;
  split(h: number, t?: number): number;                 // new vertex id; t ∈ (0,1), default 0.5
  canCollapse(h: number): boolean;                      // link condition + no fold-over of normals
  collapse(h: number, position?: Vec3): number;         // surviving vertex id
  compact(): Int32Array;                                // removes dead elements; returns old→new vertex map

  toTriangleMesh(): TriangleMesh;
  validate(): true | string;
  serialize(): string;
  static deserialize(json: unknown): HalfEdgeMesh;
}
```

| Operation | Cost |
|-----------|------|
| `fromTriangles` | Expected O(n + f) (edge hash) |
| `twin`, `next`, `prev`, `origin`, `face`, `outgoing`, `faceVertices` | O(1) |
| `vertexRing`, `valence`, `isBoundaryVertex` | O(valence) |
| `boundaryLoops`, `eulerCharacteristic` | O(halfEdgeCount) |
| `canFlip`, `flip`, `split` | O(1) amortized; `canFlip` is O(valence) (duplicate-edge check) |
| `canCollapse`, `collapse` | O(valence(a) + valence(b)) |
| `compact` | O(n + f) |

- `fromTriangles` throws `RangeError` if the input is non-manifold: an edge
  with more than two faces, a non-manifold vertex fan, or inconsistent face
  orientation across a shared edge. The error message names the first
  offending edge or vertex. Use `TriangleMesh.weld` and
  `removeDegenerate` first to clean raw meshes.
- `flip(h)` is valid only for interior edges whose flipped edge does not
  already exist. It throws `RangeError` when `canFlip(h)` is false.
- `collapse(h)` requires `canCollapse(h)`: the link condition
  `link(a) ∩ link(b) = link(ab)` holds, and no adjacent face normal flips. It
  removes `h`'s edge, the two (or one, on the boundary) incident faces, and
  vertex `origin(twin(h))`. Deleted elements are tombstoned until `compact()`.
- `validate()` checks:
  - `twin(twin(h)) = h`;
  - `next` cycles of length 3 on faces;
  - `origin(next(h)) = origin(twin(h))`;
  - boundary half-edges forming closed loops;
  - `outgoing` consistency, and a boundary `outgoing` for boundary vertices;
  - no live element referencing a dead one.

### marchingCubes and smoothMesh

```ts
export function marchingCubes(field: DenseVoxelGrid | TSDFVolume, options?: {
  channel?: string;             // DenseVoxelGrid only, default the first channel
  isoLevel?: number;            // default 0
  minWeight?: number;           // TSDFVolume only
  weightChannel?: string;       // DenseVoxelGrid: skip cubes where any corner weight < minWeight
}): TriangleMesh;

export function smoothMesh(mesh: HalfEdgeMesh, options: {
  method: 'uniform' | 'cotangent';
  lambda: number;               // step size
  iterations?: number;          // explicit, default 1
  implicit?: boolean;           // backward Euler (I − λL)x' = x via ConjugateGradient
  fixBoundary?: boolean;        // default true
}): { iterations: number; status: SolverStatus };
```

- `marchingCubes` visits every cube in O(V) (dense) or O(b·B³) (TSDF, with
  cubes that span block borders handled through neighbouring-block lookups).
  Output size is proportional to the surface. Vertices are placed by linear
  interpolation on the crossed edge and shared through a hash keyed by
  `(global voxel index, axis)`, so the output is welded, with no duplicate
  vertices.
- The lookup table is the modified table of Montani, Scateni, and Scopigno
  (1994). Ambiguous faces are resolved consistently from the sign of the
  shared face's corners, so adjacent cubes always agree and the surface has no
  cracks. Topology is consistent but not guaranteed to match the trilinear
  interpolant (that would need the asymptotic decider or Marching Cubes 33,
  which are not provided).
- Triangles are oriented so that the normal points from the inside
  (`< isoLevel`) toward the outside (`> isoLevel`). For a TSDF, that means
  toward the observed free space.
- On a closed field where every cube is observed, the result is watertight and
  manifold. It may have boundaries where the observation ends.
- `smoothMesh` builds the Laplacian `L` (uniform, or cotangent with Voronoi
  area normalization). Explicit steps cost O(I·(n + f)). Implicit steps
  assemble `I − λL` into a Part 39 `SparseMatrix` and solve per coordinate with
  `ConjugateGradient`. Negative cotangent weights (obtuse triangles) are kept,
  but the implicit system is solved as given; when it is not SPD, `status`
  reports `breakdown`.

## Registration

```ts
export class RegistrationTarget {
  constructor(cloud: PointCloud, options?: { estimateNormals?: { k?: number }; leafSize?: number });
  readonly cloud: PointCloud;
  readonly index: KdTree<number>;
  readonly hasNormals: boolean;
  nearest(point: Vec3): { index: number; distanceSquared: number } | undefined;
  validate(): true | string;
}

export interface IcpOptions {
  method?: 'point-to-point' | 'point-to-plane';   // default point-to-plane if the target has normals
  initial?: SE3;                                  // source-to-target, default identity
  maxIterations?: number;                         // default 30
  maxCorrespondenceDistance?: number;             // default Infinity
  maxNormalAngle?: number;                        // radians, point-to-plane only
  trim?: number;                                  // keep this fraction of best correspondences, (0,1], default 1
  robust?: { kernel: 'huber' | 'tukey' | 'cauchy'; scale: number };
  reciprocal?: boolean;                           // default false; requires a RegistrationTarget for the source too
  translationTolerance?: number;                  // default 1e-6 · scene extent
  rotationTolerance?: number;                     // radians, default 1e-6
  schedule?: readonly { voxelSize: number; maxCorrespondenceDistance?: number; maxIterations?: number }[];
}

export interface IcpResult {
  readonly pose: SE3;                  // maps source into the target frame
  readonly status: SolverStatus;
  readonly iterations: number;
  readonly correspondences: number;
  readonly rmse: number;               // over accepted correspondences
  readonly fitness: number;            // accepted / source points
  readonly information?: Float64Array; // 6 × 6 JᵀWJ at the solution (point-to-plane)
}

export function icp(source: PointCloud, target: RegistrationTarget, options?: IcpOptions): IcpResult;

export function projectiveIcp(
  frame: { depth: Raster; camera: PinholeCamera },
  model: { depth: Raster; normals: Raster; camera: PinholeCamera; pose: SE3 },   // e.g. TSDFVolume.raycast output
  options?: { initial?: SE3; levels?: number; iterations?: readonly number[];
              maxDistance?: number; maxNormalAngle?: number; robust?: IcpOptions['robust'] },
): IcpResult;

export function alignPoints(source: ArrayLike<number>, target: ArrayLike<number>,
                            options?: { weights?: ArrayLike<number>; scale?: boolean }):
  { pose: SE3; scale: number; status: SolverStatus };     // Umeyama
```

| Operation | Cost |
|-----------|------|
| `RegistrationTarget` build | O(m log m) for `m` target points; + normal estimation if requested |
| `icp` per iteration | O(n log m) expected for k-d queries + O(n) accumulation + O(1) solve; trimming adds O(n) (selection) |
| `projectiveIcp` per iteration | O(P) at the current pyramid level + O(1) solve |
| `alignPoints` | O(n) + one 3 × 3 SVD |

Semantics:

- **Point-to-point.** Each iteration calls `alignPoints` (Umeyama/Kabsch) on
  the accepted correspondences, with `R = U·diag(1, 1, det(UVᵀ))·Vᵀ` so that
  the result is a rotation and never a reflection.
- **Point-to-plane.** Each iteration minimizes
  `Σ w_i ((T·p_i − q_i)·n_i)²`, linearized at the current pose. The 6 × 6
  normal equations are solved with Part 39 `CholeskyFactorization`, and the
  pose is updated as `T ← SE3.exp(δ)·T`. A singular system (for example a
  planar target, which leaves three degrees of freedom unconstrained) returns
  `status: 'degenerate'` with the last good pose.
- **Rejection.** Correspondences farther than `maxCorrespondenceDistance`, or
  whose normals differ by more than `maxNormalAngle`, are rejected before
  trimming. Trimming keeps the best `⌈trim·accepted⌉` by distance (selection,
  not sorting). Robust kernels re-weight the remaining correspondences, which
  makes the method iteratively reweighted least squares.
- **Convergence.** `converged` when both the translation and rotation updates
  of an iteration fall below tolerance. Fewer than 3 (point-to-point) or 6
  (point-to-plane) accepted correspondences gives `degenerate`.
- **Schedules.** A `schedule` runs coarse-to-fine: each stage downsamples the
  source (`voxelDownsample`) and runs ICP, starting from the previous stage's
  pose. The target index is shared; it is not rebuilt per stage.
- **`projectiveIcp`.** Each frame pixel is back-projected, transformed by the
  current pose estimate into the model camera, and projected. The model
  prediction at that pixel is its correspondence. Point-to-plane minimization
  runs on a 3-level pyramid by default, with iteration counts
  `[10, 5, 4]`, finest last. Pixels whose model depth or normal is invalid are
  skipped.
- Results are deterministic. Ties in nearest-neighbour queries resolve by lower
  target index, inherited from Part 15.

## Minimal pose solvers

```ts
export interface Correspondences2D {
  readonly a: Float64Array;   // x, y pairs in image 1 (normalized rays for calibrated solvers)
  readonly b: Float64Array;   // x, y pairs in image 2
}

export interface MinimalSolver<M> {
  readonly sampleSize: number;
  readonly maxSolutions: number;
  solve(points: Correspondences2D, sample?: ArrayLike<number>): { models: M[]; status: SolverStatus };
}

export const fivePointEssential: MinimalSolver<Float64Array> & {
  solve(points: Correspondences2D, sample?: ArrayLike<number>,
        options?: { method?: 'sturm' | 'action-matrix'; polish?: boolean }):
    { models: Float64Array[]; status: SolverStatus };
};
export const sevenPointFundamental: MinimalSolver<Float64Array>;

export function decomposeEssential(E: ArrayLike<number>): SE3[];          // four candidates, ‖t‖ = 1
export function selectPoseByCheirality(E: ArrayLike<number>, points: Correspondences2D,
                                       indices?: ArrayLike<number>):
  { pose: SE3; inFront: number; status: SolverStatus };
export function triangulate(pose: SE3, points: Correspondences2D, indices?: ArrayLike<number>,
                            options?: { method?: 'dlt' | 'midpoint' }):
  { points: Float64Array; depths1: Float64Array; depths2: Float64Array };
```

Matrices are 3 × 3 row-major `Float64Array`s. The models satisfy
`b̃ᵀ·M·ã = 0`, where `ã = [a_x, a_y, 1]`. `sample`, if given, selects
`sampleSize` correspondence indices; otherwise the first `sampleSize` are used.
The pose is camera 2 relative to camera 1: a point `X` in the first camera's
frame maps to the second camera's frame as `pose.inverse().apply(X)`, matching
this part's world-from-camera convention with camera 1 as the world.

### fivePointEssential

| Step | Cost |
|------|------|
| Null space of the 5 × 9 constraint matrix | One SVD of a 9 × 9 normal matrix (Part 39 `SVDFactorization`) |
| Build the 10 × 20 cubic-constraint matrix | O(1) (fixed polynomial expansion) |
| Gauss–Jordan reduction | O(1) (fixed 10 × 20) |
| `'sturm'`: degree-10 determinant polynomial + `SturmSequence` isolation and Newton/bisection refinement | O(1) fixed size; Sturm chain O(10²) |
| `'action-matrix'`: 10 × 10 real Schur (Part 39 `SchurDecomposition`) | O(1) fixed size |
| Back-substitution and normalization | O(solutions) |

- It returns up to ten essential matrices. Each has unit Frobenius norm
  `√2`, two equal singular values, and a third that is zero (to rounding).
- `method: 'sturm'` (the default) expands Nistér's 3 × 3 polynomial matrix
  in `z` into its degree-10 determinant, and isolates every real root with
  Part 39 `SturmSequence`. Real roots are counted with a guarantee.
  `'action-matrix'` uses Stewénius's 10 × 10 action matrix and keeps the
  eigenvalues whose imaginary part is below `1e-10·|λ|`. On non-degenerate
  inputs, both methods must return the same real solution set (to 1e-8).
- `polish: true` (the default) runs up to three Newton iterations on the
  constraint system per solution.
- The status is `degenerate` if the 5 × 9 matrix has rank below 5 or the
  elimination meets a zero pivot below tolerance. It is `breakdown` if no
  real solution satisfies the constraints after polishing, in which case
  `models` is empty. Otherwise it is `converged`. It never throws on
  numerical failure. Malformed input (wrong lengths, non-finite values,
  duplicate indices in `sample`) throws `TypeError` or `RangeError`.

### Other solvers

- `sevenPointFundamental` takes the 2-D null space of the 7 × 9 system,
  solves the cubic `det(αF₁ + (1 − α)F₂) = 0` in closed form (Part 39
  quadratic and cubic helpers), and returns 1 or 3 matrices. Inputs are
  Hartley-normalized internally, and the outputs are in the input coordinates.
- `decomposeEssential` uses the SVD `E = U·diag(1, 1, 0)·Vᵀ`, with signs
  fixed so that `det(U) = det(V) = +1`, and returns
  `(UWVᵀ, ±u₃)` and `(UWᵀVᵀ, ±u₃)`.
- `selectPoseByCheirality` triangulates (`'dlt'`) every given
  correspondence under each candidate, counts the points with positive depth in
  both cameras, and returns the best candidate. Ties go to the earlier
  candidate. If the best count is below half the points, the status is
  `degenerate`.
- `triangulate('dlt')` solves the 4 × 4 homogeneous system per point by SVD.
  `'midpoint'` returns the midpoint of the closest points on the two rays.
  Points at infinity (a homogeneous `w` below tolerance) have coordinates and
  depths `Infinity`.

## PLY I/O

```ts
export function readPly(input: string | Uint8Array): { cloud?: PointCloud; mesh?: TriangleMesh };
export function writePly(geometry: PointCloud | TriangleMesh, options?: { format?: 'ascii' | 'binary_little_endian' }): string | Uint8Array;
```

The reader supports `vertex` elements with `x y z`, optional `nx ny nz`, and
optional `red green blue` (`uchar`), plus `face` elements with
`vertex_indices` (a list of `uchar`/`int`/`uint` of length 3; larger polygons
are fan-triangulated). Other properties are ignored. Malformed headers or
truncated bodies throw `TypeError`. The writer emits exactly what the reader
accepts.

## Serialization

Every serializable class uses the core `{ type, version: 1, ... }` envelope,
with the class name as the type tag:

- `PointCloud` stores its columns.
- `DenseVoxelGrid` stores its dimensions, voxel size, origin, and channels.
- `VoxelBlockHash` and `TSDFVolume` store their options plus their blocks in
  ascending key order.
- `TriangleMesh` stores its arrays.
- `HalfEdgeMesh` stores its compacted positions and triangles, and rebuilds its
  half-edges, so element ids are renumbered as if by `compact()`.
- `PinholeCamera` stores its intrinsics and size.

`RegistrationTarget` and the solvers are not serialized. Malformed payloads
throw `TypeError`, and the structure is never partially populated.

## Example

```js
import { PinholeCamera, TSDFVolume, PointCloud, RegistrationTarget, icp,
         fivePointEssential, selectPoseByCheirality, projectiveIcp } from 'ds-app/reconstruction';
import { SE3 } from 'ds-app/vision';

const camera = new PinholeCamera({ fx: 525, fy: 525, cx: 319.5, cy: 239.5 }, { width: 640, height: 480 });
const volume = new TSDFVolume({ voxelSize: 0.01, colors: true });

let pose = SE3.identity();
for (const frame of frames) {                       // depth: float32 metres, color: uint8 rgb
  if (volume.frames > 0) {
    const model = volume.raycast(camera, pose, { width: 640, height: 480 });
    pose = projectiveIcp({ depth: frame.depth, camera },
                         { ...model, camera, pose }, { initial: pose }).pose;
  }
  volume.integrate(frame.depth, camera, pose, { color: frame.color });
}
const mesh = volume.extractMesh();
mesh.isWatertight();

// Scan-to-scan alignment
const target = new RegistrationTarget(scanB, { estimateNormals: { k: 20 } });
const { pose: aToB, rmse } = icp(scanA, target, { maxCorrespondenceDistance: 0.05, trim: 0.9 });

// Minimal relative pose from five calibrated correspondences
const { models } = fivePointEssential.solve({ a: raysA, b: raysB });
const { pose: relative } = selectPoseByCheirality(models[0], { a: raysA, b: raysB });
```

## Conformance checklist

- `PinholeCamera` round-trips `project`/`unproject` and `scaled` to match the
  Part 41 `Raster` and pyramid coordinate conventions.
- `PointCloud`:
  - `fromDepth` is compared with direct back-projection;
  - `voxelDownsample` is compared with a naive per-voxel reduction;
  - normals on analytic surfaces (plane, sphere, cylinder) are within 1° on
    noise-free samples;
  - MST orientation is outward on closed surfaces;
  - outlier removal is compared with a brute-force k-NN reference.
- `VoxelBlockHash` key packing round-trips at the coordinate limits.
  Trilinear sampling across block borders matches a `DenseVoxelGrid` holding
  the same data. Eviction order is tested.
- `traverseVoxels` is compared with brute-force segment–box intersection on
  random rays, including axis-aligned rays and rays through edges and corners.
- `TSDFVolume`:
  - integrating analytic depth of a sphere and of a box from 20 seeded views
    gives an extracted surface with RMS error below one voxel;
  - raycast depth is within half a voxel of the analytic depth;
  - no block outside the truncation band is allocated without `carve`;
  - carving clears a removed object;
  - `maxBlocks` eviction is tested, along with the all-visible `RangeError`
    path;
  - `validate()` catches `|D| > 1` and `W > W_max`.
- `marchingCubes` on a sphere, a torus, and two touching spheres (the
  ambiguous configurations) is watertight and manifold. The Euler
  characteristic is 2 (sphere) and 0 (torus). The output is welded, with no
  duplicate positions. Triangles face outward.
- `TriangleMesh` `weld`, `components`, `isWatertight`, `area`, and `volume`
  are compared with brute-force references and analytic values. The A6
  `EditableMesh` conversion round-trips.
- `HalfEdgeMesh`:
  - `validate()` passes after 10⁴ seeded random flips, splits, and allowed
    collapses;
  - `canCollapse` rejects every collapse that would make the mesh
    non-manifold (brute-force check);
  - `fromTriangles` rejects non-manifold inputs with the offending element
    named;
  - boundary loops of an open grid are correct.
- `icp`:
  - recovers seeded `SE3` perturbations on synthetic surfaces;
  - point-to-plane needs at most as many iterations as point-to-point on the
    smooth test set;
  - trimmed and robust variants converge with 30% outliers;
  - a planar target reports `degenerate`;
  - results are deterministic.
- `projectiveIcp` recovers known motion between raycasts of a synthetic TSDF,
  and agrees with `icp` to within 1 mm and 0.1° on the test scene.
- `fivePointEssential`:
  - recovers the ground-truth `E` in at least 99.9% of 10⁴ seeded noise-free
    trials;
  - every model satisfies the five epipolar constraints, `det(E) = 0`, and
    the trace constraint to within 1e-9;
  - the `'sturm'` and `'action-matrix'` paths agree;
  - degenerate samples report `degenerate`.
- `sevenPointFundamental` returns the true `F` among its solutions.
  `decomposeEssential` plus `selectPoseByCheirality` recovers the ground-truth
  pose. `triangulate` is exact on noise-free data.
- `readPly(writePly(x))` round-trips clouds and meshes in both formats.
  Malformed files throw.

## Testing and benchmarks

- Unit tests: `tests/unit/reconstruction.test.ts`,
  `tests/unit/reconstruction-voxels.test.ts`,
  `tests/unit/reconstruction-meshes.test.ts`,
  `tests/unit/reconstruction-registration.test.ts`, and
  `tests/unit/reconstruction-pose.test.ts`.
- `npm run benchmark:reconstruction` (planned) reports:
  - TSDF integrate and raycast time per 640 × 480 frame at 5 mm and 1 cm
    voxels, with allocated-block counts;
  - marching-cubes triangles per second;
  - `icp` and `projectiveIcp` time and iterations for 10⁴, 10⁵, and 10⁶ points;
  - normal estimation throughput;
  - `fivePointEssential` microseconds per call for both methods;
  - RANSAC iterations to reach 99.9% confidence with the five-point solver
    compared with the eight-point solver, at 30%, 50%, and 70% outliers.
