# `ds-app/reconstruction`

Part 42 reconstruction data structures. The camera, point-cloud, PLY, voxel-volume,
mesh, registration, and minimal pose solver layer is implemented:

- `PinholeCamera` — intrinsics (`fx`, `fy`, `cx`, `cy`, `skew`) with projection,
  back-projection, unit rays, the 3 × 3 matrix and its inverse, normalized
  coordinates, pyramid scaling, containment, validation, and serialization.
- `PointCloud` — structure-of-arrays positions, optional normals, optional RGB
  colours, and optional named scalar attributes. Supports arbitrary-capacity
  column storage that grows by doubling, depth-raster construction, selection,
  concatenation, rigid transformation, bounds and centroid, voxel-grid
  downsampling, k-NN or radius PCA normal estimation, viewpoint or
  minimum-spanning-tree normal orientation, statistical and radius outlier
  removal, a reusable `KdTree` index, validation, and JSON serialization.
- `readPly` and `writePly` — ASCII and binary little-endian PLY for point clouds
  and `TriangleMesh`es with `x y z`, optional `nx ny nz`, optional
  `red green blue`, and triangulated `vertex_indices` faces (larger polygons are
  fan-triangulated on read).
- `TriangleMesh`, `HalfEdgeMesh`, `marchingCubes`, and `smoothMesh` — indexed
  triangle exchange container, manifold half-edge topology and local operators,
  crack-free isosurface extraction, and Laplacian mesh smoothing.

## Voxel volumes

```ts
import { DenseVoxelGrid, VoxelBlockHash, TSDFVolume, traverseVoxels } from 'ds-app/reconstruction';
import { Raster, SE3 } from 'ds-app/vision';

const dense = new DenseVoxelGrid({
  dimensions: [64, 64, 64],
  voxelSize: 0.02,
  channels: { occupancy: 'float32' },
});
dense.set('occupancy', 10, 20, 30, 1);
dense.sample('occupancy', [0.5, 0.6, 0.7]);  // trilinear, undefined outside

const blocks = new VoxelBlockHash({
  voxelSize: 0.01,
  blockSize: 8,
  channels: { value: 'float32' },
  maxBlocks: 4096,
});
const block = blocks.allocate(0, 0, 0);
blocks.voxel('value', [0.05, 0.05, 0.05]);   // nearest voxel
blocks.sample('value', [0.05, 0.05, 0.05]);  // trilinear across block borders

for (const step of traverseVoxels([0, 0, 0], [1, 0, 0], {
  voxelSize: 0.01,
  maxDistance: 1,
})) {
  step.voxel; // Amanatides–Woo DDA steps with tEnter / tExit
}

const volume = new TSDFVolume({ voxelSize: 0.01, truncation: 0.04, colors: true });
volume.integrate(depthRaster, camera, SE3.identity(), { color: colorRaster });
const prediction = volume.raycast(camera, SE3.identity(), { width: 640, height: 480 });
const cloud = volume.extractPoints();
const mesh = volume.extractMesh();            // TriangleMesh
```

`DenseVoxelGrid` stores one typed channel array of `uint8`, `uint16`, `float32`,
or `float64` per channel in `(z·Y + y)·X + x` order. Its `origin` is the world
position of voxel `(0,0,0)`'s centre. `VoxelBlockHash` stores contiguous `B³`
blocks (default `B = 8`) keyed by packed block coordinates, supports
`allocate`, `free`, `touch`, `evictOlderThan`, `blocksInBox`, sorted iteration,
and trilinear sampling across block borders. `TSDFVolume` integrates depth (and
optional colour) rasters into `tsdf`/`weight` (and `r`/`g`/`b`) channels using
running weighted averages, supports optional space carving and LRU block
eviction with `maxBlocks`, trilinear `sdf`/`gradient`, raycasting with block
skipping, zero-crossing point extraction, marching-cubes-style mesh extraction,
pruning, validation, and serialization.

Registration is provided by `RegistrationTarget`, `icp`, `projectiveIcp`, and
`alignPoints`; minimal relative pose is provided by `fivePointEssential`,
`sevenPointFundamental`, `decomposeEssential`, `selectPoseByCheirality`, and
`triangulate`.

## Registration

```ts
import { PointCloud, RegistrationTarget, icp, projectiveIcp, alignPoints } from 'ds-app/reconstruction';

const target = new RegistrationTarget(scanB, { estimateNormals: { k: 20 } });
const { pose, status, rmse, fitness } = icp(scanA, target, {
  maxCorrespondenceDistance: 0.05,
  trim: 0.9,
  robust: { kernel: 'huber', scale: 0.02 },
});

const model = volume.raycast(camera, lastPose, { width: 640, height: 480 });
const tracked = projectiveIcp(
  { depth: frameDepth, camera },
  { ...model, camera, pose: lastPose },
  { initial: lastPose },
).pose;
```

`RegistrationTarget` copies its cloud, optionally estimates PCA normals for
point-to-plane matching, and builds a reusable 3-D `KdTree`; `nearest` returns
the closest target index and squared distance with ties resolved by lower index.
`icp` chooses point-to-plane when the target has normals and point-to-point
otherwise. Point-to-point uses weighted Umeyama alignment; point-to-plane
accumulates and solves the 6 × 6 linearized normal equations with
`CholeskyFactorization`, reporting `degenerate` for singular configurations such
as a planar target. Both support maximum correspondence distance and normal-angle
rejection, trimming, Huber/Tukey/Cauchy robust kernels, reciprocal matching when
the source is also a `RegistrationTarget`, and coarse-to-fine `schedule` stages
that downsample the source and keep the shared target index. `projectiveIcp`
uses frame-to-model projective association over a Gaussian-style depth pyramid
(`levels`, default 3, `iterations` default `[10, 5, 4]`, finest last) and
returns the world-from-frame-camera pose. `alignPoints` performs weighted
Umeyama/Kabsch alignment with optional scale estimation and never returns a
reflection.

## Minimal pose solvers

```ts
import {
  decomposeEssential,
  fivePointEssential,
  selectPoseByCheirality,
  sevenPointFundamental,
  triangulate,
} from 'ds-app/reconstruction';

const { models: essentials } = fivePointEssential.solve({ a: raysA, b: raysB });
const { models: others } = fivePointEssential.solve(
  { a: raysA, b: raysB },
  undefined,
  { method: 'action-matrix', polish: true },
);
const { models: fundamentals } = sevenPointFundamental.solve({ a: pixelsA, b: pixelsB });

const candidates = decomposeEssential(essentials[0]);        // four SE3 candidates
const { pose, inFront } = selectPoseByCheirality(essentials[0], { a: raysA, b: raysB });
const { points, depths1, depths2 } = triangulate(pose, { a: raysA, b: raysB });
const midpoint = triangulate(pose, { a: raysA, b: raysB }, undefined, { method: 'midpoint' });
```

The solvers share the `MinimalSolver<M>` contract (`sampleSize`, `maxSolutions`,
and `solve(points, sample?)`). `a` and `b` hold interleaved `x, y` pairs;
calibrated solvers take normalized image coordinates whose homogeneous ray is
`[x, y, 1]`. `sample` selects correspondence indices (the first `sampleSize` are
used when omitted). `fivePointEssential` returns up to ten essential matrices
with Frobenius norm √2, using a Sturm-sequence degree-10 determinant root path
by default or a 10 × 10 action-matrix Schur path with `method: 'action-matrix'`;
`polish` defaults to `true`. `sevenPointFundamental` Hartley-normalizes its
seven inputs internally, solves the cubic determinant in closed form, and
returns one or three matrices in the input coordinates. `decomposeEssential`
returns four `SE3` candidates with unit translation, `selectPoseByCheirality`
picks the candidate with the most points in front of both cameras, and
`triangulate` returns `Float64Array` point and depth arrays via homogeneous DLT
(default) or ray midpoint. Points at infinity have infinite coordinates and
depths. Numerical failures are reported through `status` (`converged`,
`degenerate`, or `breakdown`) rather than thrown; malformed input throws
`TypeError` or `RangeError`.

## Meshes

```ts
import {
  DenseVoxelGrid,
  HalfEdgeMesh,
  TriangleMesh,
  marchingCubes,
  smoothMesh,
} from 'ds-app/reconstruction';

const grid = new DenseVoxelGrid({
  dimensions: [32, 32, 32],
  voxelSize: 0.05,
  channels: { sdf: 'float32' },
});
const mesh = marchingCubes(grid, { channel: 'sdf', isoLevel: 0 });

const half = mesh.toHalfEdge();             // HalfEdgeMesh, RangeError if non-manifold
half.flip(half.outgoing(0));                // after canFlip
const vertex = half.split(half.outgoing(0)); // inserts a vertex on an edge
half.collapse(half.outgoing(vertex));       // after canCollapse
half.compact();                             // remove tombstones; returns old→new vertex map

smoothMesh(half, { method: 'cotangent', lambda: 0.5, iterations: 3, implicit: true });
const rebuilt = half.toTriangleMesh();
```

`TriangleMesh` stores `Float32Array` positions, `Uint32Array` triangle indices,
and optional per-vertex normals and colours, with area or angle normal weighting,
quantized vertex welding, degenerate-face removal, connected components,
bounds, area, signed volume, rigid transforms, watertightness, A6
`EditableMesh` conversion, and JSON serialization.

`HalfEdgeMesh` builds explicit boundary half-edges from oriented triangles and
rejects non-manifold edges, inconsistent orientation, and non-manifold vertex
fans with a `RangeError` naming the offending edge or vertex. Live half-edges
are tombstoned by `flip`, `split`, and `collapse` until `compact()`.
`canCollapse` enforces the link condition and rejects normal fold-over;
`vertexRing` yields neighbours counter-clockwise; boundary vertices keep a
boundary half-edge as `outgoing(v)`.

`marchingCubes` extracts an oriented, welded, crack-free isosurface from a
`DenseVoxelGrid` channel or a `TSDFVolume`. Ambiguous faces use a consistent
canonical diagonal resolution, polygons are triangulated without chords lying
on cube faces, and triangle normals point from values below `isoLevel` toward
values above it. `smoothMesh` supports uniform and cotangent (mixed-Voronoi
area-normalized) Laplacians, explicit Jacobi steps, or implicit backward-Euler
steps solved per coordinate with Part 39 `SparseMatrix` and
`ConjugateGradient`, with optional boundary fixing.

## PinholeCamera

```ts
import { PinholeCamera } from 'ds-app/reconstruction';

const camera = new PinholeCamera(
  { fx: 525, fy: 525, cx: 319.5, cy: 239.5 },
  { width: 640, height: 480 },
);
const pixel = camera.project([0.2, -0.1, 2]);  // [u, v] or undefined when z <= 0
const point = camera.unproject(pixel![0], pixel![1], 2);
const ray = camera.ray(320, 240);              // unit direction
const half = camera.scaled(0.5);               // fx *= s, cx = (cx + 0.5)·s − 0.5
```

Cameras look along `+z`, with `x` right and `y` down. `matrix()` is the
row-major `K`; `inverseMatrix()` is `K⁻¹`; `normalize(x, y)` applies `K⁻¹` and
drops `z`. `scaled(s)` maps `f → s·f` and `c → (c + 0.5)·s − 0.5`, matching
the `Raster` pyramid convention. `contains(x, y)` requires a camera size and
tests half-open bounds `[0, width) × [0, height)`.

## PointCloud

```ts
import { PointCloud } from 'ds-app/reconstruction';
import { Raster, SE3 } from 'ds-app/vision';

const cloud = new PointCloud({
  normals: true,
  colors: true,
  attributes: ['intensity'],
});
cloud.push({
  position: [1, 2, 3],
  normal: [0, 1, 0],
  color: [200, 100, 50],
  attributes: { intensity: 0.5 },
});

const fromDepth = PointCloud.fromDepth(depthRaster, camera, {
  pose: SE3.identity(),
  color: colorRaster,
  stride: 2,
  minDepth: 0.2,
  maxDepth: 10,
});

const downsampled = cloud.voxelDownsample(0.05);          // centroid per voxel
downsampled.estimateNormals({ k: 10 });
downsampled.orientNormals({ mst: { k: 10 } });
const { cloud: clean } = downsampled.removeStatisticalOutliers({ k: 20, stdRatio: 2 });
```

Positions are `Float32Array` xyz triples, normals are `Float32Array` xyz
triples, colours are `Uint8Array` RGB triples, and each attribute is a
`Float32Array`. `positions`, `normals`, `colors`, and `attribute(name)` return
the live backing columns; `push` may grow and replace them, so previously
retained views are invalidated. `estimateNormals` writes normals in place and
returns `this`; degenerate neighbourhoods (fewer than three neighbours or
rank-deficient covariance) receive `[0, 0, 0]`. `orientNormals({ toward })`
flips normals toward a viewpoint; `orientNormals({ mst })` builds the symmetric
k-NN Riemannian graph with weight `1 − |n_i · n_j|`, takes its minimum spanning
tree, seeds the largest-`z` point of each component toward `+z`, and propagates
orientation along the tree. `voxelDownsample` groups points by
`floor(position / voxelSize)` and orders output voxels by ascending
`(vx, vy, vz)`. Outlier removal returns both the filtered cloud and the ascending
`Int32Array` of kept source indices.

`validate()` checks column types and lengths, finite positions and attributes,
unit normals (allowing zero as an unset normal), and the size/capacity invariant.

## PLY I/O

```ts
import { PointCloud, readPly, writePly } from 'ds-app/reconstruction';

const text = writePly(cloud, { format: 'ascii' });                // string
const binary = writePly(cloud, { format: 'binary_little_endian' }); // Uint8Array
const { cloud: restored } = readPly(binary);
```

The writer emits `vertex` elements with `float x y z`, optional
`float nx ny nz` when the geometry has normals, optional `uchar red green blue`
when it has colours, and for a `TriangleMesh` a `face` element with
`property list uchar int vertex_indices`. The reader accepts ASCII and binary
little-endian files, requires `x y z` on the `vertex` element, requires normal
and colour triples to be complete when present, ignores unrelated properties,
triangulates polygon faces by fan, returns both `cloud` and `mesh` when faces
are present, and throws `TypeError` for malformed headers, out-of-range face
indices, or truncated bodies.
