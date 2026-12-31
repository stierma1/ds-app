# `ds-app/reconstruction`

Part 42 reconstruction data structures. The camera, point-cloud, point-cloud PLY,
and voxel-volume layer is implemented:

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
  with `x y z`, optional `nx ny nz`, and optional `red green blue`; faces in
  input files are skipped for now.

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

The remaining Part 42 pieces (`HalfEdgeMesh`, dense-grid `marchingCubes`,
smoothing, registration, and the minimal pose solvers) are planned.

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
`float nx ny nz` when the cloud has normals, and optional `uchar red green blue`
when it has colours. The reader accepts ASCII and binary little-endian files,
requires `x y z` on the `vertex` element, requires normal and colour triples to
be complete when present, ignores unrelated properties, skips non-vertex
elements such as faces, and throws `TypeError` for malformed headers or
truncated bodies.
