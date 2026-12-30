# `ds-app/vision`

Part 41 vision data structures. The raster, filtering, window-query, scale
space, feature, and descriptor layer is implemented:

- `Raster` — a typed, strided, multi-channel 2-D pixel buffer. A raster is a
  typed array plus an offset, row stride, pixel stride, and channel stride. The
  constructor is interleaved and row-major; `view` and `channel` return
  zero-copy views with the same backing storage. Coordinates are `(x, y)` with
  `(0, 0)` at the top-left and pixel centres at integer coordinates.
- `SeparableKernel` — an odd-length horizontal and vertical tap pair with
  `gaussian`, `gaussianDerivative`, `box`, `sobel`, and `scharr` factories. Its
  `apply` performs correlated separable filtering in `Float64` accumulation,
  accepting a border mode and an optional output raster that may alias the
  source.
- `ScaleSpacePyramid` — octaves of incrementally blurred `float32` levels with
  a difference-of-Gaussians stack, absolute and relative σ helpers, coordinate
  maps, and nearest-level lookup.
- `KeypointSet` — columnar keypoint storage with top-K, grid, adaptive (ANMS),
  and radius suppression.
- `DescriptorMatrix` and `BinaryDescriptorSet` — row-major `Float32` descriptors
  with L2/L1/RootSIFT normalization and distances, and packed 32-bit-word
  binary descriptors with Hamming distance.
- `describeKeypoints` — assigns orientations to unoriented keypoints and
  computes SIFT or RootSIFT 128-D float descriptors or BRIEF/ORB binary
  descriptors on the matching `ScaleSpacePyramid` levels.
- `LinearDescriptorIndex`, `RandomizedKdForest`, `HNSWIndex`, `IVFPQIndex`, and
  `MultiIndexHash` — the `DescriptorIndex<T>` family with insertion ids,
  tombstones, exact/approximate k-NN and radius search, budgets, statistics,
  validation, and JSON serialization.
- `VocabularyTree` — a hierarchical k-means (or k-majority) codebook with a
  tf-idf inverted file for image retrieval and query scoring.

## Raster

```ts
import { Raster } from 'ds-app/vision';

const image = Raster.from(4, 4, Array.from({ length: 16 }, (_, i) => i), {
  type: 'float32',
});
const crop = image.view(1, 1, 2, 2); // zero-copy
crop.set(0, 0, 99);
image.get(1, 1);                     // 99
image.sample(1.5, 1.5, 0, { interpolation: 'bilinear', border: 'reflect101' });
```

Layout invariant: a pixel is stored at

`data[offset + y * rowStride + x * pixelStride + channel * channelStride]`.

A fresh raster has `pixelStride = channels`, `channelStride = 1`,
`rowStride = width * channels`, and `offset = 0`. Integer `set` rejects
non-integers and out-of-range values with `RangeError`; `convert` is the
saturating, round-half-to-even path. Float rasters reject non-finite values on
construction and `set`. Border modes are `constant`, `clamp`, `reflect`,
`reflect101` (default), and `wrap`. `validate()` checks the layout and, for
float rasters, finiteness. `serialize()` emits the compact row-major values, so
views serialize as standalone rasters.

## SeparableKernel

```ts
import { Raster, SeparableKernel } from 'ds-app/vision';

const blur = SeparableKernel.gaussian(1.6);
const dx = SeparableKernel.gaussianDerivative(1.6, 1, 'x');
const edges = SeparableKernel.scharr('x').apply(blur.apply(image), {
  border: 'reflect101',
});
```

`apply` correlates with `horizontal` along `x` and then `vertical` along `y`
per channel, without flipping the kernel. Cost is `O(N · c · (k_x + k_y))`.
Gaussian taps are normalized to sum to 1; derivative taps sum to 0. Even or
empty tap arrays throw `RangeError`. Output defaults to `float32` with the same
shape; `out` may alias the source.

## SummedAreaTable

```ts
import { Raster, SummedAreaTable } from 'ds-app/vision';

const image = Raster.from(3, 3, [1, 2, 3, 4, 5, 6, 7, 8, 9], { type: 'float64' });
const sat = new SummedAreaTable(image, { squared: true });
sat.sum(0, 0, 1, 1);       // 12 in O(1)
sat.mean(0, 0, 2, 2);      // 5
sat.variance(0, 0, 2, 2);  // population variance in O(1)
sat.boxFilter(1, 1, { border: 'clamp' });
```

`SummedAreaTable` builds a zero-guarded `Float64Array` integral image, plus a
second table when `squared: true`. Inclusive box queries are clamped to the
image; empty intersections return `0` from `sum` and throw `RangeError` from
`mean` and `variance`. `sumSquares` and `variance` throw `UnsupportedError`
without `squared: true`. `boxFilter` computes the centered `(2r_x + 1) × (2r_y
+ 1)` mean for every pixel in `O(N)` time: `'constant'` and `'clamp'` modes are
evaluated directly from the table, and the reflection and wrap modes use a
padded table. Serialization stores the selected source channel and rebuilds the
table; `validate()` recomputes it and compares entry by entry.

## ScaleSpacePyramid and features

```ts
import {
  Raster, ScaleSpacePyramid, KeypointSet, DescriptorMatrix, BinaryDescriptorSet,
} from 'ds-app/vision';

const pyramid = new ScaleSpacePyramid(image, { scalesPerOctave: 3 });
pyramid.level(0, 1);              // float32 Gaussian level
pyramid.dog(0, 0);                // level(0, 1) − level(0, 0)
pyramid.sigma(1, 2);              // absolute σ in input pixels
pyramid.toImage(1, 10, 20);       // octave → input coordinates

const keypoints = new KeypointSet();
keypoints.push({
  x: 12, y: 8, scale: 1.6, orientation: 0, response: 5, octave: 0, layer: 1,
});
keypoints.topK(10);
keypoints.gridSuppress(16, 1);
keypoints.adaptiveSuppress(50);
keypoints.radiusSuppress(4);

const descriptors = new DescriptorMatrix(128);
descriptors.push(Array.from({ length: 128 }, () => 0));
descriptors.normalize('root');
descriptors.distance(0, descriptors, 0);

const binary = new BinaryDescriptorSet(256);
binary.push(new Uint32Array(8));
binary.hamming(0, new Uint32Array(8));
```

`ScaleSpacePyramid` converts the source to one-channel `float32` (gray for
multi-channel input) and optionally doubles it with bilinear interpolation.
Octave 0 level 0 is blurred to `sigma0` accounting for `assumedBlur`; later
levels use incremental Gaussian blurs so their variance adds up to the claimed
relative σ, and each later octave starts from level `scalesPerOctave`
downsampled by two. `dog` throws `UnsupportedError` when the DoG stack is
disabled. Serialization stores the source raster and options and rebuilds the
pyramid; `validate()` checks shapes, σ bookkeeping, and sampled DoG identities.

`KeypointSet` columns are `Float32Array` (with `Int16Array` octave and layer
columns) and grow by doubling, invalidating previously read column references.
Suppression results are `Int32Array` indices in descending response order, with
ties broken by lower index. `DescriptorMatrix` rejects non-finite components and
`BinaryDescriptorSet` uses LSB-first bit packing within each unsigned 32-bit
word.

## describeKeypoints

```ts
import { describeKeypoints, KeypointSet, Raster } from 'ds-app/vision';

const keypoints = new KeypointSet();
keypoints.push({
  x: 64, y: 48, scale: 1.6, orientation: Number.NaN,
  response: 9, octave: 0, layer: 1,
});

const sift = describeKeypoints(image, keypoints, { kind: 'sift' });
sift.keypoints;   // oriented copies, matching descriptor rows
sift.descriptors; // DescriptorMatrix with 128 columns

const brief = describeKeypoints(image, keypoints, {
  kind: 'brief', seed: 7, bits: 256,
});
brief.descriptors; // BinaryDescriptorSet with eight words per row

const orb = describeKeypoints(image, keypoints, { kind: 'orb' });
orb.descriptors;   // oriented rBRIEF, 256 bits (eight words) per row
```

`describeKeypoints` uses the supplied `pyramid` or builds one from `image`
(with `pyramidOptions` when given). Each keypoint is mapped into its
`(octave, layer)` level and described at `scale / octaveScale(octave)` level
pixels. Finite orientations are kept; a NaN orientation is replaced by the
effective orientations from a smoothed 36-bin gradient histogram, and every
peak at least 80% of the maximum produces an oriented copy. SIFT descriptors
use a `4 × 4` grid of 8-bin orientation histograms (configurable with
`gridSize`, `bins`, and `magnification`), L2 normalization, clipping at `clip`
(default `0.2`), and renormalization; `rootsift` then applies L1 normalization
and square root. BRIEF uses `bits` seeded Gaussian point pairs over a
`patchSize` level-pixel patch rotated by the keypoint orientation, with bit
order matching `BinaryDescriptorSet`. ORB uses the same oriented patch with a
fixed 256-pair rBRIEF pattern (`seed` is ignored; `bits` may change the count
in multiples of 32). Returned keypoints and descriptor rows are aligned in
index order.

## Descriptor indexes

```ts
import {
  DescriptorMatrix, LinearDescriptorIndex, RandomizedKdForest,
  HNSWIndex, IVFPQIndex, MultiIndexHash, VocabularyTree,
} from 'ds-app/vision';

const linear = new LinearDescriptorIndex<number>({ dimensions: 128, metric: 'l2' });
linear.build(descriptors);                       // value defaults to row index
linear.knn(query, { k: 2, maxDistance: 1.5 });   // exact, sorted by (distance, index)
linear.radius(query, 0.8);

const ann = new HNSWIndex<number>({ dimensions: 128, metric: 'l2', seed: 7 });
ann.build(descriptors, values);
ann.knn(query, { k: 10, budget: 128 });          // budget overrides efSearch
ann.exact;                                        // false
HNSWIndex.deserialize(ann.serialize());

const binary = new MultiIndexHash<number>({ bits: 256, substrings: 16 });
binary.build(binaryDescriptors);
binary.knn(binaryQuery, { k: 5 });                // always exact Hamming

const tree = new VocabularyTree<string>({ branching: 8, depth: 4, metric: 'l2' });
tree.train(trainingDescriptors);
tree.addImage('frame-0', frameDescriptors);
tree.query(queryDescriptors, 5);
```

All indexes use dense monotonic insertion ids (`delete(id)` tombstones and never
reuses them), skip deleted ids, serialize with the core `{ type, version: 1 }`
envelope, and validate their internal invariants. `RandomizedKdForest` becomes
exact with `checks: Infinity` (or `budget: Infinity`), `IVFPQIndex` needs
`train(sample)` before `build`/queries and is exact with `nprobe = nlist` and
`rerank: Infinity`, and `HNSWIndex` is approximate (large `efSearch`/budget is
tested exact on conformance sets).

## Planned Part 41 structures

`CostVolume`, `GridMaxFlow`, `GridMRF`, `HoughAccumulator`, `SO3`, `SE3`,
`BlockSparseMatrix`, and `SchurComplementSolver` remain proposed in
[`docs/api/41-vision.md`](../../docs/api/41-vision.md). The folded extensions
`FenwickTree2D`, `SparseTable2D`, `MonotonicWindow` /
`slidingExtremum1D` / `slidingExtremum2D`, and `FFTPlan2D` are implemented in
their home modules and re-exported here.
