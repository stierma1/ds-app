# `ds-app/vision`

Part 41 vision data structures. The raster, filtering, window-query, scale
space, and feature layer is implemented:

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

## Planned Part 41 structures

`DescriptorIndex<T>` implementations, `VocabularyTree`, `CostVolume`,
`GridMaxFlow`, `GridMRF`, `HoughAccumulator`, `SO3`, `SE3`,
`BlockSparseMatrix`, and `SchurComplementSolver` remain proposed in
[`docs/api/41-vision.md`](../../docs/api/41-vision.md). The folded extensions
`FenwickTree2D`, `SparseTable2D`, `MonotonicWindow` /
`slidingExtremum1D` / `slidingExtremum2D`, and `FFTPlan2D` are implemented in
their home modules and re-exported here.
