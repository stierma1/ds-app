# Part 41 — Vision: rasters, scale space, descriptors, and stereo structures

**Module:** `ds-app/vision` · **Source:** `src/vision/` · **Status:**
implemented: `Raster`, `SeparableKernel`, `SummedAreaTable`,
`ScaleSpacePyramid`, `KeypointSet`, `DescriptorMatrix`, `BinaryDescriptorSet`,
`describeKeypoints`, `LinearDescriptorIndex`, `RandomizedKdForest`, `HNSWIndex`,
`IVFPQIndex`, `MultiIndexHash`, `VocabularyTree`, `CostVolume`, `GridMaxFlow`,
`GridMRF`, `HoughAccumulator`, `SO3`, `SE3`, `BlockSparseMatrix`, and
`SchurComplementSolver`, along with the folded extensions below (see
[`docs/proposals/41-vision.md`](../proposals/41-vision.md) for the design and
delivery order)

## Scope

- raster layer: `Raster`, `SeparableKernel`;
- window queries: `SummedAreaTable`, plus the extensions `FenwickTree2D`,
  `SparseTable2D`, `MonotonicWindow`, and `slidingExtremum2D`;
- spectral: the extension `FFTPlan2D`;
- scale space: `ScaleSpacePyramid`;
- features: `KeypointSet`, `DescriptorMatrix`, `BinaryDescriptorSet`, and
  `describeKeypoints` (orientation assignment plus SIFT/RootSIFT, BRIEF, and
  ORB descriptor extraction);
- descriptor indexes: the `DescriptorIndex<T>` contract with
  `LinearDescriptorIndex`, `RandomizedKdForest`, `HNSWIndex`, `IVFPQIndex`, and
  `MultiIndexHash`; plus `VocabularyTree`;
- stereo and grid optimization: `CostVolume`, `GridMaxFlow`, `GridMRF`,
  `HoughAccumulator`;
- geometry and optimization: `SO3`, `SE3`, `BlockSparseMatrix`,
  `SchurComplementSolver`.

Pipelines (DoG detection, census transforms, RANSAC, rectification, SGM, and
bundle adjustment) are specified by
[A18](../applications/A18-stereo-feature-matching.md), and ranked image matching
and retrieval by [A19](../applications/A19-image-matching.md), not here. Part 41
owns the descriptor-extraction building block (`describeKeypoints`) that both
applications reuse.
Point clouds, voxel volumes, meshes, ICP, triangulation, and the minimal pose
solvers are in [Part 42](./42-reconstruction.md).

Symbols used in complexity tables:

| Symbol | Meaning |
|--------|---------|
| `W`, `H` | Raster width and height in pixels |
| `c` | Channels per pixel |
| `N` | `W·H` (pixels) |
| `r`, `k_x`, `k_y` | Kernel radius; kernel widths |
| `D` | Number of disparities in a cost volume |
| `L` | Number of labels in an MRF |
| `n` | Stored keypoints, descriptors, or images |
| `d` | Descriptor dimension (floats) or length in bits (binary) |
| `k` | Results requested |
| `w` | Machine word size (32) |

## Common rules

```ts
import type { RandomSource, Serializable } from 'ds-app/core';

export type PixelType =
  | 'uint8' | 'uint16' | 'int16' | 'int32' | 'float32' | 'float64';

export type PixelArray =
  | Uint8Array | Uint16Array | Int16Array | Int32Array
  | Float32Array | Float64Array;

export type BorderMode =
  | 'constant'    // value outside is `borderValue` (default 0)
  | 'clamp'       // aaaa|abcd|dddd
  | 'reflect'     // dcba|abcd|dcba
  | 'reflect101'  // dcb|abcd|cba   (default)
  | 'wrap';       // abcd|abcd|abcd

export interface BorderOptions {
  border?: BorderMode;
  borderValue?: number;
}

export type Interpolation = 'nearest' | 'bilinear' | 'bicubic';
```

- **Coordinates.** `x` is the column and `y` is the row, both zero-based; `(0, 0)`
  is the top-left pixel. Pixel centres sit at integer coordinates, so
  `sample(0.5, 0, …)` is halfway between the first two pixels of row 0.
  Accessors take `(x, y)` in that order everywhere in this part.
- **Validation.** Integer coordinates and sizes must be integers
  (`TypeError` otherwise) and in range (`RangeError` otherwise). Out-of-range
  coordinates are allowed only by operations that take a `BorderMode`.
  Floating-point inputs must be finite unless a member says otherwise.
- **Fixed-shape structures are not `Container`s.** `Raster`,
  `SummedAreaTable`, `FenwickTree2D`, `SparseTable2D`, `FFTPlan2D`,
  `SeparableKernel`, `ScaleSpacePyramid`, `CostVolume`, `GridMaxFlow`,
  `GridMRF`, `HoughAccumulator`, `BlockSparseMatrix`, `SO3`, and `SE3` follow the
  Part 39 matrix convention: they implement `Serializable`, a static
  `deserialize`, and `validate(): true | string`, but not `size`, iteration, or
  `clear()`. This is a documented deviation from the
  [common contract](./00-common-contract.md#container).
- **Containers.** `KeypointSet`, `DescriptorMatrix`, `BinaryDescriptorSet`,
  every `DescriptorIndex`, and `VocabularyTree` hold a variable number of items
  and extend `ContainerBase`, with the usual `size`, iteration, `clear()`,
  `toArray()`, and `validate()` semantics.
- **Randomness.** Every randomized build takes `seed?: number` or
  `random?: RandomSource` (from `ds-app/core`). For a fixed seed, insertion
  order, and input, every result in this part is deterministic.
- **Ownership.** Constructors copy array inputs unless the option
  `copy: false` is given. In that case the structure adopts the caller's typed
  array, and the caller must not resize or reuse it. Views share storage with
  their parent, and mutating either one is visible through both.

## Raster

```ts
export interface RasterOptions extends BorderOptions {
  width: number;
  height: number;
  channels?: number;          // default 1, at most 4096
  type?: PixelType;           // default 'float32'
  data?: ArrayLike<number> | PixelArray;
  copy?: boolean;             // default true
}

export class Raster implements Serializable {
  constructor(options: RasterOptions);
  static from(width: number, height: number, data: ArrayLike<number>,
              options?: Omit<RasterOptions, 'width' | 'height' | 'data'>): Raster;
  static zeros(width: number, height: number,
               options?: { channels?: number; type?: PixelType }): Raster;

  readonly width: number;
  readonly height: number;
  readonly channels: number;
  readonly type: PixelType;
  readonly data: PixelArray;      // backing storage, shared with views
  readonly offset: number;        // index of (0, 0, channel 0) in data
  readonly rowStride: number;     // elements between (x, y) and (x, y + 1)
  readonly pixelStride: number;   // elements between (x, y) and (x + 1, y)
  readonly channelStride: number; // elements between channel c and c + 1 (1 unless a channel view)

  index(x: number, y: number, channel?: number): number;
  get(x: number, y: number, channel?: number): number;
  set(x: number, y: number, value: number, channel?: number): this;
  at(x: number, y: number, channel?: number, options?: BorderOptions): number;
  sample(x: number, y: number, channel?: number,
         options?: BorderOptions & { interpolation?: Interpolation }): number;

  view(x: number, y: number, width: number, height: number): Raster;
  channel(channel: number): Raster;
  isContiguous(): boolean;

  clone(): Raster;                                   // compact copy
  convert(type: PixelType, options?: { scale?: number; shift?: number }): Raster;
  toGray(weights?: readonly number[]): Raster;      // default ITU-R BT.601
  fill(value: number, channel?: number): this;
  copyFrom(source: Raster): this;                    // same shape required
  resize(width: number, height: number,
         options?: BorderOptions & { interpolation?: Interpolation | 'area' }): Raster;
  downsample2(): Raster;                             // every second pixel
  upsample2(options?: { interpolation?: Interpolation }): Raster;

  validate(): true | string;
  serialize(): string;
  static deserialize(json: unknown): Raster;
}
```

| Operation | Cost |
|-----------|------|
| `get`, `set`, `index`, `at` | O(1) |
| `sample` | O(1) (1 tap for nearest, 4 for bilinear, 16 for bicubic) |
| `view`, `channel` | O(1); no copy |
| `clone`, `convert`, `toGray`, `fill`, `copyFrom` | O(N·c) |
| `resize` | O(W'·H'·c) for point interpolations; O(N·c) for `'area'` |
| `downsample2`, `upsample2` | O(output pixels · c) |
| `validate` | O(1) for layout; O(N·c) when checking float finiteness |
| `serialize` | O(N·c) |

Semantics:

- Layout. A pixel value is stored at
  `data[offset + y·rowStride + x·pixelStride + c·channelStride]`. A freshly
  constructed raster is interleaved and row-major:
  `pixelStride = channels`, `channelStride = 1`, `rowStride = width·channels`,
  `offset = 0`. `channel(c)` returns a 1-channel view with the same strides and
  `offset + c`.
- `set` on an integer type throws `RangeError` for a non-integer value or a
  value outside the type's range. It never saturates silently. `convert`
  computes `value·scale + shift` (defaults 1 and 0), then rounds half to even
  and saturates to the target range. That is the only saturating path.
- Float rasters reject `NaN` and `±Infinity` on `set` and construction.
- `sample` uses separable cubic convolution with `a = −0.5` (Keys) for
  `'bicubic'`. Taps outside the raster are resolved by the border mode.
- `resize(…, { interpolation: 'area' })` is only allowed for downsizing. It
  averages the exact source area covered by each target pixel.
- `serialize()` emits `{ type: 'Raster', version: 1, width, height, channels,
  pixelType, values }`. `values` is the compact row-major interleaved sequence,
  so views serialize as standalone rasters. `deserialize` checks the length
  against `width·height·channels` and the value range of `pixelType`.
- `validate()` checks that every addressed index lies inside `data`, that
  strides are positive integers, and (for float types) that values are finite.

## SeparableKernel

```ts
export class SeparableKernel implements Serializable {
  constructor(horizontal: ArrayLike<number>, vertical?: ArrayLike<number>);
  static gaussian(sigma: number, options?: { truncate?: number }): SeparableKernel; // radius ceil(truncate·σ), truncate default 4
  static gaussianDerivative(sigma: number, order: 1 | 2, axis: 'x' | 'y'): SeparableKernel;
  static box(width: number, height?: number): SeparableKernel;
  static sobel(axis: 'x' | 'y'): SeparableKernel;
  static scharr(axis: 'x' | 'y'): SeparableKernel;

  readonly horizontal: Float64Array;   // odd length, centre at length >> 1
  readonly vertical: Float64Array;
  apply(source: Raster, options?: BorderOptions & { out?: Raster; type?: PixelType }): Raster;
  validate(): true | string;
  serialize(): string;
  static deserialize(json: unknown): SeparableKernel;
}
```

`apply` correlates (it does not flip the kernel) with `horizontal` along `x`,
then with `vertical` along `y`, per channel, accumulating in `Float64`. Cost:
O(N·c·(k_x + k_y)). Output defaults to a `float32` raster of the same shape, and
`out` may alias `source`. Gaussian taps are normalized to sum to 1; derivative
taps sum to 0. Even-length or empty kernels throw `RangeError`.

## SummedAreaTable

```ts
export class SummedAreaTable implements Serializable {
  constructor(source: Raster, options?: { channel?: number; squared?: boolean });
  readonly width: number;
  readonly height: number;
  readonly hasSquared: boolean;

  sum(x0: number, y0: number, x1: number, y1: number): number;   // inclusive box
  mean(x0: number, y0: number, x1: number, y1: number): number;
  sumSquares(x0: number, y0: number, x1: number, y1: number): number;
  variance(x0: number, y0: number, x1: number, y1: number): number;
  boxFilter(radiusX: number, radiusY?: number, options?: BorderOptions): Raster;

  validate(): true | string;
  serialize(): string;
  static deserialize(json: unknown): SummedAreaTable;
}
```

| Operation | Cost | Space |
|-----------|------|-------|
| Build | O(N) | O(N) `Float64Array` with a zero guard row and column; ×2 with `squared` |
| `sum`, `mean`, `sumSquares`, `variance` | O(1) | — |
| `boxFilter` | O(N) for any radius | O(N) output |

- Boxes are inclusive `[x0, x1] × [y0, y1]`, clamped to the image. An empty
  intersection returns sum `0`, and `mean`/`variance` throw `RangeError` for
  it.
- `sumSquares` and `variance` throw `UnsupportedError` unless
  `squared: true`. `variance` is the population variance, clamped at `0` to
  absorb cancellation.
- `boxFilter` handles out-of-image windows according to the border mode.
  `'constant'` and `'clamp'` are evaluated exactly from the table, and the other
  modes fall back to building a padded table.
- Serialization stores the source values and rebuilds the table.
  `validate()` recomputes the table in O(N) and compares.

## Extensions to existing parts

These four structures live in the modules named below, which follow the
proposal's [placement rule](../proposals/41-vision.md#placement). They are
implemented in those modules and will be re-exported from `ds-app/vision`.

### FenwickTree2D — `ds-app/interval-trees` (Part 17)

```ts
export interface FenwickTree2DOptions<T> {
  width: number;
  height: number;
  zero?: T;                         // default 0
  add?: (a: T, b: T) => T;          // default numeric +
  subtract?: (a: T, b: T) => T;     // required for range queries on custom groups
}

export class FenwickTree2D<T = number> implements Serializable {
  constructor(options: FenwickTree2DOptions<T>);
  static from(source: Raster, channel?: number): FenwickTree2D<number>;
  readonly width: number;
  readonly height: number;
  update(x: number, y: number, delta: T): void;
  set(x: number, y: number, value: T): void;
  get(x: number, y: number): T;
  prefix(x: number, y: number): T;                              // [0,x] × [0,y]
  rangeSum(x0: number, y0: number, x1: number, y1: number): T;  // inclusive
  validate(): true | string;
  serialize(): string;
  static deserialize<T>(json: unknown, options?: Pick<FenwickTree2DOptions<T>, 'add' | 'subtract'>): FenwickTree2D<T>;
}
```

| Operation | Cost |
|-----------|------|
| Build (`from`) | O(N) |
| `update`, `prefix` | O(log W · log H) |
| `set`, `get`, `rangeSum` | O(log W · log H) (`get` and `set` use four prefix queries) |
| Space | O(N) |

The group contract matches the 1-D Part 17 `FenwickTree`: `add` must be
associative and commutative with identity `zero`. `rangeSum`, `get`, and `set`
throw `UnsupportedError` without `subtract`.

### SparseTable2D — `ds-app/interval-trees` (Part 17)

```ts
export class SparseTable2D implements Serializable {
  constructor(source: Raster, options?: { channel?: number; operation?: 'min' | 'max' });
  readonly operation: 'min' | 'max';
  query(x0: number, y0: number, x1: number, y1: number): number;        // inclusive
  argQuery(x0: number, y0: number, x1: number, y1: number): [x: number, y: number];
  validate(): true | string;
  serialize(): string;
  static deserialize(json: unknown): SparseTable2D;
}
```

Build O(N · ⌈log₂W⌉ · ⌈log₂H⌉) time and space. `query` and `argQuery` are
O(1), using four overlapping power-of-two blocks. `argQuery` breaks ties by
smallest `y`, then smallest `x`. This structure is static: rebuild it after the
source changes. Rasters larger than 2²⁴ pixels throw `RangeError`, because of
the space cost.

### MonotonicWindow and slidingExtremum2D — `ds-app/lists` (Part 1)

```ts
export class MonotonicWindow<T = number> implements Serializable {
  constructor(options: { capacity: number; operation?: 'min' | 'max'; compare?: Comparator<T> });
  readonly capacity: number;     // window length
  readonly length: number;       // values currently in the window, ≤ capacity
  push(value: T): T;             // returns the current extremum
  extremum(): T | undefined;
  argExtremum(): number | undefined;   // stream index of the extremum
  clear(): void;
  validate(): true | string;
  serialize(): string;
  static deserialize<T>(json: unknown, compare?: Comparator<T>): MonotonicWindow<T>;
}

export function slidingExtremum1D(
  values: ArrayLike<number>, window: number, operation: 'min' | 'max',
  options?: BorderOptions & { out?: Float64Array },
): Float64Array;

export function slidingExtremum2D(
  source: Raster, windowX: number, windowY: number, operation: 'min' | 'max',
  options?: BorderOptions & { out?: Raster },
): Raster;
```

- `MonotonicWindow` stores `(index, value)` pairs in a Part 1 `ArrayDeque`, in
  strictly monotone order. `push` is amortized O(1) and worst-case O(capacity);
  space is O(capacity). Ties keep the most recent index, so `argExtremum` is the
  latest position of the extremum.
- `slidingExtremum1D` uses van Herk / Gil–Werman. Its cost is O(n) and at most
  three comparisons per element, whatever the window size. The window is
  centred: an odd `window` covers `[i − ⌊w/2⌋, i + ⌊w/2⌋]`, and an even one
  covers `[i − w/2, i + w/2 − 1]`. Out-of-range taps follow the border mode,
  where `'constant'` uses `borderValue` (default `+∞` for min and `−∞` for max,
  the identity choice).
- `slidingExtremum2D` applies the 1-D pass to rows and then columns, per
  channel. Its cost is O(N·c), whatever the window size. With `'max'` this is
  greyscale dilation by a rectangle, and with `'min'` it is erosion.

### FFTPlan2D — `ds-app/numeric` (Part 39)

```ts
export class FFTPlan2D implements Serializable {
  constructor(width: number, height: number, options?: { normalization?: 'backward' | 'ortho' | 'forward' });
  static forConvolution(image: Raster, kernel: Raster): FFTPlan2D;   // size ≥ image + kernel − 1 per axis
  readonly width: number;
  readonly height: number;
  forward(real: Float64Array, imag?: Float64Array, out?: { real: Float64Array; imag: Float64Array }):
    { real: Float64Array; imag: Float64Array };
  inverse(real: Float64Array, imag: Float64Array, out?: { real: Float64Array; imag: Float64Array }):
    { real: Float64Array; imag: Float64Array };
  forwardRaster(source: Raster, channel?: number): { real: Float64Array; imag: Float64Array };
  convolve(image: Raster, kernel: Raster, options?: { mode?: 'full' | 'same' | 'valid'; channel?: number }): Raster;
  correlate(image: Raster, template: Raster, options?: { mode?: 'full' | 'same' | 'valid'; normalized?: boolean; channel?: number }): Raster;
  phaseCorrelate(a: Raster, b: Raster): { dx: number; dy: number; peak: number };
  validate(): true | string;
  serialize(): string;
  static deserialize(json: unknown): FFTPlan2D;
}
```

- Arrays are row-major `width × height`. The transform applies a Part 39
  `FFTPlan` of length `width` to every row and of length `height` to every column.
  Any size is supported, through mixed radix and Bluestein. Cost:
  O(N log N); space O(N) scratch plus the two 1-D plans.
- Normalization names and scaling are identical to Part 39 `FFTPlan`.
- `convolve` and `correlate` require that the plan size is at least
  `image + kernel − 1` in each axis for `'full'`, and throw `RangeError`
  otherwise. Use a plan from `FFTPlan2D.forConvolution(image, kernel)`.
  `correlate(…, { normalized: true })` computes zero-mean normalized
  cross-correlation, with the local statistics taken from a `SummedAreaTable`.
- `phaseCorrelate` returns the integer peak of the normalized cross-power
  spectrum with parabolic sub-pixel refinement. Shifts are wrapped into
  `(−W/2, W/2]` and `(−H/2, H/2]`.
- Serialization stores size and options only, like `FFTPlan`.

## ScaleSpacePyramid

```ts
export interface ScaleSpaceOptions {
  octaves?: number;          // default: floor(log2(min(W, H))) − 3, at least 1
  scalesPerOctave?: number;  // s, default 3
  sigma0?: number;           // base blur of level 0 in its own octave, default 1.6
  assumedBlur?: number;      // blur already present in the input, default 0.5
  upsampleFirst?: boolean;   // double the input before octave 0, default true
  border?: BorderMode;       // default 'reflect101'
  dog?: boolean;             // build the DoG stack, default true
}

export class ScaleSpacePyramid implements Serializable {
  constructor(source: Raster, options?: ScaleSpaceOptions);
  readonly octaves: number;
  readonly scalesPerOctave: number;
  readonly levelsPerOctave: number;   // s + 3
  readonly dogLevelsPerOctave: number; // s + 2
  readonly baseScale: number;          // 0.5 when upsampled, 1 otherwise

  level(octave: number, index: number): Raster;     // Gaussian level, float32
  dog(octave: number, index: number): Raster;       // level(o, i+1) − level(o, i)
  sigma(octave: number, index: number): number;     // absolute σ in input-pixel units
  relativeSigma(index: number): number;             // σ within the octave
  octaveScale(octave: number): number;              // input pixels per octave pixel
  toImage(octave: number, x: number, y: number): [number, number];
  fromImage(octave: number, x: number, y: number): [number, number];
  nearestLevel(sigma: number): { octave: number; index: number };

  validate(): true | string;
  serialize(): string;
  static deserialize(json: unknown): ScaleSpacePyramid;
}
```

| Operation | Cost |
|-----------|------|
| Build | O(N_0 · Σ_levels k) ≈ O(N · s · σ₀) × 4/3; ×4 again when `upsampleFirst` |
| `level`, `dog`, `sigma`, coordinate maps | O(1) |
| Space | (s + 3 + s + 2) float32 levels per octave, about 4/3·(2s + 5)·N_0 floats in total |

- `N_0` is the pixel count of octave 0 (`4N` when upsampled). The source is
  converted to 1-channel `float32` (with `toGray` for multi-channel input).
- Level `i` of octave `o` has relative blur `σ₀·2^{i/s}` and absolute blur
  `σ₀·2^{o + i/s}·baseScale`. Each level is produced from the previous one by
  an incremental Gaussian with `σ_inc = √(σ_i² − σ_{i−1}²)`. Octave `o + 1` starts
  from `level(o, s)` downsampled by 2, which has exactly twice `σ₀`.
- `toImage(o, x, y)` maps octave pixel centres to input coordinates as
  `((x + 0.5)·octaveScale(o) − 0.5, …)`. `fromImage` is its inverse.
- With `dog: false`, `dog` throws `UnsupportedError`, and `dogLevelsPerOctave`
  is still reported.
- Serialization stores the source raster and options and rebuilds the levels.
  `validate()` checks level shapes, σ bookkeeping, and DoG identity on a
  sampled subset of pixels.

## Keypoints and descriptors

```ts
export interface Keypoint {
  x: number; y: number;        // input-image coordinates
  scale: number;               // absolute σ (detector-defined)
  orientation: number;         // radians in [−π, π); NaN if unoriented
  response: number;            // detector score, larger is stronger
  octave: number; layer: number;
}

export class KeypointSet extends ContainerBase<Keypoint> {
  constructor(options?: { capacity?: number });
  readonly x: Float32Array; readonly y: Float32Array;          // live columns, length ≥ size
  readonly scale: Float32Array; readonly orientation: Float32Array;
  readonly response: Float32Array;
  readonly octave: Int16Array; readonly layer: Int16Array;

  push(keypoint: Keypoint): number;           // returns its index
  get(index: number): Keypoint;
  set(index: number, keypoint: Keypoint): void;
  select(indices: ArrayLike<number>): KeypointSet;            // keeps order given
  topK(k: number): Int32Array;                                 // indices, descending response
  gridSuppress(cellSize: number, perCell: number): Int32Array; // strongest per cell
  adaptiveSuppress(k: number, robustness?: number): Int32Array;// ANMS, robustness default 0.9
  radiusSuppress(radius: number): Int32Array;                  // greedy NMS by response
}

export class DescriptorMatrix extends ContainerBase<Float32Array> {
  constructor(dimensions: number, options?: { capacity?: number; data?: Float32Array; copy?: boolean });
  readonly dimensions: number;
  readonly data: Float32Array;                // row-major, length ≥ size·dimensions
  row(index: number): Float32Array;           // subarray view
  push(descriptor: ArrayLike<number>): number;
  normalize(norm?: 'l2' | 'l1' | 'root'): this; // 'root' = RootSIFT (L1, then √)
  distance(i: number, other: DescriptorMatrix | ArrayLike<number>, j?: number,
           metric?: 'l2' | 'l2squared' | 'cosine'): number;
  select(indices: ArrayLike<number>): DescriptorMatrix;
}

export class BinaryDescriptorSet extends ContainerBase<Uint32Array> {
  constructor(bits: number, options?: { capacity?: number; data?: Uint32Array; copy?: boolean });
  readonly bits: number;                      // multiple of 32
  readonly wordsPerDescriptor: number;        // bits / 32
  readonly data: Uint32Array;
  row(index: number): Uint32Array;
  push(descriptor: ArrayLike<number> | Uint32Array): number; // bit array or packed words
  bit(index: number, position: number): 0 | 1;
  hamming(i: number, other: BinaryDescriptorSet | Uint32Array, j?: number): number;
  select(indices: ArrayLike<number>): BinaryDescriptorSet;
}
```

| Operation | Cost |
|-----------|------|
| `push` | Amortized O(1) for keypoints; amortized O(d) for descriptors |
| `get`, `set`, `row`, `bit` | O(1) (`set` and `row` copy or view O(d)) |
| `topK` | O(n log k) with a Part 6 `BinaryHeap` |
| `gridSuppress` | O(n log perCell + cells), bucketing through a Part 15 `SpatialHash` |
| `adaptiveSuppress` | O(n log n) expected, using a Part 15 `KdTree` over responses in descending order |
| `radiusSuppress` | O(n log n + n·m), where `m` is the mean number of neighbours in `radius` |
| `normalize` | O(n·d) |
| `distance` | O(d) |
| `hamming` | O(d/w), with the Part 24 popcount |

- Iteration yields `Keypoint` objects (or descriptor row copies) in index order.
  Columns are reallocated by doubling, so references to `x`, `y`, and the other
  columns and to `data` are invalidated by `push`. Re-read them after growing.
- Every suppression method returns indices in descending response order.
  Response ties break by lower index.
- Binary bit order: bit `p` is bit `p & 31` (LSB first) of word `p >> 5`.
  `bits` must be a positive multiple of 32.
- `DescriptorMatrix` rejects non-finite components. `normalize('l2')` leaves
  zero rows as zero.
- Serialization: `KeypointSet` serializes the seven columns truncated to
  `size`; descriptor sets serialize `dimensions` or `bits` plus row-major
  values (binary as unsigned 32-bit words).

### Descriptor extraction

```ts
export type DescriptorKind = 'sift' | 'rootsift' | 'brief' | 'orb';

export interface DescribeOptions {
  kind?: DescriptorKind;        // default 'sift'
  seed?: number;                // default 0; BRIEF point pairs (ORB uses a fixed pattern)
  gridSize?: number;            // default 4
  bins?: number;                // default 8
  magnification?: number;       // default 3; cell width in keypoint σ
  clip?: number;                // default 0.2
  patchSize?: number;           // default 31; odd, in level pixels
  bits?: number;                // default 256; multiple of 32
  border?: BorderMode;          // default 'reflect101'
  pyramid?: ScaleSpacePyramid;  // reuse an existing pyramid
  pyramidOptions?: ScaleSpaceOptions; // used when pyramid is omitted
  assignOrientation?: boolean;  // default true
}

export interface DescribeResult {
  keypoints: KeypointSet;                          // oriented copies, aligned with rows
  descriptors: DescriptorMatrix | BinaryDescriptorSet;
}

export function describeKeypoints(
  image: Raster,
  keypoints: KeypointSet,
  options?: DescribeOptions,
): DescribeResult;
```

- **Levels and coordinates.** `describeKeypoints` uses `options.pyramid`, or
  builds one from `image` with `pyramidOptions` (default pyramid options when
  omitted). Each keypoint must have a positive `scale` and valid `octave` and
  `layer`; it is mapped by `pyramid.fromImage(octave, x, y)` and its window
  scale in level pixels is `scale / pyramid.octaveScale(octave)`.
- **Orientation assignment.** Finite keypoint orientations are kept as is.
  When `orientation` is NaN and `assignOrientation` is true, a 36-bin gradient
  orientation histogram is accumulated over a window of `σ = 1.5·scale` in
  level pixels, Gaussian-weighted, and smoothed; every local maximum at least
  80% of the maximum produces an oriented copy of the keypoint with parabolic
  angle refinement. Peak ties are ordered by strength then bin. If the window
  has no gradient energy the orientation is `0`. With `assignOrientation:
  false`, NaN becomes `0`. The returned `keypoints` are aligned one-to-one
  with descriptor rows.
- **SIFT and RootSIFT.** The descriptor is a `gridSize × gridSize × bins`
  histogram (128 values by default) of gradients on the level, sampled on the
  rotated, scale-normalized window with cell width `magnification·scale` and
  trilinear interpolation in space and orientation. The spatial Gaussian
  weight has `σ` equal to half the window width. The histogram is L2
  normalized, clipped at `clip`, and L2 normalized again; `rootsift` then
  applies L1 normalization followed by square root (identical to
  `DescriptorMatrix.normalize('root')`). Zero-gradient windows yield zero rows.
- **BRIEF.** `bits` point pairs are drawn deterministically from a seeded
  Gaussian over a `patchSize`-pixel level patch (seeded by `seed`, default 0),
  rotated by the keypoint orientation. Each bit is `1` when the first bilinear
  sample is smaller than the second and is packed LSB-first into words matching
  `BinaryDescriptorSet`.
- **ORB.** Oriented BRIEF (rBRIEF) on the same Gaussian-smoothed level and
  `patchSize` level patch, with a fixed 256-pair deterministic pattern
  (`bits` defaults to 256 and may be any positive multiple of 32; `seed` is
  ignored so the ORB pattern is stable). The pattern is rotated by the
  keypoint orientation and packed identically to BRIEF. ORB and BRIEF rows are
  `BinaryDescriptorSet` values; on constant patches they are zero.
- **Cost.** Building a missing pyramid costs O(N). Gradients cost O(N) per used
  level and are cached for the call. Orientation costs O(w_o²) per keypoint,
  where `w_o` is the window radius; SIFT descriptor extraction costs O(w_d²)
  per output row; BRIEF and ORB cost O(bits) per output row. Output memory is
  O(n·d).

## Descriptor indexes

```ts
export type DescriptorMetric = 'l2' | 'l2squared' | 'cosine' | 'hamming';

export interface DescriptorMatch<T> {
  index: number;           // insertion id
  value: T;
  distance: number;
}

export interface DescriptorSearchOptions {
  k?: number;              // default 1
  maxDistance?: number;    // exclude results farther than this
  budget?: number;         // index-specific effort; see each index
}

export interface DescriptorIndexStats {
  readonly distanceEvaluations: number;   // since the last resetStats()
  readonly queries: number;
}

export interface DescriptorIndex<T> extends Container<DescriptorMatch<T>> {
  readonly dimensions: number;            // floats, or bits for binary indexes
  readonly metric: DescriptorMetric;
  readonly exact: boolean;                // true if every query is exact at its current settings
  insert(descriptor: ArrayLike<number> | Uint32Array, value: T): number;
  build(descriptors: DescriptorMatrix | BinaryDescriptorSet, values?: Iterable<T>): void;
  delete(index: number): boolean;
  knn(query: ArrayLike<number> | Uint32Array, options?: DescriptorSearchOptions): DescriptorMatch<T>[];
  knnBatch(queries: DescriptorMatrix | BinaryDescriptorSet, options?: DescriptorSearchOptions): DescriptorMatch<T>[][];
  radius(query: ArrayLike<number> | Uint32Array, radius: number, options?: { budget?: number }): DescriptorMatch<T>[];
  stats(): DescriptorIndexStats;
  resetStats(): void;
}
```

Shared semantics:

- `insert` returns a dense, monotonically increasing insertion id. `delete(id)`
  tombstones the id, which is never reused. Results never include deleted ids.
  Indexes that cannot remove in place rebuild once tombstones exceed half of
  `size`, as in Part 15's lazy rebuild.
- `knn` returns at most `k` results, sorted by `(distance, index)`
  ascending. `radius` returns every found result with `distance ≤ radius`, in the
  same order.
- **Exactness.** `exact` reports whether the index's current settings
  guarantee exact results. Approximate indexes give **no worst-case ratio bound**
  (unlike Part 21). Their contract is the documented exact setting plus the
  recall floors in the conformance checklist.
- `budget` overrides the construction default for one query. Its meaning is
  listed per index below. `budget: Infinity` selects the exact setting where one
  exists.
- `metric: 'cosine'` returns `1 − cos θ` and requires non-zero vectors.
  `'hamming'` is only valid for binary indexes, and the float metrics only for
  float indexes; a mismatch throws `TypeError`.
- Iteration yields live `(index, value)` entries in insertion order, with
  `distance: 0`.

### Implementations and complexity

Build and query costs for `n` stored descriptors of dimension `d`:

| Index | Build | `insert` | `delete` | `knn` | Space |
|-------|-------|----------|----------|-------|-------|
| `LinearDescriptorIndex` | O(n·d) copy | Amortized O(d) | O(1) tombstone | O(n·d + n log k) | O(n·d) |
| `RandomizedKdForest` | O(T·n log n) expected | O(1) recorded; rebuild | O(1) tombstone | O((checks + T log n)·d) | O(n·d + T·n) |
| `HNSWIndex` | O(n · log n · M · ef_c · d) expected | O(log n · M · ef_c · d) expected | O(1) tombstone; neighbours repaired lazily | O(log n · M · ef_s · d) expected | O(n·d + n·M) |
| `IVFPQIndex` | Training O(iters·n·(nlist + m·2^b)·d/m); adding O(n·(nlist·d + m·2^b·d/m)) | O(nlist·d + 2^b·d) | O(1) tombstone | O(nlist·d + nprobe·(n/nlist)·m + rerank·d) | O(n·m·b/8 bytes + codebooks) |
| `MultiIndexHash` | O(n·m) | Expected O(m) | Expected O(m) | Sublinear in practice; worst O(n·d/w) | O(n·(d/w + m)) |

Index parameters:

| Index | Constructor options | `budget` means | Exact setting |
|-------|---------------------|----------------|---------------|
| `LinearDescriptorIndex` | `metric`, `dimensions` | Ignored | Always exact |
| `RandomizedKdForest` | `trees: T` (default 4), `leafSize` (default 16), `topVarianceDims` (default 5), `checks` (default 64), `seed` | Maximum leaf points examined (`checks`) | `checks = Infinity` |
| `HNSWIndex` | `M` (default 16; layer 0 uses 2M), `efConstruction: ef_c` (default 200), `efSearch: ef_s` (default 64), `seed` | `ef_s` | None guaranteed; `ef_s ≥ size` is tested exact on the conformance sets |
| `IVFPQIndex` | `nlist` (default 256), `subquantizers: m` (`d % m == 0`, default 16), `bits: b` (default 8), `nprobe` (default 8), `rerank` (default 0 = no re-rank), `trainIterations` (default 25), `seed`; `train(sample)` before `build` | `nprobe` | `nprobe = nlist` with `rerank = Infinity` (exact distances on all candidates) |
| `MultiIndexHash` | `bits`, `substrings: m` (default `max(1, round(bits / log₂ n))`, fixed at build) | Ignored | Always exact |

Implementation notes that are part of the contract:

- **`RandomizedKdForest`** splits each node on a dimension drawn uniformly from
  the `topVarianceDims` highest-variance dimensions, at the mean. A query
  descends all `T` trees, then pops unexplored branches from one shared
  Part 6 `BinaryHeap`, ordered by lower-bound distance, until `checks` leaf
  points have been examined (best-bin-first search). Points reached through
  several trees are counted once, using a per-query `BitSet` (Part 24).
- **`HNSWIndex`** draws each element's level as `⌊−ln(U)·mL⌋`, with
  `mL = 1/ln M` and `U` from the seeded source. Neighbours are chosen with the
  diversity heuristic (Malkov–Yashunin, Algorithm 4). The entry point is the
  highest-level element. Deleting the entry point promotes the highest-level
  live element. `validate()` checks degree bounds per layer, symmetric
  reachability from the entry point over live nodes, and level consistency.
- **`IVFPQIndex`**: k-means++-seeded coarse quantizer (Lloyd iterations),
  residual product quantization with `m` codebooks of `2^b` centroids, and
  asymmetric distance computation from per-query lookup tables. `knn` before
  `train` throws `UnsupportedError`. With `rerank > 0`, the original vectors are
  kept and the top `rerank` candidates are re-scored exactly.
- **`MultiIndexHash`** (Norouzi–Punjani–Fleet) splits each code into `m`
  disjoint substrings with one Part 8 `HashMap` table per substring. A k-NN
  search increases the substring search radius `r` until `k` results lie within
  Hamming distance `m·(r + 1) − 1`, which by the pigeonhole bound makes the
  result exact.

### VocabularyTree

```ts
export class VocabularyTree<ImageId = string> extends ContainerBase<ImageId> {
  constructor(options: { branching: number; depth: number; metric?: 'l2' | 'hamming'; seed?: number });
  train(sample: DescriptorMatrix | BinaryDescriptorSet, options?: { iterations?: number }): void;
  readonly words: number;                       // branching^depth leaves
  quantize(descriptor: ArrayLike<number> | Uint32Array): number;   // leaf word id
  addImage(id: ImageId, descriptors: DescriptorMatrix | BinaryDescriptorSet): void;
  removeImage(id: ImageId): boolean;
  query(descriptors: DescriptorMatrix | BinaryDescriptorSet, k: number):
    { id: ImageId; score: number }[];           // descending score
  bagOfWords(descriptors: DescriptorMatrix | BinaryDescriptorSet): Map<number, number>;
}
```

| Operation | Cost |
|-----------|------|
| `train` | O(iterations · n · branching · depth · d) |
| `quantize` | O(branching · depth · d) |
| `addImage` / `removeImage` | O(f · branching · depth · d) / O(f) for `f` descriptors |
| `query` | O(f · branching · depth · d + Σ postings touched + I log k) |

- The tree is built by hierarchical k-means: k-means++ seeding with Lloyd
  iterations for float descriptors, and k-majority for binary ones.
- Scoring follows Nistér–Stewénius. Each word has weight `idf = ln(I / I_w)`.
  An image vector is its tf-idf vector normalized to L1, and the score is
  `2 − ‖q − v‖₁` over the touched words, so that it lies in `[0, 2]`. `I` is the
  number of stored images; `I_w` the number containing word `w`.
- The inverted file maps each word id to postings `(image, tf)` in a Part 8
  `HashMap`. Weights are recomputed lazily when `I` changes.
- `query` before `train` throws `UnsupportedError`. `addImage` with an existing
  id replaces that image's postings.
- `size` is the number of stored images, and iteration is in insertion order.
  Serialization stores the codebook tree and the postings.

## Stereo and grid structures

### CostVolume

```ts
export interface CostVolumeOptions {
  width: number;
  height: number;
  minDisparity?: number;       // default 0, may be negative
  disparities: number;         // D
  type?: 'uint16' | 'float32'; // default 'float32'
  fill?: number;               // initial cost, default the type maximum or +Infinity
}

export class CostVolume implements Serializable {
  constructor(options: CostVolumeOptions);
  readonly width: number;
  readonly height: number;
  readonly minDisparity: number;
  readonly disparities: number;
  readonly data: Uint16Array | Float32Array;  // index (y·W + x)·D + (d − minDisparity)

  get(x: number, y: number, disparity: number): number;
  set(x: number, y: number, disparity: number, cost: number): void;
  costs(x: number, y: number): Uint16Array | Float32Array;   // contiguous view of length D
  fillFrom(cost: (x: number, y: number, disparity: number) => number): this;

  aggregate(options: { P1: number; P2: number; paths?: 4 | 8 | 16; adaptiveP2?: Raster }): CostVolume;
  winnerTakesAll(options?: { subpixel?: boolean; uniqueness?: number; invalid?: number }): Raster;
  rightView(): CostVolume;     // C_R(x, y, d) = C_L(x + d, y, d)

  validate(): true | string;
  serialize(): string;
  static deserialize(json: unknown): CostVolume;
}
```

| Operation | Cost | Extra space |
|-----------|------|-------------|
| Construction, `fillFrom` | O(N·D) | O(N·D) |
| `get`, `set`, `costs` | O(1) | — |
| `aggregate` (`paths = p`) | O(p·N·D) | O(N·D) output (uint32 or float64 sums are narrowed at the end); O(W·D) rolling path buffer per direction |
| `winnerTakesAll` | O(N·D) | O(N) |
| `rightView` | O(N·D) | O(N·D) |

- Disparity `d` maps pixel `(x, y)` in the left image to `(x − d, y)` in the
  right image. Costs for which `x − d` falls outside the right image hold `fill`
  and are excluded from minima.
- `aggregate` sums the SGM path costs `L_r` over `paths` directions: 4 = the
  horizontal and vertical directions, 8 adds the diagonals, and 16 adds the
  knight's-move directions. Each `L_r` subtracts its previous minimum, so the
  values stay bounded by `C_max + P2`. With `adaptiveP2`, the per-pixel penalty
  is `P2 / (|∇I| + 1)` (from the given gradient raster), clamped below at `P1`.
  `P1 ≤ P2` is required, otherwise it throws `RangeError`.
- `winnerTakesAll` returns a `float32` disparity raster. With `subpixel` (the
  default), it refines the minimum by fitting a parabola through `d − 1, d, d + 1`.
  With `uniqueness = u`, a pixel is marked `invalid` (default `NaN`) unless
  `minCost·(1 + u) < secondMinCost` for some disparity at least 2 away from the
  best. Ties choose the smaller disparity.
- Serialization stores options and the cost array. `validate()` checks the
  array length and that no cost is `NaN`.

### GridMaxFlow

```ts
export class GridMaxFlow implements Serializable {
  constructor(width: number, height: number, options?: { connectivity?: 4 | 8 });
  readonly width: number;
  readonly height: number;
  readonly connectivity: 4 | 8;

  setTerminals(x: number, y: number, source: number, sink: number): void;
  addTerminals(x: number, y: number, source: number, sink: number): void;
  setEdge(x: number, y: number, direction: number, capacity: number, reverse?: number): void;
  setEdgesFrom(weight: (x: number, y: number, nx: number, ny: number) => number): void;
  maxFlow(options?: { reuseTrees?: boolean }): number;
  segment(x: number, y: number): 'source' | 'sink';
  labels(): Uint8Array;               // 1 = source side, row-major
  minCutEdges(): Array<[x: number, y: number, direction: number]>;
  validate(): true | string;
  serialize(): string;
  static deserialize(json: unknown): GridMaxFlow;
}
```

- Vertices are pixels plus implicit source `s` and sink `t`. Neighbour
  `direction` indices are 0–3 for E, S, W, N with `connectivity = 4`, and add
  4–7 for SE, SW, NW, NE with 8. Capacities are stored per (pixel, direction)
  in a `Float64Array`. There are no edge objects, and space is O(N·connectivity).
- `addTerminals` accumulates. Before solving, terminal capacities are
  normalized per pixel to `(max(0, s − t), max(0, t − s))`, which leaves the
  minimum cut unchanged and adds `min(s, t)` to the reported flow.
- `maxFlow` runs Boykov–Kolmogorov: grow the source and sink search trees,
  augment along the shortest found path, and adopt orphans. Theoretical worst
  case is O(N²·E·|C|), pseudo-polynomial for integer capacities, with `|C|` the
  cut value. On vision grids it is near-linear in practice, and the benchmark
  reports it against Part 3 `maxFlow`.
- With `reuseTrees: true` after terminal or edge changes, the solver keeps the
  residual graph and its trees (Kohli–Torr dynamic graph cuts) and repairs only
  the changed pixels. The result equals a from-scratch solve. Lowering a
  saturated edge's capacity below its flow is handled by pushing the excess to
  the terminals.
- `segment` after `maxFlow` reports the side of the minimum cut. Pixels that
  can reach both sides are assigned to `'source'`. Before `maxFlow`, it throws
  `UnsupportedError`.
- Capacities must be finite and non-negative (`RangeError` otherwise).
  `validate()` checks capacity bounds, flow conservation, and tree parent
  consistency.

### GridMRF

```ts
export type PairwiseModel =
  | { kind: 'potts'; weight: number }
  | { kind: 'truncatedLinear'; weight: number; truncation: number }
  | { kind: 'truncatedQuadratic'; weight: number; truncation: number };

export class GridMRF implements Serializable {
  constructor(options: {
    width: number; height: number; labels: number;
    unary: CostVolume | Float32Array;      // (y·W + x)·L + label
    pairwise: PairwiseModel;
    edgeWeights?: Raster;                  // optional per-pixel multiplier (2 channels: E, S)
  });
  readonly labels: number;
  energy(labeling: ArrayLike<number>): number;
  beliefPropagation(options?: { iterations?: number; levels?: number; damping?: number }): Int32Array;
  icm(initial: ArrayLike<number>, options?: { iterations?: number }): Int32Array;
  alphaExpansion(options?: { cycles?: number; initial?: ArrayLike<number> }): Int32Array; // uses GridMaxFlow
  validate(): true | string;
  serialize(): string;
  static deserialize(json: unknown): GridMRF;
}
```

| Operation | Cost |
|-----------|------|
| `energy` | O(N) |
| `beliefPropagation` (`iterations` per level, `levels`) | O(iterations · N · L) per level, total about 4/3 of the finest level's cost; O(4·N·L) message space |
| `icm` | O(iterations · N · L) |
| `alphaExpansion` | O(cycles · L) max-flow solves on `GridMaxFlow` |

- The energy is `E(f) = Σ_p U_p(f_p) + Σ_(p,q)∈E w_pq · V(f_p, f_q)` over the
  4-connected grid. `V` is `[a ≠ b]` (Potts), `min(|a − b|, τ)`, or
  `min((a − b)², τ)`, each multiplied by `weight`.
- BP is min-sum with the checkerboard schedule. Each message is computed in O(L)
  by the Felzenszwalb–Huttenlocher distance transform for these three models,
  and normalized to minimum 0. `levels > 1` runs coarse-to-fine, with unary
  costs summed over 2 × 2 blocks. Decoding takes the argmin belief, breaking ties
  by the smaller label.
- `alphaExpansion` requires a metric pairwise term and throws `RangeError`
  for `truncatedQuadratic`, which is not a metric. Every expansion move is
  guaranteed not to increase the energy, and `validate()`-style tests check
  this per move.
- `validate()` checks shapes, the finiteness of unary costs, and the pairwise
  parameter domains.

### HoughAccumulator

```ts
export class HoughAccumulator implements Serializable {
  constructor(axes: ReadonlyArray<{ min: number; max: number; bins: number }>);
  readonly dimensions: number;
  readonly data: Float64Array;              // row-major over axes, last axis fastest
  binOf(parameters: ArrayLike<number>): number | undefined;  // undefined if outside
  centreOf(bin: number): Float64Array;
  vote(parameters: ArrayLike<number>, weight?: number): boolean;     // false if outside
  voteBilinear(parameters: ArrayLike<number>, weight?: number): boolean;
  peaks(options: { k: number; threshold?: number; suppressionRadius?: number }):
    Array<{ bin: number; parameters: Float64Array; votes: number }>;
  clear(): void;
  validate(): true | string;
  serialize(): string;
  static deserialize(json: unknown): HoughAccumulator;
}
```

- Bins split `[min, max)` uniformly. `vote` is O(1), and `voteBilinear`
  distributes the weight over the `2^dimensions` neighbouring bins.
- `peaks` scans the accumulator in O(B) for `B` bins. It keeps local maxima at
  or above `threshold` over the `3^dimensions` neighbourhood, selects with a
  Part 6 `BinaryHeap` in O(B log k), then greedily suppresses peaks within
  `suppressionRadius` bins (Chebyshev distance). The result is in descending
  votes, with ties broken by smaller bin index.
- Total bins above 2²⁶ throw `RangeError`. Serialization stores the axes and
  the non-zero bins.

## Geometry and optimization

### SO3 and SE3

```ts
export type Vec3 = readonly [number, number, number];

export class SO3 implements Serializable {
  static identity(): SO3;
  static fromQuaternion(w: number, x: number, y: number, z: number): SO3;   // normalizes
  static fromAxisAngle(axis: Vec3, angle: number): SO3;
  static fromMatrix(m: ArrayLike<number> | DenseMatrix, options?: { project?: boolean }): SO3;
  static exp(omega: Vec3): SO3;
  readonly quaternion: readonly [w: number, x: number, y: number, z: number]; // w ≥ 0
  log(): Vec3;                            // ‖ω‖ ∈ [0, π]
  compose(other: SO3): SO3;               // this ∘ other
  inverse(): SO3;
  apply(point: Vec3): Vec3;
  matrix(): Float64Array;                 // 3 × 3 row-major
  adjoint(): Float64Array;                // equals matrix() for SO(3)
  interpolate(other: SO3, t: number): SO3; // geodesic (slerp)
  angleTo(other: SO3): number;
  equals(other: SO3, tolerance?: number): boolean;
  validate(): true | string;
  serialize(): string;
  static deserialize(json: unknown): SO3;
}

export class SE3 implements Serializable {
  static identity(): SE3;
  constructor(rotation: SO3, translation: Vec3);
  static exp(xi: readonly [number, number, number, number, number, number]): SE3; // [ρ; ω]
  static fromMatrix(m: ArrayLike<number> | DenseMatrix, options?: { project?: boolean }): SE3; // 4 × 4 or 3 × 4
  readonly rotation: SO3;
  readonly translation: Vec3;
  log(): [number, number, number, number, number, number];
  compose(other: SE3): SE3;
  inverse(): SE3;
  apply(point: Vec3): Vec3;
  matrix(): Float64Array;                 // 4 × 4 row-major
  adjoint(): Float64Array;                // 6 × 6 row-major
  interpolate(other: SE3, t: number): SE3;
  equals(other: SE3, tolerance?: number): boolean;
  validate(): true | string;
  serialize(): string;
  static deserialize(json: unknown): SE3;
}
```

- All operations are O(1) and every instance is immutable. Rotations are stored
  as unit quaternions in the canonical hemisphere `w ≥ 0`.
- `exp` and `log` use Taylor series below `‖ω‖ < 1e-6` (`sin θ / θ`,
  `(1 − cos θ)/θ²`, and the SE(3) `V` matrix terms), so the round trip
  `log(exp(ξ))` holds to within 1e-12 relative error near the identity. For
  `‖ω‖ = π`, `log` returns the axis with a positive first non-zero component.
- `fromMatrix` checks orthonormality to within `1e-9` and determinant `+1`,
  otherwise it throws `RangeError`. With `project: true`, it projects onto SO(3)
  through a Part 39 `SVDFactorization` (`R = U·diag(1, 1, det(UVᵀ))·Vᵀ`).
- The tangent ordering for SE(3) is `[ρ_x, ρ_y, ρ_z, ω_x, ω_y, ω_z]`.
  `adjoint()` uses the same ordering.
- Serialization stores the quaternion (and translation) only. `validate()`
  checks the unit norm to within `1e-12` and the canonical sign.

### BlockSparseMatrix and SchurComplementSolver

```ts
export class BlockSparseMatrix implements NumericMatrix {
  constructor(rowBlockSizes: readonly number[], columnBlockSizes: readonly number[]);
  readonly rows: number;                  // Σ rowBlockSizes
  readonly columns: number;
  readonly format: 'block-sparse';
  readonly blockRows: number;
  readonly blockColumns: number;
  addBlock(blockRow: number, blockColumn: number, values: ArrayLike<number>): void; // accumulates
  block(blockRow: number, blockColumn: number): Float64Array | undefined;          // row-major view
  blocksInRow(blockRow: number): Iterable<number>;     // ascending block columns
  get(row: number, column: number): number;
  matvec(x: ArrayLike<number>, out?: Float64Array): Float64Array;
  transposeMatvec(x: ArrayLike<number>, out?: Float64Array): Float64Array;
  normalEquations(): BlockSparseMatrix;                // JᵀJ, symmetric, upper blocks stored
  transpose(): BlockSparseMatrix;
  toSparse(): SparseMatrix;                            // Part 39 CSR
  toDense(): DenseMatrix;
  validate(): true | string;
  serialize(): string;
  static deserialize(json: unknown): BlockSparseMatrix;
}

export class SchurComplementSolver {
  constructor(options: {
    eliminatedFrom: number;               // first block column of the block-diagonal part (points)
    method?: 'dense-cholesky' | 'conjugate-gradient';  // default dense-cholesky
    tolerance?: number; maxIterations?: number;         // for conjugate-gradient
  });
  solve(hessian: BlockSparseMatrix, gradient: ArrayLike<number>,
        options?: { damping?: number; dampingMode?: 'additive' | 'multiplicative' }):
    { step: Float64Array; reducedSize: number; status: 'converged' | 'maxIterations' | 'breakdown' };
}
```

| Operation | Cost |
|-----------|------|
| `addBlock`, `block` | Expected O(r·c) for an `r × c` block (blocks found through a Part 8 `HashMap`) |
| `matvec`, `transposeMatvec` | O(stored entries) |
| `normalEquations` | O(Σ_rows (blocks in row)² · block area) |
| `toSparse`, `toDense` | O(stored entries) / O(rows · columns) |
| `solve` (dense) | O(Σ_points (cameras per point)² · 6²·3 + (6·cameras)³/3) |
| `solve` (CG) | O(iterations · stored entries of S) with a block-Jacobi preconditioner |

- `NumericMatrix` is the Part 39 interface, and `format: 'block-sparse'` extends
  its `MatrixFormat` union. All values are finite doubles.
- The solver partitions the Hessian as `[[B, E], [Eᵀ, C]]` at block column
  `eliminatedFrom`, and requires `C` to be block-diagonal (otherwise
  `RangeError`). It applies damping to the diagonal of `B` and `C`
  (`λ` added, or multiplied by `1 + λ`). Each `C_i` is inverted by a 3 × 3 (or
  general small) Cholesky factorization. It forms `S = B − E C⁻¹ Eᵀ` and
  `g' = g_B − E C⁻¹ g_C`, solves `S·δ_B = g'`, and back-substitutes
  `δ_C = C⁻¹ (g_C − Eᵀ δ_B)`.
- A singular `C_i` or `S` returns `status: 'breakdown'` with a zero step. It
  never throws on numerical failure.
- The solver is stateless and not serialized. `BlockSparseMatrix` serializes
  its block sizes and stored blocks in `(blockRow, blockColumn)` order.

## Serialization

Every serializable class uses the core `{ type, version: 1, ... }` envelope.
The type tags are the class names. Payload rules:

- Fixed-shape buffers (`Raster`, `CostVolume`, `HoughAccumulator`,
  `BlockSparseMatrix`) store their shape plus values.
- Derived structures (`SummedAreaTable`, `SparseTable2D`, `FenwickTree2D`,
  `ScaleSpacePyramid`) store their source and options, then rebuild.
- Plans (`FFTPlan2D`, `SeparableKernel`) store their size or taps and options.
- Descriptor indexes store their options, seed, insertion ids, tombstones,
  descriptors, and values. `HNSWIndex` also stores levels and neighbour lists,
  so that a round trip preserves query results exactly. `RandomizedKdForest`
  rebuilds from the stored seed and gives identical results. `IVFPQIndex` stores
  codebooks and codes (plus originals when `rerank > 0`).
- `GridMaxFlow` stores capacities only, so the residual state is not preserved.
  `GridMRF` stores unary costs, the pairwise model, and edge weights.

Malformed payloads throw `TypeError`, and the structure is never partially
populated. Values must satisfy the same domain checks as their constructors.

## Example

```js
import {
  Raster, ScaleSpacePyramid, SummedAreaTable, KeypointSet,
  describeKeypoints, HNSWIndex, CostVolume, SE3,
} from 'ds-app/vision';

const image = Raster.from(640, 480, grayPixels, { type: 'uint8' });

const sat = new SummedAreaTable(image, { squared: true });
sat.variance(100, 100, 108, 108);          // O(1)

const pyramid = new ScaleSpacePyramid(image, { scalesPerOctave: 3 });
pyramid.sigma(1, 2);                       // absolute σ of octave 1, level 2
pyramid.dog(1, 2).get(40, 30);

const keypoints = new KeypointSet();
// ... insert detected keypoints ...
const { descriptors } = describeKeypoints(image, keypoints, { kind: 'sift' });
const index = new HNSWIndex({ dimensions: 128, metric: 'l2', seed: 7 });
index.build(descriptors);
const [best, second] = index.knn(queryDescriptor, { k: 2 });
const passesRatioTest = best.distance < 0.8 * second.distance;

const volume = new CostVolume({ width: 640, height: 480, disparities: 64 });
// ... fill with census costs ...
const disparity = volume.aggregate({ P1: 10, P2: 120, paths: 8 })
                        .winnerTakesAll({ subpixel: true, uniqueness: 0.1 });

const pose = SE3.exp([0.1, 0, 0, 0, 0.05, 0]);
pose.inverse().compose(pose).equals(SE3.identity());   // true
```

## Conformance checklist

- `Raster`: every border mode at all eight out-of-image regions, views of
  views, channel views, the saturating `convert` path, integer-range rejection,
  and finiteness checks.
- Summed-area, `FenwickTree2D`, and `SparseTable2D` queries are tested
  differentially against brute-force loops on random rasters, including
  1 × N, N × 1, and 1 × 1 shapes.
- `slidingExtremum1D/2D` are compared against a direct scan for window sizes
  1, 2, odd, even, and larger than the image, under every border mode.
  `MonotonicWindow` is compared against a naive window, including ties.
- `FFTPlan2D` is compared with a direct DFT on sizes including primes and
  1 × N. Convolution and correlation are compared with direct loops in all
  three modes, and phase correlation recovers known integer and sub-pixel shifts.
- `ScaleSpacePyramid` levels are compared with direct Gaussian blurs of the
  base image at the claimed absolute σ (within a documented tolerance). The DoG
  identity is checked exactly, and coordinate maps round-trip.
- Every keypoint suppression method is compared with a naive O(n²) reference,
  and so is `hamming` with a bit-by-bit count.
- `describeKeypoints` SIFT/RootSIFT rows are unit norm and match
  `normalize('root')`; orientation assignment recovers ramp and rotated
  gradients; SIFT, BRIEF, and ORB descriptors are invariant under a 180° image
  and keypoint-orientation rotation; BRIEF is deterministic for a fixed seed
  and differs across seeds; ORB uses its fixed pattern regardless of `seed`;
  constant images produce zero descriptors; and returned keypoints align with
  descriptor rows.
- Every approximate `DescriptorIndex`:
  - returns results identical to `LinearDescriptorIndex` at its exact
    setting;
  - reaches recall@1 ≥ 0.90 at its default budget on the seeded clustered
    128-D conformance set of 10⁴ descriptors;
  - excludes deleted ids;
  - gives identical results after a serialization round trip.

  `MultiIndexHash` is always identical to a linear Hamming scan.
- `VocabularyTree` retrieves the exact image for queries made from that image's
  own descriptors, and scoring is compared with a dense tf-idf reference.
- `CostVolume.aggregate` is compared with a direct implementation of the SGM
  recurrence on small volumes, for 4, 8, and 16 paths.
  `winnerTakesAll` is checked for tie and uniqueness rules.
- `GridMaxFlow` flow values are compared with Part 3 `maxFlow` on the
  equivalent explicit graph, and its cut is verified to be minimal by summing
  the cut edges. Incremental re-solves are compared with from-scratch solves.
- `GridMRF` energies are compared with brute force on 3 × 3 grids with
  3 labels. BP messages are compared with an O(L²) reference, and
  α-expansion never increases the energy.
- `SO3`/`SE3`: exp/log round trips near 0, near π, and generically;
  associativity of composition; inverse identities; projection of noisy
  matrices; and the matrix and adjoint identities
  `Ad(T)·ξ = log(T·exp(ξ)·T⁻¹)` to first order.
- `SchurComplementSolver` steps match a dense LU solve of the full damped
  system on random bundle-adjustment-shaped problems.
- `validate()` detects a deliberate corruption in each structure. Examples: a
  wrong stride, a SAT cell off by one, an HNSW neighbour pointing at a missing
  id, a flow above capacity, a non-unit quaternion, and an asymmetric
  normal-equation block.

## Testing and benchmarks

- Unit test files are `tests/unit/vision.test.ts`, with stereo, grid, and Hough
  tests in `tests/unit/vision-stereo.test.ts`, geometry and optimization tests
  in `tests/unit/vision-geometry.test.ts`, descriptor-index tests in
  `tests/unit/vision-indexes.test.ts`, and the extension structures in
  `tests/unit/interval-trees.test.ts`, `tests/unit/numeric.test.ts`, and
  `tests/unit/lists.test.ts`.
- `npm run benchmark:vision` (planned) reports:
  - box-filter and Gaussian throughput at 640 × 480 and 1920 × 1080;
  - pyramid build time;
  - descriptor-index build time, query latency, and recall@1 and @10 versus
    budget at 10⁴, 10⁵, and 10⁶ descriptors, against `LinearDescriptorIndex`;
  - SGM aggregation throughput at D = 64 and 128;
  - `GridMaxFlow` versus Part 3 `maxFlow` on segmentation grids.
