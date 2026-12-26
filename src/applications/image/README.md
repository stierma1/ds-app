# applications/image — image data structures solver

A binary-image representation and processing solver for the A11 application: dense binary images,
canonical region quadtrees, linear Morton-coded quadtrees, run-length encoding, connected-component
labeling, exact and chamfer distance transforms, scanline flood fill, bit-packed morphology, and
Morton/Hilbert tile ordering. It composes Part 18 Morton addressing, Part 24 `UnionFind` and
`BitSet`, Part 1 `ArrayQueue`/`ArrayStack`, and Hilbert tile ordering from Part 20.

```js
import { BinaryImage, ImageSolver } from 'ds-app/applications/image';

const img = BinaryImage.fromBits(bits, 640, 480);
const q = img.toQuadtree();
q.nodeCount;                                      // far fewer than 640·480 for a sparse image
const labels = img.connectedComponents({ connectivity: 8 });
labels.count;                                     // number of regions
img.distanceTransform()[y][x];                    // exact distance to the nearest set pixel
img.erode({ w: 3, h: 3 }).dilate({ w: 3, h: 3 }); // opening

const solver = new ImageSolver({ tileSize: 128, tileOrder: 'hilbert' });
solver.add('mask', img);
solver.quadtree('mask').leafCount;                // cached, rebuilt after mutation
solver.union('mask', 'other');                    // lockstep quadtree boolean
solver.validate();                                // true
```

## Contract

### `BinaryImage`

Dense row-major binary image extending `ContainerBase<boolean>`: `width`, `height`, `size`
(`width * height`), `toArray`, fail-fast `[Symbol.iterator]`, `clear`, `validate`, `serialize`,
`BinaryImage.deserialize`. Bits are `0`/`1`; coordinates have `x` as column and `y` as row.

| Member | Semantics |
|--------|-----------|
| `new BinaryImage(width, height, bits?)`, `fromBits(bits, width, height)` | `bits` may be a flat array/typed array of booleans or 0/1, a row matrix, a Part 24 `BitSet` over `width * height`, or a bit string of `0`/`1`/`.`/`#`. |
| `fromRows(rows)`, `toRows()`, `toBits()`, `clone()`, `equals(other)` | Text rows (`#`/`1` set, `.`/`0` unset), copies, and comparison. |
| `get(x, y)`, `bitAt(x, y)`, `set(x, y, value?)`, `toggle(x, y)` | `get` returns boolean or `undefined` out of range; `bitAt`/`set`/`toggle` throw `TypeError`/`RangeError`. `set` returns whether the pixel changed. |
| `fill(value?)`, `count(value?)`, `ones`, `boundingBox()` | Bulk fill, pixel counts, and inclusive foreground bounds (`undefined` when empty). |
| `and` / `intersection`, `or` / `union`, `xor`, `difference`, `not` / `complement` | Non-mutating pixel-wise boolean algebra; dimension mismatch throws `RangeError`. |
| `translate(dx, dy)`, `rotate90(clockwise = true)`, `rotate180()`, `rotate270()`, `flipHorizontal()`, `flipVertical()`, `crop(x, y, w, h)` | Integer pixel transforms; rotation swaps dimensions; crop requires an in-bounds rectangle. |
| `toQuadtree()`, `toLinearQuadtree()`, `toRunLength()`, `moments()` | Representation conversions; moments delegate to the run-length encoder. |
| `connectedComponents({ connectivity? })` | Part 24 union-find two-pass labeling; `connectivity` is 4 (default) or 8; returns a `LabelImage`. |
| `floodFill(x, y, options?)` / `floodFill(seed, options?)`, `floodFillReport(...)` | Scanline fill returning a new image; the report also gives `{ filled, spans, target, value }`. Options: `value` (default complement of seed), `connectivity` (4 default), `frontier: "stack" \| "queue"`. |
| `distanceTransform(options?)`, `distanceTransformFlat(options?)` | `number[][]` rows or flat `Float64Array`. Options: `metric` (`"euclidean"` default, `"chamfer34"`, `"chamfer57"`/`"chamfer5711"`, `"manhattan"`, `"chessboard"`), `target` (`"set"` default or `"unset"`), `normalize` (chamfer weights divided by the orthogonal weight, default true). |
| `erode(kernel)`, `dilate(kernel)`, `opening(kernel)`, `closing(kernel)` | Rectangular structuring element `{ w, h, anchorX?, anchorY?, border? }`, default anchor `floor(w/2), floor(h/2)` and border 0. `opening = erode -> dilate`, `closing = dilate -> erode`. |

`BinaryImage.deserialize` accepts `{ type: "BinaryImage", version: 1, width, height, bits }` where
`bits` is a `0`/`1` string; `validate()` checks the pixel buffer, size counter, and bit values.

### `RegionQuadtree`

Canonical raster region quadtree over the smallest power-of-two square `paddedSize = 2^levels`
covering the image. Pixels outside the image frame are implicit background; a block is a leaf iff
all its pixels agree, and internal nodes are never left with four equal leaf children. Block
addresses use Part 18 `mortonCode`/`mortonCellBounds`.

| Member | Semantics |
|--------|-----------|
| `new RegionQuadtree(width, height, blocks?)`, `fromBinaryImage(image)`, `fromBlocks(width, height, blocks)` | `blocks` are aligned power-of-two `{ x, y, size, value? }` squares; foreground blocks must lie inside the image frame. |
| `width`, `height`, `paddedSize`, `levels`, `bounds`, `nodeCount`, `leafCount`, `blackLeaves`, `blackArea`, `depth` | Shape and cached summary statistics (`O(1)` access). |
| `get(x, y)` | O(levels) pixel query; `undefined` outside the image frame. |
| `leaves()` | All leaves in ascending Morton order, each carrying `{ x, y, size, level, code, prefix, value }`; `code` is the full-resolution Morton code and `prefix` is the block's own-resolution code. |
| `toBinaryImage()`, `toLinearQuadtree()` | Dense materialization and compact black-leaf form. |
| `union`/`or`, `intersection`/`and`, `xor`, `difference`, `not`/`complement` | Lockstep tree operations; uniform blocks short-circuit without descending. Complement stays inside the image frame and keeps padding background. |
| `translate(dx, dy)`, `rotate90(clockwise = true)`, `flipHorizontal()`, `flipVertical()` | Tree transforms; rotation swaps dimensions. |
| `connectedComponents({ connectivity? })` | Walks black leaves and finds edge/diagonal neighbors by range queries through the shared hierarchy. |
| `equals(other)`, `validate()`, `serialize()`, `RegionQuadtree.deserialize(json)` | Canonical leaf comparison, structural/summary validation, and compact positive-block serialization. |

`quadtreeBlockBounds(level, code, paddedSize)` wraps Part 18 `mortonCellBounds` for callers that
decode a leaf prefix back to world bounds.

### `LinearQuadtreeImage`

Stores only foreground (value 1) maximal blocks as Morton records `{ x, y, size, level, code,
prefix }`, sorted by ascending full-resolution code. Background is implicit, so sparse rasters cost
O(black leaves) space and write out in Morton order for disk storage or tiling.

| Member | Semantics |
|--------|-----------|
| `new LinearQuadtreeImage(width, height, blocks?)`, `fromRegionQuadtree(tree)`, `fromBinaryImage(image)` | Builds from aligned non-overlapping foreground blocks; overlap or out-of-frame blocks throw `RangeError`. |
| `leafCount`, `leaves()`, `codes()` | Cached count and copies of records / ascending Morton codes. |
| `get(x, y)` | O(log k) binary search over the leaf Morton intervals; `undefined` outside the frame. |
| `toRegionQuadtree()`, `toBinaryImage()` | Canonical reconstruction or dense materialization. |
| `equals(other)`, `validate()`, `serialize()`, `LinearQuadtreeImage.deserialize(json)` | Validation checks alignment, level, Morton code/prefix, decoding via `mortonCellBounds`, and disjoint sorted intervals; serialization stores decimal prefixes and levels. |

### `RunLengthImage`

Row-wise canonical runs covering `[0, width)` with alternating values; `Run` is
`{ start, end, value }` and `RunInput` also accepts `[start, end, value?]`.

| Member | Semantics |
|--------|-----------|
| `new RunLengthImage(width, height, rows?)`, `fromRuns`, `fromBits`, `fromBinaryImage` | Sorts and canonicalizes input rows, filling gaps with background 0 and merging equal neighbors; overlapping runs throw `RangeError`. |
| `width`, `height`, `runCount`, `toRuns()`, `rowRuns(y)`, `get(x, y)`, `toBits()`, `toBinaryImage()`, `toQuadtree()` | Inspection, binary-search pixel access, and conversions. |
| `or`/`union`, `and`/`intersection`, `xor`, `difference`, `not`/`complement`, `translate(dx, dy)` | Row merge in O(runs), run clipping for translation. |
| `moments()` | Foreground `{ area, sumX, sumY, sumXX, sumYY, sumXY, centroid, bounds }` in O(runs). |
| `connectedComponents({ connectivity? })` | Run-wise two-pass labeling: Part 24 `UnionFind` records equivalences between overlapping runs in adjacent rows; returns a `LabelImage`. |
| `equals`, `validate`, `serialize`, `RunLengthImage.deserialize` | Canonical alternation/coverage validation and `[start, end, value]` round trip. |

### `LabelImage`

Dense `Int32Array` labels with background 0 and contiguous component labels `1..count`;
component statistics are cached in the constructor.

- `width`, `height`, `count`, `size`, `labelAt(x, y)` / `get(x, y)`, `toArray()`, `sizes`.
- `sizeOf(label)`, `boundingBoxOf(label)`, `centroidOf(label)`, `components()` returning
  `{ label, size, bounds, centroid }[]`.
- `mask(label?)`: foreground mask (`label` omitted) or exact-label mask; `toBinaryImage()` is the
  foreground mask.
- `LabelImage.fromLabels(labels, width, height)`, `deserialize`, `serialize`, `equals`,
  `validate()`. Labels must be non-negative integers with every value `1..count` present.

### Tiling

- `tileRaster(width, height, options?)` returns `TileSpec[]`: `{ index, order, col, row, x, y,
  width, height, morton, hilbert, key }`. Options: `order` (`"row-major"`, `"morton"`, default
  `"hilbert"`), `tileWidth`/`tileHeight`, or square `tileSize` (default 256). Tiles are quantized in
  the smallest power-of-two tile grid so Morton and Hilbert keys are unique; the final tiles are
  clipped to the raster frame.
- `splitImageIntoTiles(image, options?)` returns `ImageTile[]` (`TileSpec` plus sliced `image`).
- `reassembleImageTiles(tiles, width, height)` places slices back and checks full coverage.

### `ImageSolver`

Stateful solver extending `ContainerBase<ImageSolverEntry>` over named `BinaryImage` layers.
Derived representations are cached per image with the image's mutation version, so mutating a
returned `BinaryImage` invalidates only stale derivations lazily.

| Member | Semantics |
|--------|-----------|
| `constructor(options?)` | `{ tileSize?, tileWidth?, tileHeight?, tileOrder? }`; defaults 256 and `"hilbert"`. |
| `add`/`insert`, `set`, `addBits`, `get`, `has`, `delete`/`remove`, `ids`, `toArray`, `size`, `isEmpty`, `clear`, `[Symbol.iterator]` | Named-image lifecycle and container surface; duplicate `add` throws `RangeError`. |
| `quadtree(id)`, `linearQuadtree(id)`, `runLength(id)`, `tiles(id, options?)`, `tileImages(id, options?)`, `connectedComponents(id, options?)`, `moments(id)` | Cached derivations; `validate()` validates images and fresh caches. |
| `union`, `intersection`, `xor`, `difference`, `complement` | Combine cached region quadtrees in lockstep and materialize the result. |
| `translate`, `rotate90`, `rotate180`, `rotate270`, `flipHorizontal`, `flipVertical`, `crop`, `distanceTransform`, `distanceTransformFlat`, `floodFill`, `floodFillReport`, `erode`, `dilate`, `opening`, `closing`, `boundingBox` | Non-mutating per-image operations mirroring `BinaryImage`. |
| `validate()`, `serialize()`, `ImageSolver.deserialize(json)` | Checks synchronized caches; serializes options and named images, rebuilding caches lazily. |

Unknown image ids in derived methods throw `RangeError`.

## Solver performance

`W×H` pixels, `N` quadtree nodes, `L` leaves, `R` runs, `S` spans, `k` black leaves, `d` levels,
`w` machine-word width (32 bits in `BitSet`), `α` inverse Ackermann.

| Operation | Time | Notes |
|-----------|------|-------|
| `BinaryImage` boolean ops / transforms / crop | O(W·H) | Dense byte-per-pixel loops |
| `RegionQuadtree.fromBinaryImage` | O(max(W,H)²) dense build; O(N) recursion | Canonical merge collapses uniform blocks |
| Region quadtree boolean op | O(nodes of both trees) | Lockstep; uniform leaves short-circuit |
| Region quadtree `translate` / `rotate` / flips | O(L·d) | Positive blocks painted or remapped |
| Region quadtree `connectedComponents` | O(L·d + kα + W·H) | Neighbor strips resolve adjacent leaves |
| `LinearQuadtreeImage` build / `get` / `validate` | O(k log k) / O(log k) / O(k) | Morton intervals sorted and disjoint |
| `RunLengthImage` encode / boolean op / translate | O(W·H) build, O(R) ops | Row sweeps merge run boundaries |
| Run-length `moments` / `connectedComponents` | O(R) / O(R + overlaps + kα + W·H fill) | Includes dense `LabelImage` allocation |
| `BinaryImage.connectedComponents` | O(W·H·α) | Two-pass provisional labels + Part 24 `UnionFind` |
| Euclidean distance transform | O(W·H) | Separable Felzenszwalb–Huttenlocher parabola envelope |
| Chamfer / Manhattan / chessboard transform | O(W·H) | Two raster passes; 5-7-11 includes knight offsets |
| Scanline flood fill | O(filled pixels + spans) | Spans on Part 1 `ArrayStack` or `ArrayQueue`, never per-pixel frontier |
| Rectangular erosion / dilation | O(W·H·(w + h) / 32) | Part 24 `BitSet` row shifts, AND, OR; separable two-pass |
| `tileRaster` / `splitImageIntoTiles` / `reassembleImageTiles` | O(tiles log tiles) / O(W·H) | Hilbert and Morton keys over padded tile grid |
| `ImageSolver` cached derivations | O(1) cache hit after O(build) | Invalidated lazily by `BinaryImage.version` |
| `validate` | O(pixels + nodes + leaves + fresh caches) | Checks structural and cached invariants |
| Space | O(W·H) dense; O(N) quadtree; O(L) linear; O(R) run-length | Sparse forms are proportional to content/boundary |

## Algorithms

- **Region quadtree.** Recursively subdivides the padded square into four quadrants and merges
  four equal leaf children. Boolean operations pair corresponding children, folding uniform leaves
  immediately; translation clips positive blocks and paints aligned quadtree cells, while rotation
  and flips remap aligned blocks directly. Component labeling collects black leaves and queries
  one-pixel neighbor strips around each leaf through the tree instead of scanning pixels.
- **Linear quadtree.** Stores only black leaves as full-resolution Morton starts plus block-level
  Morton prefixes. Serialization writes decimal prefixes and levels and decodes coordinates through
  Part 18 `mortonCellBounds`; validation re-encodes and checks sorted disjoint intervals.
- **Run-length operations.** Each row is canonical alternating runs. Boolean operations sweep two
  run pointers across common boundaries; moments use closed-form sums over each run's column
  range; run-based labeling records union-find edges between overlapping runs of adjacent rows
  (strict overlap for 4-connectivity, touching for 8-connectivity).
- **Connected components.** The dense two-pass algorithm stores provisional labels in an
  `Int32Array`, unions neighboring provisional labels (left, up, and for 8-connectivity up-left/up-
  right) with Part 24 `UnionFind`, then remaps roots to contiguous labels in first row-major order.
- **Distance transforms.** The exact Euclidean transform builds a lower envelope of parabolas over
  finite entries row by row and then column by column in O(W·H), skipping rows/columns with no
  feature. Chamfer transforms run forward and backward raster passes with the 3-4, 5-7-11, L1, or
  L∞ masks and normalize by the orthogonal weight by default.
- **Scanline flood fill.** A stack/queue of seed pixels expands each popped seed into its maximal
  horizontal run, fills it, and pushes one seed per overlapping target run in adjacent rows. Work
  is proportional to filled pixels and spans, not to the image area.
- **Bitset morphology.** Rows are Part 24 `BitSet`s. `BitSet.shiftLeft`/`shiftRight` are
  word-parallel, and rectangular erosion/dilation are separable horizontal then vertical passes of
  shifted-row unions/intersections with border masks for the optional 1-padding.
- **Tiling.** Tiles are ordered by row-major ordinal, Part 18 Morton code, or the recursive Hilbert
  curve used by Part 20's Hilbert R-tree, over a padded power-of-two tile grid.

## Validation and benchmarks

- `tests/unit/image.test.ts` differential-tests boolean algebra, transforms, both quadtree forms,
  run-length algebra/moments/labeling, dense/quadtree/run-length component labeling (canonicalized
  partitions), exact and L1/L∞ distance transforms against brute force, chamfer weights, flood fill
  against BFS across both connectivities and frontier types, morphology against per-pixel reference
  masks (including anchors and border 1), tile round trips/Hilbert adjacency, `BitSet` shifts,
  solver caching/invalidation/serialization, and malformed-input errors.
- `npm run benchmark:image` (default 1024×1024 synthetic shapes) reports quadtree build/boolean
  counts, linear quadtree build/query, run-length encoding, component labeling, Euclidean distance
  transform, flood fill, bitset morphology, tile ordering/slicing, and the cached solver pipeline.
  Pass a pixel size to resize.
- `npm run build` discovers `applications/image` automatically and emits its subpath build and
  declarations.
