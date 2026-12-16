# applications/layout — VLSI layout solver

A stateful VLSI layout solver and the underlying interactive corner-stitched plane. The solver
maintains multiple layout layers, supports local insert/delete editing of non-overlapping Manhattan
rectangles, answers point, neighbor, and window queries, and exposes static and sweep-line indexes
for finished layers and design-rule spacing checks.

```js
import { CornerStitchedPlane, LayoutSolver } from 'ds-app/applications/layout';

const metal1 = new CornerStitchedPlane();
const a = metal1.insert({ x: 0, y: 0, w: 10, h: 4 });
const b = metal1.insert({ x: 12, y: 0, w: 6, h: 4 });
metal1.locate(5, 2) === a;            // true
metal1.locate(11, 2).solid;           // false, a space tile between a and b
[...metal1.neighbors(a, 'right')];    // [space tile]
metal1.validate();                    // true: maximal strips, consistent stitches

const chip = new LayoutSolver({ layers: ['metal1', 'metal2'] });
const r1 = chip.insert({ x: 0, y: 0, w: 10, h: 4 }, { layer: 'metal1' });
const r2 = chip.insert({ x: 12, y: 0, w: 6, h: 4 }, { layer: 'metal1' });
chip.locate(5, 2, 'metal1') === r1;   // true
chip.neighbors(r1, 'right');          // space tile at x = 10..12
chip.staticWindow({ x: 11, y: 0, w: 2, h: 2 }, 'metal1'); // [r2]
chip.checkSpacing('metal1', 2);       // [{ a: r1, b: r2, distance: 2 }]
chip.validate();                      // true
```

## Contract

### `CornerStitchedPlane`

`CornerStitchedPlane` implements `Container<LayoutRectangle>` (the stored elements are solid
rectangles, in insertion order):

```ts
interface CornerStitchedPlaneOptions {
  bounds?: { x0: number; y0: number; x1: number; y1: number };
  autoExpand?: boolean; // default true without bounds, false with fixed bounds
}

interface LayoutRectInput { x: number; y: number; w: number; h: number }
type LayoutSide = 'left' | 'right' | 'top' | 'bottom' | 'above' | 'below';
```

| Member | Semantics |
|--------|-----------|
| `insert(rect)` / `remove(rect)` / `delete(rect)` / `erase(rect)` | Insert a solid rectangle (interiors may not overlap; touching is allowed) and return its stable `LayoutRectangle` handle, or remove/delete by handle. |
| `locate(x, y)` / `locateRectangle(x, y)` | Point-find the tile containing the half-open point `[x, y)`; the tile is a solid `LayoutRectangle` or a `LayoutSpaceTile` snapshot. Returns `undefined` outside the plane. |
| `neighbors(tile, side)` | Tiles sharing a positive-length boundary with one side of a tile, in geometric order. Accepts a solid handle or a space snapshot. |
| `window(rect)` | All tiles with closed intersection with the window (tiles touching the border count), using the stitched flood from the window center. |
| `shapesInWindow(rect)` | Solid rectangles intersecting the closed window, in insertion order. |
| `tiles()` | Every live tile in breadth-first stitch order (diagnostics). |
| `size`, `isEmpty()`, `toArray()`, `[Symbol.iterator]()` | Solid-rectangle count and insertion-order container surface. Iterators are fail-fast. |
| `tileCount`, `bounds` | Live tile count and the current bounding box. |
| `validate()` | Returns `true` or the first invariant violation. |
| `serialize()` / `CornerStitchedPlane.deserialize(json)` | Common record format; preserves bounds, auto-expand option, and rectangles in insertion order. |

With an explicit `bounds`, inserts outside the box throw `RangeError`. Without `bounds`, the plane
takes a padded box around the first insert; a later insert outside the box rebuilds the tiling around
a larger box (the rare non-local path). Invalid rectangles, non-finite coordinates, reversed
bounds, overlapping interiors, and malformed serialized payloads throw `TypeError` / `RangeError`.

### `LayoutSolver`

`LayoutSolver` implements `Container<LayoutRectangle>` over all solid rectangles across layers in
global insertion order. `VlsiLayoutSolver` is an alias.

```ts
interface LayoutSolverOptions {
  bounds?: { x0: number; y0: number; x1: number; y1: number };
  autoExpand?: boolean;
  layers?: Iterable<string>; // default ['default']
}
```

| Member | Semantics |
|--------|-----------|
| `addLayer(name)`, `hasLayer(name)`, `layerNames()`, `plane(name?)` | Layer management; `plane` returns the layer's `CornerStitchedPlane`. |
| `insert(rect, { layer? } | layerName)` | Inserts on `default` or the named layer, auto-creating a missing layer. Invalidates only that layer's static index. |
| `remove(handle)` / `delete` / `erase` | Removes by handle from its layer. |
| `locate(x, y, layer?)`, `locateRectangle`, `locateAll(x, y)` | Interactive point location on one layer or across all layers. |
| `neighbors(handle, side)` | Neighbor enumeration on the handle's layer. |
| `window(rect, { layer?, solidsOnly? } | layer?)`, `shapesInWindow` | Interactive window queries through the stitched plane. |
| `staticIndex(layer?)`, `rebuildStaticIndex(layer?)`, `staticWindow(rect, layer?)` | Lazy packed Part 20 `STRTree` index and O(log n + k) typical window queries. |
| `checkSpacing(layer?, spacing?)`, `overlaps(layer?)`, `checkSpacingBetween(layerA, layerB, spacing?)` | Sweep-line overlap and spacing checks (Euclidean gap ≤ `spacing`, default `0` for overlap/touch). |
| `size`, `isEmpty()`, `toArray()`, `[Symbol.iterator]()`, `clear()` | Common container surface over all layers. |
| `validate()`, `serialize()`, `LayoutSolver.deserialize(json)` | Invariant checks and serialization preserving layer order and global insertion order. |

### Static point location and spacing helpers

- `StaticPointLocator<T>` / `buildStaticPointLocator(shapes, options?)` indexes simple,
  non-overlapping polygons (including 45-degree edges) with Part 16's `buildTrapezoidalMap`.
  `locate(x, y)` returns the containing shape or `undefined`. Edges are normalized to CCW and
  boundary queries attribute to an adjacent candidate polygon. Crossed or overlapping boundaries
  throw `RangeError` from the Part 16 builder.
- `StaticLayoutIndex` wraps a packed Part 20 `STRTree<LayoutRectangle>` with `window`, `search`,
  `nearest`, `validate`, `size`, and `height`.
- `findClosePairs(rectangles, { spacing? })` and `findCrossLayerPairs(layerA, layerB, { spacing? })`
  run the sweep-line spacing check; pairs are `{ a, b, distance }` with a Euclidean closed-box
  distance, and `findCrossLayerPairs` always returns `a` from `layerA` and `b` from `layerB`.

## Solver performance

`T` live tiles in a layer, `n` solid rectangles on a layer, `k` reported results, `h` packed-tree
height.

| Operation | Time | Space / notes |
|-----------|------|---------------|
| `insert` / `remove` | O(tiles bordering the edit) amortized | Local splits/merges and stitch rewrites only; auto-bounds rebuild is O(n log n)-ish |
| `locate` | O(tiles crossed), ~O(√n) typical, O(T) worst | Starts at the last-tile hint, so nearby editor queries stay local |
| `neighbors` | O(neighbors on side) | Four corner stitches walk one side; no index |
| `window` (interactive) | O(tiles intersecting window + boundary) | Floods stitches from the tile at the window center |
| `shapesInWindow` | Same as `window` plus O(n) insertion-order filter | Use `staticWindow` for repeated large-layer queries |
| `staticWindow` | O(n log n) lazy build, then O(log n + k) typical (O(n) worst) | Packed STR tree; rebuilds only after a layer edit |
| `staticIndex` | O(1) cached, O(n log n) first call after an edit | Cache invalidated on insert/remove |
| `checkSpacing` | O((n + k) log n) typical, worst O(n log n + k log n) | `AugmentedIntervalTree` over active y intervals + `BinaryHeap` x-expiry |
| `checkSpacingBetween` | O((nA + nB + k) log(nA + nB)) typical | Same sweep with cross-layer filtering |
| `StaticPointLocator.locate` | O(log n) slab lookup; O(m) parity fallback only on vertex/vertical-edge x | Build uses the Part 16 slab map (O(n²) worst space for long spanning edges) |
| `validate` | O(T) per layer | Checks stitches, side coverage, canonical strips, handles, area, and cached static index |
| Serialization | O(n) | Rebuild is O(n · local edit) |
| Space | O(T) tiles + O(n) handles; static STR index O(n) built lazily | No spatial tree in the interactive plane |

## Algorithms

- **Corner stitching.** The plane completely tiles a finite box with solid and space tiles. Space
  tiles are canonical maximal horizontal strips: no two space tiles may be horizontally adjacent,
  and vertically adjacent space tiles never share identical x extent. Each tile stores four corner
  stitches (`rightTop`, `aboveRight`, `leftBottom`, `belowLeft`). Point location walks vertically
  at a probe x until `y` is inside the tile, then horizontally at the query `y`; each move strictly
  tightens the relevant coordinate bound. Neighbor enumeration follows the stitch chain along one
  side.
- **Editing.** Insertion checks positive-area overlap through the stitched window, cuts space tiles
  horizontally at the rectangle's top/bottom and vertically at its left/right, merges the stacked
  fragments into one tile, converts it to a solid tile, then re-normalizes any aligned space
  fragments locally. Deletion turns the solid tile back into space and fixes horizontal adjacency
  by splitting both tiles at each other's y-boundaries and merging the aligned pair, then merges
  identical-width vertical neighbors. Every split/merge updates only the stitches of the affected
  tiles and their immediate side neighbors.
- **Static indexes.** `StaticLayoutIndex` bulk-loads rectangles into Part 20's `STRTree` with
  Sort-Tile-Recursive packing. `LayoutSolver` builds it lazily per layer and drops it on every
  mutation, so repeated static window queries pay the O(n log n) build once per edit-free batch.
- **Spacing sweep.** `findClosePairs` sorts rectangles by left edge, keeps active y intervals in a
  Part 17 `AugmentedIntervalTree`, expires rectangles through a Part 6 `BinaryHeap`, queries
  expanded y intervals, and filters candidates by exact Euclidean box distance. Each pair is
  reported once; cross-layer sweeps tag groups and orient results `layerA`-first.
- **Static polygon location.** `StaticPointLocator` orients polygon rings CCW, feeds the
  non-crossing edge segments to Part 16's `buildTrapezoidalMap`, and checks the orientation of the
  segment immediately above or below the query point. Because the interior is on the left of a CCW
  edge, the side test identifies the containing polygon in O(1) after the map lookup; vertex or
  vertical-edge x-coordinates fall back to an O(m) parity check to disambiguate vertical ray
  tangencies.

## Validation

`CornerStitchedPlane.validate()` checks every stitch pointer's exact geometry and boundary nulls,
each side's neighbor coverage with no gaps or overlaps, space-strip canonicality (no horizontal
space adjacency, no mergeable identical-width vertical stack), solid handle/tile agreement, tile
area sum against the bounding box, and tile count consistency.

`LayoutSolver.validate()` runs every layer's plane validation, checks the global handle-to-layer
map and sizes, validates any cached STR index, and verifies every handle resolves to a live
rectangle on its recorded layer.

## Testing and benchmarks

- `tests/unit/layout.test.ts` exercises the A4 example, differential point/window/neighbor queries
  through random insert/delete sequences against a brute-force rectangle list, fixed/expanding
  bounds, clear and fail-fast iteration, serialization round trips, STR index queries, solver
  layers and static-index invalidation, spacing checks against brute-force Euclidean distances
  within and across layers, and `StaticPointLocator` against ray-casting reference tests on
  axis-aligned and 45-degree polygons.
- `npm run benchmark:layout` (default 5000 rectangles) reports corner-stitch insert throughput and
  tile count, point-location queries/s, neighbor latency, interactive vs static window queries,
  STR build time/height, interval-tree spacing sweep time, second-layer inserts, cross-layer spacing
  sweeps, edit delete/reinsert throughput, and validation time. Pass a rectangle count to resize.
