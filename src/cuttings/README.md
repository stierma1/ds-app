# cuttings — cuttings, arrangements, and partition trees

Divide-and-conquer decompositions of space for sets of hyperplanes: `(1/r)`-cuttings,
hierarchical point location in arrangements, and partition trees for simplex range
searching. The module ships:

- `buildCutting` — a `(1/r)`-cutting of a bounding simplex; every cell is a simplex,
  stores the hyperplanes crossing it, and stays inside the `n/r` crossing bound. The
  default construction is random sampling; `method: "deterministic"` selects the
  derandomized hierarchical (Chazelle-style) construction.
- `HierarchicalCutting` / `buildArrangementLocator` — a hierarchy of nested cuttings
  (randomized binary space partition) that classifies a point against an arrangement
  with exact signs in `O(log n)` expected descent plus `O(n)` output.
- `PartitionTree` / `buildPartitionTree` / `buildSimplexRangeSearch` — a linear-space
  partition tree (kd-tree) over points; queries prune boxes separated from the query
  region and count or report boxes it covers wholesale, using exact predicates.
- `CuttingPartitionTree` / `buildCuttingPartitionTree` — the multilevel cutting tree
  (polylogarithmic simplex queries, `O(n^d polylog n)` space), with the same query
  semantics as `PartitionTree`.

Cuttings are static and **not** `Container`s.

## Contract

```ts
import type { Point } from 'ds-app/core';

export interface Hyperplane {
  normal: Point;                   // normal · x = offset
  offset: number;
}

export interface Cell {
  vertices: Point[];               // simplex vertices, in any order
  crossing: number[];              // input hyperplane indices crossing the interior
  below: number;                   // hyperplanes entirely below the cell
}

export interface Cutting {
  readonly dimensions: number;
  readonly r: number;
  readonly cells: Cell[];
  readonly boundingSimplex: Point[];
  readonly bounds: { readonly min: Point; readonly max: Point };
  locate(point: Point): Cell;
  validate(): true | string;
}

export interface ArrangementLocation {
  above: number[];
  below: number[];
  on: number[];
}

export interface ArrangementLocator {
  readonly dimensions: number;
  locate(point: Point): ArrangementLocation;
  validate(): true | string;
}

export interface SimplexRangeSearch<T> {
  readonly size: number;
  query(simplex: Point[]): T[];
  count(simplex: Point[]): number;
  validate(): true | string;
}

export interface CuttingOptions {
  dimensions: number;              // 2 or 3
  rng?: RandomSource | number;     // ignored by method "deterministic"
  method?: "random" | "deterministic"; // buildCutting only; default "random"
}

export interface CuttingTreeOptions<T> extends RangeSearchOptions<T> {
  sampleSize?: number;             // hyperplanes sampled per node; default 3 (2D), 2 (3D)
}

export class CuttingPartitionTree<T> implements SimplexRangeSearch<T> {
  readonly lastQueryStatistics: { nodes: number; canonical: number; pointTests: number };
  storage(): { faces: number; storedIndices: number; structures: number; byLevel: ... };
}
export function buildCuttingPartitionTree<T>(points, valuesOrOptions?, options?): CuttingPartitionTree<T>;

export interface RangeSearchOptions<T> {
  dimensions?: number;
  values?: readonly T[];
  leafSize?: number;
  rng?: RandomSource | number;
}

export function buildCutting(
  hyperplanes: readonly Hyperplane[],
  r: number,
  options?: CuttingOptions,
): Cutting;

export function buildArrangementLocator(
  hyperplanes: readonly Hyperplane[],
  options?: CuttingOptions,
): ArrangementLocator;

export function buildPartitionTree<T>(
  points: readonly (Point | { point: Point; value: T })[],
  options?: RangeSearchOptions<T>,
): PartitionTree<T>;
export function buildPartitionTree<T>(
  points: readonly Point[],
  values: readonly T[],
  options?: RangeSearchOptions<T>,
): PartitionTree<T>;
```

### Semantics

- A `(1/r)`-cutting covers its `boundingSimplex` (which contains every vertex of the
  arrangement) with interior-disjoint simplices and every cell is crossed by at most
  `n/r` hyperplanes.
- `Cutting.locate` returns the cell containing the point. Closed boundaries belong to
  every incident cell, so ties go to the lowest-index cell. Points outside the
  bounding simplex throw `RangeError`.
- `below` counts hyperplanes that lie entirely below the cell (the cell is on the
  positive side of `normal · x = offset`).
- `ArrangementLocator.locate` classifies the point as `above`, `below`, or `on` for
  every hyperplane without testing each one at the root. Each level adds the
  hyperplanes that lie entirely on one side of the selected cell, then recurses only
  into the hyperplanes crossing that cell. Signs are exact for the given doubles (a
  computed intersection point is generally *not* exactly `on` its lines). Points
  outside the bounding region are classified directly in `O(n)`.
- `PartitionTree.query` reports values whose points lie inside the closed convex hull
  of the query vertices (a simplex, or a degenerate segment or point); `count`
  performs the same traversal without collecting values. Results follow insertion
  order. Containment is exact at every coordinate scale. Plain points act as their own values unless a parallel value array
  or `{ point, value }` entries are supplied.
- Construction is randomized but reproducible when `rng` is a seed or a
  `RandomSource`. The default seed is fixed, so repeated builds are deterministic.
- `validate()` recounts crossings and below counts, checks the `n/r` bound, checks
  that cells cover the bounding simplex exactly and do not overlap, and checks tree
  bounds and point ownership.

## Implementations and complexity

`n` hyperplanes or points, `d` dimensions (2 and 3 supported), `r` cutting parameter,
`k` reported points.

| Structure | Build | Size | Query | Space |
|-----------|-------|------|-------|-------|
| `buildCutting` (2D) | `O(n log n + n r)` expected | `O(r²)` cells measured (≈15 r²) | `O(\|C\|)` scan | `O(\|C\|)` |
| `buildCutting` (3D) | `O(n³ + n \|C\|)` | `O(r³)` cells, large constant | `O(\|C\|)` scan | `O(\|C\|)` |
| `buildCutting` deterministic (2D) | `O(n log n + n r)` (≈ 120 n r sign tests) | `O(r²)` cells measured (≈ 10–14 r²) | `O(\|C\|)` scan | `O(\|C\|)` |
| `buildCutting` deterministic (3D) | `O(n³)` region + `O(n r²)` refinement (≈ 3–7·10³ n r²) | `O(r³)` cells measured (≈ 400–820 r³) | `O(\|C\|)` scan | `O(\|C\|)` |
| `HierarchicalCutting` (2D) | `O(n²)` expected | — | `O(log n)` descent + `O(n)` output | `O(n²)` expected |
| `HierarchicalCutting` (3D) | about `n⁵` measured (tetrahedra fragment) | — | `O(log n)` descent + `O(n)` output | `O(n³)` lists |
| `PartitionTree` | `O(n log n)` expected | — | `O(n^{1−1/d} + k)` | `O(n)` |
| `CuttingPartitionTree` (2D) | follows space (0.2 s at n = 64) | — | `O(log³ n + k)` (≈ 0.2–0.27 log³ n nodes) | `O(n² log² n)` (measured, approaching asymptote) |
| `CuttingPartitionTree` (3D) | follows space | — | `O(log⁴ n + k)` | `O(n³ log³ n)`; impractical beyond n ≈ 50 |

`C` is the number of cells. Constants grow steeply with `d`; the implementation targets
`d = 2`, with `d = 3` as a functional secondary case.

### Notes

- **Exact planar geometry (`planar.ts`, `exact.ts`):** a planar cell is a convex
  polygon stored as its cyclic list of supporting lines, so each vertex is symbolic
  (two lines) and the side of a third line at a vertex is the sign of a 3×3
  determinant, evaluated with a scale-invariant float filter and an exact BigInt
  fallback. Splits, crossing counts, and touching lines are therefore exact;
  floating-point coordinates are computed once per vertex for reporting. A reported
  sliver may round to zero area; `validate()` accepts that for planar cells.
- **Bounding region:** in the plane, every arrangement vertex lies within
  `(|o_i| + |o_j|) / |sin θ_ij|` of the origin and the smallest non-zero `|sin θ|` is
  attained by lines adjacent in angle order, so the bounding triangle is found in
  `O(n log n)` without enumerating vertices (capped at `1e200`). In 3D the region
  encloses every vertex found by enumerating plane triples (`O(n³)`).
- **Cutting construction (2D):** polygons are split by random crossing lines until each
  is crossed by at most `n/r`; a child is classified only against its parent's
  crossing lines. Final polygons are fanned into triangles, which inherit the bound.
- **Cutting construction (3D):** tetrahedra are split by sampled crossing planes using
  a sign-case analysis (tetrahedron, pyramid, or prism pieces, prisms cut by a
  consistent diagonal staircase) with scale-relative tolerances.
- **Hierarchy:** a binary space partition. Each cell with more than 12 crossing
  hyperplanes is split by a random one; every hyperplane that crossed the parent is
  recorded in the child as entirely positive, entirely negative, touching (re-tested
  at query time), or crossing (leaves only). Queries choose the child by the exact sign
  of the splitting hyperplane. Measured: about `n²` stored entries and depth about
  `2.4 log₂ n` for random lines. In 3D cells are lists of tetrahedra (not stored; they
  are recomputed by `validate()`), with a widened touching band.
- **Partition tree:** points are split at the median of their widest axis (expected
  linear-time selection). Nodes store bounding boxes and subtree sizes; a query
  prunes boxes lying strictly outside a supporting line/plane of the query region,
  counts or reports boxes whose corners all lie inside it, and tests points only in
  leaves crossed by the region boundary — `O(√n)` nodes in 2D and `O(n^{2/3})` in 3D.
- **Deterministic cutting (`deterministic.ts`, `sampling.ts`):** level-by-level
  refinement. A cell crossed by `m > n/r` hyperplanes is cut by the arrangement of a
  deterministic sample of its crossing set (size `⌈c·q·log₂ 2q⌉`, `q = m / max(n/r, m/ρ)`;
  2D `ρ = 4, c = 0.25`; 3D `ρ = 4, c = 1`). The sample is a low-discrepancy ε-approximation:
  iterated halving along a space-filling curve, i.e. systematic sampling in Hilbert order of
  each line's chord endpoints on the cell boundary (2D) or Morton order of each plane's dual
  point (3D), ordered by a linear-time radix sort. 2D faces are exact symbolic polygons
  (fanned into triangles at the end); 3D faces are floating-point convex polytopes
  triangulated from their vertex centroid. Children are classified only against the
  parent's crossing set. `statistics.signTests` counts hyperplane–vertex tests.
- **Cutting tree (`cutting-tree.ts`):** duality maps a closed halfspace `a·x ≥ c` to the
  dual direction `q = (a, c)` and a point `p` to the hyperplane `N_p = (p, −1)` through the
  origin of `R^{d+1}` (`p` inside iff `N_p·q ≥ 0`). Each of the `d + 1` levels is a cutting
  tree over these hyperplanes: roots are the `2^{d+1}` orthant cones, cells are pointed cones
  with symbolic extreme rays (exact `(d+1)×(d+1)` determinant signs, filtered through cached
  cofactors), and each node cuts its cell by a deterministic sample of its crossing
  hyperplanes (a small BSP). Points whose hyperplane has a face on its closed positive side
  form the face's canonical subset (with a next-level structure when larger than
  `leafSize`); crossing points recurse. A query follows one path per level; the symbolic
  perturbation `q' = q − δ e_{d+1}` makes boundary points count as inside and removes ties.
  Single-point queries use exact hashing; other degenerate hulls (segments, polygons with
  more than three hull vertices, non-tetrahedral 3D hulls) use an internal `PartitionTree`.
  `validate()` replays every cell exactly and checks each canonical subset, leaf, and
  secondary structure.
- **Degeneracies:** parallel, concurrent, and duplicate hyperplanes are supported. The 3D
  cutting constructions are floating point: highly concurrent plane sets can produce
  overlapping cells (detected by `validate()`, which uses exact orientation tests for 3D
  overlap witnesses).

## Example

```js
import {
  buildArrangementLocator,
  buildCutting,
  buildPartitionTree,
} from 'ds-app/cuttings';

const lines = [
  { normal: [1, 0], offset: 0 },
  { normal: [0, 1], offset: 0 },
  { normal: [1, 1], offset: 1 },
  { normal: [1, -1], offset: 0 },
];

const cutting = buildCutting(lines, 2, { dimensions: 2 });
cutting.cells.every((cell) => cell.crossing.length <= lines.length / 2); // true
cutting.locate([0.25, 0.25]).crossing;                                   // at most 2
cutting.validate();                                                      // true

const locator = buildArrangementLocator(lines, { dimensions: 2, rng: 7 });
locator.locate([0.25, 0.25]);  // { above: [...], below: [...], on: [...] }

const tree = buildPartitionTree(
  [[0, 0], [1, 0], [0, 1], [2, 2]],
  { dimensions: 2 },
);
tree.query([[0, 0], [1, 0], [0, 1]]); // points in the closed triangle
tree.count([[0, 0], [1, 0], [0, 1]]);
tree.validate();                       // true
```

## Tests and benchmarks

`tests/unit/cuttings.test.ts` checks the documented example; random, parallel,
concurrent, and duplicate line sets; the crossing bound and cell disjoint/coverage
validation; exactness at small and large coordinate scales; partition-tree pruning;
hierarchy space scaling; nearly parallel lines; 3D overlap-free cuttings; boundary tie breaking; seeded reproducibility; corruption and overlap
detection; arrangement agreement with direct classification (including points on
concurrent lines); partition-tree agreement with a linear scan in 2D and 3D; value
carrying; bad-input rejection; a small 3D cutting and arrangement; deterministic cuttings
(reproducibility without a random source, degenerate families at scales 1e-6/1/1e6, pinned
cells / r² and sign tests / (n r), corruption detection, 3D); and the cutting tree
(differential tests against the linear-space tree and brute force in 2D and 3D, values and
entries, determinism and corruption detection, pinned query work / log³ n and storage). Run
`npm run benchmark:phase7-cuttings` for cutting build, locate, and validation;
hierarchical build, locate, and validation; partition-tree build, query, count, and
validation; deterministic cutting size and work ratios; and cutting-tree storage, query
work, and query time against the kd partition tree.
