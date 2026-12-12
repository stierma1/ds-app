# Part 37 — Cuttings

**Module:** `ds-app/cuttings` · **Source:** `src/cuttings/` · **Status:** done

## Scope

Divide-and-conquer decompositions of space for sets of lines, segments, and
hyperplanes: `(1/r)`-cuttings, hierarchical cuttings for point location in
arrangements, and cutting-based partition trees for simplex range searching.
These are the geometric analogue of balanced search trees for problems with no
one-dimensional order.

## Common API

```ts
import type { Point } from 'ds-app/core';

export interface Hyperplane {
  normal: Point;
  offset: number;
}

export interface Cell {
  vertices: Point[];            // simplex vertices
  crossing: number[];           // indices of hyperplanes crossing the cell
  below: number;                // count of hyperplanes entirely below the cell
}

export interface Cutting {
  readonly dimensions: number;
  readonly r: number;
  readonly cells: Cell[];
  locate(point: Point): Cell;
  validate(): true | string;
}

export interface ArrangementLocator {
  readonly dimensions: number;
  locate(point: Point): { above: number[]; below: number[]; on: number[] };
  validate(): true | string;
}

export interface SimplexRangeSearch<T> {
  readonly size: number;
  query(simplex: Point[]): T[];
  count(simplex: Point[]): number;
  validate(): true | string;
}

export interface CuttingOptions {
  dimensions: number;
  rng?: number;
  method?: 'random' | 'deterministic';   // buildCutting only; default 'random'
}

export interface RangeSearchOptions<T> {
  dimensions?: number;
  values?: readonly T[];
  leafSize?: number;
  rng?: number;
}

export function buildCutting(hyperplanes: Hyperplane[], r: number, options: CuttingOptions): Cutting;
export function buildArrangementLocator(hyperplanes: Hyperplane[], options: CuttingOptions): ArrangementLocator;
export function buildPartitionTree<T>(points: Point[], options?: RangeSearchOptions<T>): SimplexRangeSearch<T>;

// Polylogarithmic-query variant (multilevel cutting tree).
export interface CuttingTreeOptions<T> extends RangeSearchOptions<T> {
  sampleSize?: number;          // hyperplanes sampled per node; default 3 (2D), 2 (3D)
}
export class CuttingPartitionTree<T> implements SimplexRangeSearch<T> {
  constructor(points: (Point | { point: Point; value: T })[], options?: CuttingTreeOptions<T>);
  constructor(points: Point[], values: T[], options?: CuttingTreeOptions<T>);
  readonly lastQueryStatistics: { nodes: number; canonical: number; pointTests: number };
  storage(): { faces: number; storedIndices: number; structures: number;
               byLevel: { faces: number; storedIndices: number; structures: number }[] };
}
export function buildCuttingPartitionTree<T>(points: Point[], options?: CuttingTreeOptions<T>): CuttingPartitionTree<T>;
```

`buildCutting(..., { method: 'deterministic' })` selects the deterministic construction
(no random source; `rng` is ignored; the result also exposes `method` and
`statistics: { signTests, refinedCells, levels }`). `CuttingPartitionTree` has the same
query semantics as `PartitionTree` (closed convex hull, exact, insertion-order values,
plain points / parallel values / `{ point, value }` entries).

Cuttings are static and not `Container`s.

### Semantics

- A `(1/r)`-cutting is a set of interior-disjoint simplices covering a bounding
  simplex that contains every vertex of the arrangement, such that each simplex
  is crossed by at most `n/r` of the `n` input hyperplanes. (Finitely many
  bounded simplices cannot cover all of space; the bounding simplex is exposed as
  `boundingSimplex`.)
- `Cutting.locate` returns the cell containing the point; ties on cell
  boundaries go to the lowest-index cell. A point outside the bounding simplex
  throws `RangeError`.
- `ArrangementLocator.locate` classifies the point against every hyperplane
  without testing each one, by descending a hierarchy of cuttings. Signs are
  exact: `on` lists exactly the hyperplanes with `normal · x = offset` for the
  given doubles. Points outside the hierarchy's bounding region are classified
  directly.
- `SimplexRangeSearch.query` reports points inside the closed convex hull of the
  query vertices (a simplex, or a degenerate segment or point), decided with
  exact predicates; `count` does not materialize them.
- `validate()` checks that cells are disjoint and cover a bounding simplex,
  recounts crossing hyperplanes per cell, and checks the `n/r` bound.

## Implementations and complexity

| Structure | Build | Size | Query | Space |
|-----------|-------|------|-------|-------|
| `buildCutting` (Chazelle, deterministic) | O(n r^{d−1}) | O(r^d) cells | `locate` O(r^d) by scan | O(r^d) |
| `buildCutting` (random sampling) | O(n r^{d−1}) expected | O(r^d log r) cells | `locate` O(r^d) by scan | O(r^d log r) |
| `HierarchicalCutting` (point location in an arrangement) | O(n^d) | — | O(log n) descent + O(n) to emit the classification | O(n^d) |
| `PartitionTree` (simplex range searching, linear space) | O(n log n) expected | — | O(n^{1−1/d} polylog n + k) | O(n) |
| `PartitionTree` with cuttings (polylog query) | O(n^d polylog n) | — | O(log^{d+1} n + k) | O(n^d polylog n) |

Definitions: `n` hyperplanes or points, `d` dimensions (2 and 3 supported),
`r` cutting parameter, `k` reported points. Constants grow steeply with `d`;
the implementation targets `d = 2` with `d = 3` as a secondary case.

### Notes

- **Cuttings:** in the plane a cutting is a set of triangles; Chazelle's
  construction refines a coarse random cutting level by level to remove the
  `log r` factor.
- **Point location in arrangements:** a hierarchy of nested cuttings (a
  randomized binary space partition: each cell is split by a random hyperplane
  crossing it until at most 12 cross a leaf) gives O(log n) expected descent;
  each cell stores, among the hyperplanes crossing its parent, those entirely
  above or below it, so the classification is accumulated along the path.
- **Simplex range searching:** partition trees built from cuttings of the dual
  arrangement (Chazelle, Sharir, and Welzl; Matoušek); the linear-space
  variant is the practical one.
- **Deterministic cutting (`method: 'deterministic'`):** hierarchical refinement in the
  style of Chazelle and Matoušek. A cell crossed by `m > n/r` hyperplanes is cut by the
  arrangement of a deterministic sample of its crossing set (size `⌈c·q·log₂ 2q⌉` for the
  per-level ratio `q = m / max(n/r, m/ρ)`; 2D `ρ = 4, c = 0.25`, 3D `ρ = 4, c = 1`). The
  sample is an ε-approximation obtained by iterated halving along a space-filling curve
  (systematic sampling in Hilbert order of the lines' chord endpoints on the cell boundary in
  2D, Morton order of the planes' dual points in 3D; linear-time radix ordering). In 2D the
  sample's faces are exact convex polygons (symbolic vertices), refined level by level and
  fanned into triangles at the end; in 3D the sample's faces are convex polytopes (floating
  point, scale-relative tolerances) triangulated from their vertex centroid. Children are
  classified only against the parent's crossing set. Measured (random lines): 2D cells ≈
  10–14 r² (random sampling ≈ 12–17 r²) and ≈ 110–135 n·r hyperplane–vertex sign tests,
  both flat in `r` and `n`; 3D cells ≈ 400–820 r³ and ≈ 3–7·10³ n·r² sign tests at
  n = 60–120 (the 3D bounding tetrahedron still enumerates plane triples, `O(n³)`).
- **Cutting tree (`CuttingPartitionTree`):** a `d`-simplex is the intersection of `d + 1`
  closed halfspaces, and a halfspace `a·x ≥ c` is the dual point `q = (a, c)` of `R^{d+1}`
  (projectively); a data point `p` is the hyperplane `N_p = (p, −1)` through the origin, and
  `p` is in the halfspace iff `N_p·q ≥ 0`. Each level is a cutting tree over these
  hyperplanes: the roots are the `2^{d+1}` orthant cones, cells are pointed polyhedral cones
  with symbolic extreme rays (signs are exact `(d+1)×(d+1)` determinants), and each node cuts
  its cell by the arrangement of a deterministic sample of its crossing hyperplanes (a small
  BSP). For each face, the points whose hyperplane has the face on its closed positive side
  form a canonical subset carrying a structure for the next halfspace; crossing points
  recurse; nodes with ≤ `leafSize` (8) points and small canonical subsets are tested
  directly. Queries descend one root-to-leaf path per level using exact orientation
  predicates of the query vertices, with the symbolic perturbation `q' = q − δe_{d+1}` so
  boundary points count as inside and the descent never ties. Degenerate queries: a single
  point is answered by exact hashing; other non-simplex hulls (segments, collinear sets,
  polygons with more than three hull vertices, non-tetrahedral 3D hulls) are answered by an
  internal linear-space `PartitionTree`. Measured in 2D (random points, spanning triangles):
  (nodes + point tests) per query ≈ 0.27, 0.26, 0.24, 0.21, 0.19 · log³ n for n = 16 … 256;
  one level stores ≈ 1.8 n² indices; the whole structure stores 0.3, 0.7, 2.5, 4.3, 5.8 ·
  n² log² n indices for n = 16 … 256 (still approaching its asymptote; from the measured
  per-level sums the asymptotic constant is about 25). Build time follows storage (≈ 0.2 s at
  n = 64, 1.7–2.4 s at 128, 15 s at 256). 3D is correct but impractical beyond n ≈ 50
  (1.6·10⁶ stored indices and ≈ 3 s at n = 48; out of memory at n = 100).
- Exact arithmetic (filtered floating point with an exact BigInt fallback,
  `src/cuttings/exact.ts`) is used for planar cell boundaries, arrangement
  classification, and range-query containment. Planar cell vertices are
  symbolic (pairs of lines), so degenerate inputs (parallel, concurrent,
  coincident lines) are resolved exactly rather than perturbed. The 3D
  cutting constructions use floating point with scale-relative tolerances; the cutting tree
  is exact in 2D and 3D. `validate()` tests 3D cell overlap with exact orientation
  predicates (a witness point must lie strictly inside both simplices), so slivers no longer
  produce false overlaps; highly concurrent 3D plane sets can still produce genuinely
  overlapping floating-point cells in both 3D cutting constructions (open item).

## Example

```js
import { buildCutting } from 'ds-app/cuttings';

const lines = [
  { normal: [1, 0], offset: 0 }, { normal: [0, 1], offset: 0 },
  { normal: [1, 1], offset: 1 }, { normal: [1, -1], offset: 0 },
];
const cutting = buildCutting(lines, 2, { dimensions: 2 });
cutting.cells.every((c) => c.crossing.length <= lines.length / 2); // true
cutting.locate([0.25, 0.25]).crossing;                              // at most 2 lines
cutting.validate();                                                 // true
```

## Conformance checklist

- The `n/r` crossing bound is verified for every cell on random and
  degenerate (parallel, concurrent) line sets.
- Cells are checked for disjointness and coverage by sampling points.
- Arrangement point location matches a direct test against every hyperplane.
- Simplex range queries match a linear scan on random point sets.
- `validate()` detects an overlapping pair of cells and a cell exceeding the
  crossing bound.
- The deterministic cutting is reproducible without any random source, is exact on
  parallel, vertical, concurrent, coincident, and nearly parallel lines at coordinate
  scales 1e-6, 1, and 1e6, and its cells / r² and sign tests / (n r) are pinned flat.
- The cutting tree matches the linear-space partition tree and brute force (counts and
  reported values, insertion order) on random, grid, collinear, and duplicate point sets at
  scales 1e-6, 1, and 1e6, including point, segment, triangle, and four-vertex queries, in
  2D and 3D; its query work / log³ n and per-level storage are pinned; `validate()`
  detects stale canonical subsets, sizes, and missing subtrees.
