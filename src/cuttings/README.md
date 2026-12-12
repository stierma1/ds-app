# cuttings — cuttings, arrangements, and partition trees

Divide-and-conquer decompositions of space for sets of hyperplanes: `(1/r)`-cuttings,
hierarchical point location in arrangements, and partition trees for simplex range
searching. The module ships:

- `buildCutting` — a `(1/r)`-cutting of a bounding simplex; every cell is a simplex,
  stores the hyperplanes crossing it, and stays inside the `n/r` crossing bound.
- `HierarchicalCutting` / `buildArrangementLocator` — a hierarchy of `(1/2)`-cuttings
  that classifies a point against an arrangement in `O(log n)` descent plus the
  hyperplanes crossing the final leaf.
- `PartitionTree` / `buildPartitionTree` / `buildSimplexRangeSearch` — a linear-space
  partition tree over points with bounding-box pruning for closed-simplex queries.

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
  rng?: RandomSource | number;
}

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

- A `(1/r)`-cutting covers its `boundingSimplex` with interior-disjoint simplices and
  every cell is crossed by at most `n/r` hyperplanes.
- `Cutting.locate` returns the cell containing the point. Closed boundaries belong to
  every incident cell, so ties go to the lowest-index cell.
- `below` counts hyperplanes that lie entirely below the cell (the cell is on the
  positive side of `normal · x = offset`).
- `ArrangementLocator.locate` classifies the point as `above`, `below`, or `on` for
  every hyperplane without testing each one at the root. Each level adds the
  hyperplanes that lie entirely on one side of the selected cell, then recurses only
  into the hyperplanes crossing that cell.
- `PartitionTree.query` reports values whose points lie inside the closed simplex;
  `count` performs the same traversal without collecting values. Results follow
  insertion order. Plain points act as their own values unless a parallel value array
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
| `buildCutting` | `O(n r^{d−1} + C)` expected | `O(r^d log r)` cells expected | `O(\|C\|)` scan | `O(\|C\|)` |
| `HierarchicalCutting` | `O(n²)` expected in the plane | — | `O(log n + c)` | `O(n²)` expected |
| `PartitionTree` | `O(n log n)` | — | `O(n^{1−1/d} + k)` typical | `O(n)` |

`C` is the number of cells and `c` the number of hyperplanes crossing the final leaf.
Constants grow steeply with `d`; the implementation targets `d = 2`, with `d = 3` as a
functional secondary case.

### Notes

- **Cutting construction:** each heavy cell samples `2r` of its crossing hyperplanes,
  clips the cell by those lines until their arrangement is exhausted, then samples
  again from any remaining crossings. This gives the practical `O(r^d log r)` cell
  count while the final local check enforces the exact `n/r` bound.
- **Clipping:** a convex cell is split by a hyperplane and retriangulated on both
  sides. In the plane the clipped polygon is fanned into triangles; in space a
  clipped tetrahedron is coned from a vertex to its opposite facets. Signs and
  degeneracies use scale-aware tolerances derived from the cell's coordinates.
- **Hierarchy:** the root cutting uses `r = 2`. Each cell with more than 12 crossing
  hyperplanes recurses on exactly that crossing set inside the cell's bounding box.
  Parent cells contribute the hyperplanes that do not cross; boundary hyperplanes are
  re-tested so points lying exactly on a line are reported in `on`.
- **Partition tree:** points are split at the median of their widest axis. Nodes store
  axis-aligned bounding boxes, leaves test the closed simplex exactly, and queries
  prune subtrees whose boxes miss the simplex. The tree stores indices rather than
  copies of points, so `O(n)` space is shared with the point array.
- **Degeneracies:** parallel, concurrent, and duplicate hyperplanes are supported.
  Collinear or nearly degenerate cells are dropped only when they carry zero measure.
  The bounding simplex is perturbed outward by a scale-relative margin.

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
validation; boundary tie breaking; seeded reproducibility; corruption and overlap
detection; arrangement agreement with direct classification (including points on
concurrent lines); partition-tree agreement with a linear scan in 2D and 3D; value
carrying; bad-input rejection; and a small 3D cutting and arrangement. Run
`npm run benchmark:phase7-cuttings` for cutting build, locate, and validation;
hierarchical build, locate, and validation; and partition-tree build, query, count,
and validation measurements.
