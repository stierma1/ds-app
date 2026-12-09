# Part 21 — Approximate Geometric Query Structures

**Module:** `ds-app/approximate` · **Source:** `src/approximate/` · **Status:** done

## Scope

Structures that trade exactness for speed on high-dimensional geometric queries:
approximate range searching, approximate nearest-neighbor search, annulus
queries, BBD-trees, and epsilon-kernel/core-set constructions. Every query
carries an explicit error parameter.

The module ships `BBDTree`, `ApproximateKdTree`, and `AnnulusIndex`, which
implement the approximate point-index contract, plus `EpsilonKernel` for
approximate extent, width, diameter, and minimum-enclosing-ball queries.

## Common API

```ts
import type { Bounds, Container, Point } from 'ds-app/core';
import type { Metric } from 'ds-app/spatial';

export interface ApproximateResult<T> {
  value: T;
  distance: number;
  errorBound: number;
}

export interface ApproximateSpatialIndex<T> extends Container<T> {
  readonly epsilon: number;
  readonly dimensions: number;
  insert(point: Point, value: T): void;
  delete(point: Point, value?: T): boolean;
  build(points: Iterable<readonly [Point, T]>): void;
  search(bounds: Bounds, epsilon?: number): T[];
  nearest(point: Point, epsilon?: number): ApproximateResult<T> | undefined;
  nearestK(point: Point, k: number, epsilon?: number): ApproximateResult<T>[];
  annulus(center: Point, inner: number, outer: number): T[];
}

export interface ApproximateOptions {
  dimensions: number;
  epsilon: number;
  metric?: Metric;
  leafSize?: number;
  maxDepth?: number;
}

export interface EpsilonKernelOptions {
  dimensions: number;
  epsilon: number;
  metric?: Metric;
  exactThreshold?: number;
}

export interface MinimumEnclosingBall {
  center: Point;
  radius: number;
}

export class EpsilonKernel extends ContainerBase<Point> {
  readonly dimensions: number;
  readonly epsilon: number;
  readonly exactThreshold: number;
  build(points: Iterable<Point>): void;
  extent(): Bounds | undefined;
  width(direction: Point): number;
  diameter(): number;
  minimumEnclosingBall(): MinimumEnclosingBall | undefined;
}
```

### Semantics

- `epsilon` is a required, finite, non-negative relative error. Every shipped
  point index also supports the exact mode `epsilon = 0`; there is no
  `UnsupportedError` path. A per-query `epsilon` overrides the construction
  value.
- `search(bounds, epsilon)` returns every point inside `bounds` and may also
  return points inside an `epsilon`-expanded boundary. The expansion is
  `epsilon * max(span, 1)` on each axis, so a point or line query still has a
  usable tolerance band. An exact-inside point is never omitted, and every
  reported point lies inside the expanded box. Which band points are reported
  depends on the tree (a cell inside the expanded box is reported whole, a cell
  that misses `bounds` is skipped), but is deterministic for a fixed build.
- `nearest` returns a point whose distance is at most `(1 + epsilon)` times the
  true nearest distance. `errorBound` is an honest upper bound on
  `distance / trueDistance`: it is `1` when the search was exact, and never
  exceeds `1 + epsilon`. `undefined` means the index is empty.
- `nearestK` returns up to `k` results in `(distance, insertion order)` order.
  The bound applies to each reported rank: the reported distance is at most
  `(1 + epsilon)` times the corresponding true rank distance. `k = 0` returns
  an empty array.
- `annulus(center, inner, outer)` reports the points whose distance lies in the
  closed shell `[inner, outer]`, in insertion order. The implementation returns
  the exact shell; relaxation is permitted but never needed. `inner > outer`
  throws `RangeError`.
- Results are deterministic for a fixed build and query. In approximate mode a
  distance tie may resolve differently from exact mode because equal-distance
  candidates can be pruned; exact mode preserves insertion order.
- Duplicate points are allowed. `delete(point, value)` removes the first active
  matching value; `delete(point)` removes the first active matching point.
- Mutations are recorded and the structure is rebuilt before its next query,
  matching the lazy-rebuild pattern used by the other Phase 6 indexes.
- With a custom metric the BBD-tree, kd-tree, and annulus index fall back to an
  exact linear scan for `nearest`, `nearestK`, and `annulus`, because
  coordinate-box pruning is only a valid lower bound for Euclidean distance.
  Box `search` is coordinate-based and remains pruned.
- `validate()` checks the size counter, stored points and values, epsilon bounds,
  and the structure-specific decomposition. A lazily dirty index validates its
  live entry set until the next rebuild.

## Implementations and complexity

`n` points, `k` reported results, `d` dimensions, `ε` relative error.

| Structure | Build | Range query | Nearest | Space |
|-----------|-------|-------------|---------|-------|
| `BBDTree` | O(n log n) | O(log n + ε^{-(d-1)} + k) | O(ε^{-d} log n) | O(n) |
| `ApproximateKdTree` | O(n log n) | O(log n + ε^{-(d-1)} + k) typical, O(n) worst | O(ε^{-d} log n) typical, O(n) worst | O(n) |
| `EpsilonKernel` | O(n log n); O(n·d²) for d ≥ 3 with ε > 0 above `exactThreshold`, O(n) in 1-D | — | — | O(min(n, ε^{-(d-1)})) for d ≥ 3; the hull (up to n) in 2-D; 2 points in 1-D |
| `AnnulusIndex` | O(n log n) | O(log n + ε^{-(d-1)} + k) box; `annulus` O(n) worst | O(ε^{-d} log n) | O(n) |

Definitions: `n` points, `k` reported results, `d` dimensions, `ε` relative
error. The BBD-tree bounds are worst case and deterministic (Arya and Mount);
the approximate kd-tree has no worst-case guarantee and is listed with its
typical cost. Constants hidden by the `ε` terms grow quickly with dimension;
these structures are most useful for moderate `d` or with a larger `ε`.

The range-query bound is the Arya-Mount approximate range-search bound for a
box query of bounded aspect ratio: the search prunes cells that miss the exact
box and reports a cell whole once it lies inside the expanded box, so only cells
that meet the exact box and cross the expanded boundary are opened. Because the
tolerance is per axis (`ε·max(span, 1)`), a box whose shortest padded side is
`ρ` times its diameter pays O(log n + (ερ)^{-(d-1)} + k). `k` counts every
reported point, including band points. `nearestK` adds O(k log n).

Insertion and deletion are O(1) to record; the accumulated work is paid at the
next query by one O(n log n) rebuild, so a batch of mutations followed by a
query is O(n log n) for the batch. `annulus` is an exact shell query on the
same tree, and no ε-relaxation applies to it, so the ε^{-(d-1)} bound does not
hold: every cell crossing either boundary sphere must be opened down to its
points. It costs O(n) in the worst case (for example, all points just outside
the outer sphere) and O(log n + m + k) in practice, `m` the points stored in
leaves that cross a boundary sphere.

### Notes

- **BBD-tree (box-decomposition tree):** each node's cell is a quadtree box
  (`outer`) minus at most one quadtree box (`hole`), and the node also keeps
  the tight box of its entries. The build Morton-sorts the points, forms the
  compressed quadtree, and alternates fair (midpoint) splits with centroid
  shrinks, so the entry count falls by a factor 2/3 within every three levels:
  depth is at most `3 log_{3/2}(n / leafSize) + 3`, and a leaf holds at most
  `leafSize` entries unless they coincide (or the `maxDepth` cap, default 192,
  is lowered below that depth). A range query descends only where the inner
  box intersects and reports a whole subtree once its inner box is contained.
  Nearest-neighbour search is best-first and stops once the closest unvisited
  box is beyond the current worst distance divided by `1 + ε`.
- **Approximate kd-tree:** a balanced median-split tree with a tight box at
  every node. A range of at most `leafSize` entries (default 8) becomes one
  leaf bucket kept in insertion order; a larger range splits at its median on
  `depth % d`, so the depth is at most `ceil(log2(n / leafSize))` and the tree
  has O(n / leafSize) nodes. It prunes a subtree when its box distance exceeds the current
  worst distance divided by `1 + ε`; without the bounded-cell guarantee its
  worst case is linear, but it is simple and fast in practice.
- **Epsilon-kernel:** a small subset preserving the set's extent and width. In
  one dimension it keeps the two endpoints; in two dimensions it is the exact
  convex hull, so width in every direction and diameter are preserved exactly;
  in higher dimensions inputs up to `exactThreshold` points (or with `ε = 0`)
  are retained exactly, and larger inputs use the Agarwal-Har-Peled-Varadarajan
  grid construction (fattening affine frame, then the lowest and highest point
  of every column of side `ε·r/sqrt(d-1)`, `r` the frame simplex's inradius)
  plus the per-axis extremes, which keeps every directional width within a
  factor `1 - ε`. That construction's size is O(ε^{-(d-1)}) for fixed `d`
  (at most twice the input); the O(ε^{-(d-1)/2}) size of the
  Agarwal-Har-Peled-Varadarajan refinement is not implemented.
  `minimumEnclosingBall` runs the
  Badoiu-Clarkson iterative update over the kernel and returns a ball that
  contains the kernel; the radius is the true farthest distance from the
  returned centre.
- **Annulus/ring queries:** report points in a distance shell; the traversal
  discards a cell entirely inside the hole using a farthest-corner bound and a
  cell outside the ring using a nearest-corner bound.
- Exact range searching is available in Parts 15 and 17; this part is for cases
  where the exact structure's query cost is dominated by dimension.

## Serialization

The point indexes serialize the shared approximate shape. `BBDTree` and
`AnnulusIndex` also record `maxDepth`; every point index records `leafSize`:

```json
{
  "type": "BBDTree",
  "version": 1,
  "dimensions": 2,
  "epsilon": 0.1,
  "leafSize": 8,
  "maxDepth": 32,
  "entries": [[[1, 1], "a"], [[4, 4], "b"]]
}
```

`EpsilonKernel` serializes the kernel points, not the original input:

```json
{
  "type": "EpsilonKernel",
  "version": 1,
  "dimensions": 2,
  "epsilon": 0.1,
  "points": [[0, 0], [10, 0], [0, 10]]
}
```

Metrics are functions and are not serialized. `deserialize(json, options?)`
rebuilds the structure; pass the same `metric` through `options` when it is not
Euclidean. Supplying `options.dimensions`, `options.epsilon`, or a structural
size that differs from the payload throws `TypeError`. Malformed payloads never
produce a partially populated structure.

## Example

```js
import { BBDTree, EpsilonKernel } from 'ds-app/approximate';

const index = new BBDTree({ dimensions: 2, epsilon: 0.1 });
index.insert([1, 1], 'a');
index.insert([4, 4], 'b');

index.nearest([1.05, 1.05]);            // value 'a', errorBound <= 1.1
index.search({ min: [0, 0], max: [2, 2] }, 0.1); // ['a']
index.annulus([0, 0], 1, 3);             // points in the shell
index.validate();                        // true

const kernel = new EpsilonKernel({ dimensions: 2, epsilon: 0.1 });
kernel.build([[0, 0], [10, 0], [0, 10], [5, 5]]);
kernel.width([1, 0]);                    // 10
kernel.diameter();                       // sqrt(200)
kernel.minimumEnclosingBall();           // approximate enclosing ball
kernel.validate();                       // true
```

## Conformance checklist

- Approximate nearest results are compared against exact brute force; the
  distance ratio never exceeds `1 + ε`, and the reported `errorBound` is an
  upper bound on the realized ratio and at most `1 + ε`.
- Approximate range queries never omit an exact-inside point, and every reported
  point lies inside the epsilon-expanded box.
- `epsilon = 0` runs the exact mode of every shipped index; query-level epsilon
  overrides are validated and supported.
- Degenerate data (coincident points, collinear points, empty input) respects
  the error bound and deterministic exact-mode ordering.
- Core-set size and width approximation are checked exhaustively on small sets;
  in two dimensions the kernel width equals the true width in every tested
  direction, and the diameter and extent are exact.
- `validate()` detects an invalid epsilon and a cell or stored box outside its
  parent.
- Serialization round-trips every structure and rejects malformed payloads
  atomically.

## Testing and benchmarks

- `tests/unit/approximate.test.ts` runs one contract suite over `BBDTree`,
  `AnnulusIndex`, and `ApproximateKdTree`, randomized differential checks
  against exact brute force for nearest, k-NN, range, and annulus queries,
  per-query epsilon overrides, custom-metric fallbacks, degenerate data,
  serialization round trips, and deliberate structural corruption.
- The same file checks `EpsilonKernel` width on exhaustive two-dimensional
  directions, exact extent and diameter, minimum-enclosing-ball accuracy
  against a brute-force circle, higher-dimensional sampling, and validation.
- `npm run benchmark:phase6-approximate` compares build, k-NN, box-search, and
  annulus-query times for epsilon 0, 0.1, and 0.5 in 2D, 3D, and 4D against a
  linear scan.
