# approximate — approximate geometric query structures

Point indexes and core-set constructions from Part 21. The module ships
`BBDTree`, `ApproximateKdTree`, and `AnnulusIndex`, which implement the shared
`ApproximateSpatialIndex<T>` contract, plus `EpsilonKernel` for approximate
extent, width, diameter, and minimum-enclosing-ball queries.

## Contract

```ts
interface ApproximateSpatialIndex<T> extends Container<T> {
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

new BBDTree<string>({ dimensions: 2, epsilon: 0.1 });
new ApproximateKdTree<string>({ dimensions: 2, epsilon: 0.1, leafSize: 8 });
new AnnulusIndex<string>({ dimensions: 3, epsilon: 0.05 });
```

- `dimensions` is required and must be a positive integer.
- `epsilon` is required, finite, and non-negative. `0` selects the exact mode
  that every shipped index supports.
- `leafSize` defaults to 8 and `maxDepth` to 32. They control the BBD-tree
  bucket and subdivision caps; the kd-tree accepts `leafSize` for API symmetry.
- `metric` defaults to Euclidean distance. With a custom metric the indexes fall
  back to an exact linear scan for nearest and annulus queries, because
  coordinate-box pruning is only a lower bound for Euclidean distance.
- `search(bounds, epsilon?)` returns every point inside the exact box and may
  also return points inside an `epsilon`-expanded box. Each axis is expanded by
  `epsilon * max(span, 1)`.
- `nearest` returns `undefined` only when the index is empty. `errorBound` is an
  upper bound on `distance / trueDistance` in `[1, 1 + epsilon]`.
- `nearestK(point, k = 1, epsilon?)` returns up to `k` results sorted by
  `(distance, insertion order)`; `k = 0` returns an empty array.
- `annulus(center, inner, outer)` returns the closed shell in insertion order.
  `inner > outer` throws `RangeError`.
- Duplicate points are allowed, and exact-mode ties keep insertion order.
- A mutation is recorded and the structure rebuilds before its next query.
- Out-of-range points, non-finite coordinates, negative or non-integer `k`,
  invalid epsilon, malformed annulus bounds, and `undefined` values throw
  `TypeError` or `RangeError`.

`EpsilonKernel` implements `Container<Point>`:

```ts
const kernel = new EpsilonKernel({ dimensions: 2, epsilon: 0.1 });
kernel.build(points);
kernel.extent();               // Bounds | undefined
kernel.width([1, 0]);          // projection width in a direction
kernel.diameter();             // largest pairwise distance in the kernel
kernel.minimumEnclosingBall(); // { center, radius } | undefined
kernel.toArray();              // kernel points in original insertion order
```

- In one dimension the kernel keeps the two endpoints. In two dimensions it is
  the exact convex hull. In higher dimensions sets up to `exactThreshold`
  (default 256) are retained exactly, and larger sets use deterministic
  farthest-point sampling plus the per-axis extremes.
- A custom metric forces the exact kernel because coordinate-based sampling
  would not respect it.
- `width(direction)` throws `RangeError` for a zero direction.
- `minimumEnclosingBall()` runs the Badoiu-Clarkson iteration and returns a ball
  that contains the kernel; its radius is the true farthest distance from the
  returned centre.

## Complexity

`n` points, `k` reported results, `d` dimensions, `ε` relative error.

| Operation | `BBDTree` | `ApproximateKdTree` | `AnnulusIndex` | `EpsilonKernel` |
|-----------|-----------|----------------------|----------------|-----------------|
| `build` | O(n log n) | O(n log n) | O(n log n) | O(n log n) |
| `insert`/`delete` | O(1) recorded, O(n log n) rebuild next query | O(1) recorded, O(n log n) rebuild next query | O(1) recorded, O(n log n) rebuild next query | — (rebuild with `build`) |
| Box `search` | O(log n + ε^{-(d-1)} + k) | O(log n + ε^{-(d-1)} + k) typical, O(n) worst | O(log n + ε^{-(d-1)} + k) | — |
| `nearest`/`nearestK` | O(ε^{-d} log n) | O(ε^{-d} log n) typical, O(n) worst | O(ε^{-d} log n) | — |
| `annulus` | O(log n + ε^{-(d-1)} + k) | O(log n + ε^{-(d-1)} + k) typical | O(log n + ε^{-(d-1)} + k) | — |
| `width`/`diameter` | — | — | — | O(k·d) / O(k²·d) |
| `minimumEnclosingBall` | — | — | — | O(k·d·iterations) |
| Space | O(n) | O(n) | O(n) | O(k) |

The BBD-tree bounds are worst case; the approximate kd-tree is typical case
only. The `ε` terms hide constants that grow quickly with dimension.

## Invariants

1. **BBD-tree:** every node's inner box is the tight box of its entries or the
   union of its children's inner boxes; it lies inside the node's outer cell;
   every child cell is contained in its parent cell; splits separate the left
   and right inner boxes on the recorded axis; leaf counts and the size counter
   match the active entries.
2. **Approximate kd-tree:** a node at depth `depth` splits on `depth % d`; the
   left subtree lies at or below the split coordinate and the right subtree at
   or above it; every node's stored box is the tight union of its entry and its
   children's boxes; counts and size match.
3. **AnnulusIndex:** shares the BBD-tree invariants.
4. **Epsilon kernel:** every stored point is finite and has the index dimension;
   the kernel contains no coincident duplicates; the size counter matches the
   stored points; every kernel point came from the last successfully built
   input.

`validate()` returns the first failure as a string and never mutates the index.
For a lazily dirty index it validates the live entry set until the next query.

## Serialization

```json
{
  "type": "BBDTree",
  "version": 1,
  "dimensions": 2,
  "epsilon": 0.1,
  "leafSize": 8,
  "maxDepth": 32,
  "entries": [[[1, 2], "a"]]
}
```

```json
{
  "type": "EpsilonKernel",
  "version": 1,
  "dimensions": 2,
  "epsilon": 0.1,
  "points": [[0, 0], [10, 0], [0, 10]]
}
```

`ApproximateKdTree` and `AnnulusIndex` use their own `type` tags.
`AnnulusIndex` also records `leafSize` and `maxDepth`. Metrics are not
serialized; pass the same function through `options`. A payload whose
dimensions, epsilon, or structural sizes differ from an explicit option throws
`TypeError`, and malformed payloads never produce a partially built index.

## Example

```js
import {
  AnnulusIndex,
  ApproximateKdTree,
  BBDTree,
  EpsilonKernel,
} from 'ds-app/approximate';

const bbd = new BBDTree({ dimensions: 2, epsilon: 0.1 });
bbd.insert([1, 1], 'a');
bbd.insert([4, 4], 'b');

bbd.nearest([1.05, 1.05]);            // { value: 'a', distance, errorBound <= 1.1 }
bbd.search({ min: [0, 0], max: [2, 2] }, 0.1); // ['a']
bbd.annulus([0, 0], 1, 3);            // points in the shell
bbd.validate();                       // true

const kd = new ApproximateKdTree({ dimensions: 2, epsilon: 0.2 });
kd.build([[[0, 0], 'x'], [[10, 10], 'y']]);
kd.nearestK([9, 9], 2);               // two results within the error bound

const ring = new AnnulusIndex({ dimensions: 2, epsilon: 0.1 });
ring.build([[[1, 0], 'near'], [[5, 0], 'mid'], [[20, 0], 'far']]);
ring.annulus([0, 0], 0.5, 6);         // ['near', 'mid']

const kernel = new EpsilonKernel({ dimensions: 2, epsilon: 0.1 });
kernel.build([[0, 0], [10, 0], [0, 10], [5, 5]]);
kernel.width([1, 0]);                 // 10
kernel.diameter();                    // Math.SQRT2 * 10
kernel.minimumEnclosingBall();
```

## Testing and benchmarks

- `tests/unit/approximate.test.ts` runs the shared contract over the three
  point indexes, randomized differential checks against exact brute force,
  per-query epsilon overrides, custom-metric fallback, duplicate and collinear
  inputs, serialization round trips, malformed payloads, and deliberate
  structural corruption.
- The same file checks `EpsilonKernel` against exhaustive two-dimensional
  width directions, exact extent and diameter, a brute-force minimum enclosing
  ball, large three-dimensional sampling, defensive copies, and validation
  failures.
- `npm run benchmark:phase6-approximate` compares build, k-NN, box-search, and
  annulus-query times at epsilon 0, 0.1, and 0.5 in 2D, 3D, and 4D against a
  linear scan.
