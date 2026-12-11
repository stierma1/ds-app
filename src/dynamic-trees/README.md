# dynamic-trees — link-cut trees, Euler-tour trees, and top trees

Dynamic forests from Part 25. Every edge change is a `link` or `cut` while path
and subtree queries remain logarithmic. Nodes are created by the structure, are
addressed by stable integer handles, and are never copied. The module ships:

- `LinkCutTree` — preferred-path splay trees with path aggregates, `evert`,
  `lca`, and lazy path updates.
- `EulerTourTree` — the subtree/reroot interface with logarithmic subtree and
  whole-tree aggregates; path queries are rejected. It reuses the link-cut
  machinery rather than a treap over an Euler tour, so its bounds are amortized
  and `seed` is ignored (see `docs/api/25-dynamic-trees.md`, which still
  describes a treap with expected bounds).
- `TopTree` — the path and subtree interface over the link-cut machinery,
  following Tarjan and Werneck.

`LinkCutTree` and `TopTree` implement `PathForest<T, A>`; `EulerTourTree` and
`TopTree` implement `SubtreeForest<T, A>`. `TopTree` implements both. A dynamic
forest is a handle-based structure, not a `Container`: it exposes `size`,
`treeCount`, and `validate()` directly.

## Contract

```ts
type NodeId = number;

interface AggregateOptions<T, A> {
  measure: (value: T) => A;
  combine: (x: A, y: A) => A;
  identity: A;
  apply?: (aggregate: A, delta: A, count: number) => A;
}

interface DynamicForest<T> {
  readonly size: number;
  readonly treeCount: number;
  makeNode(value: T): NodeId;
  deleteNode(v: NodeId): boolean;
  link(child: NodeId, parent: NodeId): boolean;
  cut(child: NodeId): boolean;
  connected(a: NodeId, b: NodeId): boolean;
  findRoot(v: NodeId): NodeId;
  parent(v: NodeId): NodeId | undefined;
  get(v: NodeId): T;
  set(v: NodeId, value: T): void;
  validate(): true | string;
}

interface PathForest<T, A> extends DynamicForest<T> {
  evert(v: NodeId): void;
  lca(a: NodeId, b: NodeId): NodeId | undefined;
  pathAggregate(a: NodeId, b: NodeId): A;
  pathUpdate(a: NodeId, b: NodeId, delta: A): void;
  pathLength(a: NodeId, b: NodeId): number;
}

interface SubtreeForest<T, A> extends DynamicForest<T> {
  reroot(v: NodeId): void;
  subtreeAggregate(v: NodeId): A;
  treeAggregate(v: NodeId): A;
  subtreeSize(v: NodeId): number;
}
```

Constructors take `DynamicTreeOptions<T, A>`, which extends `AggregateOptions`
with:

- `equals` — used by `validate()` to compare cached aggregates with their
  recomputation; defaults to SameValueZero (`-0` equals `0`, `NaN` equals
  `NaN`). Pass a tolerance for floating-point monoids.
- `compose(first, second)` — merges two pending lazy deltas into one whose
  `apply` equals applying `first` then `second`. Supply it with `apply`: it
  keeps at most one pending delta per node, which is what makes `pathUpdate`
  (and every later operation) O(log n) amortized. Without it deltas are queued
  per node and those queues grow with the number of updates.
- `inverse` — optional shortcut for the hanging-subtree summaries (O(1)
  `combine`/`inverse` bookkeeping instead of a per-node splay tree). Nothing is
  inferred: without it the per-node splay trees are used. With a floating-point
  inverse the summaries accumulate rounding error.
- `seed` — accepted and ignored; the forests are deterministic.

```js
new LinkCutTree({
  measure: (w) => w, combine: (a, b) => a + b, identity: 0,
  apply: (sum, delta, count) => sum + delta * count,
  compose: (first, second) => first + second,
});
new EulerTourTree({ measure: (w) => w, combine: (a, b) => a + b, identity: 0, seed: 7 });
new TopTree({ measure: (w) => w, combine: (a, b) => a + b, identity: 0 });
```

### Semantics

- `link(child, parent)` requires `child` to be a current root and `parent` to be
  in a different tree; otherwise it returns `false` and changes nothing.
- `cut(child)` removes the edge to `child`'s current parent and returns `false`
  for a root. The represented root is preserved.
- `evert(v)` / `reroot(v)` makes `v` the root of its tree.
- `pathAggregate`, `pathUpdate`, and `pathLength` throw `RangeError` when the
  endpoints are disconnected. `pathLength` counts edges, so `pathLength(v, v)`
  is `0`.
- `lca` is relative to the current root and returns `undefined` for nodes in
  different trees.
- `deleteNode(v)` returns `false` and changes nothing unless `v` is isolated.
- `pathUpdate` requires `apply`; without it, `pathUpdate` throws
  `UnsupportedError`. Path updates change node measures, not stored values:
  `get(v)` still returns the stored value, `set(v, value)` reprices `v` from
  `measure(value)` and drops the updates `v` had accumulated, and
  `serialize()` writes stored values only, so accumulated path updates do not
  survive a round trip.
- `subtreeAggregate` and `treeAggregate` combine nodes in an unspecified order,
  so they are meaningful for commutative monoids. `pathAggregate` respects path
  order (from `a` to `b`).
- `validate()` checks node counts, adjacency symmetry and acyclicity, auxiliary
  splay invariants (parent links, sizes, path and hanging-subtree aggregates),
  that preferred paths and path-parent pointers represent exactly the forest's
  edges, and the per-node hanging-subtree sizes, aggregates, and virtual splay
  trees. It never mutates.
- Values must not be `undefined`; invalid or dead handles throw `RangeError`.
  Aggregate callbacks and options are validated in the constructor.

`serialize()` emits `{ type, version, nodes: [[id, value], ...], edges:
[[child, parent], ...] }` with the current rooted orientation. The static
`deserialize(json, options)` factory preserves handles, values, edges, and
orientation.

## Complexity

`n` nodes, `s` nodes in the queried subtree.

| Operation | `LinkCutTree` | `EulerTourTree` | `TopTree` |
|-----------|---------------|-----------------|-----------|
| `makeNode` / `get` / `set` | O(1) / O(1) / O(log n) amortized | O(1) / O(1) / O(log n) amortized | O(1) / O(1) / O(log n) amortized |
| `deleteNode` (isolated) | O(1) | O(1) | O(1) |
| `link` / `cut` | O(log n) amortized | O(log n) amortized | O(log n) amortized |
| `connected` / `findRoot` / `parent` | O(log n) amortized | O(log n) amortized | O(log n) amortized |
| `evert` / `reroot` | O(log n) amortized | O(log n) amortized | O(log n) amortized |
| `lca` | O(log n) amortized | — | O(log n) amortized |
| `pathAggregate` / `pathLength` | O(log n) amortized | — | O(log n) amortized |
| `pathUpdate` | O(log n) amortized with `compose` | — | O(log n) amortized with `compose` |
| `subtreeAggregate` / `subtreeSize` | O(log n) amortized | O(log n) amortized | O(log n) amortized |
| `treeAggregate` | O(log n) amortized | O(log n) amortized | O(log n) amortized |
| Space | O(n) | O(n) | O(n) |

All three structures share the preferred-path splay machinery, so their bounds
are amortized. Every node also summarizes the subtrees hanging below it through
path-parent pointers (the virtual-subtree augmentation). With an `inverse` the
summary is kept by `combine`/`inverse`; otherwise each node keeps its hanging
paths in a splay tree of their totals (the rake trees of Tarjan and Werneck's
self-adjusting top trees), so subtree and tree aggregates are logarithmic for
any monoid.

`pathUpdate` applies the delta to the path aggregates of the accessed path and
defers it to the children; the hanging-subtree summaries are kept separately,
so subtree and tree aggregates see the updated measures for any `apply`.

## Validation details

- `LinkCutTree`/`TopTree`: each auxiliary splay tree is checked for parent
  consistency, cached sizes, forward and reverse aggregates (including pending
  lazy deltas and reversal flags) and hanging-subtree totals; consecutive nodes
  of each preferred path (in lazy-reversal-aware order) and each path-parent
  pointer must be forest edges, covering every edge exactly once; each node's
  hanging size, hanging aggregate, and virtual splay tree must match the paths
  that hang below it.
- `EulerTourTree` uses the same link-cut validation; its path-query methods throw
  `UnsupportedError`, so only the forest and subtree surface is reachable.
- Every forest also checks that the adjacency is symmetric, acyclic, and has
  `size - treeCount` edges, and that the value registry matches the live nodes.

## Example

```js
import { LinkCutTree, EulerTourTree } from 'ds-app/dynamic-trees';

const forest = new LinkCutTree({
  measure: (w) => w,
  combine: (a, b) => a + b,
  identity: 0,
});
const [a, b, c] = [forest.makeNode(1), forest.makeNode(2), forest.makeNode(3)];
forest.link(b, a);
forest.link(c, b);

forest.pathAggregate(a, c); // 6
forest.pathLength(a, c);    // 2
forest.lca(a, c);           // a
forest.evert(c);            // c is now the root
forest.pathAggregate(a, c); // 6
forest.cut(c);
forest.connected(a, c);     // false
forest.validate();          // true

const tours = new EulerTourTree({
  measure: (w) => w,
  combine: (a, b) => a + b,
  identity: 0,
  seed: 11,
});
const [x, y, z] = [tours.makeNode(1), tours.makeNode(2), tours.makeNode(3)];
tours.link(y, x);
tours.link(z, y);
tours.subtreeAggregate(y);  // 5
tours.subtreeSize(y);       // 2
tours.reroot(y);
tours.subtreeAggregate(y);  // 6
tours.validate();           // true
```

## Testing and benchmarks

`tests/unit/dynamic-trees.test.ts` runs differential tests against a naive
rooted forest after every random `link`, `cut`, `evert`, `reroot`, `set`,
`pathAggregate`, `lca`, subtree, and tree query; it also checks lazy path
updates (including non-additive `apply` callbacks and non-invertible monoids),
serialization round trips, corruption detection, timing guards for the
amortized bounds, and a 100,000-node path built without recursion. Run `npm run benchmark:phase7-dynamic-trees` for
construction, path, LCA, subtree, and reroot measurements.
