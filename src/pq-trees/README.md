# pq-trees — PQ trees, PC trees, and recognition

Structures that represent all permutations of a set in which given subsets
appear consecutively. A **PQ tree** represents a family of linear orders; a
**PC tree** represents a family of circular orders. The module also ships the
consecutive-ones test, interval-graph recognition, and planarity testing with a
combinatorial embedding.

```js
import {
  hasConsecutiveOnes,
  isIntervalGraph,
  PCTree,
  PQTree,
  testPlanarity,
} from 'ds-app/pq-trees';

const tree = new PQTree(5);
tree.reduce([0, 1]);      // true
tree.reduce([1, 2]);      // true
tree.frontier();          // one admissible order, e.g. [0, 1, 2, 3, 4]
tree.permutationCount;    // 12n
tree.reduce([0, 2]);      // false, 0 and 2 cannot be adjacent
tree.isNull();            // true

const circular = new PCTree(4);
circular.reduce([0, 1]);  // 0 and 1 become a circular arc
circular.frontier();      // one admissible linear representative
circular.permutationCount;

hasConsecutiveOnes([[0, 1], [1, 2], [2, 3]], 4); // [0, 1, 2, 3]
isIntervalGraph(graph);                          // boolean
testPlanarity(graph);                            // { planar, embedding?, obstruction? }
```

## Contract

```ts
interface ConsecutiveTree {
  readonly universe: number;
  readonly permutationCount: bigint;
  readonly kind: 'pq' | 'pc';
  reduce(subset: Iterable<number>): boolean;
  frontier(): number[];
  isNull(): boolean;
  validate(): true | string;
}

interface PlanarityResult {
  planar: boolean;
  embedding?: PlanarGraph;  // rotation system; coordinates are placeholders
  obstruction?: Edge[];     // Kuratowski subdivision when not planar
}
```

`ConsecutiveTree` is not a `Container`: it represents a set of permutations of
the universe, not a set of stored elements.

### Semantics

- **Universe.** `[0, universe)`. A subset is any iterable of integer element
  indices; duplicates are ignored. Elements outside the universe throw
  `RangeError`, non-integers throw `TypeError`.
- **Reduction.** `reduce(S)` restricts the represented permutations to those in
  which `S` is consecutive (one circular arc for PC trees). It returns `false`
  and leaves the tree null when no permutation remains. Empty, singleton, and
  universal subsets are no-ops (for PC trees also subsets whose complement has
  at most one element).
- **Null trees.** Once null, `reduce` still validates its argument (throwing
  as above) and then returns `false`;
  `permutationCount` is `0n`, `frontier()` is `[]`, and `validate()` is `true`
  (a null tree is a valid empty family).
- **Frontier and count.** `frontier()` returns one permitted linear
  permutation. `permutationCount` is the exact number of permitted linear
  permutations, so a PC frontier and its rotations are counted separately.
- **Validation.** `validate()` checks node kinds, child counts (P nodes have at
  least two children, Q nodes at least three), that every element occurs once,
  and that the current frontier satisfies every previous reduction.

## Algorithms

- **PQ tree.** The Booth-Lueker P/Q template rules over P nodes (arbitrary
  child order) and Q nodes (order up to reversal), applied in one bottom-up
  pass over the whole tree, so each reduction costs O(U) rather than
  Booth-Lueker's amortized O(|S|) pertinent-subtree bound. Children are
  classified full, empty, or partial with respect to the reduced subset;
  partial children are aligned and spliced through the templates. Every
  traversal uses an explicit stack, so arbitrarily deep trees are safe. Q nodes with two children are
  canonicalised to P nodes, whose families coincide because every PQ family is
  closed under reversal.
- **PC tree.** A circular order is represented by cutting the circle before
  each possible element and keeping one PQ tree per cut. With the cut at `c`,
  a subset `S` is circularly consecutive exactly when `S` is a linear interval
  (`c ∉ S`) or its complement is a linear interval (`c ∈ S`). Every circular
  order appears once per cut, so the frontier counts sum.
- **Consecutive ones.** Feed each row to one PQ tree as a reduction; the
  frontier is a valid column order.
- **Interval graphs.** Maximum cardinality search produces an elimination
  order in O(V + E); the Tarjan-Yannakakis test rejects non-chordal graphs
  (every interval graph is chordal), and for chordal graphs the same order
  yields the at most `V` maximal cliques (Fulkerson-Gross). The clique matrix
  has one row per vertex and one column per maximal clique; it has the
  consecutive-ones property exactly when the graph is an interval graph. Rows
  with at most one clique or with every clique are skipped, and identical rows
  are reduced once.
- **Planarity.** Brandes' left-right planarity test builds a rotation system;
  each vertex's cyclic order is a linked list, so high-degree vertices cost
  O(deg), not O(deg²).
  The embedding is constructed directly from the rotation system, so its
  coordinates are placeholders and the half-edge / face structure is exact
  (Euler's formula holds). A non-planar graph is reduced to a minimal
  non-planar subgraph by greedy edge deletion when the edge count is small
  enough; that subgraph is a subdivision of `K5` or `K3,3`.

## Complexity

`U` is the universe size, `S` the reduced subset, `R` the number of reductions,
`V`/`E` the graph size, and `m` the number of maximal cliques.

| Operation | Cost |
|-----------|------|
| `PQTree` construct | O(U) |
| `PQTree.reduce(S)` | O(U) |
| `PCTree` construct | O(U²) |
| `PCTree.reduce(S)` | O(U²) |
| `frontier` | O(U) |
| `permutationCount` | O(U) (`O(U)` factorial multiplications) |
| `validate` | O(U + Σ previous subsets) |
| `PQTree` space | O(U) |
| `PCTree` space | O(U²) |
| `hasConsecutiveOnes` | O(rows · columns + ones) |
| `isIntervalGraph` | O(V + E + m²) for interval graphs (more precisely O(V + E + D·m) for `D` distinct rows spanning 2..m−1 cliques); non-chordal graphs are rejected in O(V + E) |
| `testPlanarity` | O((V + E) log V) after the `E > 3V − 6` rejection |
| Obstruction extraction | O(E · (V + E) log V), capped by `E ≤ 500` |

The left-right test sorts outgoing edges by nesting depth, which is where the
`log V` factor comes from; removing that sort with bucket queues gives the
linear bound. The PC representation deliberately trades a factor of `U` in time
and space for a short, obviously correct reduction built on the PQ templates.

## Notes

- **Determinism.** Every structure is deterministic; no randomness is used.
- **P and Q nodes.** P nodes allow every permutation of their children. Q nodes
  allow exactly two orientations. Reversing a subtree reverses both the child
  order and each child's internal order.
- **Permutation counting.** A P node with `k` children contributes `k!`; a Q
  node with at least two children contributes `2`; leaves contribute `1`.
- **Embedding coordinates.** `PlanarGraph.fromRotationSystem` places vertices on
  a unit circle only to satisfy the finite-coordinate invariant. Use the
  half-edge and face API, not the coordinates, to inspect the embedding;
  geometric operations (`addEdge`, `locate`, `triangulate`) are not meaningful
  on it.
- **Embedding handles.** The embedding numbers vertices `0..V−1` in the order
  produced by `graph.vertices()`.
- **Self-loops and parallel edges.** `testPlanarity` ignores self-loops and
  collapses parallel edges: they do not affect planarity.
- **Obstructions.** Greedy deletion produces a minimal non-planar subgraph,
  which is a subdivision of `K5` or `K3,3`. For graphs with more than 500 edges
  the obstruction is omitted to keep the test near-linear.

## Tests and benchmarks

`tests/unit/pq-trees.test.ts` differential-tests `PQTree` and `PCTree` against
brute-force permutation enumeration for universes up to seven, checks the
documented example, null handling, shape and reduction corruption detection,
the consecutive-ones and interval-graph recognizers, and planarity on `K4`,
`K5`, `K3,3`, grids, and wheels. Every returned embedding is checked with
`PlanarGraph.validate()`. Regression tests pin deep-tree traversal (no stack
overflow), argument validation on null trees, linear degree scaling in
planarity, O(V + E) clique extraction on many small cliques, and rejection of
non-planar rotation systems.

Run `npm run benchmark:phase7-pq-trees` for PQ reductions, PC reductions,
frontier counting, consecutive-ones ordering, interval-graph recognition
(random intervals and 4096 disjoint `K8`s), and planarity on a 36×36 grid and
on wheels with 1000 and 100 000 spokes.
