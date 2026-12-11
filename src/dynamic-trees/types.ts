/** Stable integer handle for a node created by a dynamic forest. */
export type NodeId = number;

/**
 * Monoid used to summarize node values. `measure` maps a stored value to an aggregate,
 * `combine` must be associative with `identity` as its two-sided identity, and the optional
 * `apply` applies one lazy path update to an aggregate that covers `count` nodes.
 */
export interface AggregateOptions<T, A> {
  measure: (value: T) => A;
  combine: (x: A, y: A) => A;
  identity: A;
  apply?: (aggregate: A, delta: A, count: number) => A;
}

/**
 * Constructor options shared by the dynamic forests.
 *
 * - `equals` is used by `validate()` to compare a cached aggregate with its recomputation
 *   (defaults to SameValueZero; pass a tolerance for floating-point monoids).
 * - `compose(first, second)` merges two pending lazy deltas into one delta whose `apply` equals
 *   applying `first` and then `second`. With it every node holds at most one pending delta, which
 *   is what keeps `pathUpdate` and every later operation within their amortized O(log n) bounds;
 *   without it deltas are queued per node and a node's queue grows with the number of updates.
 * - `inverse` is an optional shortcut for the virtual-subtree augmentation: with it a node keeps
 *   the aggregate of its hanging subtrees by `combine`/`inverse` in O(1); without it the hanging
 *   subtrees are kept in a per-node splay tree. Either way subtree and tree aggregates are
 *   O(log n) amortized and combine nodes in an unspecified order, so they are meaningful for
 *   commutative monoids.
 * - `seed` is accepted for API symmetry with randomized structures; the forests are deterministic
 *   and do not use it.
 */
export interface DynamicTreeOptions<T, A> extends AggregateOptions<T, A> {
  seed?: number;
  equals?: (x: A, y: A) => boolean;
  compose?: (first: A, second: A) => A;
  inverse?: (value: A) => A;
}

/**
 * Handle-based forest whose edges change by `link` and `cut`. It is deliberately not a
 * `Container`: nodes are created by the structure, addressed by stable integers, and never copied.
 */
export interface DynamicForest<T> {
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

/** A dynamic forest with root-to-node path queries and root changes. */
export interface PathForest<T, A> extends DynamicForest<T> {
  evert(v: NodeId): void;
  lca(a: NodeId, b: NodeId): NodeId | undefined;
  pathAggregate(a: NodeId, b: NodeId): A;
  pathUpdate(a: NodeId, b: NodeId, delta: A): void;
  pathLength(a: NodeId, b: NodeId): number;
}

/** A dynamic forest with rerooting and subtree/tree aggregates. */
export interface SubtreeForest<T, A> extends DynamicForest<T> {
  reroot(v: NodeId): void;
  subtreeAggregate(v: NodeId): A;
  treeAggregate(v: NodeId): A;
  subtreeSize(v: NodeId): number;
}
