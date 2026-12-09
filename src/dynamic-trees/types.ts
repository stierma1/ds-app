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
 * Constructor options shared by the dynamic forests. `seed` fixes the Euler-tour treap
 * priorities; `equals` is used by `validate()` to compare aggregates (defaults to `Object.is`).
 */
export interface DynamicTreeOptions<T, A> extends AggregateOptions<T, A> {
  seed?: number;
  equals?: (x: A, y: A) => boolean;
  /**
   * Inverse used by the subtree augmentation of the link-cut tree and top tree. When omitted, a
   * numeric monoid with `identity === 0` defaults to negation; other monoids without an inverse fall
   * back to a reference walk for subtree queries.
   */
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
