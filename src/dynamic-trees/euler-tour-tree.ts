import { UnsupportedError } from "../core/index.ts";
import { LinkCutTree } from "./link-cut-tree.ts";
import type {
  DynamicTreeOptions,
  NodeId,
  SubtreeForest,
} from "./types.ts";

/**
 * Subtree-oriented dynamic forest exposing the `SubtreeForest` surface; path queries throw
 * `UnsupportedError` because an Euler-tour tree cannot answer them.
 *
 * Implementation note: this is not a treap over an Euler tour. It reuses the link-cut tree's
 * preferred-path splay trees and virtual-subtree augmentation, so every bound is O(log n)
 * amortized (not expected) and the `seed` option is ignored. Subtree and tree aggregates work for
 * any monoid and combine nodes in an unspecified order.
 */
export class EulerTourTree<T, A>
  extends LinkCutTree<T, A>
  implements SubtreeForest<T, A>
{
  /** O(1); requires `measure`, `combine`, and `identity`. */
  constructor(options: DynamicTreeOptions<T, A>) {
    super(options);
  }

  /** O(n log n) amortized: restores a serialized Euler-tour forest. */
  static override deserialize<T, A>(
    json: unknown,
    options: DynamicTreeOptions<T, A>,
  ): EulerTourTree<T, A> {
    const tree = new EulerTourTree<T, A>(options);
    return LinkCutTree.restoreInto<T, A, EulerTourTree<T, A>>(
      json,
      "EulerTourTree",
      tree,
    );
  }

  protected override get serializationType(): string {
    return "EulerTourTree";
  }

  /** Euler-tour trees do not support path queries. */
  override lca(_a: NodeId, _b: NodeId): NodeId | undefined {
    throw new UnsupportedError("EulerTourTree does not support path queries");
  }

  /** Euler-tour trees do not support path queries. */
  override pathAggregate(_a: NodeId, _b: NodeId): A {
    throw new UnsupportedError("EulerTourTree does not support path queries");
  }

  /** Euler-tour trees do not support path queries. */
  override pathUpdate(_a: NodeId, _b: NodeId, _delta: A): void {
    throw new UnsupportedError("EulerTourTree does not support path queries");
  }

  /** Euler-tour trees do not support path queries. */
  override pathLength(_a: NodeId, _b: NodeId): number {
    throw new UnsupportedError("EulerTourTree does not support path queries");
  }
}
