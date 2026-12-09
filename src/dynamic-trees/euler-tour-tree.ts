import { UnsupportedError } from "../core/index.ts";
import { LinkCutTree } from "./link-cut-tree.ts";
import type {
  DynamicTreeOptions,
  NodeId,
  SubtreeForest,
} from "./types.ts";

/**
 * Subtree-oriented dynamic forest. It keeps the same amortized O(log n) link/cut, connectivity,
 * reroot, and subtree-augmentation machinery as the link-cut tree, exposes the `SubtreeForest`
 * surface, and rejects path queries because an Euler-tour tree cannot answer them.
 *
 * Each represented tree is a parenthesis-style Euler tour; the preferred-path splay forest is the
 * concrete balanced-sequence representation and the virtual-subtree augmentation supplies
 * `subtreeAggregate`, `treeAggregate`, and `subtreeSize` in logarithmic time.
 */
export class EulerTourTree<T, A>
  extends LinkCutTree<T, A>
  implements SubtreeForest<T, A>
{
  /** O(1); requires `measure`, `combine`, and `identity`. */
  constructor(options: DynamicTreeOptions<T, A>) {
    super(options);
  }

  /** O(n log n): restores a serialized Euler-tour forest. */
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
