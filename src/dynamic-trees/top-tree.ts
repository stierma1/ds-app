import { LinkCutTree } from "./link-cut-tree.ts";
import type { DynamicTreeOptions, NodeId, PathForest, SubtreeForest } from "./types.ts";

/**
 * Top tree built over the preferred-path machinery of `LinkCutTree`, following Tarjan and Werneck:
 * preferred paths are the compress trees and each node's hanging subtrees form its rake tree (a
 * splay tree of subtree totals, or a `combine`/`inverse` summary when an inverse is supplied). It
 * exposes both the path interface (`pathAggregate`, `pathUpdate`, `lca`, `evert`) and the subtree
 * interface (`reroot`, `subtreeAggregate`, `treeAggregate`, `subtreeSize`), all O(log n) amortized
 * for any monoid; subtree and tree aggregates combine nodes in an unspecified order.
 */
export class TopTree<T, A>
  extends LinkCutTree<T, A>
  implements PathForest<T, A>, SubtreeForest<T, A>
{
  /** O(1); requires `measure`, `combine`, and `identity`. */
  constructor(options: DynamicTreeOptions<T, A>) {
    super(options);
  }

  /** O(n log n) amortized: restores a serialized top tree. */
  static override deserialize<T, A>(
    json: unknown,
    options: DynamicTreeOptions<T, A>,
  ): TopTree<T, A> {
    const tree = new TopTree<T, A>(options);
    return LinkCutTree.restoreInto<T, A, TopTree<T, A>>(
      json,
      "TopTree",
      tree,
    );
  }

  protected override get serializationType(): string {
    return "TopTree";
  }

  /** O(log n) amortized: the lowest common ancestor under the current root. */
  override lca(a: NodeId, b: NodeId): NodeId | undefined {
    return super.lca(a, b);
  }
}
