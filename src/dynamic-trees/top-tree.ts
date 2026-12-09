import { LinkCutTree } from "./link-cut-tree.ts";
import type { DynamicTreeOptions, NodeId, PathForest, SubtreeForest } from "./types.ts";

/**
 * Top tree reference built over the preferred-path machinery of `LinkCutTree`, following Tarjan and
 * Werneck. It exposes both the path interface (`pathAggregate`, `pathUpdate`, `lca`, `evert`) and
 * the subtree interface (`reroot`, `subtreeAggregate`, `treeAggregate`, `subtreeSize`).
 *
 * Path aggregates retain amortized O(log n) bounds. Subtree and tree aggregates use the explicit
 * adjacency walk inherited from the link-cut base and are exact for stored values.
 */
export class TopTree<T, A>
  extends LinkCutTree<T, A>
  implements PathForest<T, A>, SubtreeForest<T, A>
{
  /** O(1); requires `measure`, `combine`, and `identity`. */
  constructor(options: DynamicTreeOptions<T, A>) {
    super(options);
  }

  /** O(n log n): restores a serialized top tree. */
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
