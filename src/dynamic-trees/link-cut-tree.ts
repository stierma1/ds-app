import { UnsupportedError } from "../core/index.ts";
import type { ResolvedAggregate } from "./aggregate.ts";
import { combine3, resolveAggregate } from "./aggregate.ts";
import { DynamicForestBase } from "./forest-base.ts";
import { readForestSnapshot } from "./serialization.ts";
import type {
  DynamicTreeOptions,
  NodeId,
  PathForest,
  SubtreeForest,
} from "./types.ts";

/** One link-cut node: an auxiliary splay node plus its represented-tree value. */
class LinkCutNode<T, A> {
  readonly id: NodeId;
  value: T;
  measureSelf: A;
  aggregate: A;
  reverseAggregate: A;
  virtualAggregate: A;
  fullAggregate: A;
  virtualSize = 0;
  fullSize = 1;
  size = 1;
  left: LinkCutNode<T, A> | null = null;
  right: LinkCutNode<T, A> | null = null;
  parent: LinkCutNode<T, A> | null = null;
  reversed = false;
  pending: A[] = [];

  constructor(
    id: NodeId,
    value: T,
    measure: (value: T) => A,
    identity: A,
  ) {
    this.id = id;
    this.value = value;
    const aggregate = measure(value);
    this.measureSelf = aggregate;
    this.aggregate = aggregate;
    this.reverseAggregate = aggregate;
    this.virtualAggregate = identity;
    this.fullAggregate = aggregate;
  }
}

/**
 * Link-cut tree over preferred paths stored as splay trees. Paths are ordered by depth; `access`
 * makes the current root-to-`v` path preferred, and splaying gives amortized O(log n) path queries.
 * `evert` lazy-reverses a path, which also swaps the forward and reverse aggregates so a
 * non-commutative monoid keeps its orientation.
 *
 * Subtree and tree aggregates are provided as a reference walk over the explicit adjacency; they
 * use the stored values and are exact for structures that do not use lazy path updates.
 */
export class LinkCutTree<T, A>
  extends DynamicForestBase<T>
  implements PathForest<T, A>, SubtreeForest<T, A>
{
  private readonly aggregateOptions: ResolvedAggregate<T, A>;
  private readonly hasSubtreeAugmentation: boolean;
  private readonly nodes = new Map<NodeId, LinkCutNode<T, A>>();

  /** O(1); requires `measure`, `combine`, and `identity`. */
  constructor(options: DynamicTreeOptions<T, A>) {
    super();
    this.aggregateOptions = resolveAggregate(options, "LinkCutTree");
    this.hasSubtreeAugmentation = this.aggregateOptions.inverse !== undefined;
  }

  /** O(n log n): restores live nodes and the serialized rooted orientation. */
  static deserialize<T, A>(
    json: unknown,
    options: DynamicTreeOptions<T, A>,
  ): LinkCutTree<T, A> {
    const tree = new LinkCutTree<T, A>(options);
    return LinkCutTree.restoreInto<T, A, LinkCutTree<T, A>>(
      json,
      "LinkCutTree",
      tree,
    );
  }

  /** Shared deserialization for `LinkCutTree` and its `TopTree` subclass. */
  protected static restoreInto<T, A, N extends LinkCutTree<T, A>>(
    json: unknown,
    type: string,
    tree: N,
  ): N {
    const snapshot = readForestSnapshot<T>(json, type);
    for (const [id, value] of snapshot.nodes) {
      tree.restoreNode(id, value);
      tree.createNode(id, value);
    }
    tree.restoreEdges(snapshot.edges, snapshot.nodes.length);
    const children = new Map<NodeId, NodeId[]>();
    const isChild = new Set<NodeId>();
    for (const [child, parent] of snapshot.edges) {
      const siblings = children.get(parent);
      if (siblings === undefined) {
        children.set(parent, [child]);
      } else {
        siblings.push(child);
      }
      isChild.add(child);
    }
    const roots = snapshot.nodes
      .map(([id]) => id)
      .filter((id) => !isChild.has(id));
    const pending = roots.slice();
    while (pending.length !== 0) {
      const parent = pending.pop() as NodeId;
      const parentNode = tree.nodes.get(parent) as LinkCutNode<T, A>;
      for (const child of children.get(parent) ?? []) {
        const childNode = tree.nodes.get(child) as LinkCutNode<T, A>;
        tree.makeRoot(childNode);
        tree.access(parentNode);
        childNode.parent = parentNode;
        parentNode.virtualSize += childNode.fullSize;
        if (tree.hasSubtreeAugmentation) {
          parentNode.virtualAggregate = tree.aggregateOptions.combine(
            parentNode.virtualAggregate,
            childNode.fullAggregate,
          );
        }
        tree.pull(parentNode);
        pending.push(child);
      }
    }
    return tree;
  }

  protected override get serializationType(): string {
    return "LinkCutTree";
  }

  protected override createNode(id: NodeId, value: T): void {
    this.nodes.set(
      id,
      new LinkCutNode<T, A>(
        id,
        value,
        this.aggregateOptions.measure,
        this.aggregateOptions.identity,
      ),
    );
  }

  protected override removeNode(id: NodeId): void {
    this.nodes.delete(id);
  }

  protected override onValueChanged(id: NodeId): void {
    const node = this.nodes.get(id) as LinkCutNode<T, A>;
    this.access(node);
    this.pushDown(node);
    node.value = this.get(id);
    node.measureSelf = this.aggregateOptions.measure(node.value);
    this.pull(node);
  }

  /** O(1): identity aggregate used for an absent child. */
  private get identity(): A {
    return this.aggregateOptions.identity;
  }

  /** O(1): true when `node` is the root of its auxiliary splay tree. */
  private isAuxRoot(node: LinkCutNode<T, A>): boolean {
    const parent = node.parent;
    return parent === null || (parent.left !== node && parent.right !== node);
  }

  /** O(1): applies one lazy delta to a whole auxiliary subtree. */
  private applyDelta(node: LinkCutNode<T, A>, delta: A): void {
    const apply = this.aggregateOptions.apply;
    if (apply === undefined) {
      throw new UnsupportedError("this forest has no apply callback");
    }
    node.aggregate = apply(node.aggregate, delta, node.size);
    node.reverseAggregate = apply(node.reverseAggregate, delta, node.size);
    node.measureSelf = apply(node.measureSelf, delta, 1);
    if (this.hasSubtreeAugmentation) {
      node.fullAggregate = apply(node.fullAggregate, delta, node.size);
    }
    node.pending.push(delta);
  }

  /** O(1): swaps the logical order of an auxiliary subtree. */
  private applyReverse(node: LinkCutNode<T, A> | null): void {
    if (node === null) {
      return;
    }
    const left = node.left;
    node.left = node.right;
    node.right = left;
    const aggregate = node.aggregate;
    node.aggregate = node.reverseAggregate;
    node.reverseAggregate = aggregate;
    node.reversed = !node.reversed;
  }

  /** O(1) per pending flag: pushes reversals and lazy deltas into the children. */
  private pushDown(node: LinkCutNode<T, A>): void {
    if (node.reversed) {
      this.applyReverse(node.left);
      this.applyReverse(node.right);
      node.reversed = false;
    }
    if (node.pending.length !== 0) {
      const pending = node.pending;
      node.pending = [];
      for (const delta of pending) {
        if (node.left !== null) {
          this.applyDelta(node.left, delta);
        }
        if (node.right !== null) {
          this.applyDelta(node.right, delta);
        }
      }
    }
  }

  /** O(1): recomputes size and the forward/reverse aggregates from the children. */
  private pull(node: LinkCutNode<T, A>): void {
    const left = node.left;
    const right = node.right;
    node.size = 1 + (left === null ? 0 : left.size) + (right === null ? 0 : right.size);
    node.aggregate = combine3(
      this.aggregateOptions.combine,
      this.identity,
      left === null ? this.identity : left.aggregate,
      node.measureSelf,
      right === null ? this.identity : right.aggregate,
    );
    node.reverseAggregate = combine3(
      this.aggregateOptions.combine,
      this.identity,
      right === null ? this.identity : right.reverseAggregate,
      node.measureSelf,
      left === null ? this.identity : left.reverseAggregate,
    );
    node.fullSize =
      (left === null ? 0 : left.fullSize) +
      1 +
      (right === null ? 0 : right.fullSize) +
      node.virtualSize;
    if (this.hasSubtreeAugmentation) {
      node.fullAggregate = this.aggregateOptions.combine(
        this.aggregateOptions.combine(
          left === null ? this.identity : left.fullAggregate,
          node.measureSelf,
        ),
        this.aggregateOptions.combine(
          right === null ? this.identity : right.fullAggregate,
          node.virtualAggregate,
        ),
      );
    }
  }

  /** O(1): single rotation that preserves path-parent pointers. */
  private rotate(node: LinkCutNode<T, A>): void {
    const parent = node.parent as LinkCutNode<T, A>;
    const grandparent = parent.parent;
    if (parent.left === node) {
      parent.left = node.right;
      if (node.right !== null) {
        node.right.parent = parent;
      }
      node.right = parent;
    } else {
      parent.right = node.left;
      if (node.left !== null) {
        node.left.parent = parent;
      }
      node.left = parent;
    }
    parent.parent = node;
    node.parent = grandparent;
    if (grandparent !== null) {
      if (grandparent.left === parent) {
        grandparent.left = node;
      } else if (grandparent.right === parent) {
        grandparent.right = node;
      }
    }
    this.pull(parent);
    this.pull(node);
  }

  /** O(log n) amortized: splays `node` to the root of its auxiliary tree. */
  private splay(node: LinkCutNode<T, A>): void {
    const path: LinkCutNode<T, A>[] = [];
    let current: LinkCutNode<T, A> = node;
    path.push(current);
    while (!this.isAuxRoot(current)) {
      current = current.parent as LinkCutNode<T, A>;
      path.push(current);
    }
    for (let index = path.length - 1; index >= 0; index--) {
      this.pushDown(path[index] as LinkCutNode<T, A>);
    }
    while (!this.isAuxRoot(node)) {
      const parent = node.parent as LinkCutNode<T, A>;
      const grandparent = parent.parent;
      if (!this.isAuxRoot(parent)) {
        const sameSide =
          (parent.left === node) ===
          ((grandparent as LinkCutNode<T, A>).left === parent);
        if (sameSide) {
          this.rotate(parent);
        } else {
          this.rotate(node);
        }
      }
      this.rotate(node);
    }
  }

  /**
   * O(log n) amortized: makes the root-to-`node` path preferred and splays `node`. Returns the
   * topmost auxiliary node reached, which `lca` uses as the join point of the two preferred paths.
   */
  private access(node: LinkCutNode<T, A>): LinkCutNode<T, A> {
    let last: LinkCutNode<T, A> | null = null;
    let current: LinkCutNode<T, A> | null = node;
    while (current !== null) {
      this.splay(current);
      const oldRight = current.right;
      if (oldRight !== last) {
        if (oldRight !== null) {
          current.virtualSize += oldRight.fullSize;
          if (this.hasSubtreeAugmentation) {
            current.virtualAggregate = this.aggregateOptions.combine(
              current.virtualAggregate,
              oldRight.fullAggregate,
            );
          }
        }
        if (last !== null) {
          current.virtualSize -= last.fullSize;
          if (this.hasSubtreeAugmentation) {
            const inverse = this.aggregateOptions.inverse as (value: A) => A;
            current.virtualAggregate = this.aggregateOptions.combine(
              current.virtualAggregate,
              inverse(last.fullAggregate),
            );
          }
        }
      }
      current.right = last;
      if (last !== null) {
        last.parent = current;
      }
      this.pull(current);
      last = current;
      current = current.parent;
    }
    this.splay(node);
    return last as LinkCutNode<T, A>;
  }

  /** O(log n) amortized: makes `node` the represented root of its tree. */
  private makeRoot(node: LinkCutNode<T, A>): void {
    this.access(node);
    this.applyReverse(node);
  }

  /** O(log n) amortized: the represented root of `node`'s tree. */
  private rootNode(node: LinkCutNode<T, A>): LinkCutNode<T, A> {
    this.access(node);
    let current = node;
    this.pushDown(current);
    while (current.left !== null) {
      current = current.left;
      this.pushDown(current);
    }
    this.splay(current);
    return current;
  }

  /** O(log n) amortized: true when both handles are in the same tree. */
  connected(a: NodeId, b: NodeId): boolean {
    this.assertNode(a);
    this.assertNode(b);
    const left = this.rootNode(this.nodes.get(a) as LinkCutNode<T, A>);
    const right = this.rootNode(this.nodes.get(b) as LinkCutNode<T, A>);
    return left === right;
  }

  /** O(log n) amortized: the current represented root. */
  findRoot(v: NodeId): NodeId {
    this.assertNode(v);
    return this.rootNode(this.nodes.get(v) as LinkCutNode<T, A>).id;
  }

  /** O(log n) amortized: the current represented parent, or `undefined` for a root. */
  parent(v: NodeId): NodeId | undefined {
    this.assertNode(v);
    const node = this.nodes.get(v) as LinkCutNode<T, A>;
    this.access(node);
    if (node.left === null) {
      return undefined;
    }
    let current = node.left;
    this.pushDown(current);
    while (current.right !== null) {
      current = current.right;
      this.pushDown(current);
    }
    return current.id;
  }

  /**
   * O(log n) amortized: links a root `child` under `parent`. Returns `false` without changing the
   * forest when `child` is not a root or both handles already share a tree.
   */
  link(child: NodeId, parent: NodeId): boolean {
    this.assertNode(child);
    this.assertNode(parent);
    if (child === parent) {
      return false;
    }
    const childNode = this.nodes.get(child) as LinkCutNode<T, A>;
    const parentNode = this.nodes.get(parent) as LinkCutNode<T, A>;
    if (this.rootNode(childNode) !== childNode) {
      return false;
    }
    if (this.rootNode(parentNode) === childNode) {
      return false;
    }
    this.makeRoot(childNode);
    this.access(parentNode);
    childNode.parent = parentNode;
    parentNode.virtualSize += childNode.fullSize;
    if (this.hasSubtreeAugmentation) {
      parentNode.virtualAggregate = this.aggregateOptions.combine(
        parentNode.virtualAggregate,
        childNode.fullAggregate,
      );
    }
    this.pull(parentNode);
    this.registerLink(child, parent);
    return true;
  }

  /**
   * O(log n) amortized: removes the edge from `child` to its represented parent. Returns `false`
   * for a root.
   */
  cut(child: NodeId): boolean {
    this.assertNode(child);
    const parentId = this.parent(child);
    if (parentId === undefined) {
      return false;
    }
    const childNode = this.nodes.get(child) as LinkCutNode<T, A>;
    const parentNode = this.nodes.get(parentId) as LinkCutNode<T, A>;
    const savedRoot = this.rootNode(childNode);
    this.makeRoot(childNode);
    this.access(parentNode);
    this.pushDown(parentNode);
    if (parentNode.left === null) {
      return false;
    }
    const detached = parentNode.left;
    parentNode.left = null;
    detached.parent = null;
    this.pull(parentNode);
    this.makeRoot(savedRoot);
    this.registerCut(child, parentId);
    return true;
  }

  /** O(log n) amortized: re-roots `v`'s tree at `v`. */
  evert(v: NodeId): void {
    this.assertNode(v);
    this.makeRoot(this.nodes.get(v) as LinkCutNode<T, A>);
  }

  /** Alias for `evert` matching the subtree-forest vocabulary. */
  reroot(v: NodeId): void {
    this.evert(v);
  }

  /**
   * O(log n) amortized: lowest common ancestor under the current root, or `undefined` when the
   * handles are in different trees.
   */
  lca(a: NodeId, b: NodeId): NodeId | undefined {
    this.assertNode(a);
    this.assertNode(b);
    const aNode = this.nodes.get(a) as LinkCutNode<T, A>;
    const bNode = this.nodes.get(b) as LinkCutNode<T, A>;
    if (this.rootNode(aNode) !== this.rootNode(bNode)) {
      return undefined;
    }
    this.access(aNode);
    const join = this.access(bNode);
    return join.id;
  }

  /** O(log n) amortized: aggregate of every node on the `a`-to-`b` path. */
  pathAggregate(a: NodeId, b: NodeId): A {
    this.assertNode(a);
    this.assertNode(b);
    const aNode = this.nodes.get(a) as LinkCutNode<T, A>;
    const bNode = this.nodes.get(b) as LinkCutNode<T, A>;
    const savedRoot = this.rootNode(aNode);
    if (this.rootNode(bNode) !== savedRoot) {
      throw new RangeError("path endpoints are not connected");
    }
    this.makeRoot(aNode);
    this.access(bNode);
    const result = bNode.aggregate;
    this.makeRoot(savedRoot);
    return result;
  }

  /** O(log n) amortized: applies one lazy delta to every node on the `a`-to-`b` path. */
  pathUpdate(a: NodeId, b: NodeId, delta: A): void {
    this.assertNode(a);
    this.assertNode(b);
    if (this.aggregateOptions.apply === undefined) {
      throw new UnsupportedError(
        "pathUpdate requires an apply callback in the constructor options",
      );
    }
    const aNode = this.nodes.get(a) as LinkCutNode<T, A>;
    const bNode = this.nodes.get(b) as LinkCutNode<T, A>;
    const savedRoot = this.rootNode(aNode);
    if (this.rootNode(bNode) !== savedRoot) {
      throw new RangeError("path endpoints are not connected");
    }
    this.makeRoot(aNode);
    this.access(bNode);
    this.applyDelta(bNode, delta);
    this.makeRoot(savedRoot);
  }

  /** O(log n) amortized: number of edges on the `a`-to-`b` path. */
  pathLength(a: NodeId, b: NodeId): number {
    this.assertNode(a);
    this.assertNode(b);
    const aNode = this.nodes.get(a) as LinkCutNode<T, A>;
    const bNode = this.nodes.get(b) as LinkCutNode<T, A>;
    const savedRoot = this.rootNode(aNode);
    if (this.rootNode(bNode) !== savedRoot) {
      throw new RangeError("path endpoints are not connected");
    }
    this.makeRoot(aNode);
    this.access(bNode);
    const nodes = bNode.size;
    this.makeRoot(savedRoot);
    return nodes - 1;
  }

  /** O(size of subtree): reference walk used when the monoid has no inverse. */
  private referenceSubtreeAggregate(v: NodeId): A {
    const parentId = this.parent(v);
    let result = this.identity;
    const stack: Array<[NodeId, NodeId | undefined]> = [[v, parentId]];
    while (stack.length !== 0) {
      const [current, from] = stack.pop() as [NodeId, NodeId | undefined];
      result = this.aggregateOptions.combine(
        result,
        this.aggregateOptions.measure(this.get(current)),
      );
      for (const neighbor of this.neighbors(current)) {
        if (neighbor !== from) {
          stack.push([neighbor, current]);
        }
      }
    }
    return result;
  }

  /** O(size of tree): reference walk used when the monoid has no inverse. */
  private referenceTreeAggregate(v: NodeId): A {
    const root = this.findRoot(v);
    let result = this.identity;
    const stack: Array<[NodeId, NodeId | undefined]> = [[root, undefined]];
    while (stack.length !== 0) {
      const [current, from] = stack.pop() as [NodeId, NodeId | undefined];
      result = this.aggregateOptions.combine(
        result,
        this.aggregateOptions.measure(this.get(current)),
      );
      for (const neighbor of this.neighbors(current)) {
        if (neighbor !== from) {
          stack.push([neighbor, current]);
        }
      }
    }
    return result;
  }

  /**
   * O(log n) amortized: aggregate of the current rooted subtree at `v`. Requires an invertible
   * monoid; without an inverse the implementation falls back to an O(size) reference walk.
   */
  subtreeAggregate(v: NodeId): A {
    this.assertNode(v);
    if (!this.hasSubtreeAugmentation) {
      return this.referenceSubtreeAggregate(v);
    }
    const node = this.nodes.get(v) as LinkCutNode<T, A>;
    this.access(node);
    if (node.left === null) {
      return node.fullAggregate;
    }
    const inverse = this.aggregateOptions.inverse as (value: A) => A;
    return this.aggregateOptions.combine(
      node.fullAggregate,
      inverse(node.left.fullAggregate),
    );
  }

  /**
   * O(log n) amortized: aggregate of every node in `v`'s component. Requires an invertible
   * monoid; without an inverse the implementation falls back to an O(n) reference walk.
   */
  treeAggregate(v: NodeId): A {
    this.assertNode(v);
    if (!this.hasSubtreeAugmentation) {
      return this.referenceTreeAggregate(v);
    }
    const node = this.nodes.get(v) as LinkCutNode<T, A>;
    this.access(node);
    return node.fullAggregate;
  }

  /** O(log n) amortized: number of nodes in the current rooted subtree at `v`. */
  subtreeSize(v: NodeId): number {
    this.assertNode(v);
    const node = this.nodes.get(v) as LinkCutNode<T, A>;
    this.access(node);
    if (node.left === null) {
      return node.fullSize;
    }
    return node.fullSize - node.left.fullSize;
  }

  /**
   * O(n): checks the shared adjacency invariants, then every auxiliary splay tree's parent links,
   * sizes, aggregate summaries, and path-parent pointers.
   */
  override validate(): true | string {
    const base = this.validateBase();
    if (base !== true) {
      return base;
    }
    if (this.nodes.size !== this._values.size) {
      return "link-cut node registry disagrees with the value registry";
    }
    const visited = new Set<LinkCutNode<T, A>>();
    const auxIndex = new Map<LinkCutNode<T, A>, LinkCutNode<T, A>>();
    for (const node of this.nodes.values()) {
      if (!this.isAuxRoot(node)) {
        continue;
      }
      const stack: Array<[LinkCutNode<T, A>, boolean]> = [[node, false]];
      const local = new Set<LinkCutNode<T, A>>();
      while (stack.length !== 0) {
        const [current, expanded] = stack.pop() as [LinkCutNode<T, A>, boolean];
        if (!expanded) {
          if (local.has(current) || visited.has(current)) {
            return `auxiliary tree repeats node ${current.id}`;
          }
          local.add(current);
          stack.push([current, true]);
          if (current.right !== null) {
            stack.push([current.right, false]);
          }
          if (current.left !== null) {
            stack.push([current.left, false]);
          }
          continue;
        }
        if (current.left !== null) {
          if (current.left.parent !== current) {
            return `node ${current.left.id} has a wrong splay parent`;
          }
        }
        if (current.right !== null) {
          if (current.right.parent !== current) {
            return `node ${current.right.id} has a wrong splay parent`;
          }
        }
        const expectedSize =
          1 +
          (current.left === null ? 0 : current.left.size) +
          (current.right === null ? 0 : current.right.size);
        if (current.size !== expectedSize) {
          return `node ${current.id} has a stale auxiliary size`;
        }
        const expectedFullSize =
          (current.left === null ? 0 : current.left.fullSize) +
          1 +
          (current.right === null ? 0 : current.right.fullSize) +
          current.virtualSize;
        if (current.fullSize !== expectedFullSize) {
          return `node ${current.id} has a stale full subtree size`;
        }
        const left = current.left;
        const right = current.right;
        let leftForward =
          left === null
            ? this.identity
            : current.reversed
              ? left.reverseAggregate
              : left.aggregate;
        let rightForward =
          right === null
            ? this.identity
            : current.reversed
              ? right.reverseAggregate
              : right.aggregate;
        let leftReverse =
          left === null
            ? this.identity
            : current.reversed
              ? left.aggregate
              : left.reverseAggregate;
        let rightReverse =
          right === null
            ? this.identity
            : current.reversed
              ? right.aggregate
              : right.reverseAggregate;
        const apply = this.aggregateOptions.apply;
        if (apply !== undefined) {
          for (const delta of current.pending) {
            if (left !== null) {
              leftForward = apply(leftForward, delta, left.size);
              leftReverse = apply(leftReverse, delta, left.size);
            }
            if (right !== null) {
              rightForward = apply(rightForward, delta, right.size);
              rightReverse = apply(rightReverse, delta, right.size);
            }
          }
        }
        const expected = combine3(
          this.aggregateOptions.combine,
          this.identity,
          leftForward,
          current.measureSelf,
          rightForward,
        );
        if (!this.aggregateOptions.equals(current.aggregate, expected)) {
          return `node ${current.id} has a stale aggregate`;
        }
        const expectedReverse = combine3(
          this.aggregateOptions.combine,
          this.identity,
          rightReverse,
          current.measureSelf,
          leftReverse,
        );
        if (
          !this.aggregateOptions.equals(
            current.reverseAggregate,
            expectedReverse,
          )
        ) {
          return `node ${current.id} has a stale reverse aggregate`;
        }
        if (this.hasSubtreeAugmentation) {
          let leftFull =
            left === null ? this.identity : left.fullAggregate;
          let rightFull =
            right === null ? this.identity : right.fullAggregate;
          if (apply !== undefined) {
            for (const delta of current.pending) {
              if (left !== null) {
                leftFull = apply(leftFull, delta, left.size);
              }
              if (right !== null) {
                rightFull = apply(rightFull, delta, right.size);
              }
            }
          }
          const expectedFull = this.aggregateOptions.combine(
            this.aggregateOptions.combine(leftFull, current.measureSelf),
            this.aggregateOptions.combine(
              rightFull,
              current.virtualAggregate,
            ),
          );
          if (
            !this.aggregateOptions.equals(
              current.fullAggregate,
              expectedFull,
            )
          ) {
            return `node ${current.id} has a stale full subtree aggregate`;
          }
        }
      }
      for (const member of local) {
        visited.add(member);
        auxIndex.set(member, node);
      }
    }
    if (visited.size !== this.nodes.size) {
      return "an auxiliary tree is not reachable from a root";
    }
    for (const node of this.nodes.values()) {
      if (
        this.isAuxRoot(node) &&
        node.parent !== null &&
        auxIndex.get(node.parent) === auxIndex.get(node)
      ) {
        return `node ${node.id} has a path-parent inside its own auxiliary tree`;
      }
    }
    return true;
  }
}
