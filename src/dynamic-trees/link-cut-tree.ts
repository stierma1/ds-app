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

/**
 * One link-cut node: an auxiliary splay node of its preferred path, plus (when it is the auxiliary
 * root of a path that hangs below another node) an element of that node's virtual splay tree.
 */
class LinkCutNode<T, A> {
  readonly id: NodeId;
  value: T;
  /** The node's own measure, including lazy path updates already applied to it. */
  measureSelf: A;
  /** Path aggregate of this auxiliary subtree in depth order, and in reverse order. */
  aggregate: A;
  reverseAggregate: A;
  /** Aggregate of every subtree hanging below this node through path-parent pointers. */
  virtualAggregate: A;
  /** `virtualAggregate` folded over the whole auxiliary subtree. */
  virtualTotal: A;
  /** Number of nodes hanging below this node through path-parent pointers. */
  virtualSize = 0;
  /** Nodes represented by this auxiliary subtree, including everything hanging below it. */
  fullSize = 1;
  /** Nodes in this auxiliary subtree. */
  size = 1;
  left: LinkCutNode<T, A> | null = null;
  right: LinkCutNode<T, A> | null = null;
  /** Splay parent, or the path-parent pointer when this node is an auxiliary root. */
  parent: LinkCutNode<T, A> | null = null;
  /** The children's subtrees still owe a reversal; this node's own pointers are already swapped. */
  reversed = false;
  /** Lazy deltas owed to the children, oldest first; at most one when `compose` is supplied. */
  pending: A[] = [];
  /** Virtual splay tree links (used only without an `inverse`). */
  vLeft: LinkCutNode<T, A> | null = null;
  vRight: LinkCutNode<T, A> | null = null;
  vParent: LinkCutNode<T, A> | null = null;
  /** Aggregate of the subtree totals of this virtual splay subtree. */
  vAggregate: A;
  /** Root of the virtual splay tree of the paths hanging below this node. */
  vRoot: LinkCutNode<T, A> | null = null;

  constructor(id: NodeId, value: T, measure: (value: T) => A, identity: A) {
    this.id = id;
    this.value = value;
    const aggregate = measure(value);
    this.measureSelf = aggregate;
    this.aggregate = aggregate;
    this.reverseAggregate = aggregate;
    this.virtualAggregate = identity;
    this.virtualTotal = identity;
    this.vAggregate = identity;
  }
}

/**
 * Link-cut tree over preferred paths stored as splay trees. Paths are ordered by depth; `access`
 * makes the current root-to-`v` path preferred, and splaying gives amortized O(log n) path queries.
 * `evert` lazy-reverses a path, which also swaps the forward and reverse aggregates so a
 * non-commutative monoid keeps its orientation along a path.
 *
 * Subtree aggregates use the virtual-subtree augmentation: every node also summarizes the
 * subtrees hanging below it through path-parent pointers. With an `inverse` that summary is kept
 * by `combine`/`inverse`; otherwise the hanging paths of a node are kept in a splay tree of their
 * totals (the rake trees of Tarjan and Werneck's self-adjusting top trees), so any monoid works.
 * Lazy path updates touch only the path aggregates, never the hanging-subtree summaries.
 */
export class LinkCutTree<T, A>
  extends DynamicForestBase<T>
  implements PathForest<T, A>, SubtreeForest<T, A>
{
  private readonly aggregateOptions: ResolvedAggregate<T, A>;
  private readonly nodes = new Map<NodeId, LinkCutNode<T, A>>();

  /** O(1); requires `measure`, `combine`, and `identity`. */
  constructor(options: DynamicTreeOptions<T, A>) {
    super();
    this.aggregateOptions = resolveAggregate(options, new.target.name);
  }

  /** O(n log n) amortized: restores live nodes and the serialized rooted orientation. */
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

  /** Shared deserialization for `LinkCutTree` and its subclasses. */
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
    // Top-down, so each child is still a singleton tree when it is hung below its parent.
    const pending = snapshot.nodes
      .map(([id]) => id)
      .filter((id) => !isChild.has(id));
    while (pending.length !== 0) {
      const parent = pending.pop() as NodeId;
      const parentNode = tree.nodes.get(parent) as LinkCutNode<T, A>;
      for (const child of children.get(parent) ?? []) {
        tree.attach(tree.nodes.get(child) as LinkCutNode<T, A>, parentNode);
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

  /** O(log n) amortized: reprices the node; this discards its accumulated path updates. */
  protected override onValueChanged(id: NodeId): void {
    const node = this.nodes.get(id) as LinkCutNode<T, A>;
    this.access(node);
    node.value = this.get(id);
    node.measureSelf = this.aggregateOptions.measure(node.value);
    this.pull(node);
  }

  /** O(1): identity aggregate used for an absent child. */
  private get identity(): A {
    return this.aggregateOptions.identity;
  }

  /** O(1): aggregate of every node represented by an auxiliary subtree (path plus hanging). */
  private total(node: LinkCutNode<T, A>): A {
    return this.aggregateOptions.combine(node.aggregate, node.virtualTotal);
  }

  /** O(1): true when `node` is the root of its auxiliary splay tree. */
  private isAuxRoot(node: LinkCutNode<T, A>): boolean {
    const parent = node.parent;
    return parent === null || (parent.left !== node && parent.right !== node);
  }

  /** O(1) with `compose`: applies one lazy delta to the path nodes of an auxiliary subtree. */
  private applyDelta(node: LinkCutNode<T, A>, delta: A): void {
    const apply = this.aggregateOptions.apply;
    if (apply === undefined) {
      throw new UnsupportedError("this forest has no apply callback");
    }
    node.aggregate = apply(node.aggregate, delta, node.size);
    node.reverseAggregate = apply(node.reverseAggregate, delta, node.size);
    node.measureSelf = apply(node.measureSelf, delta, 1);
    const compose = this.aggregateOptions.compose;
    if (compose !== undefined && node.pending.length !== 0) {
      node.pending[0] = compose(node.pending[0] as A, delta);
    } else {
      node.pending.push(delta);
    }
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

  /** O(1) per pending delta: pushes reversals and lazy deltas into the children. */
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

  /** O(1): recomputes sizes and the path and hanging-subtree summaries from the children. */
  private pull(node: LinkCutNode<T, A>): void {
    const { combine } = this.aggregateOptions;
    const identity = this.identity;
    const left = node.left;
    const right = node.right;
    node.size = 1 + (left === null ? 0 : left.size) + (right === null ? 0 : right.size);
    node.aggregate = combine3(
      combine,
      left === null ? identity : left.aggregate,
      node.measureSelf,
      right === null ? identity : right.aggregate,
    );
    node.reverseAggregate = combine3(
      combine,
      right === null ? identity : right.reverseAggregate,
      node.measureSelf,
      left === null ? identity : left.reverseAggregate,
    );
    node.fullSize =
      (left === null ? 0 : left.fullSize) +
      1 +
      (right === null ? 0 : right.fullSize) +
      node.virtualSize;
    node.virtualTotal = combine3(
      combine,
      left === null ? identity : left.virtualTotal,
      node.virtualAggregate,
      right === null ? identity : right.virtualTotal,
    );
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

  /**
   * O(log n) amortized: splays `node` to the root of its auxiliary tree. When that tree hangs
   * below another node, `node` takes over the old auxiliary root's slot in the owner's virtual
   * splay tree (the represented subtree, and so its total, is unchanged).
   */
  private splay(node: LinkCutNode<T, A>): void {
    const path: LinkCutNode<T, A>[] = [];
    let current: LinkCutNode<T, A> = node;
    path.push(current);
    while (!this.isAuxRoot(current)) {
      current = current.parent as LinkCutNode<T, A>;
      path.push(current);
    }
    const top = current;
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
    if (top !== node && node.parent !== null && this.aggregateOptions.inverse === undefined) {
      this.replaceVirtual(top, node);
    }
  }

  // ---------------------------------------------------------------------------------------------
  // Hanging subtrees: `virtualSize` / `virtualAggregate` bookkeeping.

  /** O(1): recomputes one element of a virtual splay tree. */
  private virtualPull(node: LinkCutNode<T, A>): void {
    node.vAggregate = combine3(
      this.aggregateOptions.combine,
      node.vLeft === null ? this.identity : node.vLeft.vAggregate,
      this.total(node),
      node.vRight === null ? this.identity : node.vRight.vAggregate,
    );
  }

  /** O(1): one rotation inside a virtual splay tree. */
  private virtualRotate(node: LinkCutNode<T, A>): void {
    const parent = node.vParent as LinkCutNode<T, A>;
    const grandparent = parent.vParent;
    if (parent.vLeft === node) {
      parent.vLeft = node.vRight;
      if (node.vRight !== null) {
        node.vRight.vParent = parent;
      }
      node.vRight = parent;
    } else {
      parent.vRight = node.vLeft;
      if (node.vLeft !== null) {
        node.vLeft.vParent = parent;
      }
      node.vLeft = parent;
    }
    parent.vParent = node;
    node.vParent = grandparent;
    if (grandparent !== null) {
      if (grandparent.vLeft === parent) {
        grandparent.vLeft = node;
      } else {
        grandparent.vRight = node;
      }
    }
    this.virtualPull(parent);
    this.virtualPull(node);
  }

  /** O(log n) amortized: splays an element to the root of its virtual splay (sub)tree. */
  private virtualSplay(node: LinkCutNode<T, A>): void {
    while (node.vParent !== null) {
      const parent = node.vParent;
      const grandparent = parent.vParent;
      if (grandparent !== null) {
        if ((grandparent.vLeft === parent) === (parent.vLeft === node)) {
          this.virtualRotate(parent);
        } else {
          this.virtualRotate(node);
        }
      }
      this.virtualRotate(node);
    }
  }

  /** O(1): `next` replaces `previous` as the element for the same hanging path. */
  private replaceVirtual(previous: LinkCutNode<T, A>, next: LinkCutNode<T, A>): void {
    const owner = next.parent as LinkCutNode<T, A>;
    next.vLeft = previous.vLeft;
    next.vRight = previous.vRight;
    next.vParent = previous.vParent;
    next.vAggregate = previous.vAggregate;
    if (next.vLeft !== null) {
      next.vLeft.vParent = next;
    }
    if (next.vRight !== null) {
      next.vRight.vParent = next;
    }
    if (next.vParent === null) {
      owner.vRoot = next;
    } else if (next.vParent.vLeft === previous) {
      next.vParent.vLeft = next;
    } else {
      next.vParent.vRight = next;
    }
    previous.vLeft = null;
    previous.vRight = null;
    previous.vParent = null;
  }

  /** O(1): records the auxiliary root `child` (whose path-parent is `owner`) as hanging. */
  private hang(owner: LinkCutNode<T, A>, child: LinkCutNode<T, A>): void {
    owner.virtualSize += child.fullSize;
    const inverse = this.aggregateOptions.inverse;
    if (inverse !== undefined) {
      owner.virtualAggregate = this.aggregateOptions.combine(
        owner.virtualAggregate,
        this.total(child),
      );
      return;
    }
    const root = owner.vRoot;
    child.vLeft = root;
    child.vRight = null;
    child.vParent = null;
    if (root !== null) {
      root.vParent = child;
    }
    this.virtualPull(child);
    owner.vRoot = child;
    owner.virtualAggregate = child.vAggregate;
  }

  /** O(log n) amortized: forgets the hanging path whose auxiliary root is `child`. */
  private unhang(owner: LinkCutNode<T, A>, child: LinkCutNode<T, A>): void {
    owner.virtualSize -= child.fullSize;
    const inverse = this.aggregateOptions.inverse;
    if (inverse !== undefined) {
      owner.virtualAggregate = this.aggregateOptions.combine(
        owner.virtualAggregate,
        inverse(this.total(child)),
      );
      return;
    }
    this.virtualSplay(child);
    const left = child.vLeft;
    const right = child.vRight;
    child.vLeft = null;
    child.vRight = null;
    let root: LinkCutNode<T, A> | null;
    if (left === null) {
      root = right;
      if (right !== null) {
        right.vParent = null;
      }
    } else {
      left.vParent = null;
      let last = left;
      while (last.vRight !== null) {
        last = last.vRight;
      }
      this.virtualSplay(last);
      last.vRight = right;
      if (right !== null) {
        right.vParent = last;
      }
      this.virtualPull(last);
      root = last;
    }
    owner.vRoot = root;
    owner.virtualAggregate = root === null ? this.identity : root.vAggregate;
  }

  // ---------------------------------------------------------------------------------------------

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
      if (last !== null) {
        this.unhang(current, last);
      }
      current.right = last;
      if (oldRight !== null) {
        this.hang(current, oldRight);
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

  /** O(log n) amortized: hangs the represented root `child` below `parent` (different trees). */
  private attach(child: LinkCutNode<T, A>, parent: LinkCutNode<T, A>): void {
    this.access(child);
    this.access(parent);
    child.parent = parent;
    this.hang(parent, child);
    this.pull(parent);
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
    // Splaying the predecessor pays for the walk down to it.
    this.splay(current);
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
    this.attach(childNode, parentNode);
    this.registerLink(child, parent);
    return true;
  }

  /**
   * O(log n) amortized: removes the edge from `child` to its represented parent. Returns `false`
   * for a root. The represented root of the parent's side is unchanged; `child` becomes a root.
   */
  cut(child: NodeId): boolean {
    this.assertNode(child);
    const parentId = this.parent(child);
    if (parentId === undefined) {
      return false;
    }
    const childNode = this.nodes.get(child) as LinkCutNode<T, A>;
    this.access(childNode);
    const ancestors = childNode.left as LinkCutNode<T, A>;
    childNode.left = null;
    ancestors.parent = null;
    this.pull(childNode);
    this.registerCut(child, parentId);
    return true;
  }

  /** O(log n) amortized: re-roots `v`'s tree at `v`. */
  evert(v: NodeId): void {
    this.assertNode(v);
    this.makeRoot(this.nodes.get(v) as LinkCutNode<T, A>);
  }

  /** O(log n) amortized: alias for `evert` matching the subtree-forest vocabulary. */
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
    return this.access(bNode).id;
  }

  /**
   * O(log n) amortized: everts `a`, accesses `b` so that `b`'s auxiliary tree is exactly the
   * `a`-to-`b` path, runs `read`, and restores the previous root. Throws RangeError when the
   * endpoints are disconnected.
   */
  private withPath<R>(a: NodeId, b: NodeId, read: (path: LinkCutNode<T, A>) => R): R {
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
    const result = read(bNode);
    this.makeRoot(savedRoot);
    return result;
  }

  /** O(log n) amortized: aggregate of every node on the `a`-to-`b` path, in `a`-to-`b` order. */
  pathAggregate(a: NodeId, b: NodeId): A {
    return this.withPath(a, b, (path) => path.aggregate);
  }

  /**
   * O(log n) amortized (with `compose`): applies one lazy delta to every node on the `a`-to-`b`
   * path. Throws UnsupportedError without an `apply` callback.
   */
  pathUpdate(a: NodeId, b: NodeId, delta: A): void {
    this.assertNode(a);
    this.assertNode(b);
    if (this.aggregateOptions.apply === undefined) {
      throw new UnsupportedError(
        "pathUpdate requires an apply callback in the constructor options",
      );
    }
    this.withPath(a, b, (path) => this.applyDelta(path, delta));
  }

  /** O(log n) amortized: number of edges on the `a`-to-`b` path. */
  pathLength(a: NodeId, b: NodeId): number {
    return this.withPath(a, b, (path) => path.size - 1);
  }

  /** O(log n) amortized: aggregate of the current rooted subtree at `v`. */
  subtreeAggregate(v: NodeId): A {
    this.assertNode(v);
    const node = this.nodes.get(v) as LinkCutNode<T, A>;
    this.access(node);
    // After access, `node` is the deepest node of its preferred path: its subtree is the node
    // itself plus everything hanging below it.
    return this.aggregateOptions.combine(node.measureSelf, node.virtualAggregate);
  }

  /** O(log n) amortized: aggregate of every node in `v`'s component. */
  treeAggregate(v: NodeId): A {
    this.assertNode(v);
    const node = this.nodes.get(v) as LinkCutNode<T, A>;
    this.access(node);
    return this.total(node);
  }

  /** O(log n) amortized: number of nodes in the current rooted subtree at `v`. */
  subtreeSize(v: NodeId): number {
    this.assertNode(v);
    const node = this.nodes.get(v) as LinkCutNode<T, A>;
    this.access(node);
    return 1 + node.virtualSize;
  }

  /**
   * O(n): checks the shared adjacency invariants, then every auxiliary splay tree (splay parent
   * links, sizes, forward/reverse path aggregates with pending deltas and reversal flags, hanging
   * summaries), that consecutive nodes of every preferred path and every path-parent pointer are
   * real edges covering the adjacency exactly once, and that each node's hanging size and
   * aggregate (and its virtual splay tree) match the paths hanging below it. Never mutates.
   */
  override validate(): true | string {
    const base = this.validateBase();
    if (base !== true) {
      return base;
    }
    if (this.nodes.size !== this._values.size) {
      return "link-cut node registry disagrees with the value registry";
    }
    const { combine, equals, apply, compose, inverse } = this.aggregateOptions;
    const identity = this.identity;
    const auxRootOf = new Map<LinkCutNode<T, A>, LinkCutNode<T, A>>();
    const pathTop = new Map<LinkCutNode<T, A>, LinkCutNode<T, A>>();
    const edges = new Set<string>();
    const edgeKey = (x: NodeId, y: NodeId): string => (x < y ? `${x},${y}` : `${y},${x}`);
    const addEdge = (x: LinkCutNode<T, A>, y: LinkCutNode<T, A>): string | undefined => {
      if (!this.neighbors(x.id).has(y.id)) {
        return `represented edge ${x.id}-${y.id} is not in the forest`;
      }
      const key = edgeKey(x.id, y.id);
      if (edges.has(key)) {
        return `edge ${key} is represented twice`;
      }
      edges.add(key);
      return undefined;
    };

    for (const [id, node] of this.nodes) {
      if (node.id !== id || this._values.get(id) !== node.value) {
        return `node ${id} disagrees with the value registry`;
      }
      if (apply === undefined && node.pending.length !== 0) {
        return `node ${id} has pending deltas without an apply callback`;
      }
      if (compose !== undefined && node.pending.length > 1) {
        return `node ${id} queues ${node.pending.length} pending deltas despite compose`;
      }
      if (!this.isAuxRoot(node)) {
        continue;
      }
      // In-order walk honoring lazy reversals: a node reached with parity `flip` is mirrored.
      const order: LinkCutNode<T, A>[] = [];
      const stack: Array<[LinkCutNode<T, A>, boolean]> = [];
      let current: LinkCutNode<T, A> | null = node;
      let flip = false;
      while (current !== null || stack.length !== 0) {
        while (current !== null) {
          if (auxRootOf.has(current)) {
            return `auxiliary tree repeats node ${current.id}`;
          }
          auxRootOf.set(current, node);
          stack.push([current, flip]);
          const next: LinkCutNode<T, A> | null = flip ? current.right : current.left;
          flip = flip !== current.reversed;
          current = next;
        }
        const [visited, visitedFlip] = stack.pop() as [LinkCutNode<T, A>, boolean];
        order.push(visited);
        current = visitedFlip ? visited.left : visited.right;
        flip = visitedFlip !== visited.reversed;
      }
      for (const member of order) {
        const problem = this.validateAuxNode(member);
        if (problem !== undefined) {
          return problem;
        }
      }
      for (let index = 1; index < order.length; index++) {
        const problem = addEdge(
          order[index - 1] as LinkCutNode<T, A>,
          order[index] as LinkCutNode<T, A>,
        );
        if (problem !== undefined) {
          return problem;
        }
      }
      pathTop.set(node, order[0] as LinkCutNode<T, A>);
    }
    if (auxRootOf.size !== this.nodes.size) {
      return "an auxiliary tree is not reachable from a root";
    }

    const hanging = new Map<LinkCutNode<T, A>, LinkCutNode<T, A>[]>();
    for (const [root, top] of pathTop) {
      const owner = root.parent;
      if (owner === null) {
        continue;
      }
      if (!this.nodes.has(owner.id) || this.nodes.get(owner.id) !== owner) {
        return `node ${root.id} has a path-parent that is not live`;
      }
      if (auxRootOf.get(owner) === root) {
        return `node ${root.id} has a path-parent inside its own auxiliary tree`;
      }
      const problem = addEdge(top, owner);
      if (problem !== undefined) {
        return `path-parent of node ${top.id}: ${problem}`;
      }
      const list = hanging.get(owner);
      if (list === undefined) {
        hanging.set(owner, [root]);
      } else {
        list.push(root);
      }
    }
    if (edges.size !== this._values.size - this._treeCount) {
      return "the auxiliary trees do not represent every forest edge";
    }

    for (const node of this.nodes.values()) {
      const children = hanging.get(node) ?? [];
      let size = 0;
      for (const child of children) {
        size += child.fullSize;
      }
      if (node.virtualSize !== size) {
        return `node ${node.id} has a stale hanging-subtree size`;
      }
      if (inverse !== undefined) {
        let expected = identity;
        for (const child of children) {
          expected = combine(expected, this.total(child));
        }
        if (!equals(node.virtualAggregate, expected)) {
          return `node ${node.id} has a stale hanging-subtree aggregate`;
        }
        if (node.vRoot !== null) {
          return `node ${node.id} has a virtual splay tree despite an inverse`;
        }
        continue;
      }
      const problem = this.validateVirtualTree(node, children.length);
      if (problem !== undefined) {
        return problem;
      }
    }
    for (const node of this.nodes.values()) {
      const isHanging = node.parent !== null && this.isAuxRoot(node);
      if (
        (!isHanging || inverse !== undefined) &&
        (node.vLeft !== null || node.vRight !== null || node.vParent !== null)
      ) {
        return `node ${node.id} has virtual links but does not hang below a node`;
      }
    }
    return true;
  }

  /** O(1): local checks of one auxiliary node against its children. */
  private validateAuxNode(current: LinkCutNode<T, A>): string | undefined {
    const { combine, equals, apply } = this.aggregateOptions;
    const identity = this.identity;
    const left = current.left;
    const right = current.right;
    for (const child of [left, right]) {
      if (child !== null && child.parent !== current) {
        return `node ${child.id} has a wrong splay parent`;
      }
    }
    const expectedSize =
      1 + (left === null ? 0 : left.size) + (right === null ? 0 : right.size);
    if (current.size !== expectedSize) {
      return `node ${current.id} has a stale auxiliary size`;
    }
    const expectedFullSize =
      (left === null ? 0 : left.fullSize) +
      1 +
      (right === null ? 0 : right.fullSize) +
      current.virtualSize;
    if (current.fullSize !== expectedFullSize) {
      return `node ${current.id} has a stale full subtree size`;
    }
    // A reversed flag means the children still owe a reversal, which swaps their aggregates.
    const forward = (child: LinkCutNode<T, A> | null): A =>
      child === null
        ? identity
        : current.reversed
          ? child.reverseAggregate
          : child.aggregate;
    const backward = (child: LinkCutNode<T, A> | null): A =>
      child === null
        ? identity
        : current.reversed
          ? child.aggregate
          : child.reverseAggregate;
    let leftForward = forward(left);
    let rightForward = forward(right);
    let leftReverse = backward(left);
    let rightReverse = backward(right);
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
    if (
      !equals(
        current.aggregate,
        combine3(combine, leftForward, current.measureSelf, rightForward),
      )
    ) {
      return `node ${current.id} has a stale aggregate`;
    }
    if (
      !equals(
        current.reverseAggregate,
        combine3(combine, rightReverse, current.measureSelf, leftReverse),
      )
    ) {
      return `node ${current.id} has a stale reverse aggregate`;
    }
    const expectedVirtual = combine3(
      combine,
      left === null ? identity : left.virtualTotal,
      current.virtualAggregate,
      right === null ? identity : right.virtualTotal,
    );
    if (!equals(current.virtualTotal, expectedVirtual)) {
      return `node ${current.id} has a stale hanging-subtree total`;
    }
    return undefined;
  }

  /** O(k): checks the virtual splay tree of `owner` against its `count` hanging paths. */
  private validateVirtualTree(
    owner: LinkCutNode<T, A>,
    count: number,
  ): string | undefined {
    const { combine, equals } = this.aggregateOptions;
    const root = owner.vRoot;
    const expectedAggregate = root === null ? this.identity : root.vAggregate;
    if (!equals(owner.virtualAggregate, expectedAggregate)) {
      return `node ${owner.id} has a stale hanging-subtree aggregate`;
    }
    if (root !== null && root.vParent !== null) {
      return `node ${owner.id} has a virtual root with a parent`;
    }
    let seen = 0;
    const stack: LinkCutNode<T, A>[] = root === null ? [] : [root];
    while (stack.length !== 0) {
      const element = stack.pop() as LinkCutNode<T, A>;
      seen++;
      if (seen > count) {
        return `node ${owner.id} has a virtual splay tree with extra elements`;
      }
      if (element.parent !== owner || !this.isAuxRoot(element)) {
        return `node ${element.id} is in the virtual tree of ${owner.id} but does not hang below it`;
      }
      for (const child of [element.vLeft, element.vRight]) {
        if (child !== null) {
          if (child.vParent !== element) {
            return `node ${child.id} has a wrong virtual parent`;
          }
          stack.push(child);
        }
      }
      const expected = combine3(
        combine,
        element.vLeft === null ? this.identity : element.vLeft.vAggregate,
        this.total(element),
        element.vRight === null ? this.identity : element.vRight.vAggregate,
      );
      if (!equals(element.vAggregate, expected)) {
        return `node ${element.id} has a stale virtual aggregate`;
      }
    }
    if (seen !== count) {
      return `node ${owner.id} has a virtual splay tree missing hanging paths`;
    }
    return undefined;
  }
}
