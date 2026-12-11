import { assertDefined, assertInteger } from "../core/index.ts";
import type { DynamicForest, NodeId } from "./types.ts";
import { serializeForestSnapshot } from "./serialization.ts";

/**
 * Shared handle registry for the dynamic forests: stable node ids, values, the undirected adjacency
 * used for `deleteNode`/validation, the component count, and serialization plumbing.
 *
 * Subclasses supply the auxiliary structure (splay paths, Euler tours, clusters) and decide the
 * current rooted orientation through `parent`.
 */
export abstract class DynamicForestBase<T> implements DynamicForest<T> {
  protected readonly _values = new Map<NodeId, T>();
  protected readonly _adjacency = new Map<NodeId, Set<NodeId>>();
  protected _nextId = 0;
  protected _treeCount = 0;

  /** O(1): number of live nodes. */
  get size(): number {
    return this._values.size;
  }

  /** O(1): number of connected components. */
  get treeCount(): number {
    return this._treeCount;
  }

  /** Serialized `type` tag used by `serialize` and the static `deserialize` factories. */
  protected abstract get serializationType(): string;

  abstract link(child: NodeId, parent: NodeId): boolean;
  abstract cut(child: NodeId): boolean;
  abstract connected(a: NodeId, b: NodeId): boolean;
  abstract findRoot(v: NodeId): NodeId;
  abstract parent(v: NodeId): NodeId | undefined;
  abstract validate(): true | string;

  /** O(1): registers a freshly allocated node with the subclass structure. */
  protected abstract createNode(id: NodeId, value: T): void;

  /** O(1): discards a node that `deleteNode` has already proven isolated. */
  protected abstract removeNode(id: NodeId): void;

  /** O(log n) amortized: updates the subclass aggregate after `set`. */
  protected abstract onValueChanged(id: NodeId): void;

  /** O(1): allocates a stable integer handle and stores `value`. */
  makeNode(value: T): NodeId {
    assertDefined(value, "value");
    const id = this._nextId++;
    this._values.set(id, value);
    this._adjacency.set(id, new Set());
    this._treeCount++;
    try {
      this.createNode(id, value);
    } catch (error) {
      this._values.delete(id);
      this._adjacency.delete(id);
      this._treeCount--;
      this._nextId--;
      throw error;
    }
    return id;
  }

  /**
   * O(1) plus the subclass check: removes an isolated node. A node with any incident edge is not
   * isolated, so this returns `false` and changes nothing.
   */
  deleteNode(v: NodeId): boolean {
    this.assertNode(v);
    const neighbors = this._adjacency.get(v) as Set<NodeId>;
    if (neighbors.size !== 0) {
      return false;
    }
    this._values.delete(v);
    this._adjacency.delete(v);
    this._treeCount--;
    this.removeNode(v);
    return true;
  }

  /** O(1): reads the stored value. */
  get(v: NodeId): T {
    this.assertNode(v);
    return this._values.get(v) as T;
  }

  /** O(1) plus subclass repricing: replaces the stored value. */
  set(v: NodeId, value: T): void {
    this.assertNode(v);
    assertDefined(value, "value");
    this._values.set(v, value);
    this.onValueChanged(v);
  }

  /** O(1): structural edge registration after a successful subclass `link`. */
  protected registerLink(child: NodeId, parent: NodeId): void {
    (this._adjacency.get(child) as Set<NodeId>).add(parent);
    (this._adjacency.get(parent) as Set<NodeId>).add(child);
    this._treeCount--;
  }

  /** O(1): structural edge removal after a successful subclass `cut`. */
  protected registerCut(child: NodeId, parent: NodeId): void {
    (this._adjacency.get(child) as Set<NodeId>).delete(parent);
    (this._adjacency.get(parent) as Set<NodeId>).delete(child);
    this._treeCount++;
  }

  /** O(1): throws RangeError for a handle that is not currently live. */
  protected assertNode(v: NodeId): void {
    assertInteger(v, "node");
    if (!this._values.has(v)) {
      throw new RangeError(`node ${v} is not live`);
    }
  }

  /** O(1): true when `v` is live. */
  protected hasNode(v: NodeId): boolean {
    return typeof v === "number" && Number.isInteger(v) && this._values.has(v);
  }

  /** O(1): the adjacency set of a live node. */
  protected neighbors(v: NodeId): ReadonlySet<NodeId> {
    return this._adjacency.get(v) as Set<NodeId>;
  }

  /** O(1): records a decoded node without changing the component count. */
  protected restoreNode(id: NodeId, value: T): void {
    this._values.set(id, value);
    this._adjacency.set(id, new Set());
    if (id >= this._nextId) {
      this._nextId = id + 1;
    }
  }

  /** O(m): records decoded undirected edges and sets the component count. */
  protected restoreEdges(
    edges: ReadonlyArray<readonly [NodeId, NodeId]>,
    nodes: number,
  ): void {
    for (const [child, parent] of edges) {
      (this._adjacency.get(child) as Set<NodeId>).add(parent);
      (this._adjacency.get(parent) as Set<NodeId>).add(child);
    }
    this._treeCount = nodes - edges.length;
  }

  /** O(n log n) amortized: serializes live nodes and the current rooted orientation. */
  serialize(): string {
    const nodes: Array<[NodeId, T]> = [];
    for (const [id, value] of this._values) {
      nodes.push([id, value]);
    }
    nodes.sort((a, b) => a[0] - b[0]);
    const edges: Array<[NodeId, NodeId]> = [];
    for (const [id] of nodes) {
      const p = this.parent(id);
      if (p !== undefined) {
        edges.push([id, p]);
      }
    }
    return serializeForestSnapshot(this.serializationType, nodes, edges);
  }

  /** O(n α(n)): value, adjacency, acyclicity, and component-count checks shared by every forest. */
  protected validateBase(): true | string {
    if (this._values.size !== this._adjacency.size) {
      return "value and adjacency registries disagree";
    }
    const union = new Map<NodeId, NodeId>();
    const find = (x: NodeId): NodeId => {
      let root = x;
      while ((union.get(root) as NodeId) !== root) {
        root = union.get(root) as NodeId;
      }
      while ((union.get(x) as NodeId) !== x) {
        const next = union.get(x) as NodeId;
        union.set(x, root);
        x = next;
      }
      return root;
    };
    for (const [id, value] of this._values) {
      if (value === undefined) {
        return `node ${id} has an undefined value`;
      }
      union.set(id, id);
    }
    let degreeSum = 0;
    for (const [id, neighbors] of this._adjacency) {
      for (const other of neighbors) {
        if (!this._values.has(other)) {
          return `node ${id} references missing node ${other}`;
        }
        if (other === id) {
          return `node ${id} has a self loop`;
        }
        if (!(this._adjacency.get(other) as Set<NodeId>).has(id)) {
          return `edge ${id}-${other} is not symmetric`;
        }
        degreeSum++;
      }
    }
    if (degreeSum % 2 !== 0) {
      return "adjacency degree sum is odd";
    }
    const edges = degreeSum / 2;
    let components = this._values.size;
    for (const [id, neighbors] of this._adjacency) {
      for (const other of neighbors) {
        if (id > other) {
          continue;
        }
        const left = find(id);
        const right = find(other);
        if (left === right) {
          return `edge ${id}-${other} closes a cycle`;
        }
        union.set(left, right);
        components--;
      }
    }
    if (this._treeCount !== components) {
      return `treeCount is ${this._treeCount} but the adjacency has ${components} components`;
    }
    if (edges !== this._values.size - components) {
      return "edge count is inconsistent with the component count";
    }
    return true;
  }
}
