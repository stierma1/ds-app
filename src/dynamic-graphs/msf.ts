import { EulerTourTree, LinkCutTree } from "../dynamic-trees/index.ts";
import type { NodeId } from "../dynamic-trees/index.ts";
import type { Edge, Vertex } from "../graphs/types.ts";
import { UnionFind } from "../sets/index.ts";
import { DynamicGraphBase } from "./graph-base.ts";
import type { StoredEdge } from "./graph-base.ts";
import type {
  DynamicGraphSeed,
  DynamicMSF as DynamicMSFContract,
} from "./types.ts";

interface MstValue {
  weight: number;
  edgeId: number;
}

const VERTEX_VALUE: MstValue = { weight: -Infinity, edgeId: -1 };
const IDENTITY: MstValue = { weight: -Infinity, edgeId: -1 };

function maxValue(left: MstValue, right: MstValue): MstValue {
  if (left.weight > right.weight) {
    return left;
  }
  if (right.weight > left.weight) {
    return right;
  }
  return left.edgeId >= right.edgeId ? left : right;
}

const MST_OPTIONS = {
  measure: (value: MstValue): MstValue => value,
  combine: maxValue,
  identity: IDENTITY,
  equals: (left: MstValue, right: MstValue): boolean =>
    left.weight === right.weight && left.edgeId === right.edgeId,
};

const SIZE_OPTIONS = {
  measure: (): number => 1,
  combine: (left: number, right: number): number => left + right,
  identity: 0,
  seed: 0x29_5f_a1,
};

/**
 * Dynamic minimum spanning forest over an undirected weighted multigraph.
 *
 * The forest is stored in a link-cut tree with one auxiliary node per tree
 * edge; a path aggregate yields the heaviest edge, so an insertion that closes
 * a cycle replaces a heavier edge. Deleting a tree edge scans the smaller side
 * of the cut for the lightest crossing edge.
 */
export class DynamicMSF
  extends DynamicGraphBase
  implements DynamicMSFContract
{
  protected readonly _tree = new LinkCutTree<MstValue, MstValue>(
    MST_OPTIONS,
  );
  protected readonly _sizeTree = new EulerTourTree<Vertex, number>(
    SIZE_OPTIONS,
  );
  protected readonly _nodeIds = new Map<Vertex, NodeId>();
  protected readonly _sizeNodeIds = new Map<Vertex, NodeId>();
  protected readonly _edgeNodeIds = new Map<number, NodeId>();
  protected readonly _treeEdgeIds = new Set<number>();
  protected readonly _forestIncident = new Map<Vertex, Set<number>>();
  protected _weight = 0;

  constructor(seed?: DynamicGraphSeed) {
    super();
    this.applySeed(seed);
  }

  /** O(1): total weight of the maintained minimum spanning forest. */
  get weight(): number {
    return this._weight;
  }

  /** O(1): number of components in the maintained forest. */
  get componentCount(): number {
    return this._tree.treeCount;
  }

  /** O(deg u) expected: is there a forest edge directly between `u` and `v`? */
  inForest(u: Vertex, v: Vertex): boolean {
    this.assertKnownVertex(u);
    this.assertKnownVertex(v);
    for (const id of this.incidentIds(u)) {
      if (!this._treeEdgeIds.has(id)) {
        continue;
      }
      if (this.otherEndpoint(this.edgeRecord(id), u) === v) {
        return true;
      }
    }
    return false;
  }

  /** O(k log k) snapshot: forest edges in insertion order. */
  forestEdges(): IterableIterator<Edge> {
    const ids = [...this._treeEdgeIds].sort((left, right) => left - right);
    const result: Edge[] = [];
    for (const id of ids) {
      result.push(this.publicEdge(this._edges[id]));
    }
    return result[Symbol.iterator]();
  }

  protected override onVertexAdded(vertex: Vertex): void {
    this._nodeIds.set(vertex, this._tree.makeNode(VERTEX_VALUE));
    this._sizeNodeIds.set(vertex, this._sizeTree.makeNode(vertex));
    this._forestIncident.set(vertex, new Set());
  }

  protected override onEdgeAdded(edge: StoredEdge): void {
    const fromNode = this.nodeId(edge.from);
    const toNode = this.nodeId(edge.to);
    if (!this._tree.connected(fromNode, toNode)) {
      this.attachTreeEdge(edge);
      return;
    }
    const heaviest = this._tree.pathAggregate(fromNode, toNode);
    if (heaviest.edgeId < 0 || heaviest.weight <= edge.weight) {
      return;
    }
    const replaced = this._edges[heaviest.edgeId];
    this.detachTreeEdge(replaced);
    this.attachTreeEdge(edge);
  }

  protected override onEdgeRemoved(edge: StoredEdge): void {
    if (!this._treeEdgeIds.has(edge.id)) {
      return;
    }
    this.detachTreeEdge(edge);
    this.findReplacement(edge);
  }

  /** O(log n): creates the edge node and links it between both endpoints. */
  protected attachTreeEdge(edge: StoredEdge): void {
    if (this._treeEdgeIds.has(edge.id)) {
      return;
    }
    const edgeNode = this._tree.makeNode({
      weight: edge.weight,
      edgeId: edge.id,
    });
    this._edgeNodeIds.set(edge.id, edgeNode);
    const fromNode = this.nodeId(edge.from);
    const toNode = this.nodeId(edge.to);
    this._tree.evert(fromNode);
    this._tree.link(edgeNode, fromNode);
    this._tree.evert(edgeNode);
    this._tree.link(edgeNode, toNode);
    const fromSizeNode = this.sizeNodeId(edge.from);
    const toSizeNode = this.sizeNodeId(edge.to);
    this._sizeTree.reroot(toSizeNode);
    this._sizeTree.link(toSizeNode, fromSizeNode);
    this._treeEdgeIds.add(edge.id);
    this._weight += edge.weight;
    (this._forestIncident.get(edge.from) as Set<number>).add(edge.id);
    (this._forestIncident.get(edge.to) as Set<number>).add(edge.id);
  }

  /** O(log n): unlinks both sides of an edge node and deletes it. */
  protected detachTreeEdge(edge: StoredEdge): void {
    const edgeNode = this._edgeNodeIds.get(edge.id);
    if (edgeNode === undefined) {
      return;
    }
    const fromNode = this.nodeId(edge.from);
    const toNode = this.nodeId(edge.to);
    this._tree.evert(edgeNode);
    this._tree.cut(fromNode);
    this._tree.cut(toNode);
    this._tree.deleteNode(edgeNode);
    const fromSizeNode = this.sizeNodeId(edge.from);
    const toSizeNode = this.sizeNodeId(edge.to);
    this._sizeTree.reroot(fromSizeNode);
    this._sizeTree.cut(toSizeNode);
    this._edgeNodeIds.delete(edge.id);
    this._treeEdgeIds.delete(edge.id);
    this._weight -= edge.weight;
    this._forestIncident.get(edge.from)?.delete(edge.id);
    this._forestIncident.get(edge.to)?.delete(edge.id);
  }

  /** O(smaller side + incident edges): selects the lightest crossing edge. */
  protected findReplacement(removed: StoredEdge): StoredEdge | undefined {
    const side = this.smallerSide(removed);
    const inside = new Set(side);
    let best: StoredEdge | undefined;
    for (const vertex of side) {
      for (const id of this.incidentIds(vertex)) {
        if (id === removed.id || this._treeEdgeIds.has(id)) {
          continue;
        }
        const candidate = this.edgeRecord(id);
        if (!candidate.active) {
          continue;
        }
        if (!inside.has(this.otherEndpoint(candidate, vertex))) {
          if (
            best === undefined ||
            candidate.weight < best.weight ||
            (candidate.weight === best.weight && candidate.id < best.id)
          ) {
            best = candidate;
          }
        }
      }
    }
    if (best !== undefined) {
      this.attachTreeEdge(best);
    }
    return best;
  }

  /** O(size of smaller component): enumerates one side of the cut. */
  protected smallerSide(removed: StoredEdge): Vertex[] {
    const fromSide = this.collectComponent(removed.from);
    const otherSize = this._sizeTree.treeAggregate(
      this.sizeNodeId(removed.to),
    );
    if (fromSide.length <= otherSize) {
      return fromSide;
    }
    return this.collectComponent(removed.to);
  }

  /** O(size of component): breadth-first walk over forest edges. */
  protected collectComponent(start: Vertex): Vertex[] {
    const seen = new Set<Vertex>([start]);
    const stack: Vertex[] = [start];
    while (stack.length !== 0) {
      const vertex = stack.pop() as Vertex;
      for (const id of this._forestIncident.get(vertex) as Set<number>) {
        const edge = this.edgeRecord(id);
        const next = this.otherEndpoint(edge, vertex);
        if (!seen.has(next)) {
          seen.add(next);
          stack.push(next);
        }
      }
    }
    return [...seen];
  }

  protected nodeId(vertex: Vertex): NodeId {
    const id = this._nodeIds.get(vertex);
    if (id === undefined) {
      throw new RangeError("vertex is not in the graph");
    }
    return id;
  }

  protected sizeNodeId(vertex: Vertex): NodeId {
    const id = this._sizeNodeIds.get(vertex);
    if (id === undefined) {
      throw new RangeError("vertex is not in the graph");
    }
    return id;
  }

  /**
   * O(n + m log m): checks the graph, the link-cut invariants, the maintained
   * weight, and a from-scratch Kruskal reference weight.
   */
  override validate(): true | string {
    const base = this.validateBase();
    if (base !== true) {
      return base;
    }
    const tree = this._tree.validate();
    if (tree !== true) {
      return `spanning forest: ${tree}`;
    }
    const sizes = this._sizeTree.validate();
    if (sizes !== true) {
      return `component-size tree: ${sizes}`;
    }
    if (this._sizeTree.size !== this.order) {
      return "component-size tree and graph have different vertex counts";
    }
    if (this._sizeNodeIds.size !== this.order) {
      return "component-size registry and vertex registry disagree";
    }
    if (this._tree.size !== this.order + this._treeEdgeIds.size) {
      return "link-cut node count is inconsistent with the vertex and tree-edge counts";
    }
    if (this._edgeNodeIds.size !== this._treeEdgeIds.size) {
      return "edge-node registry and tree-edge registry disagree";
    }
    if (this._treeEdgeIds.size !== this.order - this.componentCount) {
      return "forest edge count is inconsistent with the component count";
    }
    for (const [vertex, node] of this._sizeNodeIds) {
      if (this._sizeTree.get(node) !== vertex) {
        return `component-size registry is stale for ${String(vertex)}`;
      }
    }

    const model = new UnionFind<Vertex>();
    for (const vertex of this._vertices) {
      model.makeSet(vertex);
    }
    let maintained = 0;
    for (const id of this._treeEdgeIds) {
      const edge = this._edges[id];
      if (edge === undefined || !edge.active) {
        return `forest edge ${id} is not live`;
      }
      if (!this._edgeNodeIds.has(id)) {
        return `forest edge ${id} has no link-cut node`;
      }
      if (
        !(this._forestIncident.get(edge.from) as Set<number>).has(id) ||
        !(this._forestIncident.get(edge.to) as Set<number>).has(id)
      ) {
        return `forest edge ${id} is missing from the forest incidence`;
      }
      if (!model.union(edge.from, edge.to)) {
        return `forest edge ${id} closes a cycle`;
      }
      maintained += edge.weight;
    }
    if (!close(maintained, this._weight)) {
      return `weight is ${this._weight} but the forest sums to ${maintained}`;
    }

    const reference = this.referenceWeight();
    if (!close(reference, this._weight)) {
      return `forest weight is ${this._weight} but Kruskal gives ${reference}`;
    }
    return true;
  }

  /** O(m log m): minimum spanning forest weight over the live edges. */
  protected referenceWeight(): number {
    const model = new UnionFind<Vertex>();
    for (const vertex of this._vertices) {
      model.makeSet(vertex);
    }
    const edges = this._edges
      .filter((edge) => edge.active)
      .sort((left, right) => left.weight - right.weight || left.id - right.id);
    let total = 0;
    for (const edge of edges) {
      if (model.union(edge.from, edge.to)) {
        total += edge.weight;
      }
    }
    return total;
  }
}

/** Alternative Part 29 MSF surface sharing the link-cut implementation. */
export class FredericksonMSF extends DynamicMSF {}

function close(left: number, right: number): boolean {
  if (left === right) {
    return true;
  }
  const scale = Math.max(1, Math.abs(left), Math.abs(right));
  return Math.abs(left - right) <= 1e-9 * scale;
}
