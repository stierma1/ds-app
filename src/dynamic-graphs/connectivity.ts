import { UnsupportedError } from "../core/index.ts";
import { EulerTourTree } from "../dynamic-trees/index.ts";
import type { NodeId } from "../dynamic-trees/index.ts";
import { UnionFind } from "../sets/index.ts";
import type { Vertex } from "../graphs/types.ts";
import { DynamicGraphBase } from "./graph-base.ts";
import type { StoredEdge } from "./graph-base.ts";
import type {
  DynamicConnectivity as DynamicConnectivityContract,
  DynamicGraphSeed,
} from "./types.ts";

/** Constant-one monoid used to count vertices in an Euler-tour tree. */
const SIZE_OPTIONS = {
  measure: (): number => 1,
  combine: (left: number, right: number): number => left + right,
  identity: 0,
  seed: 0x29_c011,
};

/** Insert-only connectivity backed by a disjoint-set forest. */
export class IncrementalConnectivity
  extends DynamicGraphBase
  implements DynamicConnectivityContract
{
  private readonly _components = new UnionFind<Vertex>();

  constructor(seed?: DynamicGraphSeed) {
    super();
    this.applySeed(seed);
  }

  /** O(1): number of connected components. */
  get componentCount(): number {
    return this._components.setCount;
  }

  /** O(alpha(n)) amortized: are the vertices in the same component? */
  connected(u: Vertex, v: Vertex): boolean {
    this.assertKnownVertex(u);
    this.assertKnownVertex(v);
    return this._components.connected(u, v);
  }

  /** O(alpha(n)) amortized: size of the component containing `v`. */
  componentSize(v: Vertex): number {
    this.assertKnownVertex(v);
    return this._components.sizeOf(v);
  }

  /** Insert-only structures reject every deletion. */
  override removeEdge(_from: Vertex, _to: Vertex): boolean {
    throw new UnsupportedError(
      "IncrementalConnectivity does not support removeEdge",
    );
  }

  protected override onVertexAdded(vertex: Vertex): void {
    this._components.makeSet(vertex);
  }

  protected override onEdgeAdded(edge: StoredEdge): void {
    this._components.union(edge.from, edge.to);
  }

  protected override onEdgeRemoved(_edge: StoredEdge): void {
    throw new UnsupportedError(
      "IncrementalConnectivity does not support removeEdge",
    );
  }

  /** O(n + m): checks the graph and every component against a fresh union-find. */
  override validate(): true | string {
    const base = this.validateBase();
    if (base !== true) {
      return base;
    }
    if (this._components.size !== this.order) {
      return "component registry and vertex registry disagree";
    }
    const model = new UnionFind<Vertex>();
    for (const vertex of this._vertices) {
      model.makeSet(vertex);
    }
    for (const record of this._edges.values()) {
      model.union(record.from, record.to);
    }
    if (model.setCount !== this.componentCount) {
      return `componentCount is ${this.componentCount} but the graph has ${model.setCount}`;
    }
    for (const vertex of this._vertices) {
      if (model.sizeOf(vertex) !== this.componentSize(vertex)) {
        return `component size of ${String(vertex)} disagrees with the graph`;
      }
    }
    return true;
  }
}

/**
 * Shared spanning-forest connectivity core. The Euler-tour tree answers
 * `connected` and component sizes in logarithmic time; a tree-edge deletion
 * scans the smaller side of the cut for a replacement edge and relinks it.
 */
abstract class ForestConnectivityBase
  extends DynamicGraphBase
  implements DynamicConnectivityContract
{
  protected readonly _forest = new EulerTourTree<Vertex, number>(
    SIZE_OPTIONS,
  );
  protected readonly _nodeIds = new Map<Vertex, NodeId>();
  protected readonly _treeEdgeIds = new Set<number>();
  protected readonly _forestIncident = new Map<Vertex, Set<number>>();

  /** O(1): number of connected components. */
  get componentCount(): number {
    return this._forest.treeCount;
  }

  /** O(log n) amortized: connectivity in the maintained spanning forest. */
  connected(u: Vertex, v: Vertex): boolean {
    this.assertKnownVertex(u);
    this.assertKnownVertex(v);
    return this._forest.connected(this.nodeId(u), this.nodeId(v));
  }

  /** O(log n) amortized: number of vertices in `v`'s component. */
  componentSize(v: Vertex): number {
    this.assertKnownVertex(v);
    return this._forest.treeAggregate(this.nodeId(v));
  }

  protected override onVertexAdded(vertex: Vertex): void {
    this._nodeIds.set(vertex, this._forest.makeNode(vertex));
    this._forestIncident.set(vertex, new Set());
  }

  protected override onEdgeAdded(edge: StoredEdge): void {
    if (!this.connected(edge.from, edge.to)) {
      this.attachTreeEdge(edge);
    }
  }

  protected override onEdgeRemoved(edge: StoredEdge): void {
    if (!this._treeEdgeIds.has(edge.id)) {
      return;
    }
    this.detachTreeEdge(edge);
    this.findReplacement(edge);
  }

  /** O(log n): links one endpoint-rooted tree under the other. */
  protected attachTreeEdge(edge: StoredEdge): void {
    if (this._treeEdgeIds.has(edge.id)) {
      return;
    }
    const fromNode = this.nodeId(edge.from);
    const toNode = this.nodeId(edge.to);
    this._forest.reroot(toNode);
    this._forest.link(toNode, fromNode);
    this._treeEdgeIds.add(edge.id);
    (this._forestIncident.get(edge.from) as Set<number>).add(edge.id);
    (this._forestIncident.get(edge.to) as Set<number>).add(edge.id);
  }

  /** O(log n): cuts a maintained tree edge and forgets it. */
  protected detachTreeEdge(edge: StoredEdge): void {
    const fromNode = this.nodeId(edge.from);
    const toNode = this.nodeId(edge.to);
    this._forest.reroot(fromNode);
    this._forest.cut(toNode);
    this._treeEdgeIds.delete(edge.id);
    this._forestIncident.get(edge.from)?.delete(edge.id);
    this._forestIncident.get(edge.to)?.delete(edge.id);
  }

  /**
   * Searches the smaller side of a cut for a live non-tree edge crossing it and
   * attaches the lightest such edge. Returns the chosen edge, if any.
   */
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

  /**
   * O(log n + s): sizes both sides through the tree aggregate, then walks only
   * the smaller side of the just-removed cut.
   */
  protected smallerSide(removed: StoredEdge): Vertex[] {
    const fromSize = this._forest.treeAggregate(this.nodeId(removed.from));
    const toSize = this._forest.treeAggregate(this.nodeId(removed.to));
    return this.collectComponent(
      fromSize <= toSize ? removed.from : removed.to,
    );
  }


  /** O(size of component): iterative depth-first walk over maintained tree edges. */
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

  /** O(n + m): graph and spanning-forest invariants against a fresh union-find. */
  override validate(): true | string {
    const base = this.validateBase();
    if (base !== true) {
      return base;
    }
    const forest = this._forest.validate();
    if (forest !== true) {
      return `spanning forest: ${forest}`;
    }
    if (this._forest.size !== this.order) {
      return "spanning forest and graph have different vertex counts";
    }
    if (this._nodeIds.size !== this.order) {
      return "node registry and vertex registry disagree";
    }
    for (const [vertex, node] of this._nodeIds) {
      if (this._forest.get(node) !== vertex) {
        return `node registry is stale for ${String(vertex)}`;
      }
    }
    for (const id of this._treeEdgeIds) {
      const edge = this._edges.get(id);
      if (edge === undefined || !edge.active) {
        return `tree edge ${id} is not live`;
      }
      if (
        !(this._forestIncident.get(edge.from) as Set<number>).has(id) ||
        !(this._forestIncident.get(edge.to) as Set<number>).has(id)
      ) {
        return `tree edge ${id} is missing from the forest incidence`;
      }
      const fromNode = this.nodeId(edge.from);
      const toNode = this.nodeId(edge.to);
      if (
        this._forest.parent(fromNode) !== toNode &&
        this._forest.parent(toNode) !== fromNode
      ) {
        return `tree edge ${id} is not an edge of the Euler-tour forest`;
      }
    }
    if (this._treeEdgeIds.size !== this.order - this.componentCount) {
      return "spanning-forest edge count is inconsistent with the component count";
    }

    const model = new UnionFind<Vertex>();
    for (const vertex of this._vertices) {
      model.makeSet(vertex);
    }
    for (const record of this._edges.values()) {
      model.union(record.from, record.to);
    }
    if (model.setCount !== this.componentCount) {
      return `componentCount is ${this.componentCount} but the graph has ${model.setCount}`;
    }
    for (const vertex of this._vertices) {
      if (model.sizeOf(vertex) !== this.componentSize(vertex)) {
        return `component size of ${String(vertex)} disagrees with the graph`;
      }
      if (!this.connected(vertex, model.find(vertex))) {
        return `connectivity of ${String(vertex)} disagrees with the graph`;
      }
    }
    return true;
  }
}

/**
 * Delete-only connectivity. Edges may be inserted while the structure is being
 * built; the first deletion seals it, after which `addEdge` throws
 * `UnsupportedError`.
 */
export class DecrementalForestConnectivity extends ForestConnectivityBase {
  private _sealed = false;

  constructor(seed?: DynamicGraphSeed) {
    super();
    this.applySeed(seed);
  }

  /** O(1): permanently switches to the delete-only phase. */
  seal(): void {
    this._sealed = true;
  }

  /** O(1): true once the build phase has ended. */
  get sealed(): boolean {
    return this._sealed;
  }

  override addEdge(from: Vertex, to: Vertex, weight?: number): boolean {
    if (this._sealed) {
      throw new UnsupportedError(
        "DecrementalForestConnectivity does not support addEdge after sealing",
      );
    }
    return super.addEdge(from, to, weight);
  }

  override removeEdge(from: Vertex, to: Vertex): boolean {
    this._sealed = true;
    return super.removeEdge(from, to);
  }
}

/**
 * Fully dynamic connectivity over a spanning forest. Insertions that join two
 * components become tree edges; deletions of tree edges search the smaller
 * side of the cut for a replacement. Queries stay logarithmic.
 */
export class DynamicConnectivity
  extends ForestConnectivityBase
  implements DynamicConnectivityContract
{
  constructor(seed?: DynamicGraphSeed) {
    super();
    this.applySeed(seed);
  }
}
