import { assertVertex, makeEdge } from "../graphs/shared.ts";
import type { Edge, Vertex } from "../graphs/types.ts";
import type {
  DynamicGraph,
  DynamicGraphSeed,
} from "./types.ts";

/** Internal edge record. Records are kept after deletion so ids stay stable. */
export interface StoredEdge {
  readonly id: number;
  readonly from: Vertex;
  readonly to: Vertex;
  readonly weight: number;
  active: boolean;
}

function normalizeWeight(weight: number | undefined): number {
  const value = weight === undefined ? 1 : weight;
  if (typeof value !== "number" || !Number.isFinite(value)) {
    throw new TypeError("Edge weight must be a finite number");
  }
  return value;
}

/**
 * Shared undirected multigraph store for the dynamic structures: vertices in
 * insertion order, one record per added edge with an `active` flag, and an
 * incidence index from each vertex to its live edge ids.
 *
 * The base never interprets weights or connectivity. Subclasses implement the
 * `onVertexAdded`, `onEdgeAdded`, and `onEdgeRemoved` hooks and may reject
 * insertions or deletions in their public overrides.
 */
export abstract class DynamicGraphBase implements DynamicGraph {
  protected readonly _vertices = new Set<Vertex>();
  protected readonly _edges: StoredEdge[] = [];
  protected readonly _incident = new Map<Vertex, Set<number>>();
  protected _size = 0;
  protected _nextEdgeId = 0;

  /** O(1): live vertex count. */
  get order(): number {
    return this._vertices.size;
  }

  /** O(1): live edge count, counting parallel edges individually. */
  get size(): number {
    return this._size;
  }

  /** O(1) expected: registers a vertex. */
  addVertex(vertex: Vertex): boolean {
    assertVertex(vertex);
    if (this._vertices.has(vertex)) {
      return false;
    }
    this._vertices.add(vertex);
    this._incident.set(vertex, new Set());
    try {
      this.onVertexAdded(vertex);
    } catch (error) {
      this._vertices.delete(vertex);
      this._incident.delete(vertex);
      throw error;
    }
    return true;
  }

  /** O(1) expected. */
  hasVertex(vertex: Vertex): boolean {
    return this._vertices.has(vertex);
  }

  /** O(deg u + deg v) expected: tests for any live edge between the endpoints. */
  hasEdge(from: Vertex, to: Vertex): boolean {
    const record = this.newestEdge(from, to);
    return record !== undefined;
  }

  /** O(deg u + deg v): the most recently inserted live edge between the endpoints. */
  getEdge(from: Vertex, to: Vertex): Edge | undefined {
    const record = this.newestEdge(from, to);
    return record === undefined ? undefined : this.publicEdge(record);
  }

  /**
   * O(1) expected after the endpoints are known: inserts an edge. Missing
   * endpoints are created, self-loops are ignored, and parallel edges are kept.
   */
  addEdge(from: Vertex, to: Vertex, weight?: number): boolean {
    assertVertex(from, "from");
    assertVertex(to, "to");
    const value = normalizeWeight(weight);
    if (from === to) {
      return false;
    }
    this.addVertex(from);
    this.addVertex(to);
    const record: StoredEdge = {
      id: this._nextEdgeId++,
      from,
      to,
      weight: value,
      active: true,
    };
    this._edges.push(record);
    (this._incident.get(from) as Set<number>).add(record.id);
    (this._incident.get(to) as Set<number>).add(record.id);
    this._size++;
    this.onEdgeAdded(record);
    return true;
  }

  /**
   * O(deg u + deg v) expected: removes the most recently inserted live edge
   * between the endpoints. Returns false when no such edge exists.
   */
  removeEdge(from: Vertex, to: Vertex): boolean {
    const record = this.newestEdge(from, to);
    if (record === undefined) {
      return false;
    }
    record.active = false;
    this._size--;
    const fromIncident = this._incident.get(record.from);
    const toIncident = this._incident.get(record.to);
    fromIncident?.delete(record.id);
    toIncident?.delete(record.id);
    this.onEdgeRemoved(record);
    return true;
  }

  /** O(n) snapshot: vertices in insertion order. */
  vertices(): IterableIterator<Vertex> {
    return [...this._vertices][Symbol.iterator]();
  }

  /** O(m) snapshot: live edges in insertion order. */
  edges(): IterableIterator<Edge> {
    const result: Edge[] = [];
    for (const record of this._edges) {
      if (record.active) {
        result.push(this.publicEdge(record));
      }
    }
    return result[Symbol.iterator]();
  }

  /** O(deg v) snapshot: neighbors with one entry per parallel edge. */
  neighbors(vertex: Vertex): IterableIterator<Vertex> {
    this.assertKnownVertex(vertex);
    const result: Vertex[] = [];
    for (const id of this._incident.get(vertex) as Set<number>) {
      const record = this._edges[id];
      result.push(record.from === vertex ? record.to : record.from);
    }
    return result[Symbol.iterator]();
  }

  /** O(deg v) snapshot: live incidents with one entry per parallel edge. */
  incidentEdges(vertex: Vertex): IterableIterator<Edge> {
    this.assertKnownVertex(vertex);
    const result: Edge[] = [];
    for (const id of this._incident.get(vertex) as Set<number>) {
      result.push(this.publicEdge(this._edges[id]));
    }
    return result[Symbol.iterator]();
  }

  /** O(1): number of incident live edges (parallel edges count separately). */
  degree(vertex: Vertex): number {
    this.assertKnownVertex(vertex);
    return (this._incident.get(vertex) as Set<number>).size;
  }

  /** O(1) expected; throws RangeError for an unknown vertex. */
  protected assertKnownVertex(vertex: Vertex): void {
    if (!this._vertices.has(vertex)) {
      throw new RangeError("vertex is not in the graph");
    }
  }

  /** O(1): live incidence set of a known vertex. */
  protected incidentIds(vertex: Vertex): ReadonlySet<number> {
    return this._incident.get(vertex) as Set<number>;
  }

  /** O(1): internal record by id. */
  protected edgeRecord(id: number): StoredEdge {
    return this._edges[id];
  }

  /** O(1): the other endpoint of a live edge. */
  protected otherEndpoint(record: StoredEdge, vertex: Vertex): Vertex {
    return record.from === vertex ? record.to : record.from;
  }

  /** O(1): public `Edge` view of an internal record. */
  protected publicEdge(record: StoredEdge): Edge {
    return makeEdge(record.from, record.to, record.weight);
  }

  /** Seeds vertices and edges from a constructor argument. */
  protected applySeed(seed?: DynamicGraphSeed): void {
    if (seed === undefined) {
      return;
    }
    for (const vertex of seed.vertices ?? []) {
      this.addVertex(vertex);
    }
    for (const entry of seed.edges ?? []) {
      if (!Array.isArray(entry) || (entry.length !== 2 && entry.length !== 3)) {
        throw new TypeError("seed edges must be [u, v] or [u, v, weight]");
      }
      if (entry.length === 3) {
        this.addEdge(entry[0], entry[1], entry[2]);
      } else {
        this.addEdge(entry[0], entry[1]);
      }
    }
  }

  /** O(n + m): checks registry, incidence, and active-edge consistency. */
  protected validateBase(): true | string {
    if (this._vertices.size !== this._incident.size) {
      return "vertex and incidence registries disagree";
    }
    let active = 0;
    const seen = new Set<number>();
    for (const record of this._edges) {
      if (!record.active) {
        continue;
      }
      if (!this._vertices.has(record.from) || !this._vertices.has(record.to)) {
        return `edge ${record.id} names a missing vertex`;
      }
      if (record.from === record.to) {
        return `edge ${record.id} is a self loop`;
      }
      if (seen.has(record.id)) {
        return `edge ${record.id} is active more than once`;
      }
      seen.add(record.id);
      if (!(this._incident.get(record.from) as Set<number>).has(record.id)) {
        return `edge ${record.id} is missing from its source incidence`;
      }
      if (!(this._incident.get(record.to) as Set<number>).has(record.id)) {
        return `edge ${record.id} is missing from its target incidence`;
      }
      active++;
    }
    if (active !== this._size) {
      return `size is ${this._size} but ${active} edges are active`;
    }
    for (const [vertex, ids] of this._incident) {
      for (const id of ids) {
        const record = this._edges[id];
        if (record === undefined || !record.active) {
          return `vertex ${String(vertex)} references an inactive edge`;
        }
        if (record.from !== vertex && record.to !== vertex) {
          return `vertex ${String(vertex)} references an edge it does not touch`;
        }
      }
    }
    return true;
  }

  private newestEdge(from: Vertex, to: Vertex): StoredEdge | undefined {
    const fromIncident = this._incident.get(from);
    if (fromIncident === undefined || fromIncident.size === 0) {
      return undefined;
    }
    let newest: StoredEdge | undefined;
    for (const id of fromIncident) {
      const record = this._edges[id];
      if (record.from !== to && record.to !== to) {
        continue;
      }
      if (newest === undefined || record.id > newest.id) {
        newest = record;
      }
    }
    return newest;
  }

  protected abstract onVertexAdded(vertex: Vertex): void;
  protected abstract onEdgeAdded(edge: StoredEdge): void;
  protected abstract onEdgeRemoved(edge: StoredEdge): void;

  abstract validate(): true | string;
}
