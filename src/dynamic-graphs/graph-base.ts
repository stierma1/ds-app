import { assertVertex, makeEdge } from "../graphs/shared.ts";
import type { Edge, Vertex } from "../graphs/types.ts";
import type {
  DynamicGraph,
  DynamicGraphSeed,
} from "./types.ts";

/**
 * Internal edge record. Ids come from a monotonic counter, so they stay stable
 * and order edges by insertion; a record is dropped from the store when its
 * edge is deleted (`active` then turns false for holders of the object).
 */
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
 * insertion order, one record per added edge with an `active` flag, an
 * incidence index from each vertex to its live edge ids, and a pair index from
 * each unordered endpoint pair to its live edge ids in insertion order (so the
 * newest parallel edge is found in O(1) expected time).
 *
 * The base never interprets weights or connectivity. Subclasses implement the
 * `onVertexAdded`, `onEdgeAdded`, and `onEdgeRemoved` hooks and may reject
 * insertions or deletions in their public overrides.
 */
export abstract class DynamicGraphBase implements DynamicGraph {
  protected readonly _vertices = new Set<Vertex>();
  /** Live edge records by id, in insertion order. */
  protected readonly _edges = new Map<number, StoredEdge>();
  protected readonly _incident = new Map<Vertex, Set<number>>();
  /**
   * `_pairs.get(u).get(v)` and `_pairs.get(v).get(u)` are the same array: the
   * live edge ids between `u` and `v` in ascending (insertion) order. Empty
   * lists are removed, so the index holds O(n + m) entries.
   */
  protected readonly _pairs = new Map<Vertex, Map<Vertex, number[]>>();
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
    this._pairs.set(vertex, new Map());
    try {
      this.onVertexAdded(vertex);
    } catch (error) {
      this._vertices.delete(vertex);
      this._incident.delete(vertex);
      this._pairs.delete(vertex);
      throw error;
    }
    return true;
  }

  /** O(1) expected. */
  hasVertex(vertex: Vertex): boolean {
    return this._vertices.has(vertex);
  }

  /** O(1) expected: tests for any live edge between the endpoints. */
  hasEdge(from: Vertex, to: Vertex): boolean {
    const record = this.newestEdge(from, to);
    return record !== undefined;
  }

  /** O(1) expected: the most recently inserted live edge between the endpoints. */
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
    this._edges.set(record.id, record);
    (this._incident.get(from) as Set<number>).add(record.id);
    (this._incident.get(to) as Set<number>).add(record.id);
    const fromPairs = this._pairs.get(from) as Map<Vertex, number[]>;
    const between = fromPairs.get(to);
    if (between === undefined) {
      const created = [record.id];
      fromPairs.set(to, created);
      (this._pairs.get(to) as Map<Vertex, number[]>).set(from, created);
    } else {
      between.push(record.id);
    }
    this._size++;
    this.onEdgeAdded(record);
    return true;
  }

  /**
   * O(1) expected plus the subclass hook: removes the most recently inserted
   * live edge between the endpoints. Returns false when no such edge exists.
   */
  removeEdge(from: Vertex, to: Vertex): boolean {
    const record = this.newestEdge(from, to);
    if (record === undefined) {
      return false;
    }
    record.active = false;
    this._edges.delete(record.id);
    this._size--;
    this._incident.get(record.from)?.delete(record.id);
    this._incident.get(record.to)?.delete(record.id);
    const fromPairs = this._pairs.get(record.from) as Map<Vertex, number[]>;
    const between = fromPairs.get(record.to) as number[];
    between.pop();
    if (between.length === 0) {
      fromPairs.delete(record.to);
      (this._pairs.get(record.to) as Map<Vertex, number[]>).delete(record.from);
    }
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
    for (const record of this._edges.values()) {
      result.push(this.publicEdge(record));
    }
    return result[Symbol.iterator]();
  }

  /** O(deg v) snapshot: neighbors with one entry per parallel edge. */
  neighbors(vertex: Vertex): IterableIterator<Vertex> {
    this.assertKnownVertex(vertex);
    const result: Vertex[] = [];
    for (const id of this._incident.get(vertex) as Set<number>) {
      const record = this._edges.get(id) as StoredEdge;
      result.push(record.from === vertex ? record.to : record.from);
    }
    return result[Symbol.iterator]();
  }

  /** O(deg v) snapshot: live incidents with one entry per parallel edge. */
  incidentEdges(vertex: Vertex): IterableIterator<Edge> {
    this.assertKnownVertex(vertex);
    const result: Edge[] = [];
    for (const id of this._incident.get(vertex) as Set<number>) {
      result.push(this.publicEdge(this._edges.get(id) as StoredEdge));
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

  /** O(1) expected: live edge ids between two vertices, oldest first (do not mutate). */
  protected edgeIdsBetween(from: Vertex, to: Vertex): readonly number[] {
    return this._pairs.get(from)?.get(to) ?? [];
  }

  /** O(1): live incidence set of a known vertex. */
  protected incidentIds(vertex: Vertex): ReadonlySet<number> {
    return this._incident.get(vertex) as Set<number>;
  }

  /** O(1): internal record by id. */
  protected edgeRecord(id: number): StoredEdge {
    return this._edges.get(id) as StoredEdge;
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
    if (
      this._vertices.size !== this._incident.size ||
      this._vertices.size !== this._pairs.size
    ) {
      return "vertex, incidence, and pair registries disagree";
    }
    let active = 0;
    const seen = new Set<number>();
    for (const [id, record] of this._edges) {
      if (record.id !== id || !record.active) {
        return `edge store entry ${id} is stale`;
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
    let paired = 0;
    for (const [vertex, row] of this._pairs) {
      if (!this._vertices.has(vertex)) {
        return `pair index names a missing vertex ${String(vertex)}`;
      }
      for (const [other, ids] of row) {
        if (ids.length === 0) {
          return `pair index keeps an empty list for ${String(vertex)}-${String(other)}`;
        }
        if (this._pairs.get(other)?.get(vertex) !== ids) {
          return `pair index is asymmetric for ${String(vertex)}-${String(other)}`;
        }
        for (let index = 0; index < ids.length; index++) {
          const record = this._edges.get(ids[index]);
          if (
            record === undefined ||
            !record.active ||
            !(
              (record.from === vertex && record.to === other) ||
              (record.from === other && record.to === vertex)
            )
          ) {
            return `pair index lists a wrong edge for ${String(vertex)}-${String(other)}`;
          }
          if (index > 0 && ids[index - 1] >= ids[index]) {
            return `pair index is out of insertion order for ${String(vertex)}-${String(other)}`;
          }
        }
        paired += ids.length;
      }
    }
    if (paired !== 2 * this._size) {
      return "pair index does not list every live edge exactly once";
    }
    for (const [vertex, ids] of this._incident) {
      for (const id of ids) {
        const record = this._edges.get(id);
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

  /** O(1) expected: newest live edge between the endpoints (never a self-loop). */
  private newestEdge(from: Vertex, to: Vertex): StoredEdge | undefined {
    const ids = this._pairs.get(from)?.get(to);
    if (ids === undefined || ids.length === 0) {
      return undefined;
    }
    return this._edges.get(ids[ids.length - 1]);
  }

  protected abstract onVertexAdded(vertex: Vertex): void;
  protected abstract onEdgeAdded(edge: StoredEdge): void;
  protected abstract onEdgeRemoved(edge: StoredEdge): void;

  abstract validate(): true | string;
}
