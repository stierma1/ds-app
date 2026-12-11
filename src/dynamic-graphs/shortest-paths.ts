import { UnsupportedError } from "../core/index.ts";
import { MinHeap } from "../graphs/shared.ts";
import type { Vertex } from "../graphs/types.ts";
import { DynamicGraphBase } from "./graph-base.ts";
import type { StoredEdge } from "./graph-base.ts";
import type {
  DynamicGraphSeed,
  DynamicShortestPaths,
} from "./types.ts";

interface DistanceRow {
  dist: Map<Vertex, number>;
  prev: Map<Vertex, Vertex | null>;
}

interface DistanceTables {
  rows: Map<Vertex, DistanceRow>;
}

type HeapEntry = [number, Vertex];

function heapCompare(left: HeapEntry, right: HeapEntry): number {
  return left[0] - right[0];
}

function close(left: number, right: number): boolean {
  if (left === right) {
    return true;
  }
  if (!Number.isFinite(left) || !Number.isFinite(right)) {
    return false;
  }
  const scale = Math.max(1, Math.abs(left), Math.abs(right));
  return Math.abs(left - right) <= 1e-9 * scale;
}

/**
 * All-pairs shortest-path machinery shared by the incremental and fully dynamic
 * structures. Distances are maintained as a source-indexed table of rows; a
 * row maps every reachable vertex to its shortest distance and the next hop on
 * a shortest path.
 */
abstract class AllPairsBase
  extends DynamicGraphBase
  implements DynamicShortestPaths
{
  protected _tables: DistanceTables | null = null;

  constructor(seed?: DynamicGraphSeed) {
    super();
    this.applySeed(seed);
  }

  /** O(1): look up a maintained distance; rebuilds first if an update deferred work. */
  distance(u: Vertex, v: Vertex): number {
    this.assertKnownVertex(u);
    this.assertKnownVertex(v);
    const tables = this.ensureTables();
    return (tables.rows.get(u) as DistanceRow).dist.get(v) as number;
  }

  /** O(length of the path) after any deferred rebuild: one shortest path. */
  path(u: Vertex, v: Vertex): Vertex[] {
    this.assertKnownVertex(u);
    this.assertKnownVertex(v);
    return this.pathIn(this.ensureTables(), u, v);
  }

  /** O(length of the path): walks the predecessors stored in `tables`. */
  protected pathIn(tables: DistanceTables, u: Vertex, v: Vertex): Vertex[] {
    if (u === v) {
      return [u];
    }
    const row = tables.rows.get(u) as DistanceRow;
    if (!Number.isFinite(row.dist.get(v) as number)) {
      return [];
    }
    const result: Vertex[] = [v];
    let current = v;
    while (current !== u) {
      const previous = row.prev.get(current);
      if (previous === undefined || previous === null) {
        return [];
      }
      result.push(previous);
      current = previous;
      if (result.length > this.order) {
        return [];
      }
    }
    return result.reverse();
  }

  /** Rejects negative weights: both dynamic algorithms assume non-negative edges. */
  override addEdge(from: Vertex, to: Vertex, weight = 1): boolean {
    if (weight < 0) {
      throw new TypeError("Dynamic shortest paths require non-negative weights");
    }
    return super.addEdge(from, to, weight);
  }

  protected override onVertexAdded(_vertex: Vertex): void {
    this.invalidate();
  }

  protected override onEdgeAdded(_edge: StoredEdge): void {
    this.invalidate();
  }

  protected override onEdgeRemoved(_edge: StoredEdge): void {
    this.invalidate();
  }

  protected invalidate(): void {
    this._tables = null;
  }

  protected ensureTables(): DistanceTables {
    if (this._tables === null) {
      this._tables = this.referenceTables();
    }
    return this._tables;
  }

  protected referenceTables(): DistanceTables {
    const rows = new Map<Vertex, DistanceRow>();
    for (const source of this._vertices) {
      rows.set(source, this.dijkstra(source));
    }
    return { rows };
  }

  /** O((m + n) log n): one source row by Dijkstra. */
  protected dijkstra(source: Vertex): DistanceRow {
    const dist = new Map<Vertex, number>();
    const prev = new Map<Vertex, Vertex | null>();
    for (const vertex of this._vertices) {
      dist.set(vertex, Infinity);
      prev.set(vertex, null);
    }
    dist.set(source, 0);
    const heap = new MinHeap<HeapEntry>(heapCompare);
    heap.push([0, source]);
    while (!heap.isEmpty()) {
      const entry = heap.pop() as HeapEntry;
      const [du, u] = entry;
      if (du !== dist.get(u)) {
        continue;
      }
      for (const id of this.incidentIds(u)) {
        const edge = this.edgeRecord(id);
        if (!edge.active) {
          continue;
        }
        const w = this.otherEndpoint(edge, u);
        const candidate = du + edge.weight;
        if (candidate < (dist.get(w) as number)) {
          dist.set(w, candidate);
          prev.set(w, u);
          heap.push([candidate, w]);
        }
      }
    }
    return { dist, prev };
  }

  /** Weight of a vertex sequence using the lightest edge at each step. */
  protected pathCost(path: readonly Vertex[]): number {
    let total = 0;
    for (let index = 1; index < path.length; index++) {
      const weight = this.lightestEdge(path[index - 1], path[index]);
      if (!Number.isFinite(weight)) {
        return Infinity;
      }
      total += weight;
    }
    return total;
  }

  /** O(parallel u-v edges) expected: lightest live edge weight, or Infinity. */
  protected lightestEdge(u: Vertex, v: Vertex): number {
    let best = Infinity;
    for (const id of this.edgeIdsBetween(u, v)) {
      const weight = this.edgeRecord(id).weight;
      if (weight < best) {
        best = weight;
      }
    }
    return best;
  }

  /**
   * O(n(m + n) log n + n^2 * path length): checks every distance and
   * reconstructed path against a rebuild. Read-only: a retired table is not
   * rebuilt into the cache; the fresh reference is checked instead.
   */
  override validate(): true | string {
    const base = this.validateBase();
    if (base !== true) {
      return base;
    }
    const reference = this.referenceTables();
    const tables = this._tables ?? reference;
    if (tables.rows.size !== this.order) {
      return `distance table has ${tables.rows.size} rows for ${this.order} vertices`;
    }
    for (const u of this._vertices) {
      const row = tables.rows.get(u);
      if (row === undefined || row.dist.size !== this.order) {
        return `distance row for ${String(u)} is missing or has the wrong width`;
      }
      const expected = reference.rows.get(u) as DistanceRow;
      for (const v of this._vertices) {
        const actual = row.dist.get(v) as number;
        const target = expected.dist.get(v) as number;
        if (!close(actual, target)) {
          return `distance ${String(u)}->${String(v)} is ${actual} but should be ${target}`;
        }
        if (u === v && actual !== 0) {
          return `distance ${String(u)}->${String(u)} is not zero`;
        }
      }
    }
    for (const u of this._vertices) {
      for (const v of this._vertices) {
        const distance = (tables.rows.get(u) as DistanceRow).dist.get(
          v,
        ) as number;
        const path = this.pathIn(tables, u, v);
        if (!Number.isFinite(distance)) {
          if (path.length !== 0) {
            return `unreachable pair ${String(u)}->${String(v)} has a path`;
          }
          continue;
        }
        if (path[0] !== u || path[path.length - 1] !== v) {
          return `path ${String(u)}->${String(v)} has the wrong endpoints`;
        }
        if (!close(this.pathCost(path), distance)) {
          return `path ${String(u)}->${String(v)} does not achieve its distance`;
        }
      }
    }
    return true;
  }
}

/**
 * Insert-only all-pairs shortest paths following the Ramalingam-Reps idea:
 * an inserted edge only lowers distances, and only the affected rows are
 * re-relaxed. Queries are table lookups once the affected propagation settles.
 */
export class IncrementalSSSP extends AllPairsBase {
  constructor(seed?: DynamicGraphSeed) {
    super();
    this.applySeed(seed);
  }

  /** Insert-only structures reject every deletion. */
  override removeEdge(_from: Vertex, _to: Vertex): boolean {
    throw new UnsupportedError("IncrementalSSSP does not support removeEdge");
  }

  protected override onEdgeAdded(edge: StoredEdge): void {
    if (this._tables === null) {
      return;
    }
    const tables = this._tables;
    for (const source of this._vertices) {
      this.tryImprove(tables, source, edge.from, edge.to, edge.weight);
      this.tryImprove(tables, source, edge.to, edge.from, edge.weight);
    }
  }

  protected override onEdgeRemoved(_edge: StoredEdge): void {
    throw new UnsupportedError("IncrementalSSSP does not support removeEdge");
  }

  /**
   * O(n): extends a built table with the isolated vertex instead of retiring
   * it, so inserting an edge to a new endpoint stays incremental.
   */
  protected override onVertexAdded(vertex: Vertex): void {
    if (this._tables === null) {
      return;
    }
    const rows = this._tables.rows;
    for (const row of rows.values()) {
      row.dist.set(vertex, Infinity);
      row.prev.set(vertex, null);
    }
    const dist = new Map<Vertex, number>();
    const prev = new Map<Vertex, Vertex | null>();
    for (const other of this._vertices) {
      dist.set(other, Infinity);
      prev.set(other, null);
    }
    dist.set(vertex, 0);
    rows.set(vertex, { dist, prev });
  }

  private tryImprove(
    tables: DistanceTables,
    source: Vertex,
    from: Vertex,
    to: Vertex,
    weight: number,
  ): void {
    const row = tables.rows.get(source) as DistanceRow;
    const fromDistance = row.dist.get(from) as number;
    if (!Number.isFinite(fromDistance)) {
      return;
    }
    const candidate = fromDistance + weight;
    if (candidate >= (row.dist.get(to) as number)) {
      return;
    }
    row.dist.set(to, candidate);
    row.prev.set(to, from);
    this.propagate(tables, source, to);
  }

  private propagate(
    tables: DistanceTables,
    source: Vertex,
    start: Vertex,
  ): void {
    const row = tables.rows.get(source) as DistanceRow;
    const heap = new MinHeap<HeapEntry>(heapCompare);
    heap.push([row.dist.get(start) as number, start]);
    while (!heap.isEmpty()) {
      const [distance, u] = heap.pop() as HeapEntry;
      if (distance !== row.dist.get(u)) {
        continue;
      }
      for (const id of this.incidentIds(u)) {
        const edge = this.edgeRecord(id);
        if (!edge.active) {
          continue;
        }
        const w = this.otherEndpoint(edge, u);
        const candidate = distance + edge.weight;
        if (candidate < (row.dist.get(w) as number)) {
          row.dist.set(w, candidate);
          row.prev.set(w, u);
          heap.push([candidate, w]);
        }
      }
    }
  }
}

/**
 * Fully dynamic all-pairs shortest paths. Updates retire the distance table and
 * the next query rebuilds every row by Dijkstra; queries themselves are O(1)
 * table lookups. Deletions make this rebuild model necessary for correctness.
 */
export class DynamicAPSP extends AllPairsBase {
  constructor(seed?: DynamicGraphSeed) {
    super();
    this.applySeed(seed);
  }
}
