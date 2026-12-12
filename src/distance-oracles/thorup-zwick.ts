import { resolveRandomSource } from "../core/index.ts";
import type { RandomSource } from "../core/index.ts";
import type { Graph, Vertex } from "../graphs/types.ts";
import {
  buildIndexedGraph,
  connectedComponents,
  dijkstra,
  multiSourceDijkstra,
  nearlyEqual,
  reconstructPath,
  vertexIndex,
} from "./graph-data.ts";
import type { IndexedGraph } from "./graph-data.ts";
import type { DistanceOracle, OracleOptions } from "./types.ts";

interface SampledLevels {
  levels: number[][];
  levelOf: Int32Array;
}

/** O(n + m + kn) expected: nested center samples, one per connected component. */
function sampleLevels(
  graph: IndexedGraph,
  k: number,
  rng: RandomSource,
): SampledLevels {
  const all = new Array<number>(graph.n);
  for (let i = 0; i < graph.n; i++) {
    all[i] = i;
  }
  const levels: number[][] = new Array(k);
  levels[0] = all;
  const levelOf = new Int32Array(graph.n);
  if (k <= 1 || graph.n === 0) {
    return { levels, levelOf };
  }
  const component = connectedComponents(graph);
  const probability = Math.pow(graph.n, -1 / k);
  for (let i = 1; i < k; i++) {
    const previous = levels[i - 1];
    const byComponent = new Map<number, number[]>();
    for (const vertex of previous) {
      const key = component[vertex];
      const bucket = byComponent.get(key);
      if (bucket === undefined) {
        byComponent.set(key, [vertex]);
      } else {
        bucket.push(vertex);
      }
    }
    const chosen: number[] = [];
    const covered = new Set<number>();
    for (const vertex of previous) {
      if (rng.next() < probability) {
        chosen.push(vertex);
        covered.add(component[vertex]);
        levelOf[vertex] = i;
      }
    }
    // Keep one center per component so every vertex has a nearest i-center and
    // every same-component query finds a common A_{k-1} center.
    for (const [key, bucket] of byComponent) {
      if (covered.has(key)) {
        continue;
      }
      const draw = rng.next();
      const position = Math.min(
        bucket.length - 1,
        Math.max(0, Math.floor(draw * bucket.length)),
      );
      const vertex = bucket[position];
      chosen.push(vertex);
      covered.add(key);
      levelOf[vertex] = i;
    }
    levels[i] = chosen;
  }
  return { levels, levelOf };
}

/**
 * Thorup-Zwick approximate distance oracle.
 *
 * Samples nested center sets `A_0 = V ⊇ A_1 ⊇ … ⊇ A_{k-1}`, stores for every
 * vertex a bunch of centers closer to it than the next level's nearest center,
 * and answers a query by walking up the levels in O(k) time. The stretch is
 * `2k - 1`; `k = 1` stores all-pairs distances exactly.
 */
export class ThorupZwickOracle implements DistanceOracle {
  readonly stretch: number;
  readonly order: number;

  private readonly _graph: IndexedGraph;
  private readonly _k: number;
  private readonly _levels: number[][];
  private readonly _levelOf: Int32Array;
  private readonly _nearest: Int32Array[];
  private readonly _nearestDistance: Float64Array[];
  private readonly _bunches: Array<Map<number, number>>;
  private readonly _space: number;

  constructor(graph: Graph, options: OracleOptions) {
    if (options === undefined || options === null) {
      throw new TypeError("ThorupZwickOracle requires options");
    }
    if (!Number.isInteger(options.k) || options.k < 1) {
      throw new RangeError("k must be a positive integer");
    }
    this._k = options.k;
    this.stretch = 2 * options.k - 1;
    this._graph = buildIndexedGraph(graph);
    this.order = this._graph.n;
    const rng = resolveRandomSource(options.rng);
    const sampled = sampleLevels(this._graph, this._k, rng);
    this._levels = sampled.levels;
    this._levelOf = sampled.levelOf;

    this._nearest = new Array(this._k);
    this._nearestDistance = new Array(this._k);
    const identity = new Int32Array(this._graph.n);
    for (let vertex = 0; vertex < this._graph.n; vertex++) {
      identity[vertex] = vertex;
    }
    this._nearest[0] = identity;
    this._nearestDistance[0] = new Float64Array(this._graph.n);
    for (let level = 1; level < this._k; level++) {
      const result = multiSourceDijkstra(this._graph, this._levels[level]);
      this._nearest[level] = result.center;
      this._nearestDistance[level] = result.distance;
    }

    this._bunches = new Array(this._graph.n);
    for (let vertex = 0; vertex < this._graph.n; vertex++) {
      this._bunches[vertex] = new Map<number, number>();
    }
    this.buildBunches();
    let space = 0;
    for (const bunch of this._bunches) {
      space += bunch.size;
    }
    this._space = space;
  }

  /** Stored (vertex, center) pairs. */
  get spaceEstimate(): number {
    return this._space;
  }

  distance(u: Vertex, v: Vertex): number {
    const from = vertexIndex(this._graph, u, "u");
    const to = vertexIndex(this._graph, v, "v");
    return this.locate(from, to).distance;
  }

  path(u: Vertex, v: Vertex): Vertex[] {
    const from = vertexIndex(this._graph, u, "u");
    const to = vertexIndex(this._graph, v, "v");
    if (from === to) {
      return [this._graph.vertices[from]];
    }
    const located = this.locate(from, to);
    if (!Number.isFinite(located.distance)) {
      return [];
    }
    const result = dijkstra(this._graph, located.anchor);
    const anchorToU = reconstructPath(result.parent, located.anchor, from);
    const anchorToV = reconstructPath(result.parent, located.anchor, to);
    if (anchorToU.length === 0 || anchorToV.length === 0) {
      return [];
    }
    const walk: number[] = [];
    for (let i = anchorToU.length - 1; i >= 0; i--) {
      walk.push(anchorToU[i]);
    }
    for (let i = 1; i < anchorToV.length; i++) {
      walk.push(anchorToV[i]);
    }
    return walk.map((index) => this._graph.vertices[index]);
  }

  validate(): true | string {
    if (this._graph.n !== this.order) {
      return "order changed";
    }
    if (this.stretch !== 2 * this._k - 1) {
      return "stretch changed";
    }
    for (let vertex = 0; vertex < this._graph.n; vertex++) {
      const bunch = this._bunches[vertex];
      for (const [center, stored] of bunch) {
        if (!Number.isInteger(center) || center < 0 || center >= this._graph.n) {
          return `bunch ${vertex} has an invalid center ${center}`;
        }
        if (!Number.isFinite(stored) || stored < 0) {
          return `bunch ${vertex} center ${center} has an invalid distance`;
        }
        const level = this._levelOf[center];
        const limit = level + 1 < this._k
          ? this._nearestDistance[level + 1][vertex]
          : Number.POSITIVE_INFINITY;
        if (Number.isFinite(limit)) {
          const scale = Math.max(1, limit);
          if (stored > limit + 1e-9 * scale) {
            return `bunch ${vertex} center ${center} violates its level bound`;
          }
        }
      }
    }
    if (this._graph.n <= 250) {
      for (let level = 1; level < this._k; level++) {
        const fresh = multiSourceDijkstra(this._graph, this._levels[level]);
        for (let vertex = 0; vertex < this._graph.n; vertex++) {
          if (!nearlyEqual(fresh.distance[vertex], this._nearestDistance[level][vertex])) {
            return `nearest distance at level ${level} changed for vertex ${vertex}`;
          }
          if (fresh.center[vertex] !== this._nearest[level][vertex]) {
            return `nearest center at level ${level} changed for vertex ${vertex}`;
          }
        }
      }
      const centers = new Set<number>();
      for (const bunch of this._bunches) {
        for (const center of bunch.keys()) {
          centers.add(center);
        }
      }
      for (const center of centers) {
        const fresh = dijkstra(this._graph, center);
        for (let vertex = 0; vertex < this._graph.n; vertex++) {
          const stored = this._bunches[vertex].get(center);
          if (stored === undefined) {
            continue;
          }
          if (!nearlyEqual(stored, fresh.distance[vertex])) {
            return `bunch distance from vertex ${vertex} to center ${center} changed`;
          }
        }
      }
    }
    return true;
  }

  private buildBunches(): void {
    // Level 0: the bunch is every level-0 center inside the radius set by the
    // nearest level-1 center (all vertices when k = 1).
    for (let vertex = 0; vertex < this._graph.n; vertex++) {
      const limit = this._k === 1
        ? Number.POSITIVE_INFINITY
        : this._nearestDistance[1][vertex];
      if (!(limit > 0)) {
        continue;
      }
      const result = dijkstra(this._graph, vertex, limit);
      const bunch = this._bunches[vertex];
      for (let center = 0; center < this._graph.n; center++) {
        if (this._levelOf[center] !== 0) {
          continue;
        }
        const distance = result.distance[center];
        if (distance < limit) {
          bunch.set(center, distance);
        }
      }
    }
    // Levels 1..k-1: run one Dijkstra per center and keep the vertices it is
    // closer to than the next level's nearest center.
    for (let level = 1; level < this._k; level++) {
      const nextDistance = level + 1 < this._k
        ? this._nearestDistance[level + 1]
        : undefined;
      for (const center of this._levels[level]) {
        if (this._levelOf[center] !== level) {
          continue;
        }
        const result = dijkstra(this._graph, center);
        for (let vertex = 0; vertex < this._graph.n; vertex++) {
          const distance = result.distance[vertex];
          if (!Number.isFinite(distance)) {
            continue;
          }
          const limit = nextDistance === undefined
            ? Number.POSITIVE_INFINITY
            : nextDistance[vertex];
          if (distance < limit) {
            this._bunches[vertex].set(center, distance);
          }
        }
      }
    }
  }

  /**
   * Thorup-Zwick query from Figure 2: start with p_0(u) = u, then walk up the
   * sampled levels, swapping the endpoints, until the current center lies in
   * the other endpoint's bunch.
   */
  private locate(
    u: number,
    v: number,
  ): { distance: number; anchor: number } {
    if (u === v) {
      return { distance: 0, anchor: u };
    }
    let left = u;
    let right = v;
    let anchor = left;
    let anchorDistance = 0;
    for (let level = 0; level < this._k; level++) {
      if (level > 0) {
        const swap = left;
        left = right;
        right = swap;
        anchor = this._nearest[level][left];
        anchorDistance = this._nearestDistance[level][left];
      }
      const other = this._bunches[right].get(anchor);
      if (other !== undefined) {
        return { distance: anchorDistance + other, anchor };
      }
    }
    return { distance: Number.POSITIVE_INFINITY, anchor: -1 };
  }
}
