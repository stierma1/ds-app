import type { Graph, Vertex } from "../graphs/types.ts";
import {
  buildIndexedGraph,
  dijkstra,
  nearlyEqual,
  reconstructPath,
  vertexIndex,
} from "./graph-data.ts";
import type { IndexedGraph } from "./graph-data.ts";
import type { DistanceOracle } from "./types.ts";

/**
 * Landmark (ALT-style) distance bounds. Runs one Dijkstra per landmark and
 * answers `distance(u, v)` with the smallest triangle-inequality upper bound
 * `d(u, l) + d(l, v)`. Without a stretch guarantee, but cheap and exact
 * whenever a landmark lies on a shortest path.
 */
export class LandmarkOracle implements DistanceOracle {
  readonly stretch = Number.POSITIVE_INFINITY;
  readonly order: number;

  private readonly _graph: IndexedGraph;
  private readonly _landmarks: number[];
  private readonly _distances: Float64Array[];

  constructor(graph: Graph, landmarks: readonly Vertex[]) {
    this._graph = buildIndexedGraph(graph);
    this.order = this._graph.n;
    const seen = new Set<number>();
    const resolved: number[] = [];
    for (const landmark of landmarks) {
      const index = vertexIndex(this._graph, landmark, "landmark");
      if (!seen.has(index)) {
        seen.add(index);
        resolved.push(index);
      }
    }
    this._landmarks = resolved;
    this._distances = resolved.map(
      (index) => dijkstra(this._graph, index).distance,
    );
  }

  /** Stored landmark-distance rows, `L * n`. */
  get spaceEstimate(): number {
    return this._landmarks.length * this._graph.n;
  }

  distance(u: Vertex, v: Vertex): number {
    const from = vertexIndex(this._graph, u, "u");
    const to = vertexIndex(this._graph, v, "v");
    if (from === to) {
      return 0;
    }
    let best = Number.POSITIVE_INFINITY;
    for (const row of this._distances) {
      const candidate = row[from] + row[to];
      if (candidate < best) {
        best = candidate;
      }
    }
    return best;
  }

  path(u: Vertex, v: Vertex): Vertex[] {
    const from = vertexIndex(this._graph, u, "u");
    const to = vertexIndex(this._graph, v, "v");
    if (from === to) {
      return [this._graph.vertices[from]];
    }
    let landmark = -1;
    let best = Number.POSITIVE_INFINITY;
    for (let i = 0; i < this._landmarks.length; i++) {
      const index = this._landmarks[i];
      const row = this._distances[i];
      const candidate = row[from] + row[to];
      if (candidate < best) {
        best = candidate;
        landmark = index;
      }
    }
    if (landmark === -1) {
      return [];
    }
    const result = dijkstra(this._graph, landmark);
    const landmarkToU = reconstructPath(result.parent, landmark, from);
    const landmarkToV = reconstructPath(result.parent, landmark, to);
    if (landmarkToU.length === 0 || landmarkToV.length === 0) {
      return [];
    }
    const walk: number[] = [];
    for (let i = landmarkToU.length - 1; i >= 0; i--) {
      walk.push(landmarkToU[i]);
    }
    for (let i = 1; i < landmarkToV.length; i++) {
      walk.push(landmarkToV[i]);
    }
    return walk.map((index) => this._graph.vertices[index]);
  }

  validate(): true | string {
    if (this._graph.n !== this.order) {
      return "order changed";
    }
    if (this.stretch !== Number.POSITIVE_INFINITY) {
      return "stretch changed";
    }
    for (let i = 0; i < this._landmarks.length; i++) {
      const landmark = this._landmarks[i];
      if (!Number.isInteger(landmark) || landmark < 0 || landmark >= this.order) {
        return `landmark ${i} is invalid`;
      }
      const fresh = dijkstra(this._graph, landmark).distance;
      const stored = this._distances[i];
      for (let vertex = 0; vertex < this.order; vertex++) {
        if (!nearlyEqual(fresh[vertex], stored[vertex])) {
          return `landmark ${landmark} distance to vertex ${vertex} changed`;
        }
      }
    }
    return true;
  }
}

/** Builds a landmark oracle over `landmarks` (duplicates are ignored). */
export function landmarkOracle(
  graph: Graph,
  landmarks: readonly Vertex[],
): DistanceOracle {
  return new LandmarkOracle(graph, landmarks);
}
