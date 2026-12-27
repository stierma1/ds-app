import { BinaryHeap } from "../../heaps/index.ts";
import { greatCircleDistance } from "./geometry.ts";
import type { GraphView, RoadNetwork } from "./network.ts";
import type { LandmarkInfo, LandmarkOptions, RoutePoint } from "./types.ts";

interface HeapEntry {
  readonly vertex: number;
  readonly distance: number;
}

function dijkstraDistances(
  view: GraphView,
  source: number,
  reverse: boolean,
): Float64Array {
  const n = view.n;
  const distances = new Float64Array(n);
  distances.fill(Number.POSITIVE_INFINITY);
  distances[source] = 0;
  const heap = new BinaryHeap<HeapEntry>((a, b) =>
    a.distance !== b.distance ? a.distance - b.distance : a.vertex - b.vertex
  );
  heap.push({ vertex: source, distance: 0 });
  if (!reverse) {
    while (!heap.isEmpty()) {
      const current = heap.pop() as HeapEntry;
      if (current.distance !== distances[current.vertex]) {
        continue;
      }
      const startSlot = view.outOffsets[current.vertex];
      const endSlot = view.outOffsets[current.vertex + 1];
      for (let slot = startSlot; slot < endSlot; slot++) {
        const to = view.outTargets[slot];
        const next = current.distance + view.outWeights[slot];
        if (next < distances[to]) {
          distances[to] = next;
          heap.push({ vertex: to, distance: next });
        }
      }
    }
  } else {
    while (!heap.isEmpty()) {
      const current = heap.pop() as HeapEntry;
      if (current.distance !== distances[current.vertex]) {
        continue;
      }
      const startSlot = view.inOffsets[current.vertex];
      const endSlot = view.inOffsets[current.vertex + 1];
      for (let slot = startSlot; slot < endSlot; slot++) {
        const from = view.inSources[slot];
        const next = current.distance + view.inWeights[slot];
        if (next < distances[from]) {
          distances[from] = next;
          heap.push({ vertex: from, distance: next });
        }
      }
    }
  }
  return distances;
}

function statePoint(network: RoadNetwork, view: GraphView, state: number): RoutePoint {
  if (view.mode === "node") {
    return network.nodes[state].point;
  }
  const edge = network.edges[state];
  const a = network.nodes[edge.fromIndex].point;
  const b = network.nodes[edge.toIndex].point;
  return [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2];
}

function stateId(network: RoadNetwork, view: GraphView, state: number) {
  return view.mode === "node"
    ? network.nodes[state].id
    : network.edges[state].id;
}

/**
 * ALT landmark tables for a directed {@link GraphView}. Each landmark stores exact forward
 * distances `d(L, v)` and reverse distances `d(v, L)`; the triangle inequality yields a lower
 * bound on `d(u, v)` that is admissible and consistent for A*.
 */
export class AltLandmarks {
  readonly view: GraphView;
  readonly points: readonly RoutePoint[];
  readonly landmarks: readonly LandmarkInfo[];

  constructor(
    network: RoadNetwork,
    view: GraphView,
    options: LandmarkOptions = {},
  ) {
    this.view = view;
    const n = view.n;
    const points: RoutePoint[] = new Array(n);
    for (let state = 0; state < n; state++) {
      points[state] = statePoint(network, view, state);
    }
    this.points = points;
    const requested = options.landmarks ?? options.count ?? 8;
    if (!Number.isInteger(requested) || requested < 0) {
      throw new RangeError("landmarks must be a non-negative integer");
    }
    const count = Math.min(requested, n);
    const selected: number[] = [];
    if (count > 0) {
      selected.push(0);
      const minDistance = new Float64Array(n);
      minDistance.fill(Number.POSITIVE_INFINITY);
      for (let index = 1; index < count; index++) {
        const last = selected[selected.length - 1] as number;
        const lastPoint = points[last];
        let best = -1;
        let bestDistance = -1;
        for (let state = 0; state < n; state++) {
          if (selected.includes(state)) {
            continue;
          }
          const distance = greatCircleDistance(points[state], lastPoint);
          if (distance < minDistance[state]) {
            minDistance[state] = distance;
          }
          if (minDistance[state] > bestDistance) {
            bestDistance = minDistance[state];
            best = state;
          }
        }
        if (best >= 0) {
          selected.push(best);
        }
      }
    }
    const landmarks: LandmarkInfo[] = [];
    for (const vertex of selected) {
      landmarks.push({
        vertex,
        vertexId: stateId(network, view, vertex),
        point: points[vertex],
        fromDistances: dijkstraDistances(view, vertex, false),
        toDistances: dijkstraDistances(view, vertex, true),
      });
    }
    this.landmarks = landmarks;
  }

  /** O(L): admissible lower bound on `d(from, to)` in the search view. */
  lowerBound(from: number, to: number): number {
    if (from === to) {
      return 0;
    }
    let best = 0;
    for (const landmark of this.landmarks) {
      const forward = landmark.fromDistances;
      const dLT = forward[to];
      const dLV = forward[from];
      if (Number.isFinite(dLT) && Number.isFinite(dLV)) {
        const candidate = dLT - dLV;
        if (candidate > best) {
          best = candidate;
        }
      }
      const backward = landmark.toDistances;
      const dVL = backward[from];
      const dTL = backward[to];
      if (Number.isFinite(dVL) && Number.isFinite(dTL)) {
        const candidate = dVL - dTL;
        if (candidate > best) {
          best = candidate;
        }
      }
    }
    return best;
  }

  /** O(L * V): validates landmark state indices and stored distance rows. */
  validate(): true | string {
    const n = this.view.n;
    for (let index = 0; index < this.landmarks.length; index++) {
      const landmark = this.landmarks[index];
      if (
        !Number.isInteger(landmark.vertex) ||
        landmark.vertex < 0 ||
        landmark.vertex >= n
      ) {
        return `landmark ${index} vertex is out of range`;
      }
      if (landmark.fromDistances.length !== n || landmark.toDistances.length !== n) {
        return `landmark ${index} distance row has the wrong length`;
      }
      if (
        landmark.fromDistances[landmark.vertex] !== 0 ||
        landmark.toDistances[landmark.vertex] !== 0
      ) {
        return `landmark ${index} distance to itself is not zero`;
      }
      for (let state = 0; state < n; state++) {
        const a = landmark.fromDistances[state];
        const b = landmark.toDistances[state];
        if (
          !(a >= 0) ||
          !(b >= 0) ||
          Number.isNaN(a) ||
          Number.isNaN(b)
        ) {
          return `landmark ${index} has an invalid distance at state ${state}`;
        }
      }
    }
    return true;
  }
}
