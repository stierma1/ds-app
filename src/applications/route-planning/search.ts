import { IndexedBinaryHeap } from "../../heaps/index.ts";
import {
  edgeSegmentsFromStates,
  type PathSegment,
  type SourceSeed,
  type TargetSeed,
  shiftTargets,
} from "./candidates.ts";
import type { ContractionHierarchy } from "./contraction.ts";
import type { GraphView } from "./network.ts";

const EPS = 1e-12;

interface HeapKey {
  readonly vertex: number;
  readonly priority: number;
}

/**
 * Min-priority queue with O(1) membership and O(log n) decrease-key, built on the Part 6
 * IndexedBinaryHeap. The heap key is `{vertex, priority}` with `keyOf` the vertex, so each
 * vertex appears at most once and decrease-key updates its priority in place.
 */
class IndexedQueue {
  private readonly heap: IndexedBinaryHeap<HeapKey, number>;
  private readonly inQueue: Uint8Array;

  constructor(vertexCount: number) {
    this.heap = new IndexedBinaryHeap<HeapKey, number>(
      (a, b) => a.priority !== b.priority ? a.priority - b.priority : a.vertex - b.vertex,
      { keyOf: (key) => key.vertex },
    );
    this.inQueue = new Uint8Array(vertexCount);
  }

  isEmpty(): boolean {
    return this.heap.isEmpty();
  }

  heapSize(): number {
    return this.heap.size;
  }

  peekPriority(): number | undefined {
    const key = this.heap.peekKey();
    return key === undefined ? undefined : key.priority;
  }

  setPriority(vertex: number, priority: number): boolean {
    if (!Number.isFinite(priority)) {
      return false;
    }
    if (this.inQueue[vertex] === 1) {
      const changed = this.heap.decreaseKey(
        { vertex, priority: 0 },
        { vertex, priority },
      );
      return changed;
    }
    const inserted = this.heap.insert({ vertex, priority }, vertex);
    if (inserted) {
      this.inQueue[vertex] = 1;
    }
    return inserted;
  }

  pop(): HeapKey | undefined {
    const entry = this.heap.pop();
    if (entry === undefined) {
      return undefined;
    }
    const [key] = entry;
    this.inQueue[key.vertex] = 0;
    return key;
  }
}

/** Internal search statistics. */
export interface SearchStatsInternal {
  readonly settled: number;
  readonly relaxed: number;
  readonly pushed: number;
  readonly maxQueueSize: number;
  readonly shortcutsUsed?: number;
}

/** Internal outcome of a graph search. */
export interface SearchOutcome {
  readonly found: boolean;
  readonly cost: number;
  readonly segments: PathSegment[];
  readonly stats: SearchStatsInternal;
}

/** Builds a heuristic function once target offsets are known. */
export type HeuristicFactory = (
  targets: readonly TargetSeed[],
  shift: number,
  view: GraphView,
) => ((state: number) => number) | undefined;

function notFound(stats: SearchStatsInternal): SearchOutcome {
  return { found: false, cost: Number.POSITIVE_INFINITY, segments: [], stats };
}

function sourceMap(sources: readonly SourceSeed[]): Map<number, SourceSeed> {
  const map = new Map<number, SourceSeed>();
  for (const source of sources) {
    const existing = map.get(source.state);
    if (
      existing === undefined ||
      source.cost < existing.cost ||
      (source.cost === existing.cost &&
        source.startFraction < existing.startFraction)
    ) {
      map.set(source.state, source);
    }
  }
  return map;
}

function targetMap(targets: readonly TargetSeed[]): Map<number, TargetSeed> {
  const map = new Map<number, TargetSeed>();
  for (const target of targets) {
    const existing = map.get(target.state);
    if (
      existing === undefined ||
      target.cost < existing.cost ||
      (target.cost === existing.cost && target.endFraction > existing.endFraction)
    ) {
      map.set(target.state, target);
    }
  }
  return map;
}

export function edgeSegments(
  states: readonly number[],
  startFraction: number,
  endFraction: number,
): PathSegment[] | null {
  return edgeSegmentsFromStates(states, startFraction, endFraction);
}

/** Single-source/multi-target forward search (Dijkstra or A* with a heuristic factory). */
function searchForwardOnce(
  view: GraphView,
  sourcesInput: readonly SourceSeed[],
  targetsInput: readonly TargetSeed[],
  heuristicFactory?: HeuristicFactory,
): SearchOutcome {
  const sources = sourceMap(sourcesInput);
  const { targets: shifted, shift } = shiftTargets(targetsInput);
  const targets = targetMap(shifted);
  const n = view.n;
  if (sources.size === 0 || targets.size === 0 || n === 0) {
    return notFound({ settled: 0, relaxed: 0, pushed: 0, maxQueueSize: 0 });
  }
  const dist = new Float64Array(n);
  dist.fill(Number.POSITIVE_INFINITY);
  const parentV = new Int32Array(n);
  parentV.fill(-1);
  const parentE = new Int32Array(n);
  parentE.fill(-1);
  const queue = new IndexedQueue(n);
  const heuristic = heuristicFactory === undefined
    ? undefined
    : heuristicFactory(shifted, shift, view);
  const h = (state: number): number => {
    if (heuristic === undefined) {
      return 0;
    }
    const value = heuristic(state);
    return Number.isFinite(value) && value > 0 ? value : 0;
  };
  let pushed = 0;
  let relaxed = 0;
  let maxQueueSize = 0;
  let settled = 0;
  for (const source of sources.values()) {
    if (source.cost < dist[source.state]) {
      dist[source.state] = source.cost;
      parentV[source.state] = -1;
      parentE[source.state] = -1;
      if (queue.setPriority(source.state, source.cost + h(source.state))) {
        pushed++;
        if (queue.heapSize() > maxQueueSize) {
          maxQueueSize = queue.heapSize();
        }
      }
    }
  }
  let bestShifted = Number.POSITIVE_INFINITY;
  let bestTargetVertex = -1;
  let bestTarget: TargetSeed | undefined;
  while (!queue.isEmpty()) {
    const minKey = queue.peekPriority();
    if (
      bestTarget !== undefined &&
      minKey !== undefined &&
      minKey >= bestShifted - EPS
    ) {
      break;
    }
    const popped = queue.pop();
    if (popped === undefined) {
      break;
    }
    const v = popped.vertex;
    settled++;
    const target = targets.get(v);
    if (target !== undefined) {
      let valid = true;
      if (
        view.mode === "edge" &&
        parentV[v] === -1 &&
        sources.has(v)
      ) {
        const source = sources.get(v) as SourceSeed;
        if (target.endFraction + EPS < source.startFraction) {
          valid = false;
        }
      }
      if (valid) {
        const goal = dist[v] + target.cost;
        if (goal >= -EPS) {
          if (goal < bestShifted) {
            bestShifted = goal;
            bestTargetVertex = v;
            bestTarget = target;
          }
        }
      }
    }
    const startSlot = view.outOffsets[v];
    const endSlot = view.outOffsets[v + 1];
    for (let slot = startSlot; slot < endSlot; slot++) {
      const to = view.outTargets[slot];
      const next = dist[v] + view.outWeights[slot];
      if (next < dist[to]) {
        dist[to] = next;
        parentV[to] = v;
        parentE[to] = view.outOrigEdge[slot];
        relaxed++;
        if (queue.setPriority(to, next + h(to))) {
          pushed++;
          if (queue.heapSize() > maxQueueSize) {
            maxQueueSize = queue.heapSize();
          }
        }
      }
    }
  }
  if (bestTargetVertex < 0 || bestTarget === undefined) {
    return notFound({ settled, relaxed, pushed, maxQueueSize });
  }
  const vertexChain: number[] = [bestTargetVertex];
  const edgeChain: number[] = [];
  let current = bestTargetVertex;
  while (parentV[current] !== -1) {
    edgeChain.push(parentE[current]);
    current = parentV[current];
    vertexChain.push(current);
  }
  edgeChain.reverse();
  vertexChain.reverse();
  const root = vertexChain[0];
  const source = sources.get(root);
  if (source === undefined) {
    return notFound({ settled, relaxed, pushed, maxQueueSize });
  }
  let segments: PathSegment[] | null;
  if (view.mode === "node") {
    segments = [];
    if (source.prefixStep !== null) {
      segments.push(source.prefixStep);
    }
    for (const edgeIndex of edgeChain) {
      segments.push({ edgeIndex, entryFraction: 0, exitFraction: 1 });
    }
    if (bestTarget.suffixStep !== null) {
      segments.push(bestTarget.suffixStep);
    }
  } else {
    segments = edgeSegmentsFromStates(
      vertexChain,
      source.startFraction,
      bestTarget.endFraction,
    );
  }
  if (segments === null) {
    return notFound({ settled, relaxed, pushed, maxQueueSize });
  }
  const cost = bestShifted - shift;
  return {
    found: true,
    cost: cost < 0 && cost > -1e-9 ? 0 : cost,
    segments,
    stats: { settled, relaxed, pushed, maxQueueSize },
  };
}

/**
 * Forward search wrapper that handles one edge-mode corner case: source and target on the
 * same directed edge with the target behind the source. The direct zero-edge state meeting
 * is invalid, so a loop route must leave the edge and re-enter it; each outgoing transition is
 * used as a fresh source with the starting partial edge prepended.
 */
export function searchForward(
  view: GraphView,
  sourcesInput: readonly SourceSeed[],
  targetsInput: readonly TargetSeed[],
  heuristicFactory?: HeuristicFactory,
): SearchOutcome {
  const base = searchForwardOnce(view, sourcesInput, targetsInput, heuristicFactory);
  if (view.mode !== "edge") {
    return base;
  }
  const sources = sourceMap(sourcesInput);
  const targets = targetMap(targetsInput);
  let best = base;
  for (const [state, source] of sources) {
    const target = targets.get(state);
    if (target === undefined) {
      continue;
    }
    if (target.endFraction + EPS >= source.startFraction) {
      continue;
    }
    const successorSources: SourceSeed[] = [];
    const startSlot = view.outOffsets[state];
    const endSlot = view.outOffsets[state + 1];
    for (let slot = startSlot; slot < endSlot; slot++) {
      successorSources.push({
        state: view.outTargets[slot],
        cost: source.cost + view.outWeights[slot],
        startFraction: 0,
        prefixStep: null,
      });
    }
    if (successorSources.length === 0) {
      continue;
    }
    const extra = searchForwardOnce(
      view,
      successorSources,
      [target],
      heuristicFactory,
    );
    if (!extra.found) {
      continue;
    }
    const prefix: PathSegment = {
      edgeIndex: state,
      entryFraction: source.startFraction,
      exitFraction: 1,
    };
    const segments = [prefix, ...extra.segments];
    if (!best.found || extra.cost < best.cost - EPS) {
      best = {
        found: true,
        cost: extra.cost,
        segments,
        stats: extra.stats,
      };
    }
  }
  return best;
}

function considerMeeting(
  view: GraphView,
  vertex: number,
  distF: Float64Array,
  distB: Float64Array,
  parentF: Int32Array,
  parentB: Int32Array,
  sources: ReadonlyMap<number, SourceSeed>,
  targets: ReadonlyMap<number, TargetSeed>,
  shift: number,
): number {
  if (distF[vertex] === Number.POSITIVE_INFINITY || distB[vertex] === Number.POSITIVE_INFINITY) {
    return Number.POSITIVE_INFINITY;
  }
  if (
    view.mode === "edge" &&
    parentF[vertex] === -1 &&
    parentB[vertex] === -1 &&
    sources.has(vertex) &&
    targets.has(vertex)
  ) {
    const source = sources.get(vertex) as SourceSeed;
    const target = targets.get(vertex) as TargetSeed;
    if (target.endFraction + EPS < source.startFraction) {
      return Number.POSITIVE_INFINITY;
    }
  }
  const sum = distF[vertex] + distB[vertex];
  return sum - shift >= -EPS ? sum : Number.POSITIVE_INFINITY;
}

/** Bidirectional Dijkstra over the forward and reverse views. */
export function searchBidirectional(
  view: GraphView,
  sourcesInput: readonly SourceSeed[],
  targetsInput: readonly TargetSeed[],
): SearchOutcome {
  const sources = sourceMap(sourcesInput);
  const { targets: shifted, shift } = shiftTargets(targetsInput);
  const targets = targetMap(shifted);
  const n = view.n;
  if (sources.size === 0 || targets.size === 0 || n === 0) {
    return notFound({ settled: 0, relaxed: 0, pushed: 0, maxQueueSize: 0 });
  }
  const distF = new Float64Array(n);
  const distB = new Float64Array(n);
  distF.fill(Number.POSITIVE_INFINITY);
  distB.fill(Number.POSITIVE_INFINITY);
  const parentF = new Int32Array(n);
  const parentB = new Int32Array(n);
  parentF.fill(-1);
  parentB.fill(-1);
  const parentFEdge = new Int32Array(n);
  const parentBEdge = new Int32Array(n);
  parentFEdge.fill(-1);
  parentBEdge.fill(-1);
  const queueF = new IndexedQueue(n);
  const queueB = new IndexedQueue(n);
  let pushed = 0;
  let relaxed = 0;
  let maxQueueSize = 0;
  let settled = 0;
  for (const source of sources.values()) {
    if (source.cost < distF[source.state]) {
      distF[source.state] = source.cost;
      parentF[source.state] = -1;
      parentFEdge[source.state] = -1;
      if (queueF.setPriority(source.state, source.cost)) {
        pushed++;
      }
    }
  }
  for (const target of targets.values()) {
    if (target.cost < distB[target.state]) {
      distB[target.state] = target.cost;
      parentB[target.state] = -1;
      parentBEdge[target.state] = -1;
      if (queueB.setPriority(target.state, target.cost)) {
        pushed++;
      }
    }
  }
  maxQueueSize = Math.max(queueF.heapSize(), queueB.heapSize());
  let bestShifted = Number.POSITIVE_INFINITY;
  let bestMeet = -1;
  for (const state of sources.keys()) {
    if (targets.has(state)) {
      const candidate = considerMeeting(
        view,
        state,
        distF,
        distB,
        parentF,
        parentB,
        sources,
        targets,
        shift,
      );
      if (candidate < bestShifted) {
        bestShifted = candidate;
        bestMeet = state;
      }
    }
  }
  for (const state of targets.keys()) {
    if (sources.has(state)) {
      const candidate = considerMeeting(
        view,
        state,
        distF,
        distB,
        parentF,
        parentB,
        sources,
        targets,
        shift,
      );
      if (candidate < bestShifted) {
        bestShifted = candidate;
        bestMeet = state;
      }
    }
  }
  let minSettledF = Number.POSITIVE_INFINITY;
  let minSettledB = Number.POSITIVE_INFINITY;
  while (!queueF.isEmpty() || !queueB.isEmpty()) {
    const minF = queueF.peekPriority();
    const minB = queueB.peekPriority();
    if (minF === undefined && minB === undefined) {
      break;
    }
    let lowerBound = Number.POSITIVE_INFINITY;
    if (minF !== undefined && minB !== undefined) {
      lowerBound = minF + minB;
    }
    if (minB !== undefined && minSettledF !== Number.POSITIVE_INFINITY) {
      lowerBound = Math.min(lowerBound, minSettledF + minB);
    }
    if (minF !== undefined && minSettledB !== Number.POSITIVE_INFINITY) {
      lowerBound = Math.min(lowerBound, minF + minSettledB);
    }
    if (bestShifted !== Number.POSITIVE_INFINITY && lowerBound >= bestShifted - EPS) {
      break;
    }
    const useForward =
      minF !== undefined && (minB === undefined || minF <= minB);
    const popped = useForward ? queueF.pop() : queueB.pop();
    if (popped === undefined) {
      continue;
    }
    const v = popped.vertex;
    if (useForward) {
      if (distF[v] < minSettledF) {
        minSettledF = distF[v];
      }
    } else if (distB[v] < minSettledB) {
      minSettledB = distB[v];
    }
    settled++;
    const meeting = considerMeeting(
      view,
      v,
      distF,
      distB,
      parentF,
      parentB,
      sources,
      targets,
      shift,
    );
    if (meeting < bestShifted) {
      bestShifted = meeting;
      bestMeet = v;
    }
    if (useForward) {
      const startSlot = view.outOffsets[v];
      const endSlot = view.outOffsets[v + 1];
      for (let slot = startSlot; slot < endSlot; slot++) {
        const to = view.outTargets[slot];
        const next = distF[v] + view.outWeights[slot];
        if (next < distF[to]) {
          distF[to] = next;
          parentF[to] = v;
          parentFEdge[to] = view.outOrigEdge[slot];
          relaxed++;
          const candidate = considerMeeting(
            view,
            to,
            distF,
            distB,
            parentF,
            parentB,
            sources,
            targets,
            shift,
          );
          if (candidate < bestShifted) {
            bestShifted = candidate;
            bestMeet = to;
          }
          if (queueF.setPriority(to, next)) {
            pushed++;
            if (queueF.heapSize() > maxQueueSize) {
              maxQueueSize = queueF.heapSize();
            }
          }
        }
      }
    } else {
      const startSlot = view.inOffsets[v];
      const endSlot = view.inOffsets[v + 1];
      for (let slot = startSlot; slot < endSlot; slot++) {
        const from = view.inSources[slot];
        const next = distB[v] + view.inWeights[slot];
        if (next < distB[from]) {
          distB[from] = next;
          parentB[from] = v;
          parentBEdge[from] = view.inOrigEdge[slot];
          relaxed++;
          const candidate = considerMeeting(
            view,
            from,
            distF,
            distB,
            parentF,
            parentB,
            sources,
            targets,
            shift,
          );
          if (candidate < bestShifted) {
            bestShifted = candidate;
            bestMeet = from;
          }
          if (queueB.setPriority(from, next)) {
            pushed++;
            if (queueB.heapSize() > maxQueueSize) {
              maxQueueSize = queueB.heapSize();
            }
          }
        }
      }
    }
  }
  const stats: SearchStatsInternal = { settled, relaxed, pushed, maxQueueSize };
  if (
    bestMeet < 0 ||
    bestShifted === Number.POSITIVE_INFINITY ||
    bestShifted - shift < -EPS
  ) {
    return notFound(stats);
  }
  let current = bestMeet;
  const forwardVertices: number[] = [current];
  const forwardEdges: number[] = [];
  while (parentF[current] !== -1) {
    forwardEdges.push(parentFEdge[current]);
    current = parentF[current];
    forwardVertices.push(current);
  }
  forwardEdges.reverse();
  forwardVertices.reverse();
  const sourceRoot = current;
  const targetRootForBackward = bestMeet;
  current = targetRootForBackward;
  const backwardVertices: number[] = [current];
  const backwardEdges: number[] = [];
  while (parentB[current] !== -1) {
    backwardEdges.push(parentBEdge[current]);
    current = parentB[current];
    backwardVertices.push(current);
  }
  const targetRoot = current;
  const source = sources.get(sourceRoot);
  const target = targets.get(targetRoot);
  if (source === undefined || target === undefined) {
    return notFound(stats);
  }
  let segments: PathSegment[] | null;
  if (view.mode === "node") {
    segments = [];
    if (source.prefixStep !== null) {
      segments.push(source.prefixStep);
    }
    for (const edgeIndex of forwardEdges) {
      segments.push({ edgeIndex, entryFraction: 0, exitFraction: 1 });
    }
    for (const edgeIndex of backwardEdges) {
      segments.push({ edgeIndex, entryFraction: 0, exitFraction: 1 });
    }
    if (target.suffixStep !== null) {
      segments.push(target.suffixStep);
    }
  } else {
    const states = forwardVertices.concat(backwardVertices.slice(1));
    segments = edgeSegmentsFromStates(
      states,
      source.startFraction,
      target.endFraction,
    );
  }
  if (segments === null) {
    return notFound(stats);
  }
  const cost = bestShifted - shift;
  return {
    found: true,
    cost: cost < 0 && cost > -1e-9 ? 0 : cost,
    segments,
    stats,
  };
}

/** Bidirectional query on a preprocessed contraction hierarchy, with shortcut unpacking. */
function searchHierarchyOnce(
  view: GraphView,
  hierarchy: ContractionHierarchy,
  sourcesInput: readonly SourceSeed[],
  targetsInput: readonly TargetSeed[],
): SearchOutcome {
  const sources = sourceMap(sourcesInput);
  const { targets: shifted, shift } = shiftTargets(targetsInput);
  const targets = targetMap(shifted);
  const n = view.n;
  if (sources.size === 0 || targets.size === 0 || n === 0) {
    return notFound({ settled: 0, relaxed: 0, pushed: 0, maxQueueSize: 0 });
  }
  const distF = new Float64Array(n);
  const distB = new Float64Array(n);
  distF.fill(Number.POSITIVE_INFINITY);
  distB.fill(Number.POSITIVE_INFINITY);
  const parentF = new Int32Array(n);
  const parentB = new Int32Array(n);
  parentF.fill(-1);
  parentB.fill(-1);
  const parentFArc = new Int32Array(n);
  const parentBArc = new Int32Array(n);
  parentFArc.fill(-1);
  parentBArc.fill(-1);
  const queueF = new IndexedQueue(n);
  const queueB = new IndexedQueue(n);
  let pushed = 0;
  let relaxed = 0;
  let maxQueueSize = 0;
  let settled = 0;
  for (const source of sources.values()) {
    if (source.cost < distF[source.state]) {
      distF[source.state] = source.cost;
      parentF[source.state] = -1;
      parentFArc[source.state] = -1;
      if (queueF.setPriority(source.state, source.cost)) {
        pushed++;
      }
    }
  }
  for (const target of targets.values()) {
    if (target.cost < distB[target.state]) {
      distB[target.state] = target.cost;
      parentB[target.state] = -1;
      parentBArc[target.state] = -1;
      if (queueB.setPriority(target.state, target.cost)) {
        pushed++;
      }
    }
  }
  maxQueueSize = Math.max(queueF.heapSize(), queueB.heapSize());
  let bestShifted = Number.POSITIVE_INFINITY;
  let bestMeet = -1;
  const tryMeeting = (vertex: number): void => {
    const candidate = considerMeeting(
      view,
      vertex,
      distF,
      distB,
      parentF,
      parentB,
      sources,
      targets,
      shift,
    );
    if (candidate < bestShifted) {
      bestShifted = candidate;
      bestMeet = vertex;
    }
  };
  for (const state of sources.keys()) {
    if (targets.has(state)) {
      tryMeeting(state);
    }
  }
  for (const state of targets.keys()) {
    if (sources.has(state)) {
      tryMeeting(state);
    }
  }
  let minSettledF = Number.POSITIVE_INFINITY;
  let minSettledB = Number.POSITIVE_INFINITY;
  while (!queueF.isEmpty() || !queueB.isEmpty()) {
    const minF = queueF.peekPriority();
    const minB = queueB.peekPriority();
    if (minF === undefined && minB === undefined) {
      break;
    }
    let lowerBound = Number.POSITIVE_INFINITY;
    if (minF !== undefined && minB !== undefined) {
      lowerBound = minF + minB;
    }
    if (minB !== undefined && minSettledF !== Number.POSITIVE_INFINITY) {
      lowerBound = Math.min(lowerBound, minSettledF + minB);
    }
    if (minF !== undefined && minSettledB !== Number.POSITIVE_INFINITY) {
      lowerBound = Math.min(lowerBound, minF + minSettledB);
    }
    if (bestShifted !== Number.POSITIVE_INFINITY && lowerBound >= bestShifted - EPS) {
      break;
    }
    const useForward =
      minF !== undefined && (minB === undefined || minF <= minB);
    const popped = useForward ? queueF.pop() : queueB.pop();
    if (popped === undefined) {
      continue;
    }
    const v = popped.vertex;
    if (useForward) {
      if (distF[v] < minSettledF) {
        minSettledF = distF[v];
      }
    } else if (distB[v] < minSettledB) {
      minSettledB = distB[v];
    }
    settled++;
    tryMeeting(v);
    if (useForward) {
      for (const entry of hierarchy.upOut[v]) {
        const to = entry.vertex;
        const next = distF[v] + entry.weight;
        if (next < distF[to]) {
          distF[to] = next;
          parentF[to] = v;
          parentFArc[to] = entry.arc;
          relaxed++;
          if (distB[to] !== Number.POSITIVE_INFINITY) {
            tryMeeting(to);
          }
          if (queueF.setPriority(to, next)) {
            pushed++;
            if (queueF.heapSize() > maxQueueSize) {
              maxQueueSize = queueF.heapSize();
            }
          }
        }
      }
    } else {
      for (const entry of hierarchy.upBack[v]) {
        const to = entry.vertex;
        const next = distB[v] + entry.weight;
        if (next < distB[to]) {
          distB[to] = next;
          parentB[to] = v;
          parentBArc[to] = entry.arc;
          relaxed++;
          if (distF[to] !== Number.POSITIVE_INFINITY) {
            tryMeeting(to);
          }
          if (queueB.setPriority(to, next)) {
            pushed++;
            if (queueB.heapSize() > maxQueueSize) {
              maxQueueSize = queueB.heapSize();
            }
          }
        }
      }
    }
  }
  const stats: SearchStatsInternal = { settled, relaxed, pushed, maxQueueSize };
  if (
    bestMeet < 0 ||
    bestShifted === Number.POSITIVE_INFINITY ||
    bestShifted - shift < -EPS
  ) {
    return notFound(stats);
  }
  let current = bestMeet;
  const forwardArcs: number[] = [];
  while (parentF[current] !== -1) {
    forwardArcs.push(parentFArc[current]);
    current = parentF[current];
  }
  forwardArcs.reverse();
  const sourceRoot = current;
  current = bestMeet;
  const backwardArcs: number[] = [];
  while (parentB[current] !== -1) {
    backwardArcs.push(parentBArc[current]);
    current = parentB[current];
  }
  const targetRoot = current;
  const source = sources.get(sourceRoot);
  const target = targets.get(targetRoot);
  if (source === undefined || target === undefined) {
    return notFound(stats);
  }
  let shortcutsUsed = 0;
  const baseArcIds: number[] = [];
  for (const arcId of forwardArcs) {
    baseArcIds.push(...hierarchy.unpack(arcId));
    shortcutsUsed += hierarchy.lastUnpackedShortcuts;
  }
  for (const arcId of backwardArcs) {
    baseArcIds.push(...hierarchy.unpack(arcId));
    shortcutsUsed += hierarchy.lastUnpackedShortcuts;
  }
  const baseEdges: number[] = [];
  for (const arcId of baseArcIds) {
    const arc = hierarchy.arcs[arcId];
    if (arc.base) {
      baseEdges.push(arc.origEdge);
    }
  }
  let segments: PathSegment[] | null;
  if (view.mode === "node") {
    segments = [];
    if (source.prefixStep !== null) {
      segments.push(source.prefixStep);
    }
    for (const edgeIndex of baseEdges) {
      segments.push({ edgeIndex, entryFraction: 0, exitFraction: 1 });
    }
    if (target.suffixStep !== null) {
      segments.push(target.suffixStep);
    }
  } else {
    const stateSequence = [sourceRoot, ...baseEdges];
    segments = edgeSegmentsFromStates(
      stateSequence,
      source.startFraction,
      target.endFraction,
    );
  }
  if (segments === null) {
    return notFound(stats);
  }
  const cost = bestShifted - shift;
  return {
    found: true,
    cost: cost < 0 && cost > -1e-9 ? 0 : cost,
    segments,
    stats: { ...stats, shortcutsUsed },
  };
}

/**
 * Hierarchy query wrapper. Edge-mode source/target on the same directed edge with the target
 * behind the source needs a positive loop back through the network; the hierarchy stores
 * shortest simple paths and drops self-loop shortcuts, so that corner case delegates to the
 * exact bidirectional search on the full edge-expanded graph.
 */
export function searchHierarchy(
  view: GraphView,
  hierarchy: ContractionHierarchy,
  sourcesInput: readonly SourceSeed[],
  targetsInput: readonly TargetSeed[],
): SearchOutcome {
  if (view.mode === "edge") {
    const sources = sourceMap(sourcesInput);
    const targets = targetMap(targetsInput);
    for (const [state, source] of sources) {
      const target = targets.get(state);
      if (
        target !== undefined &&
        target.endFraction + EPS < source.startFraction
      ) {
        return searchBidirectional(view, sourcesInput, targetsInput);
      }
    }
  }
  return searchHierarchyOnce(view, hierarchy, sourcesInput, targetsInput);
}
