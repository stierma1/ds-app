import { normalizePoint } from "./geometry.ts";
import type { RoadNetwork } from "./network.ts";
import type {
  NodeId,
  RouteEndpoint,
  RoutePoint,
  SnapResult,
} from "./types.ts";

const EPS = 1e-12;

/** A fractional traversal of one directed edge. */
export interface PathSegment {
  readonly edgeIndex: number;
  readonly entryFraction: number;
  readonly exitFraction: number;
}

/** Source seed used by every search algorithm. */
export interface SourceSeed {
  /** Search-graph vertex (node index in node mode, edge index in edge mode). */
  readonly state: number;
  /** Initial distance label (includes any partial starting edge). */
  readonly cost: number;
  /** Edge mode: fraction where traversal of the first edge begins. */
  readonly startFraction: number;
  /** Node mode: partial edge step ending at `state`; null when starting at a node. */
  readonly prefixStep: PathSegment | null;
}

/** Target seed used by every search algorithm. */
export interface TargetSeed {
  /** Search-graph vertex (node index in node mode, edge index in edge mode). */
  readonly state: number;
  /** Node mode: suffix cost >= 0. Edge mode: negative adjustment for a partial final edge. */
  readonly cost: number;
  /** Edge mode: fraction where traversal of the last edge ends. */
  readonly endFraction: number;
  /** Node mode: partial edge step starting at `state`; null when ending at a node. */
  readonly suffixStep: PathSegment | null;
}

/** Endpoint candidate sets for one query. */
export interface CandidateSet {
  readonly mode: "node" | "edge";
  readonly sources: SourceSeed[];
  readonly targets: TargetSeed[];
  readonly direct: PathSegment[];
  readonly start: ResolvedEndpoint;
  readonly end: ResolvedEndpoint;
}

/** Resolved query endpoint. */
export type ResolvedEndpoint =
  | {
    readonly kind: "node";
    readonly id: NodeId;
    readonly index: number;
    readonly point: RoutePoint;
  }
  | {
    readonly kind: "point";
    readonly point: RoutePoint;
    readonly snap: SnapResult;
  };

/** O(1): resolves a node id or coordinate, snapping coordinates through the Part 20 R-tree. */
export function resolveEndpoint(
  network: RoadNetwork,
  endpoint: RouteEndpoint,
  role: "start" | "end",
  maxSnapDistance?: number,
): ResolvedEndpoint {
  let nodeId: NodeId | undefined;
  let pointInput: RoutePoint | undefined;
  if (Array.isArray(endpoint)) {
    pointInput = normalizePoint(endpoint, `${role} point`);
  } else if (endpoint !== null && typeof endpoint === "object") {
    const record = endpoint as {
      node?: unknown;
      point?: unknown;
      lon?: unknown;
      lat?: unknown;
      x?: unknown;
      y?: unknown;
    };
    if (record.node !== undefined) {
      nodeId = record.node as NodeId;
    } else if (record.point !== undefined) {
      pointInput = normalizePoint(record.point, `${role} point`);
    } else if (record.lon !== undefined || record.lat !== undefined) {
      pointInput = normalizePoint([record.lon, record.lat], `${role} point`);
    } else if (record.x !== undefined || record.y !== undefined) {
      pointInput = normalizePoint([record.x, record.y], `${role} point`);
    } else {
      throw new TypeError(`${role} endpoint object must have node, point, or lon/lat`);
    }
  } else if (typeof endpoint === "string" || typeof endpoint === "number") {
    nodeId = endpoint;
  } else {
    throw new TypeError(`${role} endpoint must be a node id or coordinate`);
  }
  if (nodeId !== undefined) {
    const index = network.nodeIndex.get(nodeId);
    if (index === undefined) {
      throw new RangeError(`${role} node is not in the network`);
    }
    const node = network.nodes[index];
    return {
      kind: "node",
      id: node.id,
      index,
      point: [node.point[0], node.point[1]],
    };
  }
  const point = pointInput as RoutePoint;
  const snap = network.snap(point, {
    ...(maxSnapDistance === undefined ? {} : { maxDistance: maxSnapDistance }),
  });
  if (snap === undefined) {
    throw new RangeError(
      `${role} point is not within the snap distance of any road edge`,
    );
  }
  return { kind: "point", point, snap };
}

function dedupeSources(sources: readonly SourceSeed[]): SourceSeed[] {
  const byState = new Map<number, SourceSeed>();
  for (const source of sources) {
    const existing = byState.get(source.state);
    if (
      existing === undefined ||
      source.cost < existing.cost ||
      (source.cost === existing.cost &&
        (source.startFraction < existing.startFraction ||
          (source.startFraction === existing.startFraction &&
            (source.prefixStep?.edgeIndex ?? -1) < (existing.prefixStep?.edgeIndex ?? -1))))
    ) {
      byState.set(source.state, source);
    }
  }
  return [...byState.values()].sort((a, b) => a.state - b.state);
}

function dedupeTargets(targets: readonly TargetSeed[]): TargetSeed[] {
  const byState = new Map<number, TargetSeed>();
  for (const target of targets) {
    const existing = byState.get(target.state);
    if (
      existing === undefined ||
      target.cost < existing.cost ||
      (target.cost === existing.cost &&
        (target.endFraction > existing.endFraction ||
          (target.endFraction === existing.endFraction &&
            (target.suffixStep?.edgeIndex ?? -1) < (existing.suffixStep?.edgeIndex ?? -1))))
    ) {
      byState.set(target.state, target);
    }
  }
  return [...byState.values()].sort((a, b) => a.state - b.state);
}

function nodeSourcesForPoint(
  network: RoadNetwork,
  snap: SnapResult,
): SourceSeed[] {
  const edge = network.edges[snap.edgeIndex];
  const fraction = snap.fraction;
  if (fraction <= EPS) {
    return [{
      state: edge.fromIndex,
      cost: 0,
      startFraction: 0,
      prefixStep: null,
    }];
  }
  if (fraction >= 1 - EPS) {
    return [{
      state: edge.toIndex,
      cost: 0,
      startFraction: 0,
      prefixStep: null,
    }];
  }
  const sources: SourceSeed[] = [{
    state: edge.toIndex,
    cost: (1 - fraction) * edge.travelTime,
    startFraction: 0,
    prefixStep: {
      edgeIndex: edge.index,
      entryFraction: fraction,
      exitFraction: 1,
    },
  }];
  const reverseIndex = network.reverseEdge[edge.index];
  if (reverseIndex >= 0) {
    const reverse = network.edges[reverseIndex];
    sources.push({
      state: reverse.toIndex,
      cost: fraction * reverse.travelTime,
      startFraction: 0,
      prefixStep: {
        edgeIndex: reverse.index,
        entryFraction: 1 - fraction,
        exitFraction: 1,
      },
    });
  }
  return sources;
}

function nodeTargetsForPoint(
  network: RoadNetwork,
  snap: SnapResult,
): TargetSeed[] {
  const edge = network.edges[snap.edgeIndex];
  const fraction = snap.fraction;
  if (fraction <= EPS) {
    return [{
      state: edge.fromIndex,
      cost: 0,
      endFraction: 1,
      suffixStep: null,
    }];
  }
  if (fraction >= 1 - EPS) {
    return [{
      state: edge.toIndex,
      cost: 0,
      endFraction: 1,
      suffixStep: null,
    }];
  }
  const targets: TargetSeed[] = [{
    state: edge.fromIndex,
    cost: fraction * edge.travelTime,
    endFraction: 1,
    suffixStep: {
      edgeIndex: edge.index,
      entryFraction: 0,
      exitFraction: fraction,
    },
  }];
  const reverseIndex = network.reverseEdge[edge.index];
  if (reverseIndex >= 0) {
    const reverse = network.edges[reverseIndex];
    targets.push({
      state: reverse.fromIndex,
      cost: (1 - fraction) * reverse.travelTime,
      endFraction: 1,
      suffixStep: {
        edgeIndex: reverse.index,
        entryFraction: 0,
        exitFraction: 1 - fraction,
      },
    });
  }
  return targets;
}

function edgeSourcesFromNode(network: RoadNetwork, nodeIndex: number): SourceSeed[] {
  const result: SourceSeed[] = [];
  for (const edgeIndex of network.outgoing[nodeIndex]) {
    const edge = network.edges[edgeIndex];
    result.push({
      state: edgeIndex,
      cost: edge.travelTime,
      startFraction: 0,
      prefixStep: null,
    });
  }
  return result;
}

function edgeTargetsFromNode(network: RoadNetwork, nodeIndex: number): TargetSeed[] {
  const result: TargetSeed[] = [];
  for (const edgeIndex of network.incoming[nodeIndex]) {
    result.push({
      state: edgeIndex,
      cost: 0,
      endFraction: 1,
      suffixStep: null,
    });
  }
  return result;
}

function edgeSourcesForPoint(network: RoadNetwork, snap: SnapResult): SourceSeed[] {
  const edge = network.edges[snap.edgeIndex];
  const fraction = snap.fraction;
  if (fraction <= EPS) {
    return edgeSourcesFromNode(network, edge.fromIndex);
  }
  if (fraction >= 1 - EPS) {
    return edgeSourcesFromNode(network, edge.toIndex);
  }
  const sources: SourceSeed[] = [{
    state: edge.index,
    cost: (1 - fraction) * edge.travelTime,
    startFraction: fraction,
    prefixStep: null,
  }];
  const reverseIndex = network.reverseEdge[edge.index];
  if (reverseIndex >= 0) {
    const reverse = network.edges[reverseIndex];
    sources.push({
      state: reverse.index,
      cost: fraction * reverse.travelTime,
      startFraction: 1 - fraction,
      prefixStep: null,
    });
  }
  return sources;
}

function edgeTargetsForPoint(network: RoadNetwork, snap: SnapResult): TargetSeed[] {
  const edge = network.edges[snap.edgeIndex];
  const fraction = snap.fraction;
  if (fraction <= EPS) {
    return edgeTargetsFromNode(network, edge.fromIndex);
  }
  if (fraction >= 1 - EPS) {
    return edgeTargetsFromNode(network, edge.toIndex);
  }
  const targets: TargetSeed[] = [{
    state: edge.index,
    cost: -(1 - fraction) * edge.travelTime,
    endFraction: fraction,
    suffixStep: null,
  }];
  const reverseIndex = network.reverseEdge[edge.index];
  if (reverseIndex >= 0) {
    const reverse = network.edges[reverseIndex];
    targets.push({
      state: reverse.index,
      cost: -fraction * reverse.travelTime,
      endFraction: 1 - fraction,
      suffixStep: null,
    });
  }
  return targets;
}

/** O(1): direct same-segment candidates that skip the graph search. */
export function directPathSegments(
  network: RoadNetwork,
  startSnap: SnapResult,
  endSnap: SnapResult,
): PathSegment[] {
  const result: PathSegment[] = [];
  const startEdge = network.edges[startSnap.edgeIndex];
  const endEdge = network.edges[endSnap.edgeIndex];
  let targetOnStart: number | null = null;
  if (endSnap.edgeIndex === startEdge.index) {
    targetOnStart = endSnap.fraction;
  } else if (
    network.reverseEdge[startEdge.index] === endSnap.edgeIndex ||
    (endEdge.fromIndex === startEdge.toIndex && endEdge.toIndex === startEdge.fromIndex)
  ) {
    targetOnStart = 1 - endSnap.fraction;
  }
  if (
    targetOnStart !== null &&
    startSnap.fraction <= targetOnStart + EPS
  ) {
    result.push({
      edgeIndex: startEdge.index,
      entryFraction: startSnap.fraction,
      exitFraction: targetOnStart,
    });
  }
  if (endEdge.index !== startEdge.index) {
    let startOnEnd: number | null = null;
    if (startSnap.edgeIndex === endEdge.index) {
      startOnEnd = startSnap.fraction;
    } else if (
      network.reverseEdge[endEdge.index] === startSnap.edgeIndex ||
      (startEdge.fromIndex === endEdge.toIndex && startEdge.toIndex === endEdge.fromIndex)
    ) {
      startOnEnd = 1 - startSnap.fraction;
    }
    if (
      startOnEnd !== null &&
      startOnEnd <= endSnap.fraction + EPS
    ) {
      result.push({
        edgeIndex: endEdge.index,
        entryFraction: startOnEnd,
        exitFraction: endSnap.fraction,
      });
    }
  }
  return result;
}

/** O(degree + log n): source seeds for one resolved endpoint. */
export function buildSourceSeeds(
  network: RoadNetwork,
  start: ResolvedEndpoint,
): SourceSeed[] {
  const mode = network.searchView.mode;
  if (mode === "node") {
    if (start.kind === "node") {
      return [{
        state: start.index,
        cost: 0,
        startFraction: 0,
        prefixStep: null,
      }];
    }
    return dedupeSources(nodeSourcesForPoint(network, start.snap));
  }
  if (start.kind === "node") {
    return dedupeSources(edgeSourcesFromNode(network, start.index));
  }
  return dedupeSources(edgeSourcesForPoint(network, start.snap));
}

/** O(degree + log n): target seeds for one resolved endpoint. */
export function buildTargetSeeds(
  network: RoadNetwork,
  end: ResolvedEndpoint,
): TargetSeed[] {
  const mode = network.searchView.mode;
  if (mode === "node") {
    if (end.kind === "node") {
      return [{
        state: end.index,
        cost: 0,
        endFraction: 1,
        suffixStep: null,
      }];
    }
    return dedupeTargets(nodeTargetsForPoint(network, end.snap));
  }
  if (end.kind === "node") {
    return dedupeTargets(edgeTargetsFromNode(network, end.index));
  }
  return dedupeTargets(edgeTargetsForPoint(network, end.snap));
}

/** O(degree + log n): builds endpoint candidates for the active graph view. */
export function buildCandidateSet(
  network: RoadNetwork,
  start: ResolvedEndpoint,
  end: ResolvedEndpoint,
): CandidateSet {
  const mode = network.searchView.mode;
  const sources = buildSourceSeeds(network, start);
  const targets = buildTargetSeeds(network, end);
  const direct = start.kind === "point" && end.kind === "point"
    ? directPathSegments(network, start.snap, end.snap)
    : [];
  return {
    mode,
    sources,
    targets,
    direct,
    start,
    end,
  };
}


/** Builds ordered edge segments from an edge-expanded state sequence and endpoint fractions. */
export function edgeSegmentsFromStates(
  states: readonly number[],
  startFraction: number,
  endFraction: number,
): PathSegment[] | null {
  if (states.length === 0) {
    return null;
  }
  const start = Math.max(0, Math.min(1, startFraction));
  const end = Math.max(0, Math.min(1, endFraction));
  if (states.length === 1) {
    if (end + EPS < start) {
      return null;
    }
    return [{
      edgeIndex: states[0],
      entryFraction: start,
      exitFraction: end,
    }];
  }
  const segments: PathSegment[] = [{
    edgeIndex: states[0],
    entryFraction: start,
    exitFraction: 1,
  }];
  for (let index = 1; index < states.length - 1; index++) {
    segments.push({
      edgeIndex: states[index],
      entryFraction: 0,
      exitFraction: 1,
    });
  }
  segments.push({
    edgeIndex: states[states.length - 1],
    entryFraction: 0,
    exitFraction: end,
  });
  return segments;
}

/** O(segments): total travel time of a direct/partial segment list (no turn penalties). */
export function segmentCost(
  network: RoadNetwork,
  segments: readonly PathSegment[],
): number {
  let total = 0;
  for (const segment of segments) {
    const edge = network.edges[segment.edgeIndex];
    total += (segment.exitFraction - segment.entryFraction) * edge.travelTime;
  }
  return total;
}

/** Shifts target costs so every initial backward label is non-negative. */
export function shiftTargets(targets: readonly TargetSeed[]): {
  readonly targets: TargetSeed[];
  readonly shift: number;
} {
  let shift = 0;
  for (const target of targets) {
    if (target.cost < 0 && -target.cost > shift) {
      shift = -target.cost;
    }
  }
  return {
    shift,
    targets: targets.map((target) => ({
      ...target,
      cost: target.cost + shift,
    })),
  };
}
