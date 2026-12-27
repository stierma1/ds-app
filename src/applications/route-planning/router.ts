import {
  ContainerBase,
  parseSerialized,
  readArray,
  readNumber,
  readObject,
  readString,
  readValue,
  serializeRecord,
} from "../../core/index.ts";
import { BinaryHeap } from "../../heaps/index.ts";
import {
  buildCandidateSet,
  buildSourceSeeds,
  resolveEndpoint,
  segmentCost,
  type PathSegment,
  type ResolvedEndpoint,
  type SourceSeed,
} from "./candidates.ts";
import { ContractionHierarchy } from "./contraction.ts";
import {
  clampFraction,
  convexHullRing,
  greatCircleDistance,
  interpolatePoint,
  normalizePoint,
  polylineLength,
} from "./geometry.ts";
import { AltLandmarks } from "./landmarks.ts";
import { RoadNetwork } from "./network.ts";
import type { GraphView } from "./network.ts";
import {
  searchBidirectional,
  searchForward,
  searchHierarchy,
  type HeuristicFactory,
  type SearchOutcome,
  type SearchStatsInternal,
} from "./search.ts";
import { osmToNetworkInput } from "./osm.ts";
import type {
  ContractionHierarchyStats,
  EdgeId,
  IsochroneOptions,
  IsochroneResult,
  LandmarkInfo,
  LandmarkOptions,
  NodeId,
  OsmImportOptions,
  RoadEdge,
  RoadEdgeInput,
  RoadNode,
  RoadNodeInput,
  RouteAlgorithm,
  RouteEndpoint,
  RouteOptions,
  RoutePoint,
  RoutePreprocess,
  RouteResult,
  RouteStats,
  RouteStep,
  RouterOptions,
  SnapOptions,
  SnapResult,
  TurnRestrictionInput,
} from "./types.ts";

const EPS = 1e-12;

type NormalizedAlgorithm = Exclude<RouteAlgorithm, "auto" | "astar" | "ch">;

function isIterable(value: unknown): value is Iterable<unknown> {
  return value !== null &&
    typeof value === "object" &&
    typeof (value as { [Symbol.iterator]?: unknown })[Symbol.iterator] === "function";
}

function normalizePreprocess(value: unknown): RoutePreprocess {
  if (value === undefined) {
    return "none";
  }
  if (
    value === "none" ||
    value === "landmarks" ||
    value === "landmark" ||
    value === "alt" ||
    value === "contraction-hierarchies" ||
    value === "contraction-hierarchy" ||
    value === "ch"
  ) {
    return value;
  }
  throw new RangeError(
    'preprocess must be "none", "landmarks", "alt", "contraction-hierarchies", or "ch"',
  );
}

function normalizeAlgorithm(value: RouteAlgorithm | string | undefined): NormalizedAlgorithm | "auto" {
  if (value === undefined || value === "auto") {
    return "auto";
  }
  if (value === "astar") {
    return "a-star";
  }
  if (value === "ch" || (value as string) === "contraction-hierarchies") {
    return "contraction-hierarchy";
  }
  if (value === "a*") {
    return "a-star";
  }
  if (
    value === "dijkstra" ||
    value === "a-star" ||
    value === "bidirectional" ||
    value === "alt" ||
    value === "contraction-hierarchy"
  ) {
    return value;
  }
  throw new RangeError(`unknown route algorithm ${String(value)}`);
}

function cloneEdge(edge: RoadEdge): RoadEdge {
  return {
    id: edge.id,
    index: edge.index,
    from: edge.from,
    to: edge.to,
    fromIndex: edge.fromIndex,
    toIndex: edge.toIndex,
    travelTime: edge.travelTime,
    ...(edge.name === undefined ? {} : { name: edge.name }),
    ...(edge.speedLimit === undefined ? {} : { speedLimit: edge.speedLimit }),
  };
}

function compareNodeId(a: NodeId, b: NodeId): number {
  if (typeof a === "number" && typeof b === "number") {
    return a - b;
  }
  if (typeof a === "number") {
    return -1;
  }
  if (typeof b === "number") {
    return 1;
  }
  return a < b ? -1 : a > b ? 1 : 0;
}

function appendPoint(points: RoutePoint[], point: RoutePoint): void {
  const last = points[points.length - 1];
  if (
    last !== undefined &&
    Math.abs(last[0] - point[0]) <= 1e-12 &&
    Math.abs(last[1] - point[1]) <= 1e-12
  ) {
    return;
  }
  points.push([point[0], point[1]]);
}

function statePoint(network: RoadNetwork, view: GraphView, state: number): RoutePoint {
  if (view.mode === "node") {
    return network.nodes[state].point;
  }
  const edge = network.edges[state];
  return network.nodes[edge.toIndex].point;
}

function readPoint(value: unknown, name: string): RoutePoint {
  if (!Array.isArray(value)) {
    throw new TypeError(`${name} must be an array`);
  }
  if (value.length !== 2) {
    throw new TypeError(`${name} must have two coordinates`);
  }
  return normalizePoint(value, name);
}

function boundedDijkstra(
  view: GraphView,
  seeds: readonly SourceSeed[],
  budget: number,
): { readonly dist: Float64Array; readonly settled: number } {
  const dist = new Float64Array(view.n);
  dist.fill(Number.POSITIVE_INFINITY);
  const heap = new BinaryHeap<{ vertex: number; distance: number }>((a, b) =>
    a.distance !== b.distance ? a.distance - b.distance : a.vertex - b.vertex
  );
  for (const seed of seeds) {
    if (seed.cost < dist[seed.state]) {
      dist[seed.state] = seed.cost;
      heap.push({ vertex: seed.state, distance: seed.cost });
    }
  }
  let settled = 0;
  while (!heap.isEmpty()) {
    const current = heap.pop() as { vertex: number; distance: number };
    if (current.distance !== dist[current.vertex]) {
      continue;
    }
    if (current.distance > budget + 1e-9) {
      break;
    }
    settled++;
    const startSlot = view.outOffsets[current.vertex];
    const endSlot = view.outOffsets[current.vertex + 1];
    for (let slot = startSlot; slot < endSlot; slot++) {
      const next = current.distance + view.outWeights[slot];
      if (next > budget + 1e-9) {
        continue;
      }
      const to = view.outTargets[slot];
      if (next < dist[to]) {
        dist[to] = next;
        heap.push({ vertex: to, distance: next });
      }
    }
  }
  return { dist, settled };
}

/**
 * A14 route-planning solver. Owns a directed road network (Part 3 CSR graph plus edge tables),
 * a Part 20 R-tree snap index, optional Part 36-style ALT landmark tables, and an optional
 * contraction hierarchy. Every query algorithm is exact and returns the same travel time.
 */
export class Router extends ContainerBase<RoadEdge> {
  private _network: RoadNetwork;
  private _alt: AltLandmarks | null = null;
  private _hierarchy: ContractionHierarchy | null = null;
  private _preprocess: RoutePreprocess;
  private readonly _landmarkCount: number;
  private readonly _maxSpeedOption: number | undefined;

  constructor(options?: RouterOptions);
  constructor(
    nodes: Iterable<RoadNodeInput>,
    edges: Iterable<RoadEdgeInput>,
    options?: RouterOptions,
  );
  constructor(
    first: RouterOptions | Iterable<RoadNodeInput> = {},
    second?: Iterable<RoadEdgeInput>,
    third?: RouterOptions,
  ) {
    super();
    let options: RouterOptions;
    if (second !== undefined || isIterable(first)) {
      options = {
        ...(third ?? {}),
        nodes: first as Iterable<RoadNodeInput>,
        edges: second ?? [],
      };
    } else {
      if (first === null || typeof first !== "object" || Array.isArray(first)) {
        throw new TypeError("options must be an object");
      }
      options = first as RouterOptions;
    }
    const preprocess = normalizePreprocess(options.preprocess);
    if (options.directed !== undefined && typeof options.directed !== "boolean") {
      throw new TypeError("directed must be a boolean");
    }
    const landmarkCount = options.landmarks ?? 8;
    if (!Number.isInteger(landmarkCount) || landmarkCount < 0) {
      throw new RangeError("landmarks must be a non-negative integer");
    }
    if (options.maxSpeed !== undefined) {
      if (
        typeof options.maxSpeed !== "number" ||
        !Number.isFinite(options.maxSpeed) ||
        options.maxSpeed <= 0
      ) {
        throw new RangeError("maxSpeed must be a positive finite number");
      }
    }
    const nodesInput = options.nodes ?? [];
    const edgesInput = options.edges ?? [];
    if (!isIterable(nodesInput) || !isIterable(edgesInput)) {
      throw new TypeError("nodes and edges must be iterable");
    }
    const restrictions = options.turnRestrictions ?? [];
    if (!isIterable(restrictions)) {
      throw new TypeError("turnRestrictions must be iterable");
    }
    this._network = new RoadNetwork(nodesInput, edgesInput, {
      directed: options.directed,
      turnRestrictions: restrictions,
      spatialMaxEntries: options.spatialMaxEntries,
    });
    this._size = this._network.edges.length;
    this._preprocess = preprocess;
    this._landmarkCount = landmarkCount;
    this._maxSpeedOption = options.maxSpeed;
    if (preprocess === "landmarks" || preprocess === "landmark" || preprocess === "alt") {
      this.buildLandmarks();
    } else if (
      preprocess === "contraction-hierarchies" ||
      preprocess === "contraction-hierarchy" ||
      preprocess === "ch"
    ) {
      this.buildContractionHierarchy();
    }
  }

  /** Underlying normalized network (CSR graph, edge tables, R-tree). */
  get network(): RoadNetwork {
    return this._network;
  }

  /** Normalized nodes in input order. */
  get nodes(): readonly RoadNode[] {
    return this._network.nodes;
  }

  /** Normalized edges in input order. */
  get edges(): readonly RoadEdge[] {
    return this._network.edges;
  }

  /** True when the edge-expanded search graph is active. */
  get hasTurnRestrictions(): boolean {
    return this._network.hasTurnRestrictions;
  }

  /** Landmark table when built, otherwise null. */
  get landmarks(): AltLandmarks | null {
    return this._alt;
  }

  /** Contraction hierarchy when built, otherwise null. */
  get hierarchy(): ContractionHierarchy | null {
    return this._hierarchy;
  }

  /** Contraction hierarchy preprocessing statistics when built. */
  get hierarchyStats(): ContractionHierarchyStats | undefined {
    return this._hierarchy?.stats;
  }

  /** O(V): builds ALT landmark tables for the active search graph. */
  buildLandmarks(options: LandmarkOptions | number = {}): this {
    const normalizedOptions: LandmarkOptions = typeof options === "number"
      ? { landmarks: options }
      : options;
    const requested = normalizedOptions.landmarks ?? normalizedOptions.count ?? this._landmarkCount;
    if (!Number.isInteger(requested) || requested < 0) {
      throw new RangeError("landmarks must be a non-negative integer");
    }
    this._alt = new AltLandmarks(this._network, this._network.searchView, {
      landmarks: requested,
    });
    this.touch();
    return this;
  }

  /** O(CH preprocessing): builds a contraction hierarchy for the active search graph. */
  buildContractionHierarchy(): this {
    this._hierarchy = new ContractionHierarchy(this._network.searchView);
    this.touch();
    return this;
  }

  /** O(preprocessing): runs the requested preprocessing mode lazily/explicitly. */
  preprocess(mode: RoutePreprocess = "none", options: LandmarkOptions = {}): this {
    const normalized = normalizePreprocess(mode);
    this._preprocess = normalized;
    if (normalized === "landmarks" || normalized === "landmark" || normalized === "alt") {
      return this.buildLandmarks(options);
    }
    if (
      normalized === "contraction-hierarchies" ||
      normalized === "contraction-hierarchy" ||
      normalized === "ch"
    ) {
      return this.buildContractionHierarchy();
    }
    return this;
  }

  /** O(n log n + candidates): snaps a coordinate to the nearest edge. */
  snap(point: RoutePoint, options: SnapOptions = {}): SnapResult | undefined {
    return this._network.snap(point, options);
  }

  private resolveAlgorithm(
    requested: RouteAlgorithm | undefined,
  ): NormalizedAlgorithm {
    const normalized = normalizeAlgorithm(requested);
    if (normalized !== "auto") {
      return normalized;
    }
    if (this._hierarchy !== null) {
      return "contraction-hierarchy";
    }
    if (this._alt !== null) {
      return "alt";
    }
    return "dijkstra";
  }

  private effectiveMaxSpeed(option: number | undefined): number {
    if (option !== undefined) {
      if (
        typeof option !== "number" ||
        !Number.isFinite(option) ||
        option <= 0
      ) {
        throw new RangeError("maxSpeed must be a positive finite number");
      }
      return option;
    }
    return this._maxSpeedOption ?? this._network.maxSpeedBound;
  }

  private greatCircleFactory(
    view: GraphView,
    maxSpeed: number,
  ): HeuristicFactory {
    if (!Number.isFinite(maxSpeed) || maxSpeed <= 0) {
      return () => () => 0;
    }
    const points: RoutePoint[] = new Array(view.n);
    for (let state = 0; state < view.n; state++) {
      points[state] = statePoint(this._network, view, state);
    }
    return (targets) => {
      const rows = targets.map((target) => ({
        state: target.state,
        cost: target.cost,
      }));
      if (rows.length === 0) {
        return () => 0;
      }
      return (state) => {
        const point = points[state];
        let best = Number.POSITIVE_INFINITY;
        for (const row of rows) {
          const candidate =
            greatCircleDistance(point, points[row.state]) / maxSpeed + row.cost;
          if (candidate < best) {
            best = candidate;
          }
        }
        return Number.isFinite(best) && best > 0 ? best : 0;
      };
    };
  }

  private altFactory(alt: AltLandmarks): HeuristicFactory {
    return (targets) => {
      const rows = targets.map((target) => ({
        state: target.state,
        cost: target.cost,
      }));
      return (state) => {
        if (rows.length === 0) {
          return 0;
        }
        let best = Number.POSITIVE_INFINITY;
        for (const row of rows) {
          const candidate = alt.lowerBound(state, row.state) + row.cost;
          if (candidate < best) {
            best = candidate;
          }
        }
        if (!Number.isFinite(best) || best < 0) {
          return 0;
        }
        return best;
      };
    };
  }

  private runSearch(
    algorithm: NormalizedAlgorithm,
    view: GraphView,
    candidates: ReturnType<typeof buildCandidateSet>,
    endPoint: RoutePoint,
    maxSpeed: number,
  ): SearchOutcome {
    if (algorithm === "dijkstra") {
      return searchForward(view, candidates.sources, candidates.targets);
    }
    if (algorithm === "a-star") {
      return searchForward(
        view,
        candidates.sources,
        candidates.targets,
        this.greatCircleFactory(view, maxSpeed),
      );
    }
    if (algorithm === "alt") {
      if (this._alt === null) {
        this.buildLandmarks();
      }
      return searchForward(
        view,
        candidates.sources,
        candidates.targets,
        this.altFactory(this._alt as AltLandmarks),
      );
    }
    if (algorithm === "bidirectional") {
      return searchBidirectional(view, candidates.sources, candidates.targets);
    }
    if (this._hierarchy === null) {
      this.buildContractionHierarchy();
    }
    return searchHierarchy(
      view,
      this._hierarchy as ContractionHierarchy,
      candidates.sources,
      candidates.targets,
    );
  }

  private buildSteps(segments: readonly PathSegment[]): RouteStep[] {
    const steps: RouteStep[] = [];
    let previousEdge = -1;
    for (const segment of segments) {
      const entry = clampFraction(segment.entryFraction);
      const exit = clampFraction(segment.exitFraction);
      if (exit < entry - 1e-9) {
        continue;
      }
      if (exit - entry <= EPS) {
        continue;
      }
      const edge = this._network.edges[segment.edgeIndex];
      let turnPenalty = 0;
      if (previousEdge >= 0) {
        turnPenalty = this._network.turnPenalty(previousEdge, edge.index);
        if (!Number.isFinite(turnPenalty)) {
          throw new RangeError("route traversal crosses a forbidden turn");
        }
      }
      const [a, b] = this._network.edgePoints(edge);
      steps.push({
        edgeId: edge.id,
        from: edge.from,
        to: edge.to,
        travelTime: (exit - entry) * edge.travelTime,
        fullTravelTime: edge.travelTime,
        entryFraction: entry,
        exitFraction: exit,
        turnPenalty,
        geometry: [interpolatePoint(a, b, entry), interpolatePoint(a, b, exit)],
      });
      previousEdge = edge.index;
    }
    return steps;
  }

  private zeroStats(algorithm: NormalizedAlgorithm): RouteStats {
    return {
      algorithm,
      settled: 0,
      relaxed: 0,
      pushed: 0,
      maxQueueSize: 0,
    };
  }

  /** O(query cost): computes the fastest route between two coordinates or node ids. */
  route(
    startInput: RouteEndpoint,
    endInput: RouteEndpoint,
    options: RouteOptions = {},
  ): RouteResult {
    if (options === null || typeof options !== "object" || Array.isArray(options)) {
      throw new TypeError("options must be an object");
    }
    const algorithm = this.resolveAlgorithm(options.algorithm);
    const maxSpeed = this.effectiveMaxSpeed(options.maxSpeed);
    const start = resolveEndpoint(
      this._network,
      startInput,
      "start",
      options.maxSnapDistance,
    );
    const end = resolveEndpoint(
      this._network,
      endInput,
      "end",
      options.maxSnapDistance,
    );
    const snappedStart = start.kind === "point" ? start.snap : null;
    const snappedEnd = end.kind === "point" ? end.snap : null;
    if (
      start.kind === "node" &&
      end.kind === "node" &&
      start.index === end.index
    ) {
      const point = start.point;
      return {
        found: true,
        travelTime: 0,
        distance: 0,
        geometry: [[point[0], point[1]]],
        path: [start.id],
        steps: [],
        snappedStart,
        snappedEnd,
        algorithm,
        stats: this.zeroStats(algorithm),
      };
    }
    const candidates = buildCandidateSet(this._network, start, end);
    const endPoint = end.kind === "point" ? end.snap.point : end.point;
    let directSegments: PathSegment | null = null;
    let directCost = Number.POSITIVE_INFINITY;
    for (const segment of candidates.direct) {
      const cost = segmentCost(this._network, [segment]);
      if (cost < directCost) {
        directCost = cost;
        directSegments = segment;
      }
    }
    let outcome: SearchOutcome;
    if (directSegments !== null && directCost <= EPS) {
      outcome = {
        found: true,
        cost: directCost,
        segments: [directSegments],
        stats: { settled: 0, relaxed: 0, pushed: 0, maxQueueSize: 0 },
      };
    } else {
      outcome = this.runSearch(
        algorithm,
        this._network.searchView,
        candidates,
        endPoint,
        maxSpeed,
      );
      if (
        directSegments !== null &&
        directCost < outcome.cost - EPS
      ) {
        outcome = {
          found: true,
          cost: directCost,
          segments: [directSegments],
          stats: { settled: 0, relaxed: 0, pushed: 0, maxQueueSize: 0 },
        };
      }
    }
    const stats: RouteStats = {
      algorithm,
      settled: outcome.stats.settled,
      relaxed: outcome.stats.relaxed,
      pushed: outcome.stats.pushed,
      maxQueueSize: outcome.stats.maxQueueSize,
      ...(outcome.stats.shortcutsUsed === undefined
        ? {}
        : { shortcutsUsed: outcome.stats.shortcutsUsed }),
    };
    if (!outcome.found) {
      return {
        found: false,
        travelTime: Number.POSITIVE_INFINITY,
        distance: 0,
        geometry: [],
        path: [],
        steps: [],
        snappedStart,
        snappedEnd,
        algorithm,
        stats,
      };
    }
    const steps = this.buildSteps(outcome.segments);
    const startPoint = start.kind === "point" ? start.snap.point : start.point;
    const endPointCoord = end.kind === "point" ? end.snap.point : end.point;
    const geometry: RoutePoint[] = [];
    appendPoint(geometry, startPoint);
    for (const step of steps) {
      appendPoint(geometry, step.geometry[1]);
    }
    appendPoint(geometry, endPointCoord);
    const path: NodeId[] = [];
    if (steps.length > 0) {
      path.push(steps[0].from);
      for (const step of steps) {
        if (path[path.length - 1] !== step.to) {
          path.push(step.to);
        }
      }
    } else if (start.kind === "node") {
      path.push(start.id);
    }
    const travelTime = Math.max(0, outcome.cost);
    return {
      found: true,
      travelTime,
      distance: polylineLength(geometry),
      geometry,
      path,
      steps,
      snappedStart,
      snappedEnd,
      algorithm,
      stats,
    };
  }

  /** O(isochrone search): finds the sub-network reachable within `budget` seconds. */
  isochrone(
    originInput: RoutePoint,
    budget: number,
    options: IsochroneOptions = {},
  ): IsochroneResult {
    if (typeof budget !== "number" || !Number.isFinite(budget) || budget < 0) {
      throw new RangeError("budget must be a finite non-negative number");
    }
    if (options === null || typeof options !== "object" || Array.isArray(options)) {
      throw new TypeError("options must be an object");
    }
    const origin = normalizePoint(originInput, "origin");
    const resolved = resolveEndpoint(
      this._network,
      origin,
      "start",
      options.maxSnapDistance,
    );
    if (resolved.kind !== "point") {
      throw new TypeError("isochrone origin must be a coordinate");
    }
    const snap = resolved.snap;
    const seeds = buildSourceSeeds(this._network, resolved);
    const view = this._network.searchView;
    const { dist, settled } = boundedDijkstra(view, seeds, budget);
    const nodeTimes = new Map<number, number>();
    const edgeHits: Array<{ edgeIndex: number; time: number }> = [];
    if (view.mode === "node") {
      for (let index = 0; index < this._network.nodes.length; index++) {
        if (dist[index] <= budget + 1e-9) {
          nodeTimes.set(index, dist[index]);
        }
      }
      for (const edge of this._network.edges) {
        const fromTime = dist[edge.fromIndex];
        const viaEdge = fromTime + edge.travelTime;
        let best = viaEdge <= budget + 1e-9 ? viaEdge : Number.POSITIVE_INFINITY;
        if (edge.index === snap.edgeIndex) {
          best = Math.min(best, (1 - snap.fraction) * edge.travelTime);
        }
        if (Number.isFinite(best)) {
          edgeHits.push({ edgeIndex: edge.index, time: best });
        }
      }
    } else {
      for (let state = 0; state < this._network.edges.length; state++) {
        if (dist[state] <= budget + 1e-9) {
          const edge = this._network.edges[state];
          edgeHits.push({ edgeIndex: state, time: dist[state] });
          const existing = nodeTimes.get(edge.toIndex);
          if (existing === undefined || dist[state] < existing) {
            nodeTimes.set(edge.toIndex, dist[state]);
          }
        }
      }
      if (snap.fraction <= EPS) {
        const edge = this._network.edges[snap.edgeIndex];
        nodeTimes.set(edge.fromIndex, Math.min(nodeTimes.get(edge.fromIndex) ?? 0, 0));
      } else if (snap.fraction >= 1 - EPS) {
        const edge = this._network.edges[snap.edgeIndex];
        nodeTimes.set(edge.toIndex, Math.min(nodeTimes.get(edge.toIndex) ?? 0, 0));
      }
    }
    const nodeIndices = [...nodeTimes.keys()].sort((a, b) => {
      const timeA = nodeTimes.get(a) as number;
      const timeB = nodeTimes.get(b) as number;
      if (timeA !== timeB) {
        return timeA - timeB;
      }
      return compareNodeId(this._network.nodes[a].id, this._network.nodes[b].id);
    });
    const travelTimes = new Map<NodeId, number>();
    const nodes: NodeId[] = [];
    const frontier: RoutePoint[] = [];
    const hullPoints: RoutePoint[] = [[snap.point[0], snap.point[1]]];
    for (const index of nodeIndices) {
      const node = this._network.nodes[index];
      const time = nodeTimes.get(index) as number;
      nodes.push(node.id);
      travelTimes.set(node.id, time);
      hullPoints.push([node.point[0], node.point[1]]);
      let canLeave = false;
      for (const edgeIndex of this._network.outgoing[index]) {
        const edge = this._network.edges[edgeIndex];
        if (time + edge.travelTime <= budget + 1e-9) {
          canLeave = true;
          break;
        }
      }
      if (!canLeave) {
        frontier.push([node.point[0], node.point[1]]);
      }
    }
    edgeHits.sort((a, b) => a.time !== b.time ? a.time - b.time : a.edgeIndex - b.edgeIndex);
    const edges = edgeHits.map((hit) => this._network.edges[hit.edgeIndex].id);
    const polygon = convexHullRing(hullPoints);
    return {
      origin,
      snapped: snap,
      budget,
      nodes,
      edges,
      frontier,
      polygon,
      geometry: polygon,
      travelTimes,
      settled,
    };
  }

  /** O(1): number of edges currently stored. */
  override toArray(): RoadEdge[] {
    return this._network.edges.map(cloneEdge);
  }

  override [Symbol.iterator](): IterableIterator<RoadEdge> {
    return this.snapshotIterator(this.toArray());
  }

  override clear(): void {
    this._network = new RoadNetwork([], [], { directed: this._network.directed });
    this._alt = null;
    this._hierarchy = null;
    this._size = 0;
    this.touch();
  }

  /** O(V + E + preprocessing): checks network, landmark, and hierarchy invariants. */
  override validate(): true | string {
    if (this._size !== this._network.edges.length) {
      return `size ${this._size} does not match edge count ${this._network.edges.length}`;
    }
    const networkStatus = this._network.validate();
    if (networkStatus !== true) {
      return `network: ${networkStatus}`;
    }
    if (this._alt !== null) {
      if (this._alt.view !== this._network.searchView) {
        return "landmark table was built for a different graph view";
      }
      const altStatus = this._alt.validate();
      if (altStatus !== true) {
        return `landmarks: ${altStatus}`;
      }
    }
    if (this._hierarchy !== null) {
      if (this._hierarchy.view !== this._network.searchView) {
        return "contraction hierarchy was built for a different graph view";
      }
      const chStatus = this._hierarchy.validate();
      if (chStatus !== true) {
        return `contraction hierarchy: ${chStatus}`;
      }
    }
    return true;
  }

  /** O(V + E): serializes the network and preprocessing configuration. */
  override serialize(): string {
    return serializeRecord("Router", {
      directed: this._network.directed,
      nodes: this._network.nodes.map((node) => ({
        id: node.id,
        point: [node.point[0], node.point[1]],
      })),
      edges: this._network.edges.map((edge) => ({
        id: edge.id,
        from: edge.from,
        to: edge.to,
        travelTime: edge.travelTime,
        ...(edge.name === undefined ? {} : { name: edge.name }),
        ...(edge.speedLimit === undefined ? {} : { speedLimit: edge.speedLimit }),
      })),
      turnRestrictions: this._network.restrictions.map((restriction) => ({
        via: restriction.via,
        fromEdge: restriction.fromEdge,
        toEdge: restriction.toEdge,
        forbidden: restriction.forbidden,
        penalty: restriction.penalty,
      })),
      preprocess: this._preprocess,
      hasLandmarks: this._alt !== null,
      hasHierarchy: this._hierarchy !== null,
      landmarks: this._landmarkCount,
      ...(this._maxSpeedOption === undefined ? {} : { maxSpeed: this._maxSpeedOption }),
    });
  }

  /** O(payload + preprocessing): restores a serialized router. */
  static deserialize(json: unknown): Router {
    const payload = parseSerialized(json, "Router");
    const rawNodes = readArray(payload, "nodes");
    const nodes: RoadNodeInput[] = [];
    for (let index = 0; index < rawNodes.length; index++) {
      const raw = readObject(rawNodes[index], `nodes[${index}]`);
      const id = readValue<NodeId>(raw.id, `nodes[${index}].id`);
      const point = readPoint(raw.point, `nodes[${index}].point`);
      nodes.push({ id, point });
    }
    const rawEdges = readArray(payload, "edges");
    const edges: RoadEdgeInput[] = [];
    for (let index = 0; index < rawEdges.length; index++) {
      const raw = readObject(rawEdges[index], `edges[${index}]`);
      const id = readValue<EdgeId>(raw.id, `edges[${index}].id`);
      const from = readValue<NodeId>(raw.from, `edges[${index}].from`);
      const to = readValue<NodeId>(raw.to, `edges[${index}].to`);
      const travelTime = readNumber(raw, "travelTime");
      const edge: RoadEdgeInput = { id, from, to, travelTime };
      if (raw.name !== undefined) {
        edges.push({
          ...edge,
          name: readString(raw, "name"),
          ...(raw.speedLimit === undefined
            ? {}
            : { speedLimit: readNumber(raw, "speedLimit") }),
        });
      } else if (raw.speedLimit !== undefined) {
        edges.push({ ...edge, speedLimit: readNumber(raw, "speedLimit") });
      } else {
        edges.push(edge);
      }
    }
    const rawRestrictions = payload.turnRestrictions === undefined
      ? []
      : readArray(payload, "turnRestrictions");
    const turnRestrictions: TurnRestrictionInput[] = [];
    for (let index = 0; index < rawRestrictions.length; index++) {
      const raw = readObject(rawRestrictions[index], `turnRestrictions[${index}]`);
      const via = readValue<NodeId>(raw.via, `turnRestrictions[${index}].via`);
      const fromEdge = readValue<EdgeId>(
        raw.fromEdge,
        `turnRestrictions[${index}].fromEdge`,
      );
      const toEdge = readValue<EdgeId>(
        raw.toEdge,
        `turnRestrictions[${index}].toEdge`,
      );
      const entry: {
        via: NodeId;
        fromEdge: EdgeId;
        toEdge: EdgeId;
        forbidden?: boolean;
        penalty?: number;
      } = { via, fromEdge, toEdge };
      if (raw.forbidden !== undefined) {
        if (typeof raw.forbidden !== "boolean") {
          throw new TypeError(`turnRestrictions[${index}].forbidden must be a boolean`);
        }
        entry.forbidden = raw.forbidden;
      }
      if (raw.penalty !== undefined) {
        entry.penalty = readNumber(raw, "penalty");
      }
      turnRestrictions.push(entry);
    }
    let directed = true;
    if (payload.directed !== undefined) {
      if (typeof payload.directed !== "boolean") {
        throw new TypeError("directed must be a boolean");
      }
      directed = payload.directed;
    }
    let preprocess: RoutePreprocess = "none";
    if (payload.preprocess !== undefined) {
      preprocess = normalizePreprocess(readString(payload, "preprocess"));
    }
    let landmarks = 8;
    if (payload.landmarks !== undefined) {
      landmarks = readNumber(payload, "landmarks");
    }
    let maxSpeed: number | undefined;
    if (payload.maxSpeed !== undefined) {
      maxSpeed = readNumber(payload, "maxSpeed");
    }
    const router = new Router({
      nodes,
      edges,
      turnRestrictions,
      directed,
      preprocess,
      landmarks,
      ...(maxSpeed === undefined ? {} : { maxSpeed }),
    });
    if (payload.hasLandmarks !== undefined) {
      if (typeof payload.hasLandmarks !== "boolean") {
        throw new TypeError("hasLandmarks must be a boolean");
      }
      if (payload.hasLandmarks && router.landmarks === null) {
        router.buildLandmarks();
      }
    }
    if (payload.hasHierarchy !== undefined) {
      if (typeof payload.hasHierarchy !== "boolean") {
        throw new TypeError("hasHierarchy must be a boolean");
      }
      if (payload.hasHierarchy && router.hierarchy === null) {
        router.buildContractionHierarchy();
      }
    }
    const status = router.validate();
    if (status !== true) {
      throw new TypeError(`Invalid Router payload: ${status}`);
    }
    return router;
  }

  /** Parses an OSM XML extract or an OSM JSON object into a router. */
  static async fromOSM(
    input: string | object,
    options: OsmImportOptions = {},
  ): Promise<Router> {
    let source: string | object = input;
    if (
      typeof input === "string" &&
      !input.includes("<") &&
      typeof process !== "undefined" &&
      typeof process.versions === "object" &&
      typeof process.versions.node === "string"
    ) {
      if (/\.pbf$/i.test(input)) {
        throw new TypeError(
          "PBF extracts are not supported; convert to OSM XML or pass an OSM-like object",
        );
      }
      const specifier = "node:" + "fs/promises";
      const loader = new Function(
        "specifier",
        "return import(specifier);",
      ) as (specifier: string) => Promise<{
        readFile(path: string): Promise<Uint8Array>;
      }>;
      const fs = await loader(specifier);
      const bytes = await fs.readFile(input);
      source = new TextDecoder().decode(bytes);
    }
    const network = osmToNetworkInput(source, options);
    return new Router({
      ...options,
      nodes: network.nodes,
      edges: network.edges,
      turnRestrictions: network.turnRestrictions,
    });
  }
}

/** Aliases matching the naming style of other application solvers. */
export { Router as RoutePlanner };
export { Router as RoutePlanningSolver };
export { Router as RouteIndex };
