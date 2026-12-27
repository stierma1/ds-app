import { IndexedBinaryHeap } from "../../heaps/index.ts";
import { DynamicConnectivity } from "../../dynamic-graphs/index.ts";
import {
  articulationPoints,
  bridges,
  connectedComponents,
} from "../../graphs/index.ts";
import type { Bounds } from "../../core/index.ts";
import { Navmesh } from "./navmesh.ts";
import {
  cross2,
  distance2D,
  funnelPath,
  polylineLength,
  readCrowdPoint,
  readNonNegative,
} from "./geometry.ts";
import type {
  CrowdPoint,
  FlowFieldDestination,
  FlowFieldOptions,
  FlowFieldSnapshot,
  LandmarkInfo,
  NavigationAlgorithm,
  PortalAnalysis,
  RouteFailureReason,
  RouteOptions,
  RouteResult,
  RouteStats,
  RouterOptions,
  SearchHeapKey,
} from "./types.ts";

interface SearchOutcome {
  found: boolean;
  corridor: number[];
  portals: number[];
  cost: number;
  reason?: RouteFailureReason;
  stats: RouteStats;
}

interface FlowFieldInit {
  cellCount: number;
  radius: number;
  goalCells: number[];
  distance: Float64Array;
  nextCell: Int32Array;
  nextPortal: Int32Array;
  stateVersion: number;
  policyVersion: number;
  builds: number;
}

function compareSearchKeys(a: SearchHeapKey, b: SearchHeapKey): number {
  if (a.f !== b.f) {
    return a.f - b.f;
  }
  return a.cell - b.cell;
}

/**
 * A reverse-Dijkstra flow field. Every cell stores its remaining weighted cost and
 * the next portal/cell toward the destination region, giving O(1) steering lookups.
 */
export class FlowField {
  private readonly _navmesh: Navmesh;
  readonly cellCount: number;
  readonly radius: number;
  readonly goalCells: readonly number[];
  readonly distance: Float64Array;
  readonly nextCell: Int32Array;
  readonly nextPortal: Int32Array;
  readonly stateVersion: number;
  readonly policyVersion: number;
  readonly builds: number;

  constructor(navmesh: Navmesh, init: FlowFieldInit) {
    this._navmesh = navmesh;
    this.cellCount = init.cellCount;
    this.radius = init.radius;
    this.goalCells = init.goalCells.slice();
    this.distance = init.distance;
    this.nextCell = init.nextCell;
    this.nextPortal = init.nextPortal;
    this.stateVersion = init.stateVersion;
    this.policyVersion = init.policyVersion;
    this.builds = init.builds;
  }

  /** O(1): remaining cost from `cell`, or Infinity when unreachable. */
  distanceAtCell(cell: number): number {
    return this.distance[cell] ?? Number.POSITIVE_INFINITY;
  }

  /** O(1): next cell toward the destination, or -1 at a goal/unreachable cell. */
  nextCellAt(cell: number): number {
    return this.nextCell[cell] ?? -1;
  }

  /** O(1): next portal toward the destination, or -1 at a goal/unreachable cell. */
  nextPortalAt(cell: number): number {
    return this.nextPortal[cell] ?? -1;
  }

  /** O(log n): steering sample for a position inside the navmesh. */
  sample(point: CrowdPoint): {
    cell: number;
    nextCell: number;
    nextPortal: number;
    direction: CrowdPoint;
    waypoint?: CrowdPoint;
    distance: number;
  } | undefined {
    const located = this._navmesh.locate(point);
    if (located === undefined) {
      return undefined;
    }
    const cell = located.cell;
    const nextCell = this.nextCell[cell] ?? -1;
    const nextPortal = this.nextPortal[cell] ?? -1;
    let waypoint: CrowdPoint | undefined;
    if (nextPortal >= 0) {
      waypoint = this._navmesh.portal(nextPortal)?.center;
    } else if (nextCell >= 0) {
      waypoint = this._navmesh.cell(nextCell)?.center;
    }
    let direction: CrowdPoint = [0, 0];
    if (waypoint !== undefined) {
      const dx = waypoint[0] - point[0];
      const dy = waypoint[1] - point[1];
      const length = Math.sqrt(dx * dx + dy * dy);
      if (length > 1e-12) {
        direction = [dx / length, dy / length];
      }
    }
    return {
      cell,
      nextCell,
      nextPortal,
      direction,
      waypoint,
      distance: this.distance[cell] ?? Number.POSITIVE_INFINITY,
    };
  }

  /** O(log n): unit steering direction at `point`; [0, 0] outside or at a goal. */
  directionAt(point: CrowdPoint): CrowdPoint {
    return this.sample(point)?.direction ?? [0, 0];
  }

  /** O(log n): next waypoint at `point`, or undefined at a goal/outside. */
  waypointAt(point: CrowdPoint): CrowdPoint | undefined {
    return this.sample(point)?.waypoint;
  }

  /** O(n): immutable plain-data copy. */
  snapshot(): FlowFieldSnapshot {
    return {
      cellCount: this.cellCount,
      radius: this.radius,
      goalCells: this.goalCells.slice(),
      distance: Array.from(this.distance),
      nextCell: Array.from(this.nextCell),
      nextPortal: Array.from(this.nextPortal),
      stateVersion: this.stateVersion,
      policyVersion: this.policyVersion,
      builds: this.builds,
    };
  }

  /** O(n): checks array lengths, goal distances, and next-link consistency. */
  validate(): true | string {
    if (this.distance.length !== this.cellCount || this.nextCell.length !== this.cellCount || this.nextPortal.length !== this.cellCount) {
      return "flow field arrays do not match cellCount";
    }
    const goalSet = new Set<number>();
    for (const goal of this.goalCells) {
      if (goal < 0 || goal >= this.cellCount) {
        return `flow field goal cell ${goal} is out of range`;
      }
      if (this.distance[goal] !== 0) {
        return `flow field goal cell ${goal} has non-zero distance`;
      }
      goalSet.add(goal);
    }
    for (let cell = 0; cell < this.cellCount; cell++) {
      const distance = this.distance[cell] as number;
      const next = this.nextCell[cell] as number;
      const portalId = this.nextPortal[cell] as number;
      if (Number.isNaN(distance) || distance < 0) {
        return `flow field cell ${cell} has invalid distance`;
      }
      if (next < -1 || next >= this.cellCount) {
        return `flow field cell ${cell} has invalid next cell`;
      }
      if (portalId < -1 || portalId >= this._navmesh.portalCount) {
        return `flow field cell ${cell} has invalid next portal`;
      }
      if (distance === Number.POSITIVE_INFINITY) {
        if (next !== -1 || portalId !== -1) {
          return `unreachable flow field cell ${cell} has a next link`;
        }
        continue;
      }
      if (goalSet.has(cell)) {
        if (next !== -1 || portalId !== -1) {
          return `goal flow field cell ${cell} has a next link`;
        }
        continue;
      }
      if (next === -1 || portalId === -1) {
        return `reachable non-goal flow field cell ${cell} lacks a next link`;
      }
      const portal = this._navmesh.portal(portalId);
      if (portal === undefined || !portal.cells.includes(cell) || !portal.cells.includes(next)) {
        return `flow field cell ${cell} links through a portal that does not touch it`;
      }
    }
    return true;
  }
}

/**
 * Global navigation router over a `Navmesh`: dense portal-graph search with an
 * `IndexedBinaryHeap`, clearance filtering, ALT landmark lower bounds, funnel
 * string-pulling, reverse-Dijkstra flow fields with an LRU cache, and a dynamic
 * connectivity tracker for door toggles.
 */
export class NavmeshRouter {
  readonly navmesh: Navmesh;
  private readonly _options: RouterOptions;
  private readonly _adjacency: number[][];
  private readonly _incoming: number[][];
  private readonly _minCostFactor: number;
  private readonly _stampSize: number;
  private _gStamp: Int32Array;
  private _gScore: Float64Array;
  private _parentCell: Int32Array;
  private _parentPortal: Int32Array;
  private _closedStamp: Int32Array;
  private _searchId = 0;
  private _landmarks: LandmarkInfo[] = [];
  private _landmarkFrom: Float64Array[] = [];
  private _landmarkTo: Float64Array[] = [];
  private readonly _flowFieldCache = new Map<string, FlowField>();
  private _cacheStateVersion = -1;
  private _policyVersion = 0;
  private _flowFieldBuilds = 0;
  private readonly _connectivity: DynamicConnectivity;
  private readonly _previousPortalPassable: Uint8Array;
  private readonly _previousPortalBidirectional: Uint8Array;
  private _connectivityVersion = -1;
  private _openOneWayCount = 0;
  private _analysis: PortalAnalysis | undefined;

  constructor(navmesh: Navmesh, options: RouterOptions = {}) {
    if (!(navmesh instanceof Navmesh)) {
      throw new TypeError("navmesh must be a Navmesh");
    }
    if (options === null || typeof options !== "object") {
      throw new TypeError("options must be an object");
    }
    if (
      options.algorithm !== undefined &&
      !["auto", "astar", "alt", "dijkstra"].includes(options.algorithm)
    ) {
      throw new RangeError("unknown routing algorithm");
    }
    this.navmesh = navmesh;
    this._options = { ...options };
    const count = navmesh.cellCount;
    this._adjacency = Array.from({ length: count }, () => []);
    this._incoming = Array.from({ length: count }, () => []);
    for (const portal of navmesh.portals) {
      const [first, second] = portal.cells;
      (this._adjacency[first] as number[]).push(portal.id);
      (this._adjacency[second] as number[]).push(portal.id);
      (this._incoming[first] as number[]).push(portal.id);
      (this._incoming[second] as number[]).push(portal.id);
    }
    for (const list of this._adjacency) {
      list.sort((a, b) => a - b);
    }
    let minCell = Number.POSITIVE_INFINITY;
    for (const cell of navmesh.cells) {
      if (cell.cost < minCell) {
        minCell = cell.cost;
      }
    }
    let minPortal = Number.POSITIVE_INFINITY;
    for (const portal of navmesh.portals) {
      if (portal.cost < minPortal) {
        minPortal = portal.cost;
      }
    }
    if (!Number.isFinite(minCell)) {
      minCell = 1;
    }
    if (!Number.isFinite(minPortal)) {
      minPortal = 1;
    }
    const derivedFactor = minCell * minPortal;
    this._minCostFactor = options.minCostFactor === undefined
      ? derivedFactor
      : readNonNegative(options.minCostFactor, "options.minCostFactor");
    this._stampSize = Math.max(1, count);
    this._gStamp = new Int32Array(this._stampSize);
    this._gScore = new Float64Array(this._stampSize);
    this._parentCell = new Int32Array(this._stampSize);
    this._parentPortal = new Int32Array(this._stampSize);
    this._closedStamp = new Int32Array(this._stampSize);
    if (options.maxExpansions !== undefined) {
      readNonNegative(options.maxExpansions, "options.maxExpansions");
    }
    if (options.flowFieldCacheSize !== undefined) {
      const size = options.flowFieldCacheSize;
      if (!Number.isInteger(size) || size < 0) {
        throw new RangeError("options.flowFieldCacheSize must be a non-negative integer");
      }
    }
    this._connectivity = new DynamicConnectivity();
    for (let cell = 0; cell < count; cell++) {
      this._connectivity.addVertex(cell);
    }
    this._previousPortalPassable = new Uint8Array(navmesh.portalCount);
    this._previousPortalBidirectional = new Uint8Array(navmesh.portalCount);
    this.syncConnectivity();
    if (options.landmarks !== undefined) {
      if (!Number.isInteger(options.landmarks) || options.landmarks < 0) {
        throw new RangeError("options.landmarks must be a non-negative integer");
      }
      if (options.landmarks > 0) {
        this.buildLandmarks(options.landmarks);
      }
    }
  }

  /** O(1): current router cache/policy version. */
  get policyVersion(): number {
    return this._policyVersion;
  }

  /** O(1): count of currently cached flow fields. */
  get flowFieldCacheSize(): number {
    return this._flowFieldCache.size;
  }

  /** O(1): landmarks currently available to ALT. */
  get landmarks(): readonly LandmarkInfo[] {
    return this._landmarks;
  }

  /** O(1): total flow-field constructions performed. */
  get flowFieldBuilds(): number {
    return this._flowFieldBuilds;
  }

  private syncConnectivity(): void {
    const version = this.navmesh.stateVersion;
    if (version === this._connectivityVersion) {
      return;
    }
    const count = this.navmesh.portalCount;
    if (this._connectivityVersion < 0) {
      for (let portalId = 0; portalId < count; portalId++) {
        this.updateConnectivityPortal(portalId);
      }
      this.recountOneWay();
      this._connectivityVersion = version;
      return;
    }
    for (let portalId = 0; portalId < count; portalId++) {
      this.updateConnectivityPortal(portalId);
    }
    this.recountOneWay();
    this._connectivityVersion = version;
  }

  private updateConnectivityPortal(portalId: number): void {
    const portal = this.navmesh.portal(portalId);
    if (portal === undefined) {
      return;
    }
    const passable = portal.open && (portal.forward || portal.backward) ? 1 : 0;
    const bidirectional = portal.open && portal.forward && portal.backward ? 1 : 0;
    const previousBidirectional = this._previousPortalBidirectional[portalId] as number;
    const [first, second] = portal.cells;
    if (previousBidirectional !== bidirectional) {
      if (bidirectional === 1) {
        this._connectivity.addEdge(first, second);
      } else {
        this._connectivity.removeEdge(first, second);
      }
      this._previousPortalBidirectional[portalId] = bidirectional;
    }
    this._previousPortalPassable[portalId] = passable;
  }

  private recountOneWay(): void {
    let count = 0;
    for (const portal of this.navmesh.portals) {
      if (portal.open && (portal.forward || portal.backward) && !(portal.forward && portal.backward)) {
        count++;
      }
    }
    this._openOneWayCount = count;
  }

  private nextSearchId(): number {
    this._searchId++;
    if (this._searchId >= 0x7ffffffe) {
      this._gStamp.fill(0);
      this._closedStamp.fill(0);
      this._searchId = 1;
    }
    return this._searchId;
  }

  private cellAllowedFor(cellId: number, radius: number): boolean {
    const cell = this.navmesh.cell(cellId);
    if (cell === undefined) {
      return false;
    }
    return radius <= cell.clearance + 1e-12;
  }

  private portalAllowedFor(
    portalId: number,
    fromCell: number,
    toCell: number,
    radius: number,
  ): boolean {
    const portal = this.navmesh.portal(portalId);
    if (portal === undefined) {
      return false;
    }
    if (!portal.open) {
      return false;
    }
    if (radius > 0 && portal.width + 1e-12 < radius * 2) {
      return false;
    }
    if (!portalAllowsDirection(portal, fromCell, toCell)) {
      return false;
    }
    return true;
  }

  private edgeWeight(fromCell: number, toCell: number, portalId: number): number {
    const from = this.navmesh.cell(fromCell);
    const to = this.navmesh.cell(toCell);
    const portal = this.navmesh.portal(portalId);
    if (from === undefined || to === undefined || portal === undefined) {
      return Number.POSITIVE_INFINITY;
    }
    const length = distance2D(from.center, to.center);
    const costFactor = ((from.cost + to.cost) / 2) * portal.cost;
    return length * costFactor;
  }

  private geometricWeight(fromCell: number, toCell: number): number {
    const from = this.navmesh.cell(fromCell);
    const to = this.navmesh.cell(toCell);
    if (from === undefined || to === undefined) {
      return Number.POSITIVE_INFINITY;
    }
    return distance2D(from.center, to.center);
  }

  private heuristic(
    cellId: number,
    goalCell: number,
    mode: Exclude<NavigationAlgorithm, "auto">,
  ): number {
    if (mode === "dijkstra") {
      return 0;
    }
    const cell = this.navmesh.cell(cellId);
    const goal = this.navmesh.cell(goalCell);
    if (cell === undefined || goal === undefined) {
      return 0;
    }
    let lowerBound = 0;
    if (mode === "alt" && this._landmarks.length > 0) {
      for (let index = 0; index < this._landmarks.length; index++) {
        const fromLandmark = this._landmarkFrom[index] as Float64Array;
        const toLandmark = this._landmarkTo[index] as Float64Array;
        const landmarkToGoal = fromLandmark[goalCell] as number;
        const landmarkToCell = fromLandmark[cellId] as number;
        if (
          Number.isFinite(landmarkToGoal) &&
          Number.isFinite(landmarkToCell)
        ) {
          const candidate = landmarkToGoal - landmarkToCell;
          if (candidate > lowerBound) {
            lowerBound = candidate;
          }
        }
        const cellToLandmark = toLandmark[cellId] as number;
        const goalToLandmark = toLandmark[goalCell] as number;
        if (
          Number.isFinite(cellToLandmark) &&
          Number.isFinite(goalToLandmark)
        ) {
          const candidate = cellToLandmark - goalToLandmark;
          if (candidate > lowerBound) {
            lowerBound = candidate;
          }
        }
      }
      return lowerBound * this._minCostFactor;
    }
    lowerBound = distance2D(cell.center, goal.center);
    return lowerBound * this._minCostFactor;
  }

  private resolveAlgorithm(requested?: NavigationAlgorithm): Exclude<NavigationAlgorithm, "auto"> {
    const algorithm = requested ?? this._options.algorithm ?? "auto";
    if (algorithm === "auto") {
      return this._landmarks.length > 0 ? "alt" : "astar";
    }
    if (algorithm === "alt" && this._landmarks.length === 0) {
      this.buildLandmarks(8);
    }
    return algorithm;
  }

  private search(
    source: number,
    goal: number,
    radius: number,
    algorithm: NavigationAlgorithm | undefined,
    maxExpansions: number,
  ): SearchOutcome {
    const mode = this.resolveAlgorithm(algorithm);
    const statsBase = {
      expanded: 0,
      pushed: 0,
      heapPushes: 0,
      visited: 0,
      algorithm: mode,
      usedHeuristic: mode !== "dijkstra",
      maxExpansions,
    } satisfies RouteStats;
    if (source === goal) {
      return {
        found: true,
        corridor: [source],
        portals: [],
        cost: 0,
        stats: { ...statsBase, pushed: 1, heapPushes: 1, visited: 1 },
      };
    }
    if (!this.cellAllowedFor(source, radius)) {
      return {
        found: false,
        corridor: [],
        portals: [],
        cost: Number.POSITIVE_INFINITY,
        reason: "start-clearance",
        stats: statsBase,
      };
    }
    if (!this.cellAllowedFor(goal, radius)) {
      return {
        found: false,
        corridor: [],
        portals: [],
        cost: Number.POSITIVE_INFINITY,
        reason: "goal-clearance",
        stats: statsBase,
      };
    }
    const stamp = this.nextSearchId();
    const gStamp = this._gStamp;
    const gScore = this._gScore;
    const parentCell = this._parentCell;
    const parentPortal = this._parentPortal;
    const closedStamp = this._closedStamp;
    gStamp[source] = stamp;
    gScore[source] = 0;
    parentCell[source] = -1;
    parentPortal[source] = -1;
    const heap = new IndexedBinaryHeap<SearchHeapKey, number>(
      compareSearchKeys,
      { keyOf: (key) => key.cell },
    );
    heap.insert({ f: this.heuristic(source, goal, mode), cell: source }, source);
    let expanded = 0;
    let pushed = 1;
    let heapPushes = 1;
    let visited = 1;
    let found = false;
    while (!heap.isEmpty()) {
      if (expanded >= maxExpansions) {
        return {
          found: false,
          corridor: [],
          portals: [],
          cost: Number.POSITIVE_INFINITY,
          reason: "budget",
          stats: {
            ...statsBase,
            expanded,
            pushed,
            heapPushes,
            visited,
          },
        };
      }
      const entry = heap.pop();
      if (entry === undefined) {
        break;
      }
      const current = entry[1];
      if (closedStamp[current] === stamp) {
        continue;
      }
      closedStamp[current] = stamp;
      expanded++;
      if (current === goal) {
        found = true;
        break;
      }
      const currentG = gScore[current] as number;
      for (const portalId of this._adjacency[current] as number[]) {
        const portal = this.navmesh.portal(portalId);
        if (portal === undefined) {
          continue;
        }
        const next = portal.cells[0] === current
          ? portal.cells[1]
          : portal.cells[0];
        if (!this.portalAllowedFor(portalId, current, next, radius)) {
          continue;
        }
        if (!this.cellAllowedFor(next, radius)) {
          continue;
        }
        const tentative = currentG + this.edgeWeight(current, next, portalId);
        if (closedStamp[next] === stamp) {
          continue;
        }
        const known = gStamp[next] === stamp;
        const previousG = known ? (gScore[next] as number) : Number.POSITIVE_INFINITY;
        if (known && tentative >= previousG) {
          continue;
        }
        gStamp[next] = stamp;
        gScore[next] = tentative;
        parentCell[next] = current;
        parentPortal[next] = portalId;
        if (!known) {
          visited++;
        }
        const heuristicValue = this.heuristic(next, goal, mode);
        const f = tentative + heuristicValue;
        if (known) {
          const oldF = previousG + heuristicValue;
          heap.decreaseKey({ f: oldF, cell: next }, { f, cell: next });
          heap.update({ f, cell: next }, next);
        } else {
          heap.insert({ f, cell: next }, next);
          pushed++;
          heapPushes++;
        }
      }
    }
    const stats: RouteStats = {
      ...statsBase,
      expanded,
      pushed,
      heapPushes,
      visited,
    };
    if (!found) {
      return {
        found: false,
        corridor: [],
        portals: [],
        cost: Number.POSITIVE_INFINITY,
        reason: "unreachable",
        stats,
      };
    }
    const corridor: number[] = [];
    const portals: number[] = [];
    let current = goal;
    while (current !== -1) {
      corridor.push(current);
      if (current === source) {
        break;
      }
      const portalId = parentPortal[current] as number;
      if (portalId < 0) {
        return {
          found: false,
          corridor: [],
          portals: [],
          cost: Number.POSITIVE_INFINITY,
          reason: "unreachable",
          stats,
        };
      }
      portals.push(portalId);
      current = parentCell[current] as number;
    }
    corridor.reverse();
    portals.reverse();
    return {
      found: true,
      corridor,
      portals,
      cost: gScore[goal] as number,
      stats,
    };
  }

  /** O(log n) point location plus the route search. */
  route(
    start: CrowdPoint | readonly number[],
    goal: CrowdPoint | readonly number[],
    options: RouteOptions = {},
  ): RouteResult {
    const startPoint = readCrowdPoint(start, "start");
    const goalPoint = readCrowdPoint(goal, "goal");
    if (options === null || typeof options !== "object") {
      throw new TypeError("options must be an object");
    }
    const radius = options.radius === undefined
      ? 0
      : readNonNegative(options.radius, "options.radius");
    const maxExpansions = options.maxExpansions === undefined
      ? (this._options.maxExpansions ?? Number.POSITIVE_INFINITY)
      : readNonNegative(options.maxExpansions, "options.maxExpansions");
    if (options.algorithm !== undefined) {
      if (!["auto", "astar", "alt", "dijkstra"].includes(options.algorithm)) {
        throw new RangeError("unknown routing algorithm");
      }
    }
    let startCell = options.startCell;
    if (startCell === undefined) {
      startCell = this.navmesh.locateCell(startPoint);
    } else if (!Number.isInteger(startCell) || this.navmesh.cell(startCell) === undefined) {
      throw new RangeError("startCell is out of range");
    }
    let goalCell = options.goalCell;
    if (goalCell === undefined) {
      goalCell = this.navmesh.locateCell(goalPoint);
    } else if (!Number.isInteger(goalCell) || this.navmesh.cell(goalCell) === undefined) {
      throw new RangeError("goalCell is out of range");
    }
    const fail = (
      reason: RouteFailureReason,
      stats: RouteStats,
    ): RouteResult => ({
      found: false,
      path: [],
      corridor: [],
      portals: [],
      cost: Number.POSITIVE_INFINITY,
      length: Number.POSITIVE_INFINITY,
      startCell,
      goalCell,
      reason,
      stats,
      stateVersion: this.navmesh.stateVersion,
    });
    const emptyStats: RouteStats = {
      expanded: 0,
      pushed: 0,
      heapPushes: 0,
      visited: 0,
      algorithm: "astar",
      usedHeuristic: false,
      maxExpansions,
    };
    if (this.navmesh.cellCount === 0) {
      return fail("empty", emptyStats);
    }
    if (startCell === undefined) {
      return fail("no-start", emptyStats);
    }
    if (goalCell === undefined) {
      return fail("no-goal", emptyStats);
    }
    if (!this.cellAllowedFor(startCell, radius)) {
      return fail("start-clearance", emptyStats);
    }
    if (!this.cellAllowedFor(goalCell, radius)) {
      return fail("goal-clearance", emptyStats);
    }
    if (startCell === goalCell) {
      const path: CrowdPoint[] = [startPoint, goalPoint];
      if (startPoint[0] === goalPoint[0] && startPoint[1] === goalPoint[1]) {
        path.length = 1;
      }
      const mode = this.resolveAlgorithm(options.algorithm);
      return {
        found: true,
        path,
        corridor: [startCell],
        portals: [],
        cost: 0,
        length: distance2D(startPoint, goalPoint),
        startCell,
        goalCell,
        stats: {
          expanded: 0,
          pushed: 1,
          heapPushes: 1,
          visited: 1,
          algorithm: mode,
          usedHeuristic: mode !== "dijkstra",
          maxExpansions,
        },
        stateVersion: this.navmesh.stateVersion,
      };
    }
    const outcome = this.search(
      startCell,
      goalCell,
      radius,
      options.algorithm,
      maxExpansions,
    );
    if (!outcome.found) {
      return fail(outcome.reason ?? "unreachable", outcome.stats);
    }
    const portalBounds: Array<readonly [CrowdPoint, CrowdPoint]> = [];
    for (let index = 0; index < outcome.portals.length; index++) {
      const portalId = outcome.portals[index] as number;
      const portal = this.navmesh.portal(portalId);
      const current = this.navmesh.cell(outcome.corridor[index] as number);
      const next = this.navmesh.cell(outcome.corridor[index + 1] as number);
      if (portal === undefined || current === undefined || next === undefined) {
        return fail("unreachable", outcome.stats);
      }
      const dx = next.center[0] - current.center[0];
      const dy = next.center[1] - current.center[1];
      const first = portal.endpoints[0];
      const second = portal.endpoints[1];
      const firstSide = cross2(
        [dx, dy],
        [first[0] - portal.center[0], first[1] - portal.center[1]],
      );
      const left = firstSide >= 0 ? first : second;
      const right = firstSide >= 0 ? second : first;
      portalBounds.push([left, right]);
    }
    const path = funnelPath(startPoint, goalPoint, portalBounds);
    return {
      found: true,
      path,
      corridor: outcome.corridor,
      portals: outcome.portals,
      cost: outcome.cost,
      length: polylineLength(path),
      startCell,
      goalCell,
      stats: outcome.stats,
      stateVersion: this.navmesh.stateVersion,
    };
  }

  /**
   * Builds ALT landmark lower-bound tables with forward and reverse Dijkstra over
   * geometric portal lengths (ignoring closed portals and extra cost so the bounds
   * remain admissible under future state changes).
   */
  buildLandmarks(count = 8): LandmarkInfo[] {
    if (!Number.isInteger(count) || count < 0) {
      throw new RangeError("count must be a non-negative integer");
    }
    const total = this.navmesh.cellCount;
    if (total === 0 || count === 0) {
      this._landmarks = [];
      this._landmarkFrom = [];
      this._landmarkTo = [];
      return [];
    }
    const chosen: number[] = [];
    const first = 0;
    chosen.push(first);
    let desired = Math.min(count, total);
    while (chosen.length < desired) {
      let bestCell = -1;
      let bestDistance = -1;
      for (let cell = 0; cell < total; cell++) {
        if (chosen.includes(cell)) {
          continue;
        }
        const center = (this.navmesh.cell(cell) as { center: CrowdPoint }).center;
        let nearest = Number.POSITIVE_INFINITY;
        for (const landmark of chosen) {
          const lmCenter = (this.navmesh.cell(landmark) as { center: CrowdPoint }).center;
          const distance = distance2D(center, lmCenter);
          if (distance < nearest) {
            nearest = distance;
          }
        }
        if (nearest > bestDistance) {
          bestDistance = nearest;
          bestCell = cell;
        }
      }
      if (bestCell < 0) {
        break;
      }
      chosen.push(bestCell);
    }
    this._landmarks = chosen.map((cell) => ({
      cell,
      point: (this.navmesh.cell(cell) as { center: CrowdPoint }).center,
    }));
    this._landmarkFrom = [];
    this._landmarkTo = [];
    for (const landmark of this._landmarks) {
      this._landmarkFrom.push(this.dijkstraGeometric(landmark.cell, false));
      this._landmarkTo.push(this.dijkstraGeometric(landmark.cell, true));
    }
    return this._landmarks.slice();
  }

  private dijkstraGeometric(source: number, reverse: boolean): Float64Array {
    const count = this.navmesh.cellCount;
    const distances = new Float64Array(count);
    distances.fill(Number.POSITIVE_INFINITY);
    const stamp = new Int32Array(count);
    const searchId = this.nextSearchId();
    const heap = new IndexedBinaryHeap<SearchHeapKey, number>(
      compareSearchKeys,
      { keyOf: (key) => key.cell },
    );
    distances[source] = 0;
    stamp[source] = searchId;
    heap.insert({ f: 0, cell: source }, source);
    while (!heap.isEmpty()) {
      const entry = heap.pop();
      if (entry === undefined) {
        break;
      }
      const current = entry[1];
      const currentDistance = entry[0].f;
      if (currentDistance !== (distances[current] as number)) {
        continue;
      }
      const portals = reverse
        ? this._incoming[current]
        : this._adjacency[current];
      for (const portalId of portals as number[]) {
        const portal = this.navmesh.portal(portalId);
        if (portal === undefined) {
          continue;
        }
        const neighbor = portal.cells[0] === current
          ? portal.cells[1]
          : portal.cells[0];
        const weight = this.geometricWeight(current, neighbor);
        const candidate = currentDistance + weight;
        const previous = distances[neighbor] as number;
        if (candidate + 1e-12 < previous) {
          distances[neighbor] = candidate;
          if (stamp[neighbor] === searchId) {
            heap.decreaseKey(
              { f: previous, cell: neighbor },
              { f: candidate, cell: neighbor },
            );
          } else {
            stamp[neighbor] = searchId;
            heap.insert({ f: candidate, cell: neighbor }, neighbor);
          }
        }
      }
    }
    return distances;
  }

  /** O(1) after sync: clearance-aware or directed reachability in the open portal graph. */
  reachable(
    fromCell: number,
    toCell: number,
    options: { radius?: number } = {},
  ): boolean {
    if (!Number.isInteger(fromCell) || this.navmesh.cell(fromCell) === undefined) {
      throw new RangeError("fromCell is out of range");
    }
    if (!Number.isInteger(toCell) || this.navmesh.cell(toCell) === undefined) {
      throw new RangeError("toCell is out of range");
    }
    const radius = options.radius === undefined
      ? 0
      : readNonNegative(options.radius, "options.radius");
    if (fromCell === toCell) {
      return this.cellAllowedFor(fromCell, radius);
    }
    if (radius > 0) {
      return this.directedReachable(fromCell, toCell, radius);
    }
    this.syncConnectivity();
    if (this._openOneWayCount === 0) {
      return this._connectivity.connected(fromCell, toCell);
    }
    return this.directedReachable(fromCell, toCell, 0);
  }

  private directedReachable(fromCell: number, toCell: number, radius: number): boolean {
    if (!this.cellAllowedFor(fromCell, radius) || !this.cellAllowedFor(toCell, radius)) {
      return false;
    }
    const visited = new Uint8Array(this.navmesh.cellCount);
    const queue: number[] = [fromCell];
    visited[fromCell] = 1;
    for (let head = 0; head < queue.length; head++) {
      const current = queue[head] as number;
      if (current === toCell) {
        return true;
      }
      for (const portalId of this._adjacency[current] as number[]) {
        const portal = this.navmesh.portal(portalId);
        if (portal === undefined) {
          continue;
        }
        const next = portal.cells[0] === current ? portal.cells[1] : portal.cells[0];
        if (!this.portalAllowedFor(portalId, current, next, radius)) {
          continue;
        }
        if (!this.cellAllowedFor(next, radius) || visited[next] === 1) {
          continue;
        }
        visited[next] = 1;
        queue.push(next);
      }
    }
    return false;
  }

  /** Resolves a flow-field destination into a sorted, deduplicated goal-cell list. */
  private resolveFlowFieldGoals(
    destination: number | FlowFieldDestination,
    radius: number,
  ): number[] {
    const goals = new Set<number>();
    const addGoal = (cell: number): void => {
      if (!this.cellAllowedFor(cell, radius)) {
        return;
      }
      goals.add(cell);
    };
    if (typeof destination === "number") {
      addGoal(destination);
    } else if (destination !== null && typeof destination === "object") {
      if (Array.isArray(destination.cells)) {
        for (const cell of destination.cells) {
          if (!Number.isInteger(cell) || this.navmesh.cell(cell) === undefined) {
            throw new RangeError("flow field destination cell is out of range");
          }
          addGoal(cell);
        }
      }
      if (destination.point !== undefined) {
        const point = readCrowdPoint(destination.point, "destination.point");
        const located = this.navmesh.locateCell(point);
        if (located !== undefined) {
          addGoal(located);
        }
        const regionRadius = destination.regionRadius === undefined
          ? 0
          : readNonNegative(destination.regionRadius, "destination.regionRadius");
        if (regionRadius > 0) {
          for (const cell of this.navmesh.cells) {
            if (distance2D(cell.center, point) <= regionRadius) {
              addGoal(cell.id);
            }
          }
        }
      }
    } else {
      throw new TypeError("destination must be a cell id or a destination object");
    }
    return [...goals].sort((a, b) => a - b);
  }

  /** Builds or returns a cached flow field for a destination region. */
  flowField(
    destination: number | FlowFieldDestination,
    options: FlowFieldOptions = {},
  ): FlowField {
    const radius = options.radius === undefined
      ? 0
      : readNonNegative(options.radius, "options.radius");
    if (this._cacheStateVersion !== this.navmesh.stateVersion) {
      const currentVersion = this.navmesh.stateVersion;
      for (const [key, field] of this._flowFieldCache) {
        if (field.stateVersion !== currentVersion) {
          this._flowFieldCache.delete(key);
        }
      }
      this._cacheStateVersion = currentVersion;
    }
    const goals = this.resolveFlowFieldGoals(destination, radius);
    if (goals.length === 0) {
      throw new RangeError("flow field destination does not resolve to a walkable cell");
    }
    const key = `${goals.join(",")}|${radius}|${this.navmesh.stateVersion}|${this._policyVersion}`;
    const cached = this._flowFieldCache.get(key);
    if (cached !== undefined) {
      this._flowFieldCache.delete(key);
      this._flowFieldCache.set(key, cached);
      return cached;
    }
    const field = this.buildFlowField(goals, radius);
    const capacity = this._options.flowFieldCacheSize ?? 16;
    if (capacity > 0) {
      this._flowFieldCache.set(key, field);
      while (this._flowFieldCache.size > capacity) {
        const oldest = this._flowFieldCache.keys().next().value as string | undefined;
        if (oldest === undefined) {
          break;
        }
        this._flowFieldCache.delete(oldest);
      }
    }
    return field;
  }

  /** O(1) helper: flow field for one goal cell. */
  flowFieldForCell(cell: number, radius = 0): FlowField {
    return this.flowField(cell, { radius });
  }

  private buildFlowField(goals: number[], radius: number): FlowField {
    const count = this.navmesh.cellCount;
    const distance = new Float64Array(count);
    distance.fill(Number.POSITIVE_INFINITY);
    const nextCell = new Int32Array(count);
    nextCell.fill(-1);
    const nextPortal = new Int32Array(count);
    nextPortal.fill(-1);
    const heap = new IndexedBinaryHeap<SearchHeapKey, number>(
      compareSearchKeys,
      { keyOf: (key) => key.cell },
    );
    for (const goal of goals) {
      distance[goal] = 0;
      heap.insert({ f: 0, cell: goal }, goal);
    }
    while (!heap.isEmpty()) {
      const entry = heap.pop();
      if (entry === undefined) {
        break;
      }
      const current = entry[1];
      const currentDistance = entry[0].f;
      if (currentDistance !== (distance[current] as number)) {
        continue;
      }
      for (const portalId of this._incoming[current] as number[]) {
        const portal = this.navmesh.portal(portalId);
        if (portal === undefined) {
          continue;
        }
        const predecessor = portal.cells[0] === current
          ? portal.cells[1]
          : portal.cells[0];
        if (!this.cellAllowedFor(predecessor, radius)) {
          continue;
        }
        if (!this.portalAllowedFor(portalId, predecessor, current, radius)) {
          continue;
        }
        const candidate = currentDistance + this.edgeWeight(predecessor, current, portalId);
        const previous = distance[predecessor] as number;
        if (candidate + 1e-12 < previous) {
          distance[predecessor] = candidate;
          nextCell[predecessor] = current;
          nextPortal[predecessor] = portalId;
          if (heap.has({ f: previous, cell: predecessor })) {
            heap.decreaseKey(
              { f: previous, cell: predecessor },
              { f: candidate, cell: predecessor },
            );
          } else {
            heap.insert({ f: candidate, cell: predecessor }, predecessor);
          }
        }
      }
    }
    this._flowFieldBuilds++;
    return new FlowField(this.navmesh, {
      cellCount: count,
      radius,
      goalCells: goals,
      distance,
      nextCell,
      nextPortal,
      stateVersion: this.navmesh.stateVersion,
      policyVersion: this._policyVersion,
      builds: this._flowFieldBuilds,
    });
  }

  /** O(1): drops every cached flow field and advances the policy version. */
  invalidateFlowFields(): void {
    this._flowFieldCache.clear();
    this._policyVersion++;
  }

  /** Static connected components, bridge portals, and articulation cells of the portal graph. */
  analyze(): PortalAnalysis {
    if (this._analysis !== undefined) {
      return this._analysis;
    }
    const count = this.navmesh.cellCount;
    const graph = this.navmesh.undirectedPortalGraph;
    const groups = connectedComponents(graph);
    const componentOf = new Int32Array(count);
    componentOf.fill(-1);
    for (let component = 0; component < groups.length; component++) {
      for (const vertex of groups[component] as Array<number>) {
        componentOf[vertex] = component;
      }
    }
    const bridgeEdges = bridges(graph);
    const bridgePortalIds = new Set<number>();
    for (const edge of bridgeEdges) {
      const data = edge.data as { portalId?: number } | undefined;
      if (data?.portalId !== undefined) {
        bridgePortalIds.add(data.portalId);
      }
    }
    const articulation = articulationPoints(graph) as number[];
    this._analysis = {
      components: Array.from(componentOf),
      componentCount: groups.length,
      bridges: [...bridgePortalIds].sort((a, b) => a - b),
      articulationCells: articulation
        .filter((cell) => typeof cell === "number")
        .sort((a, b) => a - b),
    };
    return this._analysis;
  }

  /** O(1): clears cached static analysis after the map changes. */
  invalidateAnalysis(): void {
    this._analysis = undefined;
  }

  /** O(V+E) plus dynamic-structure state: checks router invariants and caches. */
  validate(): true | string {
    if (this._adjacency.length !== this.navmesh.cellCount) {
      return "router adjacency size does not match navmesh";
    }
    if (this._gStamp.length !== this._stampSize) {
      return "search stamps do not match router size";
    }
    for (const field of this._flowFieldCache.values()) {
      const result = field.validate();
      if (result !== true) {
        return `cached flow field invalid: ${result}`;
      }
    }
    if (this._landmarks.length !== this._landmarkFrom.length || this._landmarks.length !== this._landmarkTo.length) {
      return "landmark table lengths disagree";
    }
    for (let index = 0; index < this._landmarks.length; index++) {
      const fromTable = this._landmarkFrom[index] as Float64Array;
      const toTable = this._landmarkTo[index] as Float64Array;
      if (fromTable.length !== this.navmesh.cellCount || toTable.length !== this.navmesh.cellCount) {
        return "landmark table length does not match cell count";
      }
    }
    this.syncConnectivity();
    const connectivityResult = this._connectivity.validate();
    if (connectivityResult !== true) {
      return `connectivity tracker invalid: ${connectivityResult}`;
    }
    return true;
  }
}

function portalAllowsDirection(
  portal: { cells: readonly [number, number]; forward: boolean; backward: boolean },
  fromCell: number,
  toCell: number,
): boolean {
  if (fromCell === portal.cells[0] && toCell === portal.cells[1]) {
    return portal.forward;
  }
  if (fromCell === portal.cells[1] && toCell === portal.cells[0]) {
    return portal.backward;
  }
  return false;
}

/** Convenience helper for callers building a bounding box around a point. */
export function crowdPointBounds(point: CrowdPoint, pad: number): Bounds {
  return {
    min: [point[0] - pad, point[1] - pad],
    max: [point[0] + pad, point[1] + pad],
  };
}
