import { resolveRandomSource } from "../../core/index.ts";
import type { RandomSource } from "../../core/index.ts";
import { CalendarQueue } from "../../heaps/index.ts";
import { Navmesh } from "./navmesh.ts";
import { NavmeshRouter } from "./router.ts";
import { FlowField } from "./router.ts";
import { CrowdNeighborIndex, WallSpatialIndex } from "./spatial.ts";
import { solveOrca } from "./orca.ts";
import {
  distance2D,
  distancePointToPolyline,
  readCrowdPoint,
  readNonNegative,
  readPositive,
  unitDirection,
} from "./geometry.ts";
import type {
  CrowdAgentInput,
  CrowdAgentSnapshot,
  CrowdPoint,
  CrowdSegment,
  CrowdSimulationOptions,
  CrowdSnapshot,
  CrowdStepStats,
  CrowdTraceSample,
  FlowFieldOptions,
  OrcaNeighbor,
  OrcaSolveOptions,
  PortalState,
  WallSegment,
} from "./types.ts";

interface AgentRecord {
  id: number;
  position: [number, number];
  velocity: [number, number];
  preferredVelocity: [number, number];
  radius: number;
  maxSpeed: number;
  maxAcceleration: number;
  responsibility: number;
  reciprocal: boolean;
  goal?: CrowdPoint;
  goalCell?: number;
  corridor: number[];
  portals: number[];
  path: CrowdPoint[];
  pathIndex: number;
  stateVersion: number;
  flowField?: FlowField;
  useFlowField: boolean;
  replans: number;
  lastReplanTime: number;
  arrived: boolean;
  slowTime: number;
  stuckAttempts: number;
  yielded: boolean;
  yieldUntil: number;
  escapeDirection: CrowdPoint;
  lastDesiredDirection: CrowdPoint;
  lastPosition: CrowdPoint;
  tag?: string | number;
}

interface ReplanRequest {
  readonly agentId: number;
}

interface ResolvedOptions {
  dt: number;
  startTime: number;
  seed: number;
  rng: RandomSource;
  maxNeighbors: number;
  neighborMargin: number;
  neighborPadding: number;
  timeHorizon: number;
  timeHorizonObstacles: number;
  safetyMargin: number;
  avoidanceBias: number;
  spatial: CrowdSimulationOptions["spatial"];
  avoidWalls: boolean;
  resolveContacts: boolean;
  contactIterations: number;
  replanBudget: number;
  replanCooldown: number;
  corridorMargin: number;
  stuckSpeedFraction: number;
  stuckTime: number;
  yieldTime: number;
  lookahead: number;
  flowFieldRegionRadius: number;
  flowFieldThreshold: number;
  arrivalRadius: number;
  initialReplanSpread: number;
}

function resolveOptions(options: CrowdSimulationOptions): ResolvedOptions {
  if (options === null || typeof options !== "object") {
    throw new TypeError("options must be an object");
  }
  const dt = options.dt === undefined ? 0.1 : readPositive(options.dt, "options.dt");
  const startTime = options.startTime === undefined
    ? 0
    : readNonNegative(options.startTime, "options.startTime");
  const seed = options.seed === undefined ? 1 : options.seed;
  if (!Number.isInteger(seed)) {
    throw new TypeError("options.seed must be an integer");
  }
  const rng = resolveRandomSource(options.rng ?? seed);
  const maxNeighbors = options.maxNeighbors ?? 12;
  if (!Number.isInteger(maxNeighbors) || maxNeighbors < 0) {
    throw new RangeError("options.maxNeighbors must be a non-negative integer");
  }
  const neighborMargin = options.neighborMargin === undefined
    ? 1.5
    : readNonNegative(options.neighborMargin, "options.neighborMargin");
  const neighborPadding = options.neighborPadding === undefined
    ? 0.5
    : readNonNegative(options.neighborPadding, "options.neighborPadding");
  const timeHorizon = options.timeHorizon === undefined
    ? 1
    : readPositive(options.timeHorizon, "options.timeHorizon");
  const timeHorizonObstacles = options.timeHorizonObstacles === undefined
    ? 0.5
    : readPositive(options.timeHorizonObstacles, "options.timeHorizonObstacles");
  const safetyMargin = options.safetyMargin === undefined
    ? 0.05
    : readNonNegative(options.safetyMargin, "options.safetyMargin");
  const avoidanceBias = options.avoidanceBias === undefined
    ? 0.05
    : readNonNegative(options.avoidanceBias, "options.avoidanceBias");
  const avoidWalls = options.avoidWalls !== false;
  if (typeof options.avoidWalls !== "undefined" && typeof options.avoidWalls !== "boolean") {
    throw new TypeError("options.avoidWalls must be a boolean");
  }
  const resolveContacts = options.resolveContacts !== false;
  if (typeof options.resolveContacts !== "undefined" && typeof options.resolveContacts !== "boolean") {
    throw new TypeError("options.resolveContacts must be a boolean");
  }
  const contactIterations = options.contactIterations ?? 2;
  if (!Number.isInteger(contactIterations) || contactIterations < 1) {
    throw new RangeError("options.contactIterations must be a positive integer");
  }
  const replanBudget = options.replanBudget ?? 16;
  if (!Number.isInteger(replanBudget) || replanBudget < 0) {
    throw new RangeError("options.replanBudget must be a non-negative integer");
  }
  const replanCooldown = options.replanCooldown === undefined
    ? 0.25
    : readNonNegative(options.replanCooldown, "options.replanCooldown");
  const corridorMargin = options.corridorMargin === undefined
    ? 1
    : readNonNegative(options.corridorMargin, "options.corridorMargin");
  const stuckSpeedFraction = options.stuckSpeedFraction === undefined
    ? 0.15
    : readNonNegative(options.stuckSpeedFraction, "options.stuckSpeedFraction");
  if (stuckSpeedFraction > 1) {
    throw new RangeError("options.stuckSpeedFraction must be at most 1");
  }
  const stuckTime = options.stuckTime === undefined
    ? 0.5
    : readPositive(options.stuckTime, "options.stuckTime");
  const yieldTime = options.yieldTime === undefined
    ? 0.3
    : readNonNegative(options.yieldTime, "options.yieldTime");
  const lookahead = options.lookahead === undefined
    ? 1
    : readPositive(options.lookahead, "options.lookahead");
  const flowFieldRegionRadius = options.flowFieldRegionRadius === undefined
    ? 0.5
    : readNonNegative(options.flowFieldRegionRadius, "options.flowFieldRegionRadius");
  const flowFieldThreshold = options.flowFieldThreshold ?? 6;
  if (!Number.isInteger(flowFieldThreshold) || flowFieldThreshold < 0) {
    throw new RangeError("options.flowFieldThreshold must be a non-negative integer");
  }
  const arrivalRadius = options.arrivalRadius === undefined
    ? 0.25
    : readNonNegative(options.arrivalRadius, "options.arrivalRadius");
  const initialReplanSpread = options.initialReplanSpread === undefined
    ? 0
    : readNonNegative(options.initialReplanSpread, "options.initialReplanSpread");
  if (options.spatial !== undefined && (options.spatial === null || typeof options.spatial !== "object")) {
    throw new TypeError("options.spatial must be an object");
  }
  return {
    dt,
    startTime,
    seed,
    rng,
    maxNeighbors,
    neighborMargin,
    neighborPadding,
    timeHorizon,
    timeHorizonObstacles,
    safetyMargin,
    avoidanceBias,
    spatial: options.spatial,
    avoidWalls,
    resolveContacts,
    contactIterations,
    replanBudget,
    replanCooldown,
    corridorMargin,
    stuckSpeedFraction,
    stuckTime,
    yieldTime,
    lookahead,
    flowFieldRegionRadius,
    flowFieldThreshold,
    arrivalRadius,
    initialReplanSpread,
  };
}

/**
 * Fixed-tick crowd simulation: global corridor/flow-field routing, selective
 * staggered replanning, ORCA/RVO local velocity selection, spatial wall/agent
 * queries, contact resolution, and door/portal state invalidation.
 */
export class CrowdSimulation {
  readonly navmesh: Navmesh;
  readonly router: NavmeshRouter;
  private readonly _options: ResolvedOptions;
  private readonly _agents = new Map<number, AgentRecord>();
  private readonly _neighborIndex: CrowdNeighborIndex;
  private readonly _wallIndex = new WallSpatialIndex();
  private readonly _dynamicWalls = new Map<number, WallSegment>();
  private _nextAgentId = 1;
  private _nextDynamicWallId = 1_000_000;
  private _time: number;
  private _ticks = 0;
  private _wallStateVersion = -1;
  private _queue: CalendarQueue<ReplanRequest>;
  private readonly _replanQueued = new Set<number>();
  private _totalReplans = 0;
  private _totalFlowFieldUses = 0;
  private _totalStuckEvents = 0;
  private _totalYieldEvents = 0;
  private _maxRadius = 0;
  private _lastStats: CrowdStepStats;

  constructor(
    navmesh: Navmesh,
    routerOrOptions: NavmeshRouter | CrowdSimulationOptions = {},
    maybeOptions: CrowdSimulationOptions = {},
  ) {
    if (!(navmesh instanceof Navmesh)) {
      throw new TypeError("navmesh must be a Navmesh");
    }
    let router: NavmeshRouter;
    let rawOptions: CrowdSimulationOptions;
    if (routerOrOptions instanceof NavmeshRouter) {
      router = routerOrOptions;
      rawOptions = maybeOptions;
    } else {
      router = new NavmeshRouter(navmesh);
      rawOptions = routerOrOptions;
    }
    if (router.navmesh !== navmesh) {
      throw new RangeError("router must operate on the same navmesh");
    }
    this.navmesh = navmesh;
    this.router = router;
    this._options = resolveOptions(rawOptions);
    this._time = this._options.startTime;
    this._queue = new CalendarQueue<ReplanRequest>({
      now: this._options.startTime,
      bucketWidth: this._options.dt,
      bucketCount: 16,
    });
    this._neighborIndex = new CrowdNeighborIndex(
      {
        ...(this._options.spatial ?? {}),
        kind: this._options.spatial?.kind ?? "spatial-hash",
        cellSize: this._options.spatial?.cellSize ?? 2,
      },
      navmesh.bounds,
    );
    this.refreshWallsIfNeeded();
    this._lastStats = this.emptyStats();
  }

  private emptyStats(): CrowdStepStats {
    return {
      time: this._time,
      ticks: this._ticks,
      replans: this._totalReplans,
      replanBacklog: 0,
      flowFieldUses: this._totalFlowFieldUses,
      flowFieldBuilds: this.router.flowFieldBuilds,
      stuckEvents: this._totalStuckEvents,
      yieldEvents: this._totalYieldEvents,
      neighborsExamined: 0,
      maxNeighborsPerAgent: 0,
      overlapPairs: 0,
      maxOverlap: 0,
      maxWallPenetration: 0,
      arrivedAgents: 0,
      activeAgents: 0,
    };
  }

  /** O(1): configured fixed tick. */
  get dt(): number {
    return this._options.dt;
  }

  /** O(1): current simulation time. */
  get time(): number {
    return this._time;
  }

  /** O(1): number of ticks processed. */
  get tickCount(): number {
    return this._ticks;
  }

  /** O(1): number of live agents. */
  get agentCount(): number {
    return this._agents.size;
  }

  /** O(1): last tick's statistics. */
  get lastStats(): CrowdStepStats {
    return this._lastStats;
  }

  /** O(1): pending replan requests. */
  get pendingReplans(): number {
    return this._queue.size;
  }

  /** O(1): neighbors index kind. */
  get neighborIndexKind(): string {
    return this._neighborIndex.kind;
  }

  /** O(1): registered dynamic walls. */
  get dynamicWallCount(): number {
    return this._dynamicWalls.size;
  }

  private sortedAgents(): AgentRecord[] {
    return [...this._agents.values()].sort((a, b) => a.id - b.id);
  }

  /** O(n): current physical walls (navmesh boundary, closed portals, dynamic props). */
  walls(): WallSegment[] {
    this.refreshWallsIfNeeded();
    return this._wallIndex.walls();
  }

  private refreshWallsIfNeeded(): void {
    if (this._wallStateVersion === this.navmesh.stateVersion && this._wallIndex.size > 0) {
      return;
    }
    const walls = this.navmesh.wallSegments().slice();
    for (const wall of this._dynamicWalls.values()) {
      walls.push(wall);
    }
    this._wallIndex.rebuild(walls);
    this._wallStateVersion = this.navmesh.stateVersion;
  }

  /** Adds a temporary prop segment to local avoidance. Returns its wall id. */
  addObstacle(segment: CrowdSegment, options: { id?: number } = {}): number {
    if (!Array.isArray(segment) || segment.length !== 2) {
      throw new TypeError("segment must be a pair of endpoints");
    }
    if (options === null || typeof options !== "object") {
      throw new TypeError("options must be an object");
    }
    let id = options.id;
    if (id === undefined) {
      while (this._wallIndex.wall(this._nextDynamicWallId) !== undefined) {
        this._nextDynamicWallId++;
      }
      id = this._nextDynamicWallId++;
    }
    if (!Number.isInteger(id) || id < 0) {
      throw new RangeError("obstacle id must be a non-negative integer");
    }
    const wall: WallSegment = {
      id,
      a: readCrowdPoint(segment[0], "segment[0]"),
      b: readCrowdPoint(segment[1], "segment[1]"),
      kind: "dynamic",
    };
    this._dynamicWalls.set(id, wall);
    this._wallStateVersion = -1;
    this.refreshWallsIfNeeded();
    return id;
  }

  /** Removes a temporary prop segment. */
  removeObstacle(id: number): boolean {
    const existed = this._dynamicWalls.delete(id);
    if (existed) {
      this._wallStateVersion = -1;
      this.refreshWallsIfNeeded();
    }
    return existed;
  }

  private snapshotAgent(record: AgentRecord): CrowdAgentSnapshot {
    return {
      id: record.id,
      position: [record.position[0], record.position[1]],
      velocity: [record.velocity[0], record.velocity[1]],
      preferredVelocity: [
        record.preferredVelocity[0],
        record.preferredVelocity[1],
      ],
      radius: record.radius,
      maxSpeed: record.maxSpeed,
      goal: record.goal === undefined
        ? undefined
        : [record.goal[0], record.goal[1]],
      goalCell: record.goalCell,
      corridor: record.corridor.slice(),
      portals: record.portals.slice(),
      path: record.path.map((point) => [point[0], point[1]] as CrowdPoint),
      stateVersion: record.stateVersion,
      arrived: record.arrived,
      replans: record.replans,
      tag: record.tag,
    };
  }

  /** O(1): public snapshot for one agent. */
  agent(id: number): CrowdAgentSnapshot | undefined {
    const record = this._agents.get(id);
    return record === undefined ? undefined : this.snapshotAgent(record);
  }

  /** O(n log n): public snapshots sorted by id. */
  agents(): CrowdAgentSnapshot[] {
    return this.sortedAgents().map((record) => this.snapshotAgent(record));
  }

  /** O(n log n): compact state snapshot. */
  snapshot(): CrowdSnapshot {
    return { time: this._time, agents: this.agents() };
  }

  /** Adds one agent and schedules its initial replan. */
  addAgent(input: CrowdAgentInput): number {
    if (input === null || typeof input !== "object") {
      throw new TypeError("agent input must be an object");
    }
    const position = readCrowdPoint(input.position, "input.position");
    const located = this.navmesh.locate(position);
    if (located === undefined) {
      throw new RangeError("agent position must lie inside the walkable navmesh");
    }
    let id = input.id;
    if (id === undefined) {
      id = this._nextAgentId;
      while (this._agents.has(id)) {
        id++;
      }
      this._nextAgentId = id + 1;
    } else if (!Number.isInteger(id) || id < 0) {
      throw new RangeError("agent id must be a non-negative integer");
    } else if (this._agents.has(id)) {
      throw new RangeError(`agent ${id} already exists`);
    }
    const radius = input.radius === undefined
      ? 0.4
      : readPositive(input.radius, "input.radius");
    const maxSpeed = input.maxSpeed === undefined
      ? 2
      : readPositive(input.maxSpeed, "input.maxSpeed");
    let maxAcceleration = Number.POSITIVE_INFINITY;
    if (input.maxAcceleration !== undefined) {
      maxAcceleration = readNonNegative(
        input.maxAcceleration,
        "input.maxAcceleration",
      );
    }
    const responsibility = input.responsibility === undefined
      ? 0.5
      : readNonNegative(input.responsibility, "input.responsibility");
    if (responsibility > 1) {
      throw new RangeError("input.responsibility must be between 0 and 1");
    }
    if (
      input.reciprocal !== undefined &&
      typeof input.reciprocal !== "boolean"
    ) {
      throw new TypeError("input.reciprocal must be a boolean");
    }
    let goal: CrowdPoint | undefined;
    let goalCell: number | undefined;
    if (input.goal !== undefined) {
      goal = readCrowdPoint(input.goal, "input.goal");
      if (input.goalCell !== undefined) {
        if (!Number.isInteger(input.goalCell) || this.navmesh.cell(input.goalCell) === undefined) {
          throw new RangeError("input.goalCell is out of range");
        }
        goalCell = input.goalCell;
      } else {
        goalCell = this.navmesh.locateCell(goal);
      }
    } else if (input.goalCell !== undefined) {
      if (!Number.isInteger(input.goalCell) || this.navmesh.cell(input.goalCell) === undefined) {
        throw new RangeError("input.goalCell is out of range");
      }
      goalCell = input.goalCell;
      const cell = this.navmesh.cell(goalCell) as { center: CrowdPoint };
      goal = cell.center;
    }
    const record: AgentRecord = {
      id,
      position: [position[0], position[1]],
      velocity: [0, 0],
      preferredVelocity: [0, 0],
      radius,
      maxSpeed,
      maxAcceleration,
      responsibility,
      reciprocal: input.reciprocal !== false,
      goal,
      goalCell,
      corridor: [],
      portals: [],
      path: [],
      pathIndex: 0,
      stateVersion: -1,
      useFlowField: false,
      replans: 0,
      lastReplanTime: Number.NEGATIVE_INFINITY,
      arrived: false,
      slowTime: 0,
      stuckAttempts: 0,
      yielded: false,
      yieldUntil: 0,
      escapeDirection: [1, 0],
      lastDesiredDirection: [0, 0],
      lastPosition: position,
      tag: input.tag,
    };
    this._agents.set(id, record);
    if (radius > this._maxRadius) {
      this._maxRadius = radius;
    }
    if (goal !== undefined) {
      const spread = this._options.initialReplanSpread === 0
        ? 0
        : this._options.rng.next() * this._options.initialReplanSpread;
      this.scheduleReplan(id, this._time + spread);
    }
    this._lastStats = this.computePassiveStats(false);
    return id;
  }

  /** Removes one agent. */
  removeAgent(id: number): boolean {
    const existed = this._agents.delete(id);
    if (existed) {
      this._replanQueued.delete(id);
      this.recomputeMaxRadius();
    }
    return existed;
  }

  private recomputeMaxRadius(): void {
    let max = 0;
    for (const agent of this._agents.values()) {
      if (agent.radius > max) {
        max = agent.radius;
      }
    }
    this._maxRadius = max;
  }

  /** Changes an agent's goal and requests a route from its current cell. */
  setGoal(id: number, goal: CrowdPoint): void {
    const agent = this._agents.get(id);
    if (agent === undefined) {
      throw new RangeError(`unknown agent ${id}`);
    }
    const point = readCrowdPoint(goal, "goal");
    agent.goal = point;
    agent.goalCell = this.navmesh.locateCell(point);
    agent.arrived = false;
    agent.slowTime = 0;
    agent.stuckAttempts = 0;
    agent.yielded = false;
    agent.corridor = [];
    agent.portals = [];
    agent.path = [];
    agent.pathIndex = 0;
    agent.flowField = undefined;
    agent.useFlowField = false;
    agent.stateVersion = -1;
    this.requestReplan(agent, true);
  }

  /** Clears an agent's goal and route. */
  clearGoal(id: number): boolean {
    const agent = this._agents.get(id);
    if (agent === undefined) {
      return false;
    }
    agent.goal = undefined;
    agent.goalCell = undefined;
    agent.arrived = false;
    agent.corridor = [];
    agent.portals = [];
    agent.path = [];
    agent.pathIndex = 0;
    agent.flowField = undefined;
    agent.useFlowField = false;
    agent.stateVersion = -1;
    return true;
  }

  private scheduleReplan(id: number, dueTime: number): void {
    if (!this._agents.has(id) || this._replanQueued.has(id)) {
      return;
    }
    const at = Math.max(dueTime, this._time);
    this._queue.schedule(at, { agentId: id });
    this._replanQueued.add(id);
  }

  private requestReplan(agent: AgentRecord, force = false): void {
    if (!force && this._time - agent.lastReplanTime < this._options.replanCooldown) {
      return;
    }
    this.scheduleReplan(agent.id, this._time);
  }

  private flowFieldChainUsesPortal(
    field: FlowField,
    startCell: number,
    portalId: number,
  ): boolean {
    let cell = startCell;
    const limit = this.navmesh.cellCount + 1;
    for (let step = 0; step < limit; step++) {
      if (field.nextPortal[cell] === portalId) {
        return true;
      }
      const next = field.nextCell[cell] as number;
      if (next < 0) {
        return false;
      }
      cell = next;
    }
    return false;
  }

  private updatePortalAffected(portalId: number): void {
    for (const agent of this._agents.values()) {
      let usesPortal = agent.portals.includes(portalId);
      if (!usesPortal && agent.useFlowField && agent.flowField !== undefined) {
        const located = this.navmesh.locateCell(agent.position);
        if (located !== undefined) {
          usesPortal = this.flowFieldChainUsesPortal(
            agent.flowField,
            located,
            portalId,
          );
        }
      }
      if (usesPortal) {
        agent.corridor = [];
        agent.portals = [];
        agent.path = [];
        agent.pathIndex = 0;
        agent.flowField = undefined;
        agent.useFlowField = false;
        agent.stateVersion = -1;
        this.requestReplan(agent, true);
      }
    }
  }

  /** Updates a portal state and replans only agents whose live route uses it. */
  setPortalState(id: number, patch: Partial<PortalState>): boolean {
    const changed = this.navmesh.setPortalState(id, patch);
    if (changed) {
      this._wallStateVersion = -1;
      this.updatePortalAffected(id);
    }
    return changed;
  }

  /** Opens or closes a portal. */
  setPortalOpen(id: number, open: boolean): boolean {
    return this.setPortalState(id, { open });
  }

  /** Blocks a portal (door closes). */
  blockPortal(id: number): boolean {
    return this.setPortalState(id, { open: false });
  }

  /** Unblocks a portal (door opens). */
  unblockPortal(id: number): boolean {
    return this.setPortalState(id, { open: true });
  }

  private countGoalGroup(goalCell: number): number {
    let count = 0;
    for (const agent of this._agents.values()) {
      if (agent.goalCell === goalCell && agent.goal !== undefined) {
        count++;
      }
    }
    return count;
  }

  /** Plans or replans one agent. Returns true when a route was installed. */
  private planAgent(agent: AgentRecord): boolean {
    if (agent.goal === undefined) {
      agent.corridor = [];
      agent.portals = [];
      agent.path = [];
      agent.flowField = undefined;
      agent.useFlowField = false;
      return false;
    }
    let goalCell = agent.goalCell;
    if (goalCell === undefined) {
      goalCell = this.navmesh.locateCell(agent.goal);
      agent.goalCell = goalCell;
    }
    if (goalCell === undefined) {
      agent.corridor = [];
      agent.portals = [];
      agent.path = [];
      agent.flowField = undefined;
      agent.useFlowField = false;
      agent.stateVersion = this.navmesh.stateVersion;
      return false;
    }
    const threshold = this._options.flowFieldThreshold;
    if (threshold > 0 && this.countGoalGroup(goalCell) >= threshold) {
      try {
        const field = this.router.flowField(
          {
            point: agent.goal,
            regionRadius: this._options.flowFieldRegionRadius,
          },
          { radius: agent.radius },
        );
        agent.flowField = field;
        agent.useFlowField = true;
        agent.corridor = [];
        agent.portals = [];
        agent.path = [];
        agent.pathIndex = 0;
        agent.stateVersion = this.navmesh.stateVersion;
        agent.replans++;
        agent.lastReplanTime = this._time;
        this._totalReplans++;
        return true;
      } catch {
        // Fall back to a per-agent route when the goal region cannot be resolved.
      }
    }
    const result = this.router.route(agent.position, agent.goal, {
      radius: agent.radius,
    });
    agent.flowField = undefined;
    agent.useFlowField = false;
    agent.stateVersion = this.navmesh.stateVersion;
    if (!result.found) {
      agent.corridor = [];
      agent.portals = [];
      agent.path = [];
      agent.pathIndex = 0;
      return false;
    }
    agent.corridor = result.corridor.slice();
    agent.portals = result.portals.slice();
    agent.path = result.path.map((point) => [point[0], point[1]] as CrowdPoint);
    agent.pathIndex = agent.path.length > 1 ? 1 : 0;
    agent.replans++;
    agent.lastReplanTime = this._time;
    this._totalReplans++;
    return true;
  }

  private processReplanQueue(due: readonly ReplanRequest[]): void {
    let processed = 0;
    for (const request of due) {
      this._replanQueued.delete(request.agentId);
      const agent = this._agents.get(request.agentId);
      if (agent === undefined) {
        continue;
      }
      if (processed >= this._options.replanBudget) {
        this.scheduleReplan(request.agentId, this._time);
        continue;
      }
      processed++;
      if (agent.goal === undefined) {
        this.planAgent(agent);
        continue;
      }
      this.planAgent(agent);
    }
  }

  private preferredVelocityFor(agent: AgentRecord): CrowdPoint {
    if (agent.arrived || agent.goal === undefined) {
      return [0, 0];
    }
    if (agent.useFlowField) {
      const field = agent.flowField;
      if (field === undefined) {
        agent.useFlowField = false;
        this.requestReplan(agent, true);
        return [0, 0];
      }
      const sample = field.sample(agent.position);
      if (sample === undefined) {
        this.requestReplan(agent, false);
        return [0, 0];
      }
      if (sample.nextPortal >= 0) {
        const allowed = this.navmesh.portalAllows(
          sample.nextPortal,
          sample.cell,
          sample.nextCell,
        ) && this.navmesh.portalFits(sample.nextPortal, agent.radius) &&
          this.navmesh.cellFits(sample.nextCell, agent.radius);
        if (!allowed) {
          agent.flowField = undefined;
          agent.useFlowField = false;
          this.requestReplan(agent, true);
          return [0, 0];
        }
      }
      this._totalFlowFieldUses++;
      if (distance2D(agent.position, agent.goal) <= this._options.arrivalRadius) {
        return [0, 0];
      }
      if (sample.nextCell < 0) {
        const direction = unitDirection(agent.position, agent.goal);
        return [
          direction[0] * agent.maxSpeed,
          direction[1] * agent.maxSpeed,
        ];
      }
      if (sample.direction[0] === 0 && sample.direction[1] === 0) {
        const direction = unitDirection(agent.position, agent.goal);
        return [
          direction[0] * agent.maxSpeed,
          direction[1] * agent.maxSpeed,
        ];
      }
      return [
        sample.direction[0] * agent.maxSpeed,
        sample.direction[1] * agent.maxSpeed,
      ];
    }
    if (agent.path.length > 0) {
      if (agent.pathIndex >= agent.path.length) {
        agent.pathIndex = agent.path.length - 1;
      }
      while (
        agent.pathIndex < agent.path.length - 1 &&
        distance2D(agent.position, agent.path[agent.pathIndex] as CrowdPoint) <=
          this._options.lookahead
      ) {
        agent.pathIndex++;
      }
      const target = agent.path[agent.pathIndex] as CrowdPoint;
      if (distance2D(agent.position, agent.goal) <= this._options.arrivalRadius) {
        return [0, 0];
      }
      const direction = unitDirection(agent.position, target);
      if (direction[0] === 0 && direction[1] === 0) {
        return [0, 0];
      }
      return [direction[0] * agent.maxSpeed, direction[1] * agent.maxSpeed];
    }
    if (distance2D(agent.position, agent.goal) <= this._options.arrivalRadius) {
      return [0, 0];
    }
    const direction = unitDirection(agent.position, agent.goal);
    return [direction[0] * agent.maxSpeed, direction[1] * agent.maxSpeed];
  }

  private syncNeighborIndex(agents: readonly AgentRecord[], time: number): void {
    this._neighborIndex.sync(
      agents.map((agent) => ({
        id: agent.id,
        position: agent.position,
        velocity: agent.velocity,
      })),
      time,
    );
  }

  private gatherNeighbors(
    agent: AgentRecord,
    agents: readonly AgentRecord[],
    time: number,
  ): { neighbors: OrcaNeighbor[]; examined: number } {
    const margin = this._options.neighborMargin;
    const padding = this._options.neighborPadding;
    const worldRange = (agent.radius + this._maxRadius) * margin + padding;
    let tprTime = time;
    if (this._neighborIndex.kind === "tpr") {
      tprTime = time + (this._options.spatial?.hazardHorizon ?? 0.5);
    }
    const candidates = this._neighborIndex.query(
      agent.position,
      worldRange,
      this._neighborIndex.kind === "tpr" ? tprTime : undefined,
    );
    const byId = new Map<number, AgentRecord>();
    for (const other of agents) {
      byId.set(other.id, other);
    }
    const neighbors: OrcaNeighbor[] = [];
    let examined = 0;
    for (const id of candidates) {
      if (id === agent.id) {
        continue;
      }
      const other = byId.get(id);
      if (other === undefined) {
        continue;
      }
      examined++;
      const exactRange = (agent.radius + other.radius) * margin + padding;
      if (this._neighborIndex.kind === "tpr") {
        const predictedSelf = this._neighborIndex.predictedPosition(agent.id, tprTime);
        const predictedOther = this._neighborIndex.predictedPosition(id, tprTime);
        if (predictedSelf !== undefined && predictedOther !== undefined) {
          if (distance2D(predictedSelf, predictedOther) > exactRange) {
            continue;
          }
        }
      } else if (distance2D(agent.position, other.position) > exactRange) {
        continue;
      }
      neighbors.push({
        id: other.id,
        position: [other.position[0], other.position[1]],
        velocity: [other.velocity[0], other.velocity[1]],
        radius: other.radius,
        responsibility: other.responsibility,
        reciprocal: other.reciprocal,
      });
    }
    return { neighbors, examined };
  }

  private gatherWalls(agent: AgentRecord): WallSegment[] {
    if (!this._options.avoidWalls) {
      return [];
    }
    const queryRadius = agent.radius + agent.maxSpeed * this._options.timeHorizonObstacles +
      this._options.safetyMargin;
    if (queryRadius <= 0) {
      return [];
    }
    return this._wallIndex.query(agent.position, queryRadius).slice(0, 32);
  }

  private contactPairs(agents: readonly AgentRecord[]): Array<[AgentRecord, AgentRecord]> {
    const byId = new Map<number, AgentRecord>();
    for (const agent of agents) {
      byId.set(agent.id, agent);
    }
    const seen = new Set<string>();
    const pairs: Array<[AgentRecord, AgentRecord]> = [];
    for (const agent of agents) {
      const queryRadius = agent.radius + this._maxRadius + 1e-6;
      const candidates = this._neighborIndex.query(
        agent.position,
        queryRadius,
        this._neighborIndex.kind === "tpr" ? this._time : undefined,
      );
      for (const otherId of candidates) {
        if (otherId === agent.id) {
          continue;
        }
        const other = byId.get(otherId);
        if (other === undefined) {
          continue;
        }
        const low = agent.id < other.id ? agent : other;
        const high = agent.id < other.id ? other : agent;
        const key = `${low.id}:${high.id}`;
        if (seen.has(key)) {
          continue;
        }
        seen.add(key);
        if (distance2D(low.position, high.position) > low.radius + high.radius + 1e-6) {
          continue;
        }
        pairs.push([low, high]);
      }
    }
    return pairs;
  }

  private resolveContacts(agents: readonly AgentRecord[], walls: readonly WallSegment[]): {
    overlapPairs: number;
    maxOverlap: number;
    maxWallPenetration: number;
  } {
    let maxOverlap = 0;
    let overlapPairs = 0;
    let maxWallPenetration = 0;
    void walls;
    if (!this._options.resolveContacts) {
      // Still report residual overlaps without modifying positions.
      for (const [a, b] of this.contactPairs(agents)) {
        const distance = distance2D(a.position, b.position);
        const minDistance = a.radius + b.radius;
        if (distance < minDistance - 1e-9) {
          overlapPairs++;
          const overlap = minDistance - distance;
          if (overlap > maxOverlap) maxOverlap = overlap;
        }
      }
      return { overlapPairs, maxOverlap, maxWallPenetration: 0 };
    }
    for (let iteration = 0; iteration < this._options.contactIterations; iteration++) {
      this.syncNeighborIndex(agents, this._time);
      for (const [a, b] of this.contactPairs(agents)) {
        let dx = b.position[0] - a.position[0];
        let dy = b.position[1] - a.position[1];
        let distance = Math.sqrt(dx * dx + dy * dy);
        const minDistance = a.radius + b.radius;
        if (distance >= minDistance) {
          continue;
        }
        if (distance <= 1e-12) {
          const sign = a.id <= b.id ? 1 : -1;
          dx = sign;
          dy = 0;
          distance = 1;
        }
        const nx = dx / distance;
        const ny = dy / distance;
        const overlap = minDistance - distance;
        const push = overlap * 0.5;
        a.position[0] -= nx * push;
        a.position[1] -= ny * push;
        b.position[0] += nx * push;
        b.position[1] += ny * push;
        const relX = b.velocity[0] - a.velocity[0];
        const relY = b.velocity[1] - a.velocity[1];
        const along = relX * nx + relY * ny;
        if (along < 0) {
          const correction = -along * 0.5;
          a.velocity[0] -= nx * correction;
          a.velocity[1] -= ny * correction;
          b.velocity[0] += nx * correction;
          b.velocity[1] += ny * correction;
        }
      }
      for (const agent of agents) {
        const nearby = this._wallIndex.query(
          agent.position,
          agent.radius + this._options.safetyMargin + 1e-6,
        );
        for (const wall of nearby) {
          const abx = wall.b[0] - wall.a[0];
          const aby = wall.b[1] - wall.a[1];
          const lengthSq = abx * abx + aby * aby;
          let t = 0;
          if (lengthSq > 0) {
            t = ((agent.position[0] - wall.a[0]) * abx +
              (agent.position[1] - wall.a[1]) * aby) / lengthSq;
            t = t < 0 ? 0 : t > 1 ? 1 : t;
          }
          const cx = wall.a[0] + abx * t;
          const cy = wall.a[1] + aby * t;
          let dx = agent.position[0] - cx;
          let dy = agent.position[1] - cy;
          let distance = Math.sqrt(dx * dx + dy * dy);
          if (distance >= agent.radius) {
            continue;
          }
          if (distance <= 1e-12) {
            const length = Math.sqrt(lengthSq);
            dx = length > 0 ? -aby / length : 1;
            dy = length > 0 ? abx / length : 0;
            distance = 0;
          } else {
            dx /= distance;
            dy /= distance;
          }
          const penetration = agent.radius - distance;
          agent.position[0] += dx * penetration;
          agent.position[1] += dy * penetration;
          const along = agent.velocity[0] * dx + agent.velocity[1] * dy;
          if (along < 0) {
            agent.velocity[0] -= dx * along;
            agent.velocity[1] -= dy * along;
          }
        }
      }
    }
    // Measure residual overlaps and wall penetration.
    this.syncNeighborIndex(agents, this._time);
    for (const [a, b] of this.contactPairs(agents)) {
      const distance = distance2D(a.position, b.position);
      const minDistance = a.radius + b.radius;
      if (distance < minDistance - 1e-9) {
        overlapPairs++;
        const overlap = minDistance - distance;
        if (overlap > maxOverlap) maxOverlap = overlap;
      }
    }
    for (const agent of agents) {
      const nearby = this._wallIndex.query(
        agent.position,
        agent.radius + this._options.safetyMargin + 1e-6,
      );
      for (const wall of nearby) {
        const abx = wall.b[0] - wall.a[0];
        const aby = wall.b[1] - wall.a[1];
        const lengthSq = abx * abx + aby * aby;
        let t = 0;
        if (lengthSq > 0) {
          t = ((agent.position[0] - wall.a[0]) * abx +
            (agent.position[1] - wall.a[1]) * aby) / lengthSq;
          t = t < 0 ? 0 : t > 1 ? 1 : t;
        }
        const cx = wall.a[0] + abx * t;
        const cy = wall.a[1] + aby * t;
        const distance = distance2D(agent.position, [cx, cy]);
        if (distance < agent.radius - 1e-9) {
          const penetration = agent.radius - distance;
          if (penetration > maxWallPenetration) {
            maxWallPenetration = penetration;
          }
        }
      }
    }
    return { overlapPairs, maxOverlap, maxWallPenetration };
  }

  private computePassiveStats(
    afterStep: boolean,
    extra?: {
      neighborsExamined?: number;
      maxNeighborsPerAgent?: number;
      overlapPairs?: number;
      maxOverlap?: number;
      maxWallPenetration?: number;
    },
  ): CrowdStepStats {
    let arrivedAgents = 0;
    for (const agent of this._agents.values()) {
      if (agent.arrived) {
        arrivedAgents++;
      }
    }
    void afterStep;
    return {
      time: this._time,
      ticks: this._ticks,
      replans: this._totalReplans,
      replanBacklog: this._queue.size,
      flowFieldUses: this._totalFlowFieldUses,
      flowFieldBuilds: this.router.flowFieldBuilds,
      stuckEvents: this._totalStuckEvents,
      yieldEvents: this._totalYieldEvents,
      neighborsExamined: extra?.neighborsExamined ?? 0,
      maxNeighborsPerAgent: extra?.maxNeighborsPerAgent ?? 0,
      overlapPairs: extra?.overlapPairs ?? 0,
      maxOverlap: extra?.maxOverlap ?? 0,
      maxWallPenetration: extra?.maxWallPenetration ?? 0,
      arrivedAgents,
      activeAgents: this._agents.size - arrivedAgents,
    };
  }

  /** Advances the crowd by one fixed tick. */
  step(dt: number = this._options.dt): CrowdStepStats {
    const stepDt = readPositive(dt, "dt");
    this._time += stepDt;
    this._ticks++;
    this.refreshWallsIfNeeded();
    const due = this._queue.advance(this._time);
    this.processReplanQueue(due);
    // Catch direct navmesh mutations (not routed through this simulation) and
    // discard only routes whose portals are no longer legally traversable.
    for (const agent of this._agents.values()) {
      if (
        agent.portals.length > 0 &&
        agent.stateVersion !== this.navmesh.stateVersion
      ) {
        let valid = true;
        for (let index = 0; index < agent.portals.length; index++) {
          const portalId = agent.portals[index] as number;
          const from = agent.corridor[index] as number;
          const to = agent.corridor[index + 1] as number;
          if (
            !this.navmesh.portalAllows(portalId, from, to) ||
            !this.navmesh.portalFits(portalId, agent.radius) ||
            !this.navmesh.cellFits(from, agent.radius) ||
            !this.navmesh.cellFits(to, agent.radius)
          ) {
            valid = false;
            break;
          }
        }
        if (!valid) {
          agent.corridor = [];
          agent.portals = [];
          agent.path = [];
          agent.pathIndex = 0;
          agent.stateVersion = -1;
          this.requestReplan(agent, true);
        } else {
          agent.stateVersion = this.navmesh.stateVersion;
        }
      }
    }
    const agents = this.sortedAgents();
    this.syncNeighborIndex(agents, this._time);
    let neighborsExamined = 0;
    let maxNeighborsPerAgent = 0;
    const solved = new Map<number, { vx: number; vy: number }>();
    const solveOptions: OrcaSolveOptions = {
      timeHorizon: this._options.timeHorizon,
      timeHorizonObstacles: this._options.timeHorizonObstacles,
      timeStep: stepDt,
      maxNeighbors: this._options.maxNeighbors,
      safetyMargin: this._options.safetyMargin,
      avoidanceBias: this._options.avoidanceBias,
    };
    for (const agent of agents) {
      const preferred = this.preferredVelocityFor(agent);
      let targetPreferred: CrowdPoint = preferred;
      if (distance2D(agent.position, agent.goal ?? agent.position) <= this._options.arrivalRadius && agent.goal !== undefined) {
        agent.arrived = true;
        targetPreferred = [0, 0];
      } else if (agent.goal !== undefined) {
        agent.arrived = false;
      }
      if (
        agent.goal !== undefined &&
        !agent.arrived &&
        agent.yielded &&
        this._time < agent.yieldUntil
      ) {
        const escapeSpeed = agent.maxSpeed * 0.5;
        targetPreferred = [
          agent.escapeDirection[0] * escapeSpeed,
          agent.escapeDirection[1] * escapeSpeed,
        ];
      }
      const desiredDirection = unitDirection([0, 0], targetPreferred);
      agent.lastDesiredDirection = desiredDirection;
      agent.preferredVelocity = [targetPreferred[0], targetPreferred[1]];
      const gathered = this.gatherNeighbors(agent, agents, this._time);
      neighborsExamined += gathered.examined;
      if (gathered.neighbors.length > maxNeighborsPerAgent) {
        maxNeighborsPerAgent = Math.min(
          gathered.neighbors.length,
          this._options.maxNeighbors,
        );
      }
      const walls = this.gatherWalls(agent);
      const solution = solveOrca(
        {
          id: agent.id,
          position: [agent.position[0], agent.position[1]],
          velocity: [agent.velocity[0], agent.velocity[1]],
          preferredVelocity: targetPreferred,
          radius: agent.radius,
          maxSpeed: agent.maxSpeed,
          responsibility: agent.responsibility,
          reciprocal: agent.reciprocal,
          avoidanceBias: this._options.avoidanceBias,
        },
        gathered.neighbors,
        walls,
        {
          ...solveOptions,
          ...(Number.isFinite(agent.maxAcceleration)
            ? { maxAcceleration: agent.maxAcceleration }
            : {}),
        },
      );
      solved.set(agent.id, {
        vx: solution.velocity[0],
        vy: solution.velocity[1],
      });
    }
    // Integrate positions with the simultaneously selected velocities.
    for (const agent of agents) {
      const velocity = solved.get(agent.id) as { vx: number; vy: number };
      agent.velocity[0] = velocity.vx;
      agent.velocity[1] = velocity.vy;
      agent.position[0] += velocity.vx * stepDt;
      agent.position[1] += velocity.vy * stepDt;
    }
    // Re-sync broad phase for contact resolution and residual checks.
    this.syncNeighborIndex(agents, this._time);
    const contact = this.resolveContacts(agents, this._wallIndex.walls());
    // Post-movement bookkeeping: arrival, stuck detection, corridor deviation.
    for (const agent of agents) {
      if (agent.goal !== undefined) {
        if (distance2D(agent.position, agent.goal) <= this._options.arrivalRadius) {
          agent.arrived = true;
        }
      }
      const speed = Math.sqrt(
        agent.velocity[0] * agent.velocity[0] +
          agent.velocity[1] * agent.velocity[1],
      );
      if (
        agent.goal !== undefined &&
        !agent.arrived &&
        !agent.useFlowField &&
        agent.path.length > 0
      ) {
        const deviation = distancePointToPolyline(agent.position, agent.path);
        if (deviation > this._options.corridorMargin) {
          this.requestReplan(agent, false);
        }
      }
      if (agent.yielded && this._time >= agent.yieldUntil) {
        agent.yielded = false;
        agent.slowTime = 0;
      }
      if (agent.goal !== undefined && !agent.arrived) {
        const slowThreshold = this._options.stuckSpeedFraction * agent.maxSpeed;
        if (agent.yielded) {
          agent.slowTime = 0;
        } else if (speed < slowThreshold) {
          agent.slowTime += stepDt;
          if (agent.slowTime >= this._options.stuckTime) {
            agent.slowTime = 0;
            if (agent.stuckAttempts === 0) {
              agent.stuckAttempts = 1;
              agent.yielded = true;
              agent.yieldUntil = this._time + this._options.yieldTime;
              const dir = agent.lastDesiredDirection;
              const dirLength = Math.sqrt(dir[0] * dir[0] + dir[1] * dir[1]);
              if (dirLength > 1e-9) {
                // Right-hand lateral escape perpendicular to the desired direction.
                agent.escapeDirection = [dir[1] / dirLength, -dir[0] / dirLength];
              } else {
                agent.escapeDirection = [1, 0];
              }
              this._totalYieldEvents++;
            } else {
              agent.stuckAttempts = 0;
              this._totalStuckEvents++;
              this.requestReplan(agent, true);
            }
          }
        } else {
          agent.slowTime = 0;
          if (!agent.yielded) {
            agent.stuckAttempts = 0;
          }
        }
      }
      agent.lastPosition = [agent.position[0], agent.position[1]];
    }
    this._lastStats = this.computePassiveStats(true, {
      neighborsExamined,
      maxNeighborsPerAgent,
      overlapPairs: contact.overlapPairs,
      maxOverlap: contact.maxOverlap,
      maxWallPenetration: contact.maxWallPenetration,
    });
    return this._lastStats;
  }

  /** Runs a fixed number of ticks. */
  advance(
    ticks: number,
    dt: number = this._options.dt,
  ): CrowdStepStats {
    if (!Number.isInteger(ticks) || ticks < 0) {
      throw new RangeError("ticks must be a non-negative integer");
    }
    let stats = this._lastStats;
    for (let index = 0; index < ticks; index++) {
      stats = this.step(dt);
    }
    return stats;
  }

  /** Runs `ticks` and records every agent's position and velocity after each tick. */
  trace(ticks: number, dt: number = this._options.dt): CrowdTraceSample[] {
    if (!Number.isInteger(ticks) || ticks < 0) {
      throw new RangeError("ticks must be a non-negative integer");
    }
    const samples: CrowdTraceSample[] = [];
    for (let index = 0; index < ticks; index++) {
      this.step(dt);
      for (const agent of this.sortedAgents()) {
        samples.push({
          time: this._time,
          id: agent.id,
          position: [agent.position[0], agent.position[1]],
          velocity: [agent.velocity[0], agent.velocity[1]],
          arrived: agent.arrived,
        });
      }
    }
    return samples;
  }

  /** Immediately replans every agent (bypassing the per-tick budget). */
  replanAll(): number {
    let count = 0;
    for (const agent of this.sortedAgents()) {
      if (agent.goal === undefined) {
        continue;
      }
      if (this.planAgent(agent)) {
        count++;
      }
    }
    return count;
  }

  /** O(1): computes a route-like flow field through the router and validates the cache. */
  flowField(
    destination: Parameters<NavmeshRouter["flowField"]>[0],
    options?: FlowFieldOptions,
  ): FlowField {
    return this.router.flowField(destination, options);
  }

  /** O(n + structures): checks every composed structure and per-agent route. */
  validate(): true | string {
    const navmeshResult = this.navmesh.validate();
    if (navmeshResult !== true) {
      return `navmesh invalid: ${navmeshResult}`;
    }
    const routerResult = this.router.validate();
    if (routerResult !== true) {
      return `router invalid: ${routerResult}`;
    }
    const wallResult = this._wallIndex.validate();
    if (wallResult !== true) {
      return `wall index invalid: ${wallResult}`;
    }
    const neighborResult = this._neighborIndex.validate();
    if (neighborResult !== true) {
      return `neighbor index invalid: ${neighborResult}`;
    }
    const queueResult = this._queue.validate();
    if (queueResult !== true) {
      return `replan queue invalid: ${queueResult}`;
    }
    if (!Number.isFinite(this._time)) {
      return "simulation time is not finite";
    }
    for (const [id, agent] of this._agents) {
      if (agent.id !== id) {
        return "agent registry key does not match its id";
      }
      for (const value of [...agent.position, ...agent.velocity, ...agent.preferredVelocity]) {
        if (!Number.isFinite(value)) {
          return `agent ${id} has a non-finite kinematic value`;
        }
      }
      if (!(agent.radius > 0) || !Number.isFinite(agent.radius)) {
        return `agent ${id} has an invalid radius`;
      }
      if (!(agent.maxSpeed > 0) || !Number.isFinite(agent.maxSpeed)) {
        return `agent ${id} has an invalid max speed`;
      }
      if (agent.portals.length > 0) {
        if (agent.corridor.length !== agent.portals.length + 1) {
          return `agent ${id} corridor/portal lengths disagree`;
        }
        for (let index = 0; index < agent.portals.length; index++) {
          const portalId = agent.portals[index] as number;
          const portal = this.navmesh.portal(portalId);
          const from = agent.corridor[index] as number;
          const to = agent.corridor[index + 1] as number;
          if (portal === undefined) {
            return `agent ${id} route references unknown portal ${portalId}`;
          }
          if (!portal.open) {
            return `agent ${id} live route uses closed portal ${portalId}`;
          }
          if (!this.navmesh.portalAllows(portalId, from, to)) {
            return `agent ${id} route traverses portal ${portalId} against its direction`;
          }
          if (this.navmesh.portalFits(portalId, agent.radius) === false) {
            return `agent ${id} route uses portal ${portalId} narrower than its radius`;
          }
        }
        for (const cellId of agent.corridor) {
          if (!this.navmesh.cellFits(cellId, agent.radius)) {
            return `agent ${id} route uses cell ${cellId} smaller than its radius`;
          }
        }
      }
      for (const point of agent.path) {
        if (!Number.isFinite(point[0]) || !Number.isFinite(point[1])) {
          return `agent ${id} path has a non-finite point`;
        }
      }
    }
    return true;
  }
}
