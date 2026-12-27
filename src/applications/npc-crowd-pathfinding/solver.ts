import { Navmesh, buildNavmesh } from "./navmesh.ts";
import { NavmeshRouter, FlowField } from "./router.ts";
import { CrowdSimulation } from "./crowd.ts";
import { SpaceTimePlanner } from "./space-time.ts";
import { CrowdNeighborIndex, WallSpatialIndex } from "./spatial.ts";
import type {
  CrowdAgentInput,
  CrowdAgentSnapshot,
  CrowdMapInput,
  CrowdPathfindingSolverOptions,
  CrowdPoint,
  CrowdSegment,
  CrowdSnapshot,
  CrowdStepStats,
  CrowdSpatialOptions,
  FlowFieldDestination,
  FlowFieldOptions,
  NavmeshOptions,
  NavmeshTriangleInput,
  PSLGInput,
  PortalState,
  RouteOptions,
  RouteResult,
  SpaceTimePlanOptions,
  SpaceTimePlanResult,
  WallSegment,
} from "./types.ts";

function isTriangleMapInput(
  input: CrowdMapInput,
): input is { readonly triangles: readonly NavmeshTriangleInput[] } {
  return (
    input !== null &&
    typeof input === "object" &&
    "triangles" in input &&
    Array.isArray((input as { triangles?: unknown }).triangles)
  );
}

/**
 * High-level A16 solver. Composes the `Navmesh`, `NavmeshRouter` (A-star/ALT flow
 * fields), `CrowdSimulation` (ORCA local avoidance with spatial indexes), and
 * `SpaceTimePlanner` (strict small-group reservation planning) behind one API.
 */
export class CrowdPathfindingSolver {
  readonly navmesh: Navmesh;
  readonly router: NavmeshRouter;
  readonly simulation: CrowdSimulation;
  readonly spaceTime: SpaceTimePlanner;

  constructor(
    input: Navmesh | CrowdMapInput,
    options: CrowdPathfindingSolverOptions = {},
  ) {
    if (options === null || typeof options !== "object") {
      throw new TypeError("options must be an object");
    }
    let navmesh: Navmesh;
    if (input instanceof Navmesh) {
      navmesh = input;
    } else if (input !== null && typeof input === "object" && isTriangleMapInput(input)) {
      navmesh = Navmesh.fromTriangles(input.triangles, options.navmesh);
    } else if (
      input !== null &&
      typeof input === "object" &&
      Array.isArray((input as { segments?: unknown }).segments)
    ) {
      navmesh = Navmesh.fromPSLG(input as CrowdMapInput as { segments: readonly never[] }, options.navmesh);
    } else {
      throw new TypeError("solver input must be a Navmesh, triangle set, or PSLG");
    }
    this.navmesh = navmesh;
    this.router = new NavmeshRouter(navmesh, options.router);
    this.simulation = new CrowdSimulation(navmesh, this.router, options);
    this.spaceTime = new SpaceTimePlanner(navmesh);
  }

  static fromTriangles(
    triangles: readonly NavmeshTriangleInput[],
    options: CrowdPathfindingSolverOptions & { navmesh?: NavmeshOptions } = {},
  ): CrowdPathfindingSolver {
    return new CrowdPathfindingSolver({ triangles }, options);
  }

  static fromPSLG(
    input: PSLGInput,
    options: CrowdPathfindingSolverOptions & { navmesh?: NavmeshOptions } = {},
  ): CrowdPathfindingSolver {
    return new CrowdPathfindingSolver(
      input as CrowdMapInput,
      options,
    );
  }

  /** Global route query with funnel string-pulling. */
  route(
    start: CrowdPoint,
    goal: CrowdPoint,
    options?: RouteOptions,
  ): RouteResult {
    return this.router.route(start, goal, options);
  }

  /** Cached reverse-Dijkstra flow field for a destination region. */
  flowField(
    destination: number | FlowFieldDestination,
    options?: FlowFieldOptions,
  ): FlowField {
    return this.router.flowField(destination, options);
  }

  /** Adds an agent to the crowd simulation. */
  addAgent(input: CrowdAgentInput): number {
    return this.simulation.addAgent(input);
  }

  /** Removes an agent. */
  removeAgent(id: number): boolean {
    return this.simulation.removeAgent(id);
  }

  /** Changes an agent's destination. */
  setGoal(id: number, goal: CrowdPoint): void {
    this.simulation.setGoal(id, goal);
  }

  /** Clears an agent's destination. */
  clearGoal(id: number): boolean {
    return this.simulation.clearGoal(id);
  }

  /** Snapshot of one agent. */
  agent(id: number): CrowdAgentSnapshot | undefined {
    return this.simulation.agent(id);
  }

  /** Snapshots of every agent sorted by id. */
  agents(): CrowdAgentSnapshot[] {
    return this.simulation.agents();
  }

  /** Compact snapshot of the whole crowd. */
  snapshot(): CrowdSnapshot {
    return this.simulation.snapshot();
  }

  /** Advances the simulation by one fixed tick. */
  step(dt?: number): CrowdStepStats {
    return this.simulation.step(dt);
  }

  /** Advances the simulation by a number of ticks. */
  advance(ticks: number, dt?: number): CrowdStepStats {
    return this.simulation.advance(ticks, dt);
  }

  /** Updates a portal/door state and selectively invalidates live routes. */
  setPortalState(id: number, patch: Partial<PortalState>): boolean {
    return this.simulation.setPortalState(id, patch);
  }

  /** Opens or closes a portal. */
  setPortalOpen(id: number, open: boolean): boolean {
    return this.simulation.setPortalOpen(id, open);
  }

  /** Blocks a portal. */
  blockPortal(id: number): boolean {
    return this.simulation.blockPortal(id);
  }

  /** Unblocks a portal. */
  unblockPortal(id: number): boolean {
    return this.simulation.unblockPortal(id);
  }

  /** Adds a temporary obstacle segment to local avoidance. */
  addObstacle(segment: CrowdSegment, options?: { id?: number }): number {
    return this.simulation.addObstacle(segment, options);
  }

  /** Removes a temporary obstacle. */
  removeObstacle(id: number): boolean {
    return this.simulation.removeObstacle(id);
  }

  /** Current wall segments visible to local avoidance. */
  walls(): WallSegment[] {
    return this.simulation.walls();
  }

  /** Strict collision-free time-expanded plan for a small named group. */
  planSpaceTime(
    start: number | CrowdPoint,
    goal: number | CrowdPoint,
    options?: SpaceTimePlanOptions,
  ): SpaceTimePlanResult {
    return this.spaceTime.plan(start, goal, options);
  }

  /** Replans every agent immediately. */
  replanAll(): number {
    return this.simulation.replanAll();
  }

  /** O(structures): validates every layer of the solver. */
  validate(): true | string {
    const navmeshResult = this.navmesh.validate();
    if (navmeshResult !== true) {
      return `navmesh invalid: ${navmeshResult}`;
    }
    const routerResult = this.router.validate();
    if (routerResult !== true) {
      return `router invalid: ${routerResult}`;
    }
    const simulationResult = this.simulation.validate();
    if (simulationResult !== true) {
      return `simulation invalid: ${simulationResult}`;
    }
    const spaceTimeResult = this.spaceTime.validate();
    if (spaceTimeResult !== true) {
      return `space-time planner invalid: ${spaceTimeResult}`;
    }
    return true;
  }
}

export type {
  CrowdSpatialOptions,
  CrowdStepStats,
  FlowFieldDestination,
  FlowFieldOptions,
  WallSegment,
};
export { buildNavmesh, Navmesh, NavmeshRouter, CrowdSimulation, SpaceTimePlanner, CrowdNeighborIndex, WallSpatialIndex };
