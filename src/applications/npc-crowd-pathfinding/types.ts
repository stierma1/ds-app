import type { RandomSource } from "../../core/index.ts";
import type { IndexedBinaryHeapOptions } from "../../heaps/index.ts";

/** A two-dimensional point in map coordinates. */
export type CrowdPoint = readonly [number, number];

/** A closed line segment `[a, b]`. */
export type CrowdSegment = readonly [CrowdPoint, CrowdPoint];

/** One triangle supplied to the navmesh builder. */
export interface NavmeshTriangleInput {
  /** Triangle corners in any winding order. */
  vertices: readonly [CrowdPoint, CrowdPoint, CrowdPoint];
  /** Whether the triangle is traversable; defaults to true. */
  walkable?: boolean;
  /** Optional explicit maximum inscribed disc radius; defaults to the inradius. */
  clearance?: number;
  /** Optional terrain multiplier applied to traversal distance; defaults to 1. */
  cost?: number;
  /** Optional terrain label. */
  terrain?: string;
  /** Optional user tag carried on the cell. */
  tag?: string | number;
}

/** A PSLG segment given either as vertex indices or as two coordinates. */
export type PSLGSegmentInput =
  | readonly [number, number]
  | readonly [CrowdPoint, CrowdPoint];

/** Input accepted by `Navmesh.fromPSLG`. */
export interface PSLGInput {
  /** Optional vertex table used by index-based segments. */
  vertices?: readonly CrowdPoint[];
  /** Boundary/obstacle segments. Crossing segments require an overlay first. */
  segments: readonly PSLGSegmentInput[];
}

/** One bounded face of the input PSLG, passed to the walkability classifier. */
export interface PSLGFaceInfo {
  readonly id: number;
  readonly ring: readonly CrowdPoint[];
  readonly holes: ReadonlyArray<readonly CrowdPoint[]>;
  readonly area: number;
  readonly centroid: CrowdPoint;
}

/** Attributes returned by a PSLG face classifier. */
export interface PSLGFaceAttributes {
  walkable?: boolean;
  clearance?: number;
  cost?: number;
  terrain?: string;
  tag?: string | number;
}

/** Options accepted by `Navmesh.fromTriangles` and `Navmesh.fromPSLG`. */
export interface NavmeshOptions {
  /** Default terrain cost multiplier for cells lacking an explicit cost; defaults to 1. */
  defaultCost?: number;
  /** Default terrain label; defaults to `"walkable"`. */
  defaultTerrain?: string;
  /** Explicit default cell clearance; when omitted the triangle inradius is used. */
  defaultClearance?: number;
  /**
   * PSLG-only: decides whether a bounded face becomes walkable. When omitted every
   * bounded face is walkable.
   */
  walkable?: (face: PSLGFaceInfo) => boolean;
  /** PSLG-only: per-face attributes, applied after `walkable`. */
  faceAttributes?: (face: PSLGFaceInfo) => PSLGFaceAttributes | undefined;
}

/** Runtime cell record for one convex (typically triangular) walkable navmesh face. */
export interface NavmeshCell {
  readonly id: number;
  readonly vertices: readonly [CrowdPoint, CrowdPoint, CrowdPoint];
  readonly center: CrowdPoint;
  readonly area: number;
  /** Largest disc radius guaranteed to fit inside the cell. */
  readonly clearance: number;
  /** Terrain cost multiplier (>= 0); traversal distance is multiplied by it. */
  readonly cost: number;
  readonly terrain: string;
  readonly tag?: string | number;
  /** Portals incident to the cell, in ascending portal order. */
  readonly neighborPortals: readonly number[];
}

/** Directed usage of a portal. */
export interface PortalState {
  /** True when the portal is passable in either allowed direction. */
  open: boolean;
  /** True when travel from portal cell 0 to cell 1 is allowed. */
  forward: boolean;
  /** True when travel from portal cell 1 to cell 0 is allowed. */
  backward: boolean;
  /** Extra traversal cost multiplier (>= 0), typically for doors or congestion. */
  cost: number;
}

/** Runtime portal record shared by two adjacent walkable cells. */
export interface NavmeshPortal extends PortalState {
  readonly id: number;
  readonly cells: readonly [number, number];
  readonly endpoints: readonly [CrowdPoint, CrowdPoint];
  readonly center: CrowdPoint;
  /** Geometric width (length of the shared edge). */
  readonly width: number;
}

/** Edge payload stored in the portal CSR graph. */
export interface PortalEdgeData {
  readonly portalId: number;
}

/** Result of locating a point in the navmesh. */
export interface NavmeshLocation {
  readonly cell: number;
  readonly point: CrowdPoint;
  readonly clearance: number;
}

/** Wall segment used by local avoidance and spatial queries. */
export interface WallSegment {
  readonly id: number;
  readonly a: CrowdPoint;
  readonly b: CrowdPoint;
  /** Source category: navmesh boundary, blocked door, or a dynamic prop. */
  readonly kind: "boundary" | "portal" | "dynamic";
  /** Portal that produced the wall, when `kind === "portal"`. */
  readonly portalId?: number;
}

/** Global routing algorithm selector. */
export type NavigationAlgorithm =
  | "auto"
  | "astar"
  | "alt"
  | "dijkstra";

/** Counters and diagnostics from one route search. */
export interface RouteStats {
  readonly expanded: number;
  readonly pushed: number;
  readonly heapPushes: number;
  readonly visited: number;
  readonly algorithm: Exclude<NavigationAlgorithm, "auto">;
  readonly usedHeuristic: boolean;
  readonly maxExpansions: number;
}

/** Reason a route could not be produced. */
export type RouteFailureReason =
  | "no-start"
  | "no-goal"
  | "start-clearance"
  | "goal-clearance"
  | "unreachable"
  | "budget"
  | "empty";

/** Result of a global route query. */
export interface RouteResult {
  readonly found: boolean;
  /** Funnel-shortened polyline from start to goal; empty when not found. */
  readonly path: readonly CrowdPoint[];
  /** Ordered walkable cell ids along the corridor. */
  readonly corridor: readonly number[];
  /** Ordered portal ids crossed between corridor cells. */
  readonly portals: readonly number[];
  /** Weighted corridor cost; Infinity when not found. */
  readonly cost: number;
  /** Geometric length of `path`; Infinity when not found. */
  readonly length: number;
  readonly startCell?: number;
  readonly goalCell?: number;
  readonly reason?: RouteFailureReason;
  readonly stats: RouteStats;
  readonly stateVersion: number;
}

/** Options for `NavmeshRouter`. */
export interface RouterOptions {
  /** Default search algorithm; `"auto"` uses ALT when landmarks exist, otherwise A*. */
  algorithm?: NavigationAlgorithm;
  /** Optional number of ALT landmarks to build eagerly; defaults to 0. */
  landmarks?: number;
  /** Default per-search expansion budget; defaults to Infinity. */
  maxExpansions?: number;
  /** Maximum cached flow fields; defaults to 16. */
  flowFieldCacheSize?: number;
  /** Heuristic accuracy lower bound on cost per unit length; derived when omitted. */
  minCostFactor?: number;
}

/** Options for a single route query. */
export interface RouteOptions {
  /** Agent radius for clearance filtering; defaults to 0. */
  radius?: number;
  /** Algorithm override for this query. */
  algorithm?: NavigationAlgorithm;
  /** Expansion budget override for this query. */
  maxExpansions?: number;
  /** Pre-located start cell, skipping point location. */
  startCell?: number;
  /** Pre-located goal cell, skipping point location. */
  goalCell?: number;
}

/** One landmark used by ALT lower bounds. */
export interface LandmarkInfo {
  readonly cell: number;
  readonly point: CrowdPoint;
}

/** Static chokepoint analysis of the portal graph. */
export interface PortalAnalysis {
  readonly components: readonly number[];
  readonly componentCount: number;
  readonly bridges: readonly number[];
  readonly articulationCells: readonly number[];
}

/** Destination request for a flow field. */
export interface FlowFieldDestination {
  /** Destination point, located into a cell when `cells` is omitted. */
  point?: CrowdPoint;
  /** Explicit goal cells; when present `point` is not required. */
  cells?: readonly number[];
  /** Include cells whose center is within this distance of `point`; defaults to 0. */
  regionRadius?: number;
}

/** Options for building a flow field. */
export interface FlowFieldOptions {
  /** Agent radius for clearance filtering; defaults to 0. */
  radius?: number;
}

/** Immutable flow field snapshot (one reverse Dijkstra from the goal region). */
export interface FlowFieldSnapshot {
  readonly cellCount: number;
  readonly radius: number;
  readonly goalCells: readonly number[];
  readonly distance: readonly number[];
  readonly nextCell: readonly number[];
  readonly nextPortal: readonly number[];
  readonly stateVersion: number;
  readonly policyVersion: number;
  readonly builds: number;
}

/** A moving hazard or other time-parameterized obstacle query result. */
export interface PredictiveNeighbor {
  readonly id: number;
  readonly position: CrowdPoint;
  readonly distance: number;
}

/** Velocity-space local avoidance agent state. */
export interface OrcaAgentState {
  readonly id: number;
  readonly position: CrowdPoint;
  readonly velocity: CrowdPoint;
  readonly preferredVelocity: CrowdPoint;
  readonly radius: number;
  readonly maxSpeed: number;
  /** Fraction of collision avoidance this agent takes; defaults to 0.5. */
  readonly responsibility?: number;
  /** False for players/scripted bodies that do not yield; defaults to true. */
  readonly reciprocal?: boolean;
  /** Optional right-hand bias used to break head-on symmetry. */
  readonly avoidanceBias?: number;
}

/** Neighbor state passed to the ORCA constraint builder. */
export interface OrcaNeighbor {
  readonly id: number;
  readonly position: CrowdPoint;
  readonly velocity: CrowdPoint;
  readonly radius: number;
  /** Fraction of avoidance the neighbor takes; defaults to 0.5. */
  readonly responsibility?: number;
  /** False when the neighbor will not reciprocate; defaults to true. */
  readonly reciprocal?: boolean;
}

/** Velocity half-plane `normal · v >= offset`. */
export interface OrcaHalfPlane {
  readonly normal: CrowdPoint;
  readonly offset: number;
  readonly source: "agent" | "wall" | "bias";
  readonly neighborId?: number;
}

/** Options accepted by the ORCA local solver. */
export interface OrcaSolveOptions {
  /** Prediction horizon for agent-agent avoidance; defaults to 1. */
  timeHorizon?: number;
  /** Prediction horizon for static obstacles; defaults to 0.5. */
  timeHorizonObstacles?: number;
  /** Integration step used for penetration recovery; defaults to 0.1. */
  timeStep?: number;
  /** Maximum neighbor constraints considered; defaults to 12. */
  maxNeighbors?: number;
  /** Optional acceleration limit applied after the velocity LP; defaults to Infinity. */
  maxAcceleration?: number;
  /** Optional safety margin added to radii; defaults to 0. */
  safetyMargin?: number;
  /** Optional right-hand head-on bias; defaults to 0. */
  avoidanceBias?: number;
}

/** Half-plane collection plus the selected velocity for one agent. */
export interface OrcaSolution {
  readonly velocity: CrowdPoint;
  readonly preferredVelocity: CrowdPoint;
  readonly halfPlanes: readonly OrcaHalfPlane[];
  readonly feasible: boolean;
  readonly speedClamped: boolean;
}

/** Neighbor index implementation. */
export type NeighborIndexKind = "spatial-hash" | "quadtree" | "tpr";

/** Options for the crowd spatial indexes. */
export interface CrowdSpatialOptions {
  /** Neighbor index implementation; defaults to `"spatial-hash"`. */
  kind?: NeighborIndexKind;
  /** Spatial-hash cell size; defaults to 2. */
  cellSize?: number;
  /** Quadtree universe bounds; required for `"quadtree"` and derived from the navmesh otherwise. */
  bounds?: { readonly min: CrowdPoint; readonly max: CrowdPoint };
  /** Quadtree maximum depth; defaults to 12. */
  maxDepth?: number;
  /** TPR-tree prediction horizon in seconds; defaults to 0.5. */
  hazardHorizon?: number;
}

/** Agent creation input. */
export interface CrowdAgentInput {
  /** Stable numeric id; auto-assigned when omitted. */
  id?: number;
  position: CrowdPoint;
  /** Optional destination point. */
  goal?: CrowdPoint;
  /** Optional pre-resolved destination cell. */
  goalCell?: number;
  /** Disc radius; defaults to 0.4. */
  radius?: number;
  /** Maximum speed in map units per second; defaults to 2. */
  maxSpeed?: number;
  /** Maximum acceleration in map units per second squared; defaults to Infinity. */
  maxAcceleration?: number;
  /** Fraction of pairwise avoidance this agent takes; defaults to 0.5. */
  responsibility?: number;
  /** False for a non-yielding player/scripted body; defaults to true. */
  reciprocal?: boolean;
  /** Optional explicit agent tag. */
  tag?: string | number;
}

/** Public snapshot of one agent. */
export interface CrowdAgentSnapshot {
  readonly id: number;
  readonly position: CrowdPoint;
  readonly velocity: CrowdPoint;
  readonly preferredVelocity: CrowdPoint;
  readonly radius: number;
  readonly maxSpeed: number;
  readonly goal?: CrowdPoint;
  readonly goalCell?: number;
  readonly corridor: readonly number[];
  readonly portals: readonly number[];
  readonly path: readonly CrowdPoint[];
  readonly stateVersion: number;
  readonly arrived: boolean;
  readonly replans: number;
  readonly tag?: string | number;
}

/** Options for `CrowdSimulation`. */
export interface CrowdSimulationOptions {
  /** Fixed simulation tick; defaults to 0.1 seconds. */
  dt?: number;
  /** Initial clock; defaults to 0. */
  startTime?: number;
  /** Seed for deterministic replan scheduling; defaults to 1. */
  seed?: number;
  /** Random source; overrides `seed` when supplied. */
  rng?: RandomSource | number;
  /** Maximum *other* neighbor constraints per agent per tick; defaults to 12. */
  maxNeighbors?: number;
  /** Neighbor interaction range multiplier on `(rSelf + rOther)`; defaults to 1.5. */
  neighborMargin?: number;
  /** Additional absolute interaction padding; defaults to 0.5. */
  neighborPadding?: number;
  /** Agent-agent avoidance horizon in seconds; defaults to 1. */
  timeHorizon?: number;
  /** Static-obstacle avoidance horizon in seconds; defaults to 0.5. */
  timeHorizonObstacles?: number;
  /** Safety margin added to wall queries; defaults to 0.05. */
  safetyMargin?: number;
  /** Right-hand head-on preference strength; defaults to 0.05. */
  avoidanceBias?: number;
  /** Neighbor index options. */
  spatial?: CrowdSpatialOptions;
  /** Whether wall constraints are applied; defaults to true. */
  avoidWalls?: boolean;
  /** Whether direct contact overlap is resolved after integration; defaults to true. */
  resolveContacts?: boolean;
  /** Contact resolution iterations per tick; defaults to 2. */
  contactIterations?: number;
  /** Maximum route searches processed per tick; defaults to 16. */
  replanBudget?: number;
  /** Delay before an agent that just replanned can request again; defaults to 0.25 s. */
  replanCooldown?: number;
  /** Distance from the funnel path that marks an agent as off-corridor; defaults to 1. */
  corridorMargin?: number;
  /** Speed below which an agent is considered slow, as a fraction of maxSpeed; defaults to 0.15. */
  stuckSpeedFraction?: number;
  /** Time an agent must be slow before yielding, then replanning; defaults to 0.5 s. */
  stuckTime?: number;
  /** Duration of the temporary lateral yield response; defaults to 0.3 s. */
  yieldTime?: number;
  /** Lookahead distance along the funnel path; defaults to 1. */
  lookahead?: number;
  /** Goal-region radius for flow fields; defaults to 0.5. */
  flowFieldRegionRadius?: number;
  /** Agent count sharing a goal cell that triggers a flow field; defaults to 6. */
  flowFieldThreshold?: number;
  /** Arrival distance to a point goal; defaults to 0.25. */
  arrivalRadius?: number;
  /** Stagger initial replan requests over this interval; defaults to 0 (all due at t=0). */
  initialReplanSpread?: number;
}

/** Position/velocity trace of one agent at one tick. */
export interface CrowdTraceSample {
  readonly time: number;
  readonly id: number;
  readonly position: CrowdPoint;
  readonly velocity: CrowdPoint;
  readonly arrived: boolean;
}

/** Aggregated metrics after one simulation tick. */
export interface CrowdStepStats {
  readonly time: number;
  readonly ticks: number;
  readonly replans: number;
  readonly replanBacklog: number;
  readonly flowFieldUses: number;
  readonly flowFieldBuilds: number;
  readonly stuckEvents: number;
  readonly yieldEvents: number;
  readonly neighborsExamined: number;
  readonly maxNeighborsPerAgent: number;
  readonly overlapPairs: number;
  readonly maxOverlap: number;
  readonly maxWallPenetration: number;
  readonly arrivedAgents: number;
  readonly activeAgents: number;
}

/** Compact public snapshot of the whole crowd. */
export interface CrowdSnapshot {
  readonly time: number;
  readonly agents: readonly CrowdAgentSnapshot[];
}

/** Options for the strict space-time planner. */
export interface SpaceTimePlanOptions {
  /** Agent radius for clearance filtering; defaults to 0. */
  radius?: number;
  /** Time at which the agent starts; defaults to 0. */
  startTime?: number;
  /** Maximum number of ticks to expand; defaults to 64. */
  maxTime?: number;
  /** Maximum expanded states; defaults to 10000. */
  maxExpansions?: number;
}

/** Result of a strict collision-free plan. */
export interface SpaceTimePlanResult {
  readonly found: boolean;
  readonly cells: readonly number[];
  readonly portals: readonly number[];
  readonly startTime: number;
  readonly endTime: number;
  readonly expansions: number;
  readonly reason?: "no-start" | "no-goal" | "clearance" | "unreachable" | "budget";
}

/** Input map accepted by the high-level solver. */
export type CrowdMapInput =
  | { readonly triangles: readonly NavmeshTriangleInput[] }
  | PSLGInput;

/** Options accepted by the high-level solver. */
export interface CrowdPathfindingSolverOptions extends CrowdSimulationOptions {
  navmesh?: NavmeshOptions;
  router?: RouterOptions;
}

/** Key type used internally by the indexed search heap. */
export interface SearchHeapKey {
  readonly f: number;
  readonly cell: number;
}

/** Options accepted by `IndexedBinaryHeap` for search keys. */
export type SearchHeapOptions = IndexedBinaryHeapOptions<SearchHeapKey>;
