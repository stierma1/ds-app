/** A geographic point `[longitude, latitude]` in degrees. */
export type RoutePoint = readonly [number, number];

/** Node identifier in a road network. */
export type NodeId = string | number;

/** Edge identifier in a road network. */
export type EdgeId = string | number;

/** Input node accepted by {@link Router}. */
export interface RoadNodeInput {
  readonly id: NodeId;
  /** Coordinate `[longitude, latitude]`; or supply `lon`/`lat` or `x`/`y`. */
  readonly point?: RoutePoint;
  readonly lon?: number;
  readonly lat?: number;
  readonly x?: number;
  readonly y?: number;
}

/** Normalized road-network node. */
export interface RoadNode {
  readonly id: NodeId;
  readonly point: RoutePoint;
  readonly index: number;
}

/** Input directed road edge. `travelTime` (or `time`/`weight`) is in seconds. */
export interface RoadEdgeInput {
  readonly id?: EdgeId;
  readonly from: NodeId;
  readonly to: NodeId;
  readonly travelTime?: number;
  readonly time?: number;
  readonly weight?: number;
  readonly name?: string;
  readonly speedLimit?: number;
}

/** Normalized directed road edge. */
export interface RoadEdge {
  readonly id: EdgeId;
  readonly index: number;
  readonly from: NodeId;
  readonly to: NodeId;
  readonly fromIndex: number;
  readonly toIndex: number;
  readonly travelTime: number;
  readonly name?: string;
  readonly speedLimit?: number;
}

/** A forbidden or penalized turn through `via` from one edge to another. */
export interface TurnRestrictionInput {
  readonly via: NodeId;
  readonly fromEdge: EdgeId;
  readonly toEdge: EdgeId;
  /** Defaults to `true` when `penalty` is absent. */
  readonly forbidden?: boolean;
  /** Extra travel time in seconds for an allowed, penalized turn. Defaults to `0`. */
  readonly penalty?: number;
}

/** Normalized turn restriction. */
export interface TurnRestriction {
  readonly via: NodeId;
  readonly fromEdge: EdgeId;
  readonly toEdge: EdgeId;
  readonly forbidden: boolean;
  readonly penalty: number;
}

/** Options accepted by {@link Router} / {@link RoutePlanner}. */
export interface RouterOptions {
  readonly nodes?: Iterable<RoadNodeInput>;
  readonly edges?: Iterable<RoadEdgeInput>;
  readonly turnRestrictions?: Iterable<TurnRestrictionInput>;
  /** Travel-time-weight graph is directed by default. */
  readonly directed?: boolean;
  /** Preprocessing to run after construction. */
  readonly preprocess?: RoutePreprocess;
  /** Number of ALT landmarks when preprocessing landmarks (default 8). */
  readonly landmarks?: number;
  /** Optional upper bound on speed in metres/second for great-circle A*. */
  readonly maxSpeed?: number;
  /** R-tree leaf capacity for edge snapping (default 8). */
  readonly spatialMaxEntries?: number;
}

/** Preprocessing modes supported by the router. */
export type RoutePreprocess =
  | "none"
  | "landmarks"
  | "landmark"
  | "alt"
  | "contraction-hierarchies"
  | "contraction-hierarchy"
  | "ch";

/** Query algorithms. */
export type RouteAlgorithm =
  | "auto"
  | "dijkstra"
  | "a-star"
  | "astar"
  | "bidirectional"
  | "alt"
  | "contraction-hierarchy"
  | "ch";

/** A route endpoint: a node id, a coordinate, or an explicit wrapper. */
export type RouteEndpoint =
  | NodeId
  | RoutePoint
  | { readonly node: NodeId }
  | { readonly point: RoutePoint };

/** Options for snapping a coordinate to the nearest edge. */
export interface SnapOptions {
  /** Maximum allowed snap distance in metres; farther points return `undefined`. */
  readonly maxDistance?: number;
}

/** Result of snapping a coordinate to an edge. */
export interface SnapResult {
  readonly edgeId: EdgeId;
  readonly edgeIndex: number;
  readonly from: NodeId;
  readonly to: NodeId;
  /** Fraction `0..1` along the edge from `from` to `to`. */
  readonly fraction: number;
  /** Nearest point on the edge. */
  readonly point: RoutePoint;
  /** Distance from the query point to `point`, in metres. */
  readonly distance: number;
  /** Full edge travel time in seconds. */
  readonly travelTime: number;
}

/** Options accepted by {@link Router.route}. */
export interface RouteOptions {
  /** Route algorithm; `"auto"` picks CH, then ALT, then Dijkstra. */
  readonly algorithm?: RouteAlgorithm;
  /** Maximum snap distance from each endpoint to an edge, in metres. */
  readonly maxSnapDistance?: number;
  /** Optional upper bound on speed in metres/second for great-circle A*. */
  readonly maxSpeed?: number;
}

/** Statistics reported for one query. */
export interface RouteStats {
  readonly algorithm: Exclude<RouteAlgorithm, "auto" | "astar" | "ch">;
  readonly settled: number;
  readonly relaxed: number;
  readonly pushed: number;
  readonly maxQueueSize: number;
  readonly shortcutsUsed?: number;
}

/** One traversed road edge (or fractional part of an edge) on a route. */
export interface RouteStep {
  readonly edgeId: EdgeId;
  readonly from: NodeId;
  readonly to: NodeId;
  /** Travel time actually spent on this edge portion, in seconds. */
  readonly travelTime: number;
  /** Full travel time of the underlying edge, in seconds. */
  readonly fullTravelTime: number;
  /** Fraction along the edge where this step starts. */
  readonly entryFraction: number;
  /** Fraction along the edge where this step ends. */
  readonly exitFraction: number;
  /** Turn penalty paid to enter this edge from the previous edge, in seconds. */
  readonly turnPenalty: number;
  /** Straight segment endpoints of the traversed portion. */
  readonly geometry: readonly [RoutePoint, RoutePoint];
}

/** Result of a point-to-point route query. */
export interface RouteResult {
  readonly found: boolean;
  /** Total travel time in seconds, including partial endpoint edges and turn penalties. */
  readonly travelTime: number;
  /** Geographic length of the route geometry in metres. */
  readonly distance: number;
  /** Coordinate sequence along the route, starting and ending at the snapped endpoints. */
  readonly geometry: RoutePoint[];
  /** Network node ids traversed, from the first edge tail to the last edge head. */
  readonly path: NodeId[];
  /** Edge-level route steps in travel order. */
  readonly steps: RouteStep[];
  readonly snappedStart: SnapResult | null;
  readonly snappedEnd: SnapResult | null;
  readonly algorithm: Exclude<RouteAlgorithm, "auto" | "astar" | "ch">;
  readonly stats: RouteStats;
}

/** Options accepted by {@link Router.isochrone}. */
export interface IsochroneOptions {
  readonly algorithm?: RouteAlgorithm;
  readonly maxSnapDistance?: number;
  readonly maxSpeed?: number;
}

/** Result of an isochrone query. */
export interface IsochroneResult {
  readonly origin: RoutePoint;
  readonly snapped: SnapResult;
  /** Travel-time budget in seconds. */
  readonly budget: number;
  /** Node ids reachable within the budget, ordered by travel time then id. */
  readonly nodes: NodeId[];
  /** Edge ids reachable within the budget, ordered by first discovery. */
  readonly edges: EdgeId[];
  /** Reachable nodes whose every outgoing edge exceeds the budget (coordinates). */
  readonly frontier: RoutePoint[];
  /** Convex-hull ring of the reachable coordinates (closed when non-empty). */
  readonly polygon: RoutePoint[];
  /** Alias for `polygon`. */
  readonly geometry: RoutePoint[];
  /** Travel time in seconds to each reachable node. */
  readonly travelTimes: ReadonlyMap<NodeId, number>;
  readonly settled: number;
}

/** A single landmark table row. */
export interface LandmarkInfo {
  readonly vertex: number;
  readonly vertexId: NodeId | EdgeId;
  readonly point: RoutePoint;
  readonly fromDistances: Float64Array;
  readonly toDistances: Float64Array;
}

/** Statistics for contraction-hierarchy preprocessing. */
export interface ContractionHierarchyStats {
  readonly vertices: number;
  readonly baseArcs: number;
  readonly shortcuts: number;
  readonly preprocessingMs: number;
}

/** Options for ALT landmark preprocessing. */
export interface LandmarkOptions {
  readonly landmarks?: number;
  readonly count?: number;
}

/** Options for OSM conversion. */
export interface OsmImportOptions extends RouterOptions {
  /** Maximum speed used for missing maxspeed tags, in km/h (default 50). */
  readonly defaultSpeedKph?: number;
  /** Default one-way assumption when a way has no oneway tag. */
  readonly defaultOneWay?: boolean;
}
