import { AdjacencyList, CSR } from "../../graphs/index.ts";
import type { Edge } from "../../graphs/index.ts";
import { RTree } from "../../r-trees/index.ts";
import {
  greatCircleDistance,
  normalizePoint,
  projectPointToSegment,
  segmentBounds,
} from "./geometry.ts";
import type {
  EdgeId,
  NodeId,
  RoadEdge,
  RoadEdgeInput,
  RoadNode,
  RoadNodeInput,
  RoutePoint,
  SnapOptions,
  SnapResult,
  TurnRestriction,
  TurnRestrictionInput,
} from "./types.ts";

/** Edge payload carried by the Part 3 CSR representation. */
export interface RoadEdgeData {
  readonly edgeIndex: number;
}

function assertId(value: unknown, name: string): asserts value is NodeId {
  if (typeof value === "string") {
    if (value.length === 0) {
      throw new TypeError(`${name} must be a non-empty string or a finite number`);
    }
    return;
  }
  if (typeof value === "number" && Number.isFinite(value)) {
    return;
  }
  throw new TypeError(`${name} must be a non-empty string or a finite number`);
}

function readTravelTime(edge: RoadEdgeInput, index: number): number {
  const value = edge.travelTime ?? edge.time ?? edge.weight;
  if (typeof value !== "number" || !Number.isFinite(value) || value < 0) {
    throw new RangeError(`edges[${index}].travelTime must be a finite non-negative number`);
  }
  return Object.is(value, -0) ? 0 : value;
}

function readNodePoint(node: RoadNodeInput, index: number): RoutePoint {
  if (node.point !== undefined) {
    return normalizePoint(node.point, `nodes[${index}].point`);
  }
  if (node.lon !== undefined || node.lat !== undefined) {
    return normalizePoint([node.lon, node.lat], `nodes[${index}]`);
  }
  if (node.x !== undefined || node.y !== undefined) {
    return normalizePoint([node.x, node.y], `nodes[${index}]`);
  }
  throw new TypeError(`nodes[${index}] must supply point, lon/lat, or x/y`);
}

/** One compact adjacency view used by every search algorithm. */
export interface GraphView {
  /** `"node"` uses network nodes; `"edge"` is the line graph for turn restrictions. */
  readonly mode: "node" | "edge";
  readonly n: number;
  readonly arcCount: number;
  readonly outOffsets: Int32Array;
  readonly outTargets: Int32Array;
  readonly outWeights: Float64Array;
  readonly outOrigEdge: Int32Array;
  readonly inOffsets: Int32Array;
  readonly inSources: Int32Array;
  readonly inWeights: Float64Array;
  readonly inOrigEdge: Int32Array;
  readonly inArc: Int32Array;
  /** Search-vertex index -> network node index (node mode) or edge index (edge mode). */
  readonly originalOfState: Int32Array;
}

interface TempArc {
  readonly from: number;
  readonly to: number;
  readonly weight: number;
  readonly origEdge: number;
}

function buildGraphView(
  mode: "node" | "edge",
  n: number,
  arcs: readonly TempArc[],
): GraphView {
  const outCounts = new Int32Array(n);
  const inCounts = new Int32Array(n);
  for (const arc of arcs) {
    outCounts[arc.from]++;
    inCounts[arc.to]++;
  }
  const outOffsets = new Int32Array(n + 1);
  const inOffsets = new Int32Array(n + 1);
  for (let index = 0; index < n; index++) {
    outOffsets[index + 1] = outOffsets[index] + outCounts[index];
    inOffsets[index + 1] = inOffsets[index] + inCounts[index];
  }
  const arcCount = arcs.length;
  const outTargets = new Int32Array(arcCount);
  const outWeights = new Float64Array(arcCount);
  const outOrigEdge = new Int32Array(arcCount);
  const inSources = new Int32Array(arcCount);
  const inWeights = new Float64Array(arcCount);
  const inOrigEdge = new Int32Array(arcCount);
  const inArc = new Int32Array(arcCount);
  const outCursor = outOffsets.slice(0, n);
  const inCursor = inOffsets.slice(0, n);
  for (const arc of arcs) {
    const slot = outCursor[arc.from]++;
    outTargets[slot] = arc.to;
    outWeights[slot] = arc.weight;
    outOrigEdge[slot] = arc.origEdge;
    const incoming = inCursor[arc.to]++;
    inSources[incoming] = arc.from;
    inWeights[incoming] = arc.weight;
    inOrigEdge[incoming] = arc.origEdge;
    inArc[incoming] = slot;
  }
  const originalOfState = new Int32Array(n);
  for (let index = 0; index < n; index++) {
    originalOfState[index] = index;
  }
  return {
    mode,
    n,
    arcCount,
    outOffsets,
    outTargets,
    outWeights,
    outOrigEdge,
    inOffsets,
    inSources,
    inWeights,
    inOrigEdge,
    inArc,
    originalOfState,
  };
}

/** Normalized road network with CSR traversal, turn rules, and an R-tree snap index. */
export class RoadNetwork {
  readonly directed: boolean;
  readonly nodes: readonly RoadNode[];
  readonly edges: readonly RoadEdge[];
  readonly nodeIndex: ReadonlyMap<NodeId, number>;
  readonly edgeIndex: ReadonlyMap<EdgeId, number>;
  readonly outgoing: readonly (readonly number[])[];
  readonly incoming: readonly (readonly number[])[];
  readonly reverseEdge: Int32Array;
  readonly restrictions: readonly TurnRestriction[];
  readonly hasTurnRestrictions: boolean;
  readonly csr: CSR<unknown, RoadEdgeData>;
  readonly nodeView: GraphView;
  readonly edgeView: GraphView | null;
  readonly rtree: RTree<number>;
  readonly maxSpeedBound: number;
  readonly maxEdgeTravelTime: number;
  private readonly csrEdgeCount: number;
  private readonly turnRules: ReadonlyMap<string, { readonly forbidden: boolean; readonly penalty: number }>;

  constructor(
    nodesInput: Iterable<RoadNodeInput>,
    edgesInput: Iterable<RoadEdgeInput>,
    options: {
      readonly directed?: boolean;
      readonly turnRestrictions?: Iterable<TurnRestrictionInput>;
      readonly spatialMaxEntries?: number;
    } = {},
  ) {
    this.directed = options.directed !== false;
    const nodes: RoadNode[] = [];
    const nodeIndex = new Map<NodeId, number>();
    let nodeCount = 0;
    for (const input of nodesInput) {
      if (input === null || typeof input !== "object" || Array.isArray(input)) {
        throw new TypeError(`nodes[${nodeCount}] must be an object`);
      }
      assertId(input.id, `nodes[${nodeCount}].id`);
      const id = input.id;
      if (nodeIndex.has(id)) {
        throw new RangeError(`duplicate node id ${String(id)}`);
      }
      const point = readNodePoint(input, nodeCount);
      nodeIndex.set(id, nodeCount);
      nodes.push({ id, point, index: nodeCount });
      nodeCount++;
    }
    this.nodes = nodes;
    this.nodeIndex = nodeIndex;

    const edges: RoadEdge[] = [];
    const edgeIndex = new Map<EdgeId, number>();
    const usedIds = new Set<EdgeId>();
    const rawEdges = [...edgesInput];
    let edgeCursor = 0;
    const uniqueEdgeId = (preferred: EdgeId | undefined, index: number): EdgeId => {
      if (preferred !== undefined) {
        assertId(preferred, `edges[${index}].id`);
        if (usedIds.has(preferred)) {
          throw new RangeError(`duplicate edge id ${String(preferred)}`);
        }
        usedIds.add(preferred);
        return preferred;
      }
      let candidate: EdgeId = index;
      if (usedIds.has(candidate)) {
        let suffix = 0;
        do {
          candidate = `edge:${index}:${suffix++}`;
        } while (usedIds.has(candidate));
      }
      usedIds.add(candidate);
      return candidate;
    };
    const appendEdge = (
      id: EdgeId,
      fromIndex: number,
      toIndex: number,
      travelTime: number,
      name: string | undefined,
      speedLimit: number | undefined,
    ): void => {
      const edge: RoadEdge = {
        id,
        index: edgeCursor,
        from: nodes[fromIndex].id,
        to: nodes[toIndex].id,
        fromIndex,
        toIndex,
        travelTime,
        ...(name === undefined ? {} : { name }),
        ...(speedLimit === undefined ? {} : { speedLimit }),
      };
      edgeIndex.set(id, edgeCursor);
      edges.push(edge);
      edgeCursor++;
    };
    for (let index = 0; index < rawEdges.length; index++) {
      const input = rawEdges[index] as RoadEdgeInput;
      if (input === null || typeof input !== "object" || Array.isArray(input)) {
        throw new TypeError(`edges[${index}] must be an object`);
      }
      assertId(input.from, `edges[${index}].from`);
      assertId(input.to, `edges[${index}].to`);
      const fromIndex = nodeIndex.get(input.from);
      const toIndex = nodeIndex.get(input.to);
      if (fromIndex === undefined) {
        throw new RangeError(`edges[${index}].from references unknown node ${String(input.from)}`);
      }
      if (toIndex === undefined) {
        throw new RangeError(`edges[${index}].to references unknown node ${String(input.to)}`);
      }
      const travelTime = readTravelTime(input, index);
      if (input.speedLimit !== undefined) {
        if (
          typeof input.speedLimit !== "number" ||
          !Number.isFinite(input.speedLimit) ||
          input.speedLimit < 0
        ) {
          throw new RangeError(`edges[${index}].speedLimit must be non-negative`);
        }
      }
      const id = uniqueEdgeId(input.id, index);
      appendEdge(id, fromIndex, toIndex, travelTime, input.name, input.speedLimit);
      if (!this.directed) {
        const reverseBase = typeof id === "string" ? `${id}#reverse` : `edge:${index}:reverse`;
        let reverseId: EdgeId = reverseBase;
        let suffix = 0;
        while (usedIds.has(reverseId)) {
          reverseId = `${reverseBase}:${suffix++}`;
        }
        usedIds.add(reverseId);
        appendEdge(reverseId, toIndex, fromIndex, travelTime, input.name, input.speedLimit);
      }
    }
    this.edges = edges;
    this.edgeIndex = edgeIndex;

    const outgoing: number[][] = Array.from({ length: nodeCount }, () => []);
    const incoming: number[][] = Array.from({ length: nodeCount }, () => []);
    for (const edge of edges) {
      outgoing[edge.fromIndex].push(edge.index);
      incoming[edge.toIndex].push(edge.index);
    }
    this.outgoing = outgoing;
    this.incoming = incoming;

    const reverseEdge = new Int32Array(edges.length);
    reverseEdge.fill(-1);
    const bestByPair = new Map<string, number>();
    for (const edge of edges) {
      const key = `${edge.fromIndex},${edge.toIndex}`;
      const existing = bestByPair.get(key);
      if (
        existing === undefined ||
        edge.travelTime < edges[existing].travelTime ||
        (edge.travelTime === edges[existing].travelTime && edge.index < existing)
      ) {
        bestByPair.set(key, edge.index);
      }
    }
    for (const edge of edges) {
      const reverse = bestByPair.get(`${edge.toIndex},${edge.fromIndex}`);
      if (reverse !== undefined && reverse !== edge.index) {
        reverseEdge[edge.index] = reverse;
      }
    }
    this.reverseEdge = reverseEdge;

    const restrictionList: TurnRestriction[] = [];
    const turnRules = new Map<string, { forbidden: boolean; penalty: number }>();
    const rawRestrictions = options.turnRestrictions === undefined
      ? []
      : [...options.turnRestrictions];
    for (let index = 0; index < rawRestrictions.length; index++) {
      const input = rawRestrictions[index] as TurnRestrictionInput;
      if (input === null || typeof input !== "object" || Array.isArray(input)) {
        throw new TypeError(`turnRestrictions[${index}] must be an object`);
      }
      assertId(input.via, `turnRestrictions[${index}].via`);
      assertId(input.fromEdge, `turnRestrictions[${index}].fromEdge`);
      assertId(input.toEdge, `turnRestrictions[${index}].toEdge`);
      const viaIndex = nodeIndex.get(input.via);
      if (viaIndex === undefined) {
        throw new RangeError(`turnRestrictions[${index}].via references unknown node ${String(input.via)}`);
      }
      const fromEdgeIndex = edgeIndex.get(input.fromEdge);
      if (fromEdgeIndex === undefined) {
        throw new RangeError(`turnRestrictions[${index}].fromEdge references unknown edge ${String(input.fromEdge)}`);
      }
      const toEdgeIndex = edgeIndex.get(input.toEdge);
      if (toEdgeIndex === undefined) {
        throw new RangeError(`turnRestrictions[${index}].toEdge references unknown edge ${String(input.toEdge)}`);
      }
      const fromEdge = edges[fromEdgeIndex];
      const toEdge = edges[toEdgeIndex];
      if (fromEdge.toIndex !== viaIndex) {
        throw new RangeError(`turnRestrictions[${index}].fromEdge does not end at via`);
      }
      if (toEdge.fromIndex !== viaIndex) {
        throw new RangeError(`turnRestrictions[${index}].toEdge does not start at via`);
      }
      const penalty = input.penalty ?? 0;
      if (typeof penalty !== "number" || !Number.isFinite(penalty) || penalty < 0) {
        throw new RangeError(`turnRestrictions[${index}].penalty must be non-negative`);
      }
      if (input.forbidden !== undefined && typeof input.forbidden !== "boolean") {
        throw new TypeError(`turnRestrictions[${index}].forbidden must be a boolean`);
      }
      const forbidden = input.forbidden === true || (input.forbidden === undefined && input.penalty === undefined);
      const restriction: TurnRestriction = {
        via: input.via,
        fromEdge: input.fromEdge,
        toEdge: input.toEdge,
        forbidden,
        penalty,
      };
      restrictionList.push(restriction);
      const key = `${fromEdgeIndex},${toEdgeIndex}`;
      const existing = turnRules.get(key);
      if (existing === undefined) {
        turnRules.set(key, { forbidden, penalty });
      } else {
        turnRules.set(key, {
          forbidden: existing.forbidden || forbidden,
          penalty: existing.penalty + penalty,
        });
      }
    }
    this.restrictions = restrictionList;
    this.turnRules = turnRules;
    let hasRestrictions = false;
    for (const rule of turnRules.values()) {
      if (rule.forbidden || rule.penalty > 0) {
        hasRestrictions = true;
        break;
      }
    }
    this.hasTurnRestrictions = hasRestrictions;

    const list = new AdjacencyList<unknown, RoadEdgeData>(true);
    for (const node of nodes) {
      list.addVertex(node.id);
    }
    // The Part 3 Graph contract stores one edge per ordered pair. Keep the fastest
    // representative per pair in the CSR view; parallel road edges remain in the
    // normalized edge table and in the search graph.
    const csrByPair = new Map<string, RoadEdge>();
    for (const edge of edges) {
      const key = `${String(edge.from)}:${String(edge.to)}`;
      const existing = csrByPair.get(key);
      if (
        existing === undefined ||
        edge.travelTime < existing.travelTime ||
        (edge.travelTime === existing.travelTime && edge.index < existing.index)
      ) {
        csrByPair.set(key, edge);
      }
    }
    for (const edge of csrByPair.values()) {
      list.addEdge(edge.from, edge.to, edge.travelTime, {
        edgeIndex: edge.index,
      });
    }
    this.csr = CSR.from(list);
    this.csrEdgeCount = csrByPair.size;

    const nodeArcs: TempArc[] = edges.map((edge) => ({
      from: edge.fromIndex,
      to: edge.toIndex,
      weight: edge.travelTime,
      origEdge: edge.index,
    }));
    this.nodeView = buildGraphView("node", nodeCount, nodeArcs);

    let edgeView: GraphView | null = null;
    if (hasRestrictions) {
      const edgeArcs: TempArc[] = [];
      for (const fromEdge of edges) {
        const via = fromEdge.toIndex;
        const optionsFrom = outgoing[via];
        for (const toEdgeIndex of optionsFrom) {
          const rule = turnRules.get(`${fromEdge.index},${toEdgeIndex}`);
          if (rule?.forbidden) {
            continue;
          }
          const toEdge = edges[toEdgeIndex];
          const penalty = rule?.penalty ?? 0;
          edgeArcs.push({
            from: fromEdge.index,
            to: toEdgeIndex,
            weight: penalty + toEdge.travelTime,
            origEdge: toEdgeIndex,
          });
        }
      }
      edgeView = buildGraphView("edge", edges.length, edgeArcs);
    }
    this.edgeView = edgeView;

    let maxSpeedBound = 0;
    let maxEdgeTravelTime = 0;
    let zeroTimePositiveLength = false;
    for (const edge of edges) {
      if (edge.travelTime > maxEdgeTravelTime) {
        maxEdgeTravelTime = edge.travelTime;
      }
      const a = nodes[edge.fromIndex].point;
      const b = nodes[edge.toIndex].point;
      const length = greatCircleDistance(a, b);
      if (length > 0) {
        if (edge.travelTime === 0) {
          zeroTimePositiveLength = true;
        } else {
          const speed = length / edge.travelTime;
          if (speed > maxSpeedBound) {
            maxSpeedBound = speed;
          }
        }
      }
    }
    this.maxSpeedBound = zeroTimePositiveLength ? Infinity : maxSpeedBound;
    this.maxEdgeTravelTime = maxEdgeTravelTime;

    const rtree = new RTree<number>({
      dimensions: 2,
      maxEntries: options.spatialMaxEntries ?? 8,
      split: "rstar",
    });
    const entries: Array<readonly [ReturnType<typeof segmentBounds>, number]> = [];
    for (const edge of edges) {
      const a = nodes[edge.fromIndex].point;
      const b = nodes[edge.toIndex].point;
      entries.push([segmentBounds(a, b), edge.index]);
    }
    rtree.bulkLoad(entries);
    this.rtree = rtree;
  }

  /** O(1): endpoints and coordinates of an edge. */
  edgePoints(edge: RoadEdge): readonly [RoutePoint, RoutePoint] {
    return [
      this.nodes[edge.fromIndex].point,
      this.nodes[edge.toIndex].point,
    ];
  }

  /** O(1): forbidden returns `Infinity`; otherwise the turn penalty in seconds. */
  turnPenalty(fromEdgeIndex: number, toEdgeIndex: number): number {
    const rule = this.turnRules.get(`${fromEdgeIndex},${toEdgeIndex}`);
    if (rule === undefined) {
      return 0;
    }
    return rule.forbidden ? Infinity : rule.penalty;
  }

  /** The active graph view: line graph when turn restrictions exist, otherwise node graph. */
  get searchView(): GraphView {
    return this.edgeView ?? this.nodeView;
  }

  /**
   * O((log n + candidates) * projection): snaps `point` to the nearest road segment.
   * Returns `undefined` when the network has no edges or when `maxDistance` is exceeded.
   */
  snap(pointInput: RoutePoint, options: SnapOptions = {}): SnapResult | undefined {
    const point = normalizePoint(pointInput, "point");
    if (options.maxDistance !== undefined) {
      if (
        typeof options.maxDistance !== "number" ||
        !Number.isFinite(options.maxDistance) ||
        options.maxDistance < 0
      ) {
        throw new RangeError("maxDistance must be a finite non-negative number");
      }
    }
    const total = this.edges.length;
    if (total === 0) {
      return undefined;
    }
    let bestEdge = -1;
    let bestFraction = 0;
    let bestPoint: RoutePoint = point;
    let bestDistance = Number.POSITIVE_INFINITY;
    const consider = (edgeIndex: number): void => {
      const edge = this.edges[edgeIndex];
      const [a, b] = this.edgePoints(edge);
      const projection = projectPointToSegment(point, a, b);
      if (
        projection.distance < bestDistance ||
        (projection.distance === bestDistance && edge.index < bestEdge)
      ) {
        bestDistance = projection.distance;
        bestEdge = edge.index;
        bestFraction = projection.fraction;
        bestPoint = projection.point;
      }
    };
    // Seed with a small box-nearest batch, then collect every box whose box
    // distance is at most that exact distance. Any segment that could improve
    // the answer has box distance <= its segment distance <= the seed best.
    const initial = this.rtree.nearest(point, Math.min(8, total));
    for (const candidate of initial) {
      consider(candidate.value);
    }
    if (bestEdge >= 0 && bestDistance > 0) {
      for (const candidate of this.rtree.range(point, bestDistance)) {
        consider(candidate.value);
      }
    } else if (bestEdge >= 0) {
      for (const candidate of this.rtree.range(point, 0)) {
        consider(candidate.value);
      }
    }
    if (bestEdge < 0) {
      return undefined;
    }
    if (options.maxDistance !== undefined && bestDistance > options.maxDistance) {
      return undefined;
    }
    const edge = this.edges[bestEdge];
    return {
      edgeId: edge.id,
      edgeIndex: edge.index,
      from: edge.from,
      to: edge.to,
      fraction: bestFraction,
      point: bestPoint,
      distance: bestDistance,
      travelTime: edge.travelTime,
    };
  }

  /** O(E log E): validates the CSR graph, edge tables, and snap index. */
  validate(): true | string {
    if (this.nodes.length !== this.nodeIndex.size) {
      return "node index size mismatch";
    }
    if (this.edges.length !== this.edgeIndex.size) {
      return "edge index size mismatch";
    }
    if (this.csr.order !== this.nodes.length) {
      return "CSR order mismatch";
    }
    if (this.csr.size !== this.csrEdgeCount) {
      return "CSR size mismatch";
    }
    for (let index = 0; index < this.nodes.length; index++) {
      const node = this.nodes[index];
      if (node.index !== index || this.nodeIndex.get(node.id) !== index) {
        return `node ${index} index mismatch`;
      }
    }
    for (let index = 0; index < this.edges.length; index++) {
      const edge = this.edges[index];
      if (edge.index !== index || this.edgeIndex.get(edge.id) !== index) {
        return `edge ${index} index mismatch`;
      }
      if (!Number.isFinite(edge.travelTime) || edge.travelTime < 0) {
        return `edge ${index} has invalid travel time`;
      }
      const fromNode = this.nodes[edge.fromIndex];
      const toNode = this.nodes[edge.toIndex];
      if (fromNode === undefined || toNode === undefined) {
        return `edge ${index} references missing node`;
      }
      if (fromNode.id !== edge.from || toNode.id !== edge.to) {
        return `edge ${index} endpoint id mismatch`;
      }
    }
    if (this.rtree.size !== this.edges.length) {
      return "snap index size mismatch";
    }
    const csrStatus = this.csr.validate();
    if (csrStatus !== true) {
      return `CSR invalid: ${csrStatus}`;
    }
    return true;
  }
}

/** Normalizes OSM-like numeric/string ids for external callers. */
export function readNodeId(value: unknown, name: string): NodeId {
  assertId(value, name);
  return value;
}

/** O(1): bounds of an edge for spatial queries. */
export function edgeBounds(
  network: RoadNetwork,
  edge: RoadEdge,
): { readonly min: RoutePoint; readonly max: RoutePoint } {
  const [a, b] = network.edgePoints(edge);
  return segmentBounds(a, b);
}

export type { Edge as GraphEdge, EdgeId, NodeId };
