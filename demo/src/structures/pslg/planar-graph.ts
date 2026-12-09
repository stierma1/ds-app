/**
 * PHASE 6 — PlanarGraph adapter (DCEL).
 *
 * The drawing reads the REAL doubly connected edge list: `_vertices`, `_halfEdges` and `_faces`
 * are TypeScript-`private` but reachable at runtime, so every dot, arrow and tinted face comes
 * from the live topology. If a future refactor hides those fields the view degrades to an
 * explicit empty state instead of inventing a subdivision.
 *
 * Teaching point: an undirected edge is TWO half-edges (`e`, `e ^ 1`) with `twin`/`next`/`prev`.
 * The inspector card (`inspect(e)`) prints that local neighbourhood, and the view highlights the
 * inspected half-edge.
 */
import { PlanarGraph } from "@ds/pslg/index.ts";
import type { FaceId, HalfEdgeId, VertexId } from "@ds/pslg/index.ts";
import { arg, defineStructure, optArg } from "../../registry/types.ts";
import type { MethodDescriptor, ParamDescriptor } from "../../registry/types.ts";
import { haloText, round, svgEl, theme } from "../../viz/index.ts";
import {
  computeDomain,
  createSpatialChart,
  drawScatter,
  renderSpatialEmpty,
} from "../spatial/spatial-viz.ts";
import type { Pt, SpatialChart } from "../spatial/spatial-viz.ts";

/* -------------------------------------------------------------------------- */
/* Access to the live DCEL                                                     */
/* -------------------------------------------------------------------------- */

interface VertexView {
  x: number;
  y: number;
  active: boolean;
  halfEdge: number;
}

interface HalfEdgeView {
  origin: number;
  twin: number;
  next: number;
  prev: number;
  face: number;
  active: boolean;
}

interface FaceView {
  id: number;
  outer: boolean;
  cycles: number[];
  outerCycle: number;
  holes: number[];
  ring: Array<[number, number]>;
  holeRings: Array<Array<[number, number]>>;
  area: number;
}

interface GraphInternals {
  vertices: VertexView[];
  halfEdges: HalfEdgeView[];
  faces: FaceView[];
}

/** Read the live records, validating their shape before use. */
function internalsOf(graph: PlanarGraph): GraphInternals | null {
  const view = graph as unknown as {
    _vertices?: VertexView[];
    _halfEdges?: HalfEdgeView[];
    _faces?: FaceView[];
  };
  if (!Array.isArray(view._vertices) || !Array.isArray(view._halfEdges) || !Array.isArray(view._faces)) {
    return null;
  }
  return { vertices: view._vertices, halfEdges: view._halfEdges, faces: view._faces };
}

function activeVertices(graph: PlanarGraph): Array<{ id: VertexId; x: number; y: number }> {
  const internals = internalsOf(graph);
  if (internals === null) return [];
  return internals.vertices
    .map((vertex, id) => ({ id, x: vertex.x, y: vertex.y, active: vertex.active }))
    .filter((vertex) => vertex.active)
    .map(({ id, x, y }) => ({ id, x, y }));
}

function activeHalfEdges(graph: PlanarGraph): HalfEdgeId[] {
  const internals = internalsOf(graph);
  if (internals === null) return [];
  const result: HalfEdgeId[] = [];
  internals.halfEdges.forEach((edge, id) => {
    if (edge.active) result.push(id);
  });
  return result;
}

/* -------------------------------------------------------------------------- */
/* Last-operation memory (per live instance)                                   */
/* -------------------------------------------------------------------------- */

interface LastOperation {
  label: string;
  face?: FaceId;
  point?: Pt;
  /** Vertex-pair keys of the diagonals `triangulate()` added. */
  diagonals?: string[];
  /** Half-edge the inspector should highlight. */
  inspected?: HalfEdgeId;
}

const lastOps = new WeakMap<object, LastOperation>();

function remember(graph: object, op: LastOperation | undefined): void {
  if (op === undefined) lastOps.delete(graph);
  else lastOps.set(graph, op);
}

function recall(graph: object): LastOperation | undefined {
  return lastOps.get(graph);
}

/* -------------------------------------------------------------------------- */
/* Seeded subdivision                                                          */
/* -------------------------------------------------------------------------- */

/**
 * Six vertices, nine edges, four bounded faces: a square `A-B-C-D` with a lower triangle
 * `A-B-F`, an upper quadrilateral `A-F-E-D`, a top triangle `D-E-C` and a right quadrilateral
 * `E-C-B-F`. Every face is convex enough to tint, and the outer face stays unfilled.
 */
const SEED_VERTICES: ReadonlyArray<readonly [number, number]> = [
  [1, 1], // A
  [9, 1], // B
  [9, 9], // C
  [1, 9], // D
  [5, 2], // F (lower centre)
  [5, 6], // E (upper centre)
];

const SEED_EDGES: ReadonlyArray<readonly [number, number]> = [
  [0, 1],
  [1, 2],
  [2, 3],
  [3, 0],
  [0, 4],
  [4, 1],
  [4, 5],
  [5, 3],
  [5, 2],
];

const FACE_TINTS: readonly string[] = [
  theme.accent,
  theme.good,
  theme.hot,
  "#9b8cff",
  theme.bad,
  "#2dd4bf",
];

function tintForFace(face: FaceId): string {
  return FACE_TINTS[face % FACE_TINTS.length] as string;
}

/** `x1,y1|x2,y2` with the endpoints sorted, so an undirected edge has one key. */
function edgeKey(a: Pt, b: Pt): string {
  const [first, second] = a.x < b.x || (a.x === b.x && a.y <= b.y) ? [a, b] : [b, a];
  return `${first.x},${first.y}|${second.x},${second.y}`;
}

function seedGraph(): PlanarGraph {
  const graph = new PlanarGraph();
  for (const [x, y] of SEED_VERTICES) graph.addVertex(x, y);
  for (const [u, v] of SEED_EDGES) graph.addEdge(u, v);
  return graph;
}

function edgesOf(graph: PlanarGraph): Array<[Pt, Pt]> {
  const internals = internalsOf(graph);
  if (internals === null) return [];
  const result: Array<[Pt, Pt]> = [];
  for (const halfEdge of activeHalfEdges(graph)) {
    if (halfEdge % 2 !== 0) continue; // one half-edge per undirected edge
    const edge = internals.halfEdges[halfEdge] as HalfEdgeView;
    const twin = internals.halfEdges[edge.twin] as HalfEdgeView;
    const from = internals.vertices[edge.origin] as VertexView;
    const to = internals.vertices[twin.origin] as VertexView;
    result.push([{ x: from.x, y: from.y }, { x: to.x, y: to.y }]);
  }
  return result;
}

/** Edge keys present in `after` but not in `before` — the diagonals triangulation added. */
function addedEdgeKeys(before: PlanarGraph, after: PlanarGraph): string[] {
  const seen = new Set(edgesOf(before).map(([a, b]) => edgeKey(a, b)));
  return edgesOf(after)
    .map(([a, b]) => edgeKey(a, b))
    .filter((key) => !seen.has(key));
}

/* -------------------------------------------------------------------------- */
/* Parameter parsing                                                           */
/* -------------------------------------------------------------------------- */

const vertexParam = (name: string, description: string): ParamDescriptor => ({
  name,
  type: "VertexId",
  required: true,
  kind: "integer",
  placeholder: "0",
  description,
});

const halfEdgeParam = (name: string, description: string): ParamDescriptor => ({
  name,
  type: "HalfEdgeId",
  required: true,
  kind: "integer",
  placeholder: "0",
  description,
});

const pointParam = (name: string, description: string): ParamDescriptor => ({
  name,
  type: "Point (x, y)",
  required: true,
  kind: "string",
  placeholder: "[4, 4]",
  description,
  parse: (raw) => parseXY(raw, name),
});

function parseXY(raw: unknown, name: string): [number, number] {
  const text = String(raw).trim();
  let values: unknown = text;
  if (text.startsWith("[") || text.startsWith("{")) {
    try {
      values = JSON.parse(text);
    } catch {
      throw new TypeError(`${name} must be a point such as [4, 4] or {"x": 4, "y": 4}`);
    }
  }
  if (Array.isArray(values) && values.length === 2) {
    const [x, y] = values.map(Number);
    if (Number.isFinite(x) && Number.isFinite(y)) return [x as number, y as number];
  }
  if (typeof values === "object" && values !== null) {
    const record = values as { x?: unknown; y?: unknown };
    const x = Number(record.x);
    const y = Number(record.y);
    if (Number.isFinite(x) && Number.isFinite(y)) return [x, y];
  }
  const parts = text.split(/[,\s]+/).filter((part) => part.length > 0);
  if (parts.length === 2 && parts.every((part) => Number.isFinite(Number(part)))) {
    return [Number(parts[0]), Number(parts[1])];
  }
  throw new TypeError(`${name} must be a point such as [4, 4] or {"x": 4, "y": 4}`);
}

/** `{ vertices: [[x, y], ...], edges: [[u, v], ...] }` — a second graph for `overlay`. */
function buildFromSpec(raw: unknown): PlanarGraph {
  const text = String(raw).trim();
  let value: unknown = text;
  if (text.startsWith("{") || text.startsWith("[")) {
    try {
      value = JSON.parse(text);
    } catch {
      throw new TypeError('other must be JSON: {"vertices": [[x, y], ...], "edges": [[u, v], ...]}');
    }
  }
  if (Array.isArray(value)) value = { vertices: value, edges: [] };
  if (typeof value !== "object" || value === null) {
    throw new TypeError('other must be JSON: {"vertices": [[x, y], ...], "edges": [[u, v], ...]}');
  }
  const spec = value as { vertices?: unknown; edges?: unknown };
  if (!Array.isArray(spec.vertices)) {
    throw new TypeError("other.vertices must be an array of [x, y] points");
  }
  const graph = new PlanarGraph();
  const ids: VertexId[] = spec.vertices.map((vertex, index) => {
    const [x, y] = parseXY(vertex, `other.vertices[${index}]`);
    return graph.addVertex(x, y);
  });
  if (spec.edges !== undefined) {
    if (!Array.isArray(spec.edges)) throw new TypeError("other.edges must be an array of [u, v] pairs");
    for (const pair of spec.edges) {
      if (!Array.isArray(pair) || pair.length !== 2) {
        throw new TypeError("other.edges entries must be [u, v] pairs of vertex indices");
      }
      const u = ids[Number(pair[0])];
      const v = ids[Number(pair[1])];
      if (u === undefined || v === undefined) {
        throw new RangeError(`other.edges references a vertex index outside 0..${ids.length - 1}`);
      }
      graph.addEdge(u, v);
    }
  }
  return graph;
}

/* -------------------------------------------------------------------------- */
/* Drawing                                                                     */
/* -------------------------------------------------------------------------- */

function drawFace(chart: SpatialChart, ring: Array<[number, number]>, color: string, opacity: number): void {
  if (ring.length < 3) return;
  const d = ring
    .map(([x, y], index) => `${index === 0 ? "M" : "L"}${round(chart.toX(x))},${round(chart.toY(y))}`)
    .join(" ");
  chart.layer("grid").append(
    svgEl("path", {
      d: `${d} Z`,
      fill: color,
      "fill-opacity": opacity,
      stroke: color,
      "stroke-opacity": 0.5,
      "stroke-width": 1,
    }),
  );
}

/** One arrowhead on the pixel segment toward `(x2, y2)`, placed at fraction `t`. */
function drawArrowHead(
  chart: SpatialChart,
  from: Pt,
  to: Pt,
  color: string,
  t: number,
  size = 6,
): void {
  const x1 = chart.toX(from.x);
  const y1 = chart.toY(from.y);
  const x2 = chart.toX(to.x);
  const y2 = chart.toY(to.y);
  const dx = x2 - x1;
  const dy = y2 - y1;
  const length = Math.hypot(dx, dy);
  if (length < 1e-6) return;
  const ux = dx / length;
  const uy = dy / length;
  const cx = x1 + dx * t;
  const cy = y1 + dy * t;
  const backX = cx - ux * size;
  const backY = cy - uy * size;
  const half = size * 0.55;
  chart.layer("partition").append(
    svgEl("polygon", {
      points: [
        `${round(cx)},${round(cy)}`,
        `${round(backX - uy * half)},${round(backY + ux * half)}`,
        `${round(backX + uy * half)},${round(backY - ux * half)}`,
      ].join(" "),
      fill: color,
      "fill-opacity": 0.9,
    }),
  );
}

function renderSubdivision(host: HTMLElement, graph: PlanarGraph): void {
  const vertices = activeVertices(graph);
  if (vertices.length === 0) {
    renderSpatialEmpty(host, "empty planar graph — addVertex() and addEdge() build the DCEL");
    return;
  }
  const internals = internalsOf(graph);
  if (internals === null) {
    renderSpatialEmpty(
      host,
      "DCEL records are not reachable on this instance — cannot draw the real subdivision",
    );
    return;
  }

  const last = recall(graph);
  const points: Pt[] = vertices.map((vertex) => ({ x: vertex.x, y: vertex.y }));
  const domain = computeDomain(points, { padFraction: 0.12 });
  const chart = createSpatialChart(host, {
    points,
    domain,
    caption:
      `DCEL · V ${graph.vertexCount} · E ${graph.halfEdgeCount / 2} · F ${graph.faceCount}` +
      ` · location ${graph.locationBuilt ? "built" : "not built"}` +
      ` · ${last?.label ?? "no operation yet"}`,
    minWidth: 560,
  });

  // Faces, tinted by id; the outer face has no ring and stays unfilled.
  for (const face of internals.faces) {
    if (face.outer || face.ring.length < 3) continue;
    const highlighted = last?.face === face.id;
    drawFace(chart, face.ring, tintForFace(face.id), highlighted ? 0.34 : 0.13);
    for (const hole of face.holeRings) {
      drawFace(chart, hole, theme.panel, 0.9);
    }
    const [labelX, labelY] = face.ring[0] as [number, number];
    chart.layer("cells").append(
      haloText(chart.toX(labelX) + 6, chart.toY(labelY) - 6, `f${face.id}`, {
        size: 10,
        fill: highlighted ? theme.hot : tintForFace(face.id),
        mono: true,
        weight: 600,
      }),
    );
  }

  // Every undirected edge once, as a line with an arrowhead in each direction.
  const edges = edgesOf(graph);
  for (const [a, b] of edges) {
    chart.layer("partition").append(
      svgEl("line", {
        x1: round(chart.toX(a.x)),
        y1: round(chart.toY(a.y)),
        x2: round(chart.toX(b.x)),
        y2: round(chart.toY(b.y)),
        stroke: theme.edge,
        "stroke-width": 1.4,
      }),
    );
    drawArrowHead(chart, a, b, theme.accentLine as string, 0.66);
    drawArrowHead(chart, b, a, theme.accentLine as string, 0.66);
  }

  // Diagonals added by the last triangulate(), and the inspected half-edge.
  if (last?.diagonals !== undefined) {
    for (const key of last.diagonals) {
      const [first, second] = key.split("|");
      const [x1, y1] = (first as string).split(",").map(Number);
      const [x2, y2] = (second as string).split(",").map(Number);
      chart.layer("partition").append(
        svgEl("line", {
          x1: round(chart.toX(x1 as number)),
          y1: round(chart.toY(y1 as number)),
          x2: round(chart.toX(x2 as number)),
          y2: round(chart.toY(y2 as number)),
          stroke: theme.good,
          "stroke-width": 2.4,
          "stroke-dasharray": "6 3",
        }),
      );
    }
  }
  if (last?.inspected !== undefined) {
    const edge = internals.halfEdges[last.inspected];
    if (edge?.active) {
      const from = internals.vertices[edge.origin] as VertexView;
      const to = internals.vertices[
        (internals.halfEdges[edge.twin] as HalfEdgeView).origin
      ] as VertexView;
      chart.layer("query").append(
        svgEl("line", {
          x1: round(chart.toX(from.x)),
          y1: round(chart.toY(from.y)),
          x2: round(chart.toX(to.x)),
          y2: round(chart.toY(to.y)),
          stroke: theme.hot,
          "stroke-width": 3.2,
        }),
      );
      chart.layer("query").append(
        haloText(
          (chart.toX(from.x) + chart.toX(to.x)) / 2,
          (chart.toY(from.y) + chart.toY(to.y)) / 2 - 9,
          `e${last.inspected} → f${edge.face}`,
          { size: 10, fill: theme.hot, mono: true, weight: 600 },
        ),
      );
    }
  }

  // Located point.
  if (last?.point !== undefined) {
    const { x, y } = last.point;
    chart.layer("query").append(
      svgEl("circle", {
        cx: round(chart.toX(x)),
        cy: round(chart.toY(y)),
        r: 5,
        fill: theme.hot,
        "fill-opacity": 0.9,
      }),
    );
    chart.layer("query").append(
      haloText(chart.toX(x) + 8, chart.toY(y) - 8, last.face === undefined ? "∉ graph" : `f${last.face}`, {
        size: 10,
        fill: theme.hot,
        weight: 600,
      }),
    );
  }

  drawScatter(
    chart,
    vertices.map((vertex) => ({
      x: vertex.x,
      y: vertex.y,
      label: `v${vertex.id}`,
      tone: "normal",
      radius: 3.6,
      title: `vertex ${vertex.id} (${vertex.x}, ${vertex.y})`,
    })),
  );

  chart.legend([
    { label: "tinted face (by id)", color: tintForFace(1), shape: "dot" },
    { label: "half-edge directions", color: theme.accent, shape: "line" },
    { label: "located / inspected", color: theme.hot, shape: "dot" },
    { label: "triangulation diagonal", color: theme.good, shape: "dashed" },
  ]);
}

/* -------------------------------------------------------------------------- */
/* Adapter                                                                     */
/* -------------------------------------------------------------------------- */

function describeInspection(graph: PlanarGraph, halfEdge: HalfEdgeId): string {
  const internals = internalsOf(graph);
  if (internals === null) return "DCEL records not reachable";
  const edge = internals.halfEdges[halfEdge];
  if (edge === undefined || !edge.active) return `half-edge ${halfEdge} is not active`;
  const twin = internals.halfEdges[edge.twin] as HalfEdgeView;
  return (
    `e${halfEdge}: source v${edge.origin} → target v${twin.origin} · twin e${edge.twin} · ` +
    `next e${edge.next} · prev e${edge.prev} · face f${edge.face}`
  );
}

const countMethods: readonly MethodDescriptor<PlanarGraph>[] = [
  {
    name: "vertexCount",
    signature: "get vertexCount(): number",
    doc: "Number of active vertices.",
    invoke: (graph) => graph.vertexCount,
    resultKind: "number",
  },
  {
    name: "halfEdgeCount",
    signature: "get halfEdgeCount(): number",
    doc: "Number of active half-edges, twice the number of undirected edges.",
    invoke: (graph) => graph.halfEdgeCount,
    resultKind: "number",
  },
  {
    name: "faceCount",
    signature: "get faceCount(): number",
    doc: "Number of faces including the outer face 0.",
    invoke: (graph) => graph.faceCount,
    resultKind: "number",
  },
  {
    name: "locationBuilt",
    signature: "get locationBuilt(): boolean",
    doc: "True once buildLocation() has built the slab point-location index.",
    invoke: (graph) => graph.locationBuilt,
    resultKind: "boolean",
  },
];

export const planarGraph = defineStructure<PlanarGraph>({
  meta: {
    id: "planar-graph",
    name: "PlanarGraph (DCEL)",
    module: "pslg",
    phase: 6,
    family: "Planar subdivision",
    summary:
      "A doubly connected edge list (half-edge structure) for a planar straight-line graph: every undirected edge is two half-edges linked by twin, next and prev, and every half-edge bounds one face. Best at topology queries — walking a face boundary or the edges around a vertex in O(1) per step.",
    useCases:
      "Default choice when you need the topology of a planar subdivision — which faces an edge separates, the boundary of a face, the edges around a vertex — as in GIS polygon layers, mesh editing and computational-geometry algorithms such as overlay and triangulation. Against a plain list of polygon rings it costs more memory and bookkeeping, but rings need O(n) scans to answer any adjacency question. This implementation favours exactness over speed: every addEdge/removeEdge/removeVertex re-checks the segment against the whole graph and rebuilds the face cycles in O(V + E), so it suits interactive editing of hundreds to thousands of edges, not bulk construction of large meshes. Its overlay is a quadratic pairwise-intersection pass and its point location is a slab index with O(n²) worst-case space, so for large inputs use a sweep-line overlay (Bentley–Ottmann) and a randomized trapezoidal map or a triangulation-based locator instead.",
    complexity: [
      { operation: "addVertex", bound: "O(1)", note: "isolated vertex; invalidates the location index" },
      { operation: "addEdge", bound: "O(V + E) typical, O(V + E log Δ + H·r) worst", note: "checks the segment against every edge and vertex, then rebuilds the cycles" },
      { operation: "removeEdge / removeVertex", bound: "O(V + E) typical, O(V + E log Δ + H·r) worst", note: "deactivates the half-edge pair(s) and rebuilds" },
      { operation: "twin / next / prev / source / target / face", bound: "O(1)" },
      { operation: "incidentHalfEdges", bound: "O(deg v)" },
      { operation: "buildLocation", bound: "O(n²) time and space worst case", note: "vertical-slab sweep over every vertex x-coordinate" },
      { operation: "locate", bound: "O(log n) typical after buildLocation, O(n) otherwise", note: "binary search for the slab, then within it; O(n) scan before buildLocation or on a slab boundary" },
      { operation: "triangulate", bound: "O(n²) simple faces, O(n³) with holes", note: "batched ear clipping; holes get validated bridges first; returns a new graph" },
      { operation: "overlay", bound: "O((n + k)²)", note: "pairwise intersections, split, deduplicate; k intersection points; inputs untouched" },
      { operation: "validate", bound: "O(V + E)", note: "cycles, twin/next links, face cycles, Euler's formula" },
    ],
    caveats: [
      "addEdge throws RangeError for self-loops, duplicate edges, crossings, collinear overlaps, and edges that pass through another vertex — the graph must stay a valid embedding at every step.",
      "locate() works before buildLocation() but falls back to a linear face scan; buildLocation() is what makes it O(log n), at up to O(n²) memory for the slab table.",
      "Every structural mutation invalidates the slab index, so locationBuilt flips back to false after addVertex/addEdge/removeEdge/removeVertex.",
      "triangulate() and overlay() return NEW graphs; the live instance is untouched unless you make the result live.",
      "addVertex accepts a point that coincides with an existing vertex, but addEdge then rejects any edge touching it (\"edge endpoint coincides with another vertex\"); keep coordinates distinct.",
    ],
    tags: ["dcel", "planar", "half-edge", "topology", "triangulation", "point location", "gis"],
    state: "plain",
  },
  factory: {
    create() {
      return seedGraph();
    },
    initialState:
      "Six vertices and nine edges forming a square split into four bounded faces (A-B-F, A-F-E-D, D-E-C, E-C-B-F); the outer face is face 0 and is not tinted.",
  },
  methods: [
    {
      name: "addVertex",
      signature: "addVertex(x: number, y: number): VertexId",
      doc: "Add an isolated vertex and return its handle; every existing handle stays valid.",
      params: [
        { name: "x", type: "number", required: true, kind: "number", default: "10", description: "Vertex x coordinate." },
        { name: "y", type: "number", required: true, kind: "number", default: "5", description: "Vertex y coordinate." },
      ],
      invoke: (graph, args) => {
        const id = graph.addVertex(arg<number>(args, 0, "x"), arg<number>(args, 1, "y"));
        remember(graph, { label: `addVertex(${String(args[0])}, ${String(args[1])}) → v${id}` });
        return id;
      },
      resultKind: "number",
      mutates: true,
    },
    {
      name: "removeVertex",
      signature: "removeVertex(v: VertexId): boolean",
      doc: "Remove a vertex together with every incident edge; returns false for an inactive handle.",
      params: [vertexParam("v", "Vertex handle to remove.")],
      invoke: (graph, args) => {
        const v = arg<number>(args, 0, "v");
        const removed = graph.removeVertex(v);
        remember(graph, { label: `removeVertex(v${v}) → ${String(removed)}` });
        return removed;
      },
      resultKind: "boolean",
      mutates: true,
    },
    {
      name: "addEdge",
      signature: "addEdge(u: VertexId, v: VertexId): HalfEdgeId",
      doc: "Insert an undirected edge if it crosses nothing and is not a duplicate; returns the u→v half-edge.",
      params: [
        vertexParam("u", "First endpoint."),
        vertexParam("v", "Second endpoint."),
      ],
      invoke: (graph, args) => {
        const u = arg<number>(args, 0, "u");
        const v = arg<number>(args, 1, "v");
        const halfEdge = graph.addEdge(u, v);
        remember(graph, { label: `addEdge(v${u}, v${v}) → e${halfEdge}` });
        return halfEdge;
      },
      resultKind: "number",
      mutates: true,
    },
    {
      name: "removeEdge",
      signature: "removeEdge(e: HalfEdgeId): boolean",
      doc: "Remove both half-edges of an edge and merge the two faces that shared it.",
      params: [halfEdgeParam("e", "Either half-edge of the edge.")],
      invoke: (graph, args) => {
        const e = arg<number>(args, 0, "e");
        const removed = graph.removeEdge(e);
        remember(graph, { label: `removeEdge(e${e}) → ${String(removed)}` });
        return removed;
      },
      resultKind: "boolean",
      mutates: true,
    },
    {
      name: "source",
      signature: "source(e: HalfEdgeId): VertexId",
      doc: "Origin vertex of a half-edge.",
      params: [halfEdgeParam("e", "Half-edge handle.")],
      invoke: (graph, args) => graph.source(arg<number>(args, 0, "e")),
      resultKind: "number",
    },
    {
      name: "target",
      signature: "target(e: HalfEdgeId): VertexId",
      doc: "Destination vertex of a half-edge (the origin of its twin).",
      params: [halfEdgeParam("e", "Half-edge handle.")],
      invoke: (graph, args) => graph.target(arg<number>(args, 0, "e")),
      resultKind: "number",
    },
    {
      name: "twin",
      signature: "twin(e: HalfEdgeId): HalfEdgeId",
      doc: "The opposite half-edge of the same undirected edge; twin(twin(e)) === e.",
      params: [halfEdgeParam("e", "Half-edge handle.")],
      invoke: (graph, args) => {
        const e = arg<number>(args, 0, "e");
        const twin = graph.twin(e);
        remember(graph, { label: `twin(e${e}) = e${twin}`, inspected: e });
        return twin;
      },
      resultKind: "number",
    },
    {
      name: "next",
      signature: "next(e: HalfEdgeId): HalfEdgeId",
      doc: "Next half-edge counterclockwise around face(e); prev(next(e)) === e.",
      params: [halfEdgeParam("e", "Half-edge handle.")],
      invoke: (graph, args) => {
        const e = arg<number>(args, 0, "e");
        const next = graph.next(e);
        remember(graph, { label: `next(e${e}) = e${next}`, inspected: e });
        return next;
      },
      resultKind: "number",
    },
    {
      name: "prev",
      signature: "prev(e: HalfEdgeId): HalfEdgeId",
      doc: "Previous half-edge around face(e).",
      params: [halfEdgeParam("e", "Half-edge handle.")],
      invoke: (graph, args) => {
        const e = arg<number>(args, 0, "e");
        const prev = graph.prev(e);
        remember(graph, { label: `prev(e${e}) = e${prev}`, inspected: e });
        return prev;
      },
      resultKind: "number",
    },
    {
      name: "face",
      signature: "face(e: HalfEdgeId): FaceId",
      doc: "The face on the left of a half-edge.",
      params: [halfEdgeParam("e", "Half-edge handle.")],
      invoke: (graph, args) => {
        const e = arg<number>(args, 0, "e");
        const face = graph.face(e);
        remember(graph, { label: `face(e${e}) = f${face}`, face, inspected: e });
        return face;
      },
      resultKind: "number",
    },
    {
      name: "incidentHalfEdges",
      signature: "incidentHalfEdges(v: VertexId): IterableIterator<HalfEdgeId>",
      doc: "Outgoing half-edges of a vertex in counterclockwise order.",
      params: [vertexParam("v", "Vertex handle.")],
      invoke: (graph, args) => {
        const v = arg<number>(args, 0, "v");
        const list = [...graph.incidentHalfEdges(v)];
        remember(graph, { label: `incidentHalfEdges(v${v}) → [${list.map((e) => `e${e}`).join(", ")}]` });
        return list;
      },
      resultKind: "list",
    },
    {
      name: "outerFace",
      signature: "outerFace(): FaceId",
      doc: "The handle of the unbounded outer face, always 0.",
      invoke: (graph) => graph.outerFace(),
      resultKind: "number",
    },
    {
      name: "buildLocation",
      signature: "buildLocation(options?: { rng?: number }): void",
      doc: "Build the vertical-slab point-location index so locate() becomes O(log n).",
      params: [
        {
          name: "rng",
          type: "number",
          required: false,
          kind: "integer",
          placeholder: "(optional)",
          description: "Optional reproducibility seed accepted for interface compatibility.",
        },
      ],
      invoke: (graph, args) => {
        const rng = optArg<number>(args, 0);
        const result = graph.buildLocation(rng === undefined ? undefined : { rng });
        remember(graph, { label: "buildLocation() → slab index built" });
        return result;
      },
      resultKind: "void",
      mutates: true,
    },
    {
      name: "locate",
      signature: "locate(point: Point): FaceId | undefined",
      doc: "Report the bounded face containing a point, or face 0 for points outside every bounded face.",
      params: [pointParam("point", "Query point to locate.")],
      invoke: (graph, args) => {
        const point = arg<[number, number]>(args, 0, "point");
        const face = graph.locate(point);
        remember(graph, {
          label:
            face === undefined
              ? `locate(${point.join(", ")}) → undefined (empty graph)`
              : `locate(${point.join(", ")}) → f${face}${face === 0 ? " (outer face)" : ""}`,
          face,
          point: { x: point[0], y: point[1] },
        });
        return face;
      },
      resultKind: "number",
    },
    {
      name: "triangulate",
      signature: "triangulate(): PlanarGraph",
      doc: "Return a new graph in which every bounded face is a triangle; the live graph is untouched.",
      invoke: (graph) => {
        const result = graph.triangulate();
        remember(result, {
          label: `triangulate() added ${addedEdgeKeys(graph, result).length} diagonals`,
          diagonals: addedEdgeKeys(graph, result),
        });
        return result;
      },
      returnsInstance: true,
    },
    {
      name: "overlay",
      signature: "overlay(other: PlanarGraph): PlanarGraph",
      doc: "Return the arrangement of this graph and another one as a new graph; neither input is mutated.",
      params: [
        {
          name: "other",
          type: "string",
          required: true,
          kind: "string",
          placeholder: '{"vertices": [[4, 0], [4, 10]], "edges": [[0, 1]]}',
          description:
            "Second graph as JSON {vertices: [[x, y], ...], edges: [[u, v], ...]} using indices into that vertex list.",
          parse: (raw) => raw,
        },
      ],
      invoke: (graph, args) => {
        const other = buildFromSpec(arg<string>(args, 0, "other"));
        const result = graph.overlay(other);
        remember(result, {
          label: `overlay(${other.vertexCount}V/${other.halfEdgeCount / 2}E) → ${result.vertexCount}V/${result.halfEdgeCount / 2}E/${result.faceCount}F`,
        });
        return result;
      },
      returnsInstance: true,
    },
    {
      name: "validate",
      signature: "validate(): true | string",
      doc: "Check handles, twin/next/prev identities, vertex incidence, face cycles and Euler's formula.",
      invoke: (graph) => graph.validate(),
    },
    {
      name: "inspect",
      signature: "inspect(e): string — adapter helper, not a library method",
      doc: "Print the local neighbourhood of a half-edge: source, target, twin, next, prev and face.",
      params: [halfEdgeParam("e", "Half-edge handle to inspect.")],
      invoke: (graph, args) => {
        const e = arg<number>(args, 0, "e");
        remember(graph, { label: `inspect(e${e})`, inspected: e });
        return describeInspection(graph, e);
      },
      resultKind: "string",
      note: "Read-only adapter helper that exposes the twin/next/prev links the DCEL is built around.",
    },
    ...countMethods,
  ],
  visualizer: {
    view: "Subdivision + half-edge inspector",
    note: "Real DCEL: face rings, half-edge pairs and vertex positions are read from the live `_vertices`/`_halfEdges`/`_faces` records. The outer face has no ring and is left unfilled; faces are tinted by their id, and the arrowheads show the direction of each half-edge pair.",
    render(host, graph) {
      renderSubdivision(host, graph);
    },
    dispose(host) {
      host.replaceChildren();
    },
  },
  deriveState: (graph) => {
    const last = recall(graph);
    const internals = internalsOf(graph);
    const bounded = internals === null ? 0 : internals.faces.filter((face) => !face.outer && face.ring.length >= 3).length;
    const euler = graph.vertexCount - graph.halfEdgeCount / 2 + graph.faceCount;
    return [
      { label: "vertices", value: String(graph.vertexCount) },
      { label: "edges", value: String(graph.halfEdgeCount / 2), hint: `${graph.halfEdgeCount} half-edges` },
      { label: "faces", value: String(graph.faceCount), hint: `${bounded} bounded + outer face 0` },
      { label: "Euler V−E+F", value: String(euler), hint: "1 + number of connected components" },
      {
        label: "location index",
        value: graph.locationBuilt ? "built" : "not built",
        // Read from the live instance on every render; `locate()` itself does NOT build the
        // index (it falls back to a naive scan), so only `buildLocation()` can flip this.
        hint: graph.locationBuilt
          ? "live: locate() uses the O(log n) slab index"
          : "live: locate() scans naively until buildLocation() builds the index",
      },
      { label: "last operation", value: last?.label ?? "none yet" },
    ];
  },
});
