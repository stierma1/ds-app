/**
 * PHASE 7 — landmark (ALT-style) oracle adapter (id `landmark-oracle`).
 *
 * Landmarks are vertices with a full Dijkstra row stored. For a query (u, v) every landmark
 * yields an upper bound d(u,k) + d(k,v) and, by the triangle inequality,
 * |d(u,k) − d(k,v)| ≤ d(u,v). The drawing emphasises the landmarks on the graph, prints the
 * real `_distances` rows for u and v, and plots the bracket around the exact distance — that
 * interval is the whole lesson.
 */
import { LandmarkOracle, landmarkOracle } from "@ds/distance-oracles/index.ts";
import type { DistanceOracle } from "@ds/distance-oracles/index.ts";
import type { Edge, Vertex } from "@ds/graphs/index.ts";
import { arg, defineStructure } from "../../registry/types.ts";
import type { StructureVisualizer } from "../../registry/types.ts";
import { htmlEl, renderGraph, round, theme } from "../../viz/index.ts";
import {
  landmarksParam,
  seedGraph,
  setCaption,
  svgEl,
  svgRoot,
  vertexParam,
} from "./shared.ts";

interface LandmarkView {
  _landmarks: number[];
  _distances: Float64Array[];
  _graph: {
    vertices: Vertex[];
    edges: Array<{ from: number; to: number; weight: number; edge: Edge }>;
    adj: Array<Array<{ to: number; weight: number }>>;
    n: number;
  };
}

const memory = new WeakMap<object, { u: number; v: number }>();

function viewOf(oracle: LandmarkOracle): LandmarkView {
  return oracle as unknown as LandmarkView;
}

/** Exact Dijkstra over the oracle's own indexed adjacency (independent of the oracle rows). */
function exactDistance(view: LandmarkView, from: number, to: number): number {
  const distance = new Float64Array(view._graph.n).fill(Number.POSITIVE_INFINITY);
  const settled = new Uint8Array(view._graph.n);
  distance[from] = 0;
  for (;;) {
    let current = -1;
    let best = Number.POSITIVE_INFINITY;
    for (let index = 0; index < view._graph.n; index++) {
      if (settled[index] === 0 && (distance[index] as number) < best) {
        best = distance[index] as number;
        current = index;
      }
    }
    if (current < 0) break;
    settled[current] = 1;
    if (current === to) return best;
    for (const arc of view._graph.adj[current] ?? []) {
      const candidate = best + arc.weight;
      if (candidate < (distance[arc.to] as number)) distance[arc.to] = candidate;
    }
  }
  return distance[to] as number;
}

function queryOf(oracle: LandmarkOracle, view: LandmarkView): { u: number; v: number } {
  const stored = memory.get(oracle);
  if (stored !== undefined) return stored;
  const landmarks = new Set(view._landmarks);
  const candidates = Array.from({ length: view._graph.n }, (_, index) => index).filter((index) => !landmarks.has(index));
  return { u: candidates[0] ?? 0, v: candidates[1] ?? Math.min(1, view._graph.n - 1) };
}

const visualizer: StructureVisualizer<LandmarkOracle> = {
  view: "Graph + landmark distance table + bound interval",
  note:
    "Landmarks, rows and edge weights are the real oracle internals. The exact distance is recomputed with Dijkstra over the same indexed graph so the bracket can be checked; the right-hand endpoint of the shaded interval is the oracle's own estimate.",
  render(host, oracle, _ctx) {
    const view = viewOf(oracle);
    const { u, v } = queryOf(oracle, view);
    const names = view._graph.vertices.map(String);
    const exact = exactDistance(view, u, v);
    const estimate = oracle.distance(names[u] as string, names[v] as string);
    const landmarks = new Set(view._landmarks);

    host.replaceChildren();
    const graphHost = htmlEl("div");
    host.append(graphHost);
    renderGraph(
      graphHost,
      view._graph.vertices.map((vertex, index) => ({
        id: String(vertex),
        label: String(vertex),
        tone: landmarks.has(index) ? "hot" : index === u ? "good" : index === v ? "bad" : "normal",
      })),
      view._graph.edges.map((edge) => ({
        from: String(view._graph.vertices[edge.from]),
        to: String(view._graph.vertices[edge.to]),
        weight: edge.weight,
      })),
      { layout: "circle", seed: 7, height: 330, caption: "seeded 9-vertex graph · orange = landmark, green = u, red = v" },
    );

    const tableWrap = htmlEl("div");
    host.append(tableWrap);
    const width = 880;
    const rowHeight = 24;
    const tableTop = 54;
    const barTop = tableTop + view._landmarks.length * rowHeight + 34;
    const height = barTop + 96;
    const svg = svgRoot(tableWrap, width, height, { minWidth: width });
    setCaption(
      tableWrap,
      `query (${names[u]}, ${names[v]}) · exact d = ${exact} · oracle estimate = ${estimate} · landmarks ${view._landmarks.map((index) => names[index]).join(", ")}`,
    );

    const headers = ["landmark k", "d(u,k)", "d(k,v)", "|difference| = lower", "sum = upper"];
    const columns = [20, 200, 300, 400, 610];
    for (let index = 0; index < headers.length; index++) {
      const label = svgEl("text", {
        x: columns[index],
        y: tableTop - 8,
        "font-size": 9,
        "font-family": theme.mono,
        fill: theme.muted,
      });
      label.textContent = headers[index] ?? "";
      svg.append(label);
    }

    let lower = 0;
    let upper = Number.POSITIVE_INFINITY;
    for (let row = 0; row < view._landmarks.length; row++) {
      const landmark = view._landmarks[row] as number;
      const distances = view._distances[row] as Float64Array;
      const toU = distances[u] as number;
      const toV = distances[v] as number;
      const difference = Math.abs(toU - toV);
      const sum = toU + toV;
      lower = Math.max(lower, difference);
      upper = Math.min(upper, sum);
      const y = tableTop + row * rowHeight + 12;
      const values = [names[landmark] ?? "", String(toU), String(toV), String(difference), String(sum)];
      for (let column = 0; column < values.length; column++) {
        const node = svgEl("text", {
          x: columns[column],
          y,
          "font-size": 10,
          "font-family": theme.mono,
          fill: column === 4 ? theme.hot : column === 3 ? theme.accent : theme.text,
          "dominant-baseline": "middle",
        });
        node.textContent = values[column] ?? "";
        svg.append(node);
      }
    }

    // Bound interval: lower ≤ exact ≤ upper.
    const scaleMax = Math.max(upper, exact, 1) * 1.12;
    const toX = (value: number): number => 40 + (value / scaleMax) * (width - 90);
    const barY = barTop + 26;
    svg.append(
      svgEl("line", {
        x1: 40,
        y1: barY,
        x2: width - 50,
        y2: barY,
        stroke: theme.line,
        "stroke-width": 2,
      }),
    );
    svg.append(
      svgEl("rect", {
        x: round(toX(lower)),
        y: barY - 11,
        width: round(Math.max(2, toX(upper) - toX(lower))),
        height: 22,
        fill: theme.accentSoft,
        stroke: theme.accentLine,
      }),
    );
    const marker = (value: number, color: string, label: string, dy: number): void => {
      svg.append(
        svgEl("line", {
          x1: round(toX(value)),
          y1: barY - 16,
          x2: round(toX(value)),
          y2: barY + 16,
          stroke: color,
          "stroke-width": 2,
        }),
      );
      const node = svgEl("text", {
        x: round(toX(value)),
        y: barY + dy,
        "text-anchor": "middle",
        "font-size": 9,
        "font-family": theme.mono,
        fill: color,
      });
      node.textContent = label;
      svg.append(node);
    };
    marker(lower, theme.accent, `lower ${lower}`, 30);
    marker(exact, theme.good, `exact ${exact}`, 44);
    marker(upper, theme.hot, `upper ${upper}`, -24);

    const caption = svgEl("text", {
      x: 20,
      y: height - 12,
      "font-size": 10,
      "font-family": theme.mono,
      fill: theme.muted,
    });
    caption.textContent = `max_k |d(u,k) − d(k,v)| = ${lower} ≤ d(u,v) = ${exact} ≤ min_k (d(u,k) + d(k,v)) = ${upper}`;
    svg.append(caption);

    // Graph caption lives on graphHost; table caption on tableWrap (no stacking).
    const header = tableWrap.querySelector("text");
    if (header !== null) header.textContent = `landmark rows for query (${names[u]}, ${names[v]})`;
  },
};

const qParam = (name: string, fallback: string, description: string) => vertexParam(name, description, fallback);

export const landmarkOraclePage = defineStructure<LandmarkOracle>({
  meta: {
    id: "landmark-oracle",
    name: "LandmarkOracle",
    module: "distance-oracles",
    phase: 7,
    family: "Landmark (ALT) distance bounds",
    summary:
      "Stores one Dijkstra row per landmark and answers d(u,v) with the smallest triangle-inequality upper bound d(u,k) + d(k,v); the matching lower bound max_k |d(u,k) − d(k,v)| brackets the true distance.",
    useCases:
      "Landmark oracles are the cheap way to get admissible distance bounds without preprocessing all pairs: map routing and ETA services that pick a handful of hub intersections or airports, network latency estimation between hosts via a few beacon nodes, and A* heuristics for road networks and games (ALT uses the landmark lower bound as an admissible heuristic). The estimate is exact whenever some landmark lies on a shortest path, which is common in road networks, and the bounds come with a correctness guarantee rather than a stretch factor. Against running Dijkstra per query, preprocessing L rows costs O(L(m + n log n)) and each query is O(L); against Thorup–Zwick the memory is much smaller (L·n rather than bunches) but there is no worst-case stretch — a badly placed landmark can leave the upper bound loose. Choose landmarks by farthest-point or by degree/centrality to tighten both bounds.",
    complexity: [
      { operation: "build", bound: "O(L(m + n log n))", note: "one Dijkstra per landmark" },
      { operation: "distance(u,v)", bound: "O(L)", note: "min over landmarks of d(u,k) + d(k,v)" },
      { operation: "path(u,v)", bound: "O(m + n log n)", note: "reconstructs through the best landmark's shortest-path tree" },
      { operation: "space", bound: "O(L·n)", note: "one distance row per landmark" },
      { operation: "stretch", bound: "∞ / no bound", note: "landmarks give bounds, not a multiplicative guarantee" },
      { operation: "validate", bound: "O(L(m + n log n))", note: "recomputes every stored row" },
    ],
    caveats: [
      "There is no stretch guarantee: the estimate is only as tight as the landmarks allow, and a bad landmark set can be far from the true distance.",
      "The returned value is an upper bound d(u,k) + d(k,v), not an exact distance; the lower bound max_k |d(u,k) − d(k,v)| is available but is not what distance() returns.",
      "The graph must be undirected with finite non-negative weights; directed graphs and negative weights throw RangeError.",
      "Space grows linearly with the number of landmarks times the vertex count, so adding landmarks has a real memory cost on large graphs.",
    ],
    tags: ["distance-oracle", "landmarks", "alt", "triangle-inequality", "bounds"],
  },
  factory: {
    create(ctx) {
      const { graph } = seedGraph();
      const landmarks = ["A", "E", "I"];
      // The seed is accepted by the graph builder indirectly; the landmark choice is fixed.
      void ctx.seed;
      return new LandmarkOracle(graph, landmarks);
    },
    initialState: "Seeded 9-vertex graph, landmarks A, E and I (three Dijkstra rows).",
  },
  methods: [
    {
      name: "distance",
      signature: "distance(u, v): number",
      doc: "Smallest triangle-inequality upper bound d(u,k) + d(k,v) over the landmarks.",
      params: [qParam("u", "B", "Query source vertex (name or index)."), qParam("v", "H", "Query target vertex (name or index).")],
      invoke: (oracle, args) => {
        const u = arg<string>(args, 0, "u");
        const v = arg<string>(args, 1, "v");
        const names = viewOf(oracle)._graph.vertices.map(String);
        memory.set(oracle, { u: names.indexOf(u), v: names.indexOf(v) });
        return oracle.distance(u, v);
      },
      resultKind: "number",
    },
    {
      name: "path",
      signature: "path(u, v): Vertex[]",
      doc: "Walk of total weight equal to the returned estimate, through the best landmark.",
      params: [qParam("u", "B", "Query source vertex."), qParam("v", "H", "Query target vertex.")],
      invoke: (oracle, args) => {
        const u = arg<string>(args, 0, "u");
        const v = arg<string>(args, 1, "v");
        const names = viewOf(oracle)._graph.vertices.map(String);
        memory.set(oracle, { u: names.indexOf(u), v: names.indexOf(v) });
        return oracle.path(u, v);
      },
      resultKind: "list",
    },
    {
      name: "spaceEstimate",
      signature: "spaceEstimate: number",
      doc: "Stored (landmark, vertex) distance pairs.",
      invoke: (oracle) => oracle.spaceEstimate,
      resultKind: "number",
    },
    {
      name: "stretch",
      signature: "stretch: number",
      doc: "Always Infinity for landmark bounds (no multiplicative guarantee).",
      invoke: (oracle) => (oracle.stretch === Number.POSITIVE_INFINITY ? "Infinity" : oracle.stretch),
      resultKind: "custom",
    },
    {
      name: "order",
      signature: "order: number",
      doc: "Vertex count of the preprocessed graph.",
      invoke: (oracle) => oracle.order,
      resultKind: "number",
    },
    {
      name: "validate",
      signature: "validate(): true | string",
      doc: "Recompute every stored landmark row and compare.",
      invoke: (oracle) => oracle.validate(),
      resultKind: "boolean",
    },
  ],
  statics: [
    {
      name: "landmarkOracle",
      signature: "landmarkOracle(graph, landmarks): DistanceOracle",
      doc: "Build a landmark oracle over the seeded graph with a different landmark set.",
      params: [landmarksParam()],
      invoke: (args) => {
        const raw = args[0];
        const landmarks = Array.isArray(raw)
          ? raw.map(String)
          : String(raw ?? "").split(/[,\s]+/).filter(Boolean);
        return landmarkOracle(seedGraph().graph, landmarks);
      },
      resultKind: "this",
      returnsInstance: true,
    },
  ],
  visualizer,
  deriveState(oracle) {
    const view = viewOf(oracle);
    const { u, v } = queryOf(oracle, view);
    const names = view._graph.vertices.map(String);
    const exact = exactDistance(view, u, v);
    const estimate = oracle.distance(names[u] as string, names[v] as string);
    return [
      { label: "order", value: String(oracle.order) },
      { label: "landmarks", value: view._landmarks.map((index) => names[index]).join(", ") },
      { label: "space", value: `${oracle.spaceEstimate} pairs = ${view._landmarks.length} × ${oracle.order}` },
      { label: "stretch", value: "no bound (landmark bounds)" },
      { label: "query", value: `(${names[u]}, ${names[v]}) estimate ${estimate} vs exact ${exact}` },
      { label: "bounds", value: `lower ≤ ${exact} ≤ upper ${estimate}` },
    ];
  },
});

/** Repoints a freshly-built static instance at the live slot. */
export function isLandmarkOracle(value: unknown): value is DistanceOracle {
  return value instanceof LandmarkOracle;
}
