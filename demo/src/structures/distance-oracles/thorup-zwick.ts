/**
 * PHASE 7 — Thorup–Zwick oracle adapter (id `thorup-zwick-oracle`).
 *
 * Nested center samples A_0 ⊇ … ⊇ A_{k−1}, one bunch per vertex, and a query that climbs the
 * levels in O(k) with stretch 2k − 1. The drawing shows the real sampled layers, the bunch
 * anchor the query chose, the estimate against exact Dijkstra, and — from the buildSpanner
 * static — the kept spanner edges and the observed all-pairs stretch of that spanner.
 */
import { ThorupZwickOracle, buildSpanner } from "@ds/distance-oracles/index.ts";
import type { Edge, Vertex } from "@ds/graphs/index.ts";
import { arg, defineStructure } from "../../registry/types.ts";
import type { StructureVisualizer, StaticMethodDescriptor } from "../../registry/types.ts";
import { htmlEl, renderGraph, theme } from "../../viz/index.ts";
import {
  allPairs,
  edgeKey,
  integerParam,
  seedGraph,
  setCaption,
  svgEl,
  svgRoot,
  vertexParam,
} from "./shared.ts";

interface TzView {
  _graph: {
    vertices: Vertex[];
    edges: Array<{ from: number; to: number; weight: number; edge: Edge }>;
    adj: Array<Array<{ to: number; weight: number }>>;
    n: number;
  };
  _k: number;
  _levels: number[][];
  _levelOf: Int32Array;
  _bunches: Array<Map<number, number>>;
  _space: number;
}

const memory = new WeakMap<object, { u: number; v: number }>();

function viewOf(oracle: ThorupZwickOracle): TzView {
  return oracle as unknown as TzView;
}

function exactDistance(view: TzView, from: number, to: number): number {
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

/** Reconstruct the anchor the query uses: the i-center in u's bunch at the smallest level. */
function anchorOf(view: TzView, u: number): { center: number; level: number } | undefined {
  const bunch = view._bunches[u];
  if (bunch === undefined) return undefined;
  for (let level = 0; level < view._k; level++) {
    for (const center of bunch.keys()) {
      if (view._levelOf[center] === level) return { center, level };
    }
  }
  return undefined;
}

function queryOf(oracle: ThorupZwickOracle, view: TzView): { u: number; v: number } {
  const stored = memory.get(oracle);
  if (stored !== undefined) return stored;
  return { u: 0, v: Math.min(view._graph.n - 1, 5) };
}

/** Observed stretch of the spanner built by the static, over all pairs. */
function spannerStats(view: TzView): { kept: number; total: number; maxStretch: number; tie: string } {
  const built = seedGraph();
  const kept = buildSpanner(built.graph, view._k);
  const keptKeys = new Set(kept.map((edge) => edgeKey(edge)));
  const keptEdges = built.edges.filter((edge) => keptKeys.has(edgeKey(edge)));
  const exact = allPairs(built.vertices, built.edges);
  const span = allPairs(built.vertices, keptEdges);
  let maxStretch = 1;
  let tie = "";
  for (const u of built.vertices) {
    for (const v of built.vertices) {
      if (u === v) continue;
      const exactValue = exact.get(u)?.get(v) ?? Number.POSITIVE_INFINITY;
      const spanValue = span.get(u)?.get(v) ?? Number.POSITIVE_INFINITY;
      if (!Number.isFinite(exactValue) || exactValue === 0) continue;
      const stretch = spanValue / exactValue;
      if (stretch > maxStretch) {
        maxStretch = stretch;
        tie = `${u}–${v}`;
      }
    }
  }
  return { kept: kept.length, total: built.edges.length, maxStretch, tie };
}

const visualizer: StructureVisualizer<ThorupZwickOracle> = {
  view: "Sampled layers + bunch query + spanner",
  note:
    "Layers, bunch sizes and space are real `_levels` / `_bunches` / `_space` fields. The anchor is reconstructed by walking u's bunch at the smallest sampled level. Exact distances and the spanner's observed stretch are recomputed here for comparison, not stored by the oracle.",
  render(host, oracle, _ctx) {
    const view = viewOf(oracle);
    const { u, v } = queryOf(oracle, view);
    const names = view._graph.vertices.map(String);
    const exact = exactDistance(view, u, v);
    const estimate = oracle.distance(names[u] as string, names[v] as string);
    const observed = exact > 0 && Number.isFinite(exact) ? estimate / exact : 1;
    const anchor = anchorOf(view, u);
    const spanner = spannerStats(view);

    host.replaceChildren();
    const graphHost = htmlEl("div");
    host.append(graphHost);
    const built = seedGraph();
    const keptKeys = new Set(buildSpanner(built.graph, view._k).map((edge) => edgeKey(edge)));
    renderGraph(
      graphHost,
      view._graph.vertices.map((vertex, index) => ({
        id: String(vertex),
        label: String(vertex),
        tone: index === u ? "good" : index === v ? "bad" : view._levelOf[index] === 0 ? "dim" : "hot",
      })),
      view._graph.edges.map((edge) => {
        const fromName = String(view._graph.vertices[edge.from]);
        const toName = String(view._graph.vertices[edge.to]);
        const kept = keptKeys.has(edgeKey({ from: fromName, to: toName }));
        return {
          from: fromName,
          to: toName,
          weight: edge.weight,
          highlight: kept,
          dashed: !kept,
        };
      }),
      {
        layout: "circle",
        seed: 7,
        height: 330,
        caption: `sampled centers = orange (level > 0) · spanner edges solid, dropped edges dashed · u = ${names[u]}, v = ${names[v]}`,
      },
    );

    const panelWrap = htmlEl("div");
    host.append(panelWrap);
    const width = 880;
    const rowHeight = 30;
    const top = 66;
    const height = top + view._k * rowHeight + 210;
    const svg = svgRoot(panelWrap, width, height, { minWidth: width });
    setCaption(
      panelWrap,
      `k = ${view._k} · stretch bound ${oracle.stretch} · query (${names[u]}, ${names[v]}) estimate ${estimate} vs exact ${exact} (observed ${observed.toFixed(2)}×) · space ${view._space} pairs`,
    );

    const heading = svgEl("text", {
      x: 20,
      y: 24,
      "font-size": 11,
      "font-weight": 600,
      "font-family": theme.font,
      fill: theme.text,
    });
    heading.textContent = "layered sampling A₀ ⊇ A₁ ⊇ … ⊇ A_{k−1} (exponential sampling by n^(−1/k))";
    svg.append(heading);

    for (let level = 0; level < view._k; level++) {
      const y = top + level * rowHeight;
      const label = svgEl("text", {
        x: 20,
        y,
        "font-size": 10,
        "font-family": theme.mono,
        fill: theme.muted,
        "dominant-baseline": "middle",
      });
      label.textContent = `A${level}`;
      svg.append(label);
      const members = view._levels[level] ?? [];
      let x = 58;
      for (const center of members) {
        const isAnchor = anchor?.center === center;
        svg.append(
          svgEl("rect", {
            x,
            y: y - 11,
            width: 30,
            height: 22,
            rx: 3,
            fill: isAnchor ? theme.hotSoft : level === 0 ? theme.node : theme.accentSoft,
            stroke: isAnchor ? theme.hot : level === 0 ? theme.nodeStroke : theme.accentLine,
          }),
        );
        const textNode = svgEl("text", {
          x: x + 15,
          y,
          "text-anchor": "middle",
          "font-size": 9,
          "font-family": theme.mono,
          fill: theme.text,
          "dominant-baseline": "middle",
        });
        textNode.textContent = names[center] ?? "";
        svg.append(textNode);
        x += 34;
      }
      if (members.length === 0) {
        const empty = svgEl("text", { x: 58, y, "font-size": 9, fill: theme.faint });
        empty.textContent = "∅";
        svg.append(empty);
      }
    }

    // Estimate vs exact vs bound.
    const barY = top + view._k * rowHeight + 44;
    const scale = Math.max(oracle.stretch * exact, estimate, 1) || 1;
    const toX = (value: number): number => 40 + (value / scale) * (width - 90);
    const bar = (value: number, color: string, label: string, dy: number): void => {
      svg.append(
        svgEl("line", {
          x1: toX(value),
          y1: barY - 12,
          x2: toX(value),
          y2: barY + 12,
          stroke: color,
          "stroke-width": 2,
        }),
      );
      const node = svgEl("text", {
        x: toX(value),
        y: barY + dy,
        "text-anchor": "middle",
        "font-size": 9,
        "font-family": theme.mono,
        fill: color,
      });
      node.textContent = label;
      svg.append(node);
    };
    svg.append(svgEl("line", { x1: 40, y1: barY, x2: width - 50, y2: barY, stroke: theme.line, "stroke-width": 2 }));
    svg.append(
      svgEl("rect", {
        x: toX(exact),
        y: barY - 10,
        width: Math.max(2, toX(oracle.stretch * exact) - toX(exact)),
        height: 20,
        fill: theme.accentSoft,
        stroke: theme.accentLine,
      }),
    );
    bar(exact, theme.good, `exact ${exact}`, 30);
    bar(estimate, theme.hot, `estimate ${estimate}`, -18);
    bar(oracle.stretch * exact, theme.faint, `bound ${oracle.stretch}× = ${oracle.stretch * exact}`, 30);

    const anchorText = svgEl("text", {
      x: 20,
      y: barY + 62,
      "font-size": 10,
      "font-family": theme.mono,
      fill: theme.muted,
    });
    anchorText.textContent =
      anchor === undefined
        ? "no common bunch center for this query"
        : `anchor = ${names[anchor.center]} at level A${anchor.level}: d(u,anchor) + d(anchor,v) = ${estimate}`;
    svg.append(anchorText);

    const spannerText = svgEl("text", {
      x: 20,
      y: barY + 84,
      "font-size": 10,
      "font-family": theme.mono,
      fill: theme.muted,
    });
    spannerText.textContent = `spanner kept ${spanner.kept}/${spanner.total} edges · bound ${2 * view._k - 1}× · observed max stretch ${spanner.maxStretch === 1 ? "1.00" : spanner.maxStretch.toFixed(2)}×${spanner.tie === "" ? "" : ` (at ${spanner.tie})`}`;
    svg.append(spannerText);

    const footer = svgEl("text", {
      x: 20,
      y: barY + 106,
      "font-size": 9,
      "font-family": theme.font,
      fill: theme.faint,
    });
    footer.textContent = `stored pairs: ${view._space} · bunch sizes ${view._bunches
      .slice(0, 5)
      .map((bunch) => bunch.size)
      .join(", ")}${view._bunches.length > 5 ? ", …" : ""} · query touches O(k) bunches`;
    svg.append(footer);
  },
};

const algorithmParam = {
  name: "algorithm",
  type: "enum",
  required: false,
  kind: "enum" as const,
  default: "greedy",
  description: "Spanner construction: greedy (deterministic) or Baswana–Sen (randomized).",
  choices: [
    { label: "greedy", value: "greedy" },
    { label: "baswana-sen", value: "baswana-sen" },
  ],
};

const buildSpannerStatic: StaticMethodDescriptor = {
  name: "buildSpanner",
  signature: "buildSpanner(graph, k, { algorithm }): Edge[]",
  doc: "Build a (2k − 1)-spanner of the seeded graph and return the kept edges.",
  params: [
    integerParam("k", "Spanner stretch parameter; the bound is 2k − 1.", "3"),
    algorithmParam,
  ],
  invoke: (args) => {
    const k = arg<number>(args, 0, "k");
    const algorithm = (args[1] as string | undefined) === "baswana-sen" ? "baswana-sen" : "greedy";
    return buildSpanner(seedGraph().graph, k, { algorithm });
  },
  resultKind: "custom",
  formatResult: (value) => {
    const edges = value as Edge[];
    return `kept ${edges.length} edges: ${edges.map((edge) => `${edge.from}–${edge.to} (${edge.weight})`).join(", ")}`;
  },
};

const uParam = vertexParam("u", "Query source vertex (name or index).", "B");
const vParam = vertexParam("v", "Query target vertex (name or index).", "H");

export const thorupZwickOraclePage = defineStructure<ThorupZwickOracle>({
  meta: {
    id: "thorup-zwick-oracle",
    name: "ThorupZwickOracle",
    module: "distance-oracles",
    phase: 7,
    family: "Layered-sampling approximate oracle",
    summary:
      "Samples nested center sets A_0 = V ⊇ A_1 ⊇ … ⊇ A_{k−1}, stores each vertex's bunch of nearby centers, and answers distance queries in O(k) time with multiplicative stretch 2k − 1 and O(n^{1+1/k}) space.",
    useCases:
      "Thorup–Zwick oracles are the right tool when you need a guaranteed approximation with small space: routing and ETA services on continental road networks, latency estimation in overlay networks, and graph-search heuristics where a 3× or 5× guarantee is acceptable but all-pairs distances are not. The exponential sampling gives a provable 2k − 1 stretch with roughly n^{1+1/k} storage, and queries touch only O(k) bunches, so latency is predictable. Against a landmark oracle, TZ trades a worst-case guarantee for more preprocessing and a fixed stretch factor; against running Dijkstra per query it is dramatically faster on large graphs; against a spanner plus Dijkstra it answers in O(k) rather than O(m log n) but returns an estimate, not a route. Choosing k is the whole design decision: k = 2 gives stretch 3 with more space, larger k saves memory and loosens the bound.",
    complexity: [
      { operation: "build", bound: "O(km + kn log n) expected", note: "sampling plus multi-source Dijkstra per level" },
      { operation: "distance(u,v)", bound: "O(k)", note: "walks u's bunch and v's bunch up the levels" },
      { operation: "path(u,v)", bound: "O(m + n log n)", note: "reconstructs through the chosen anchor" },
      { operation: "space", bound: "O(n^{1+1/k})", note: "bunches of sampled centers; this build stores O(spaceEstimate) pairs" },
      { operation: "stretch", bound: "2k − 1", note: "multiplicative, for every pair" },
      { operation: "validate", bound: "O(km + kn log n)", note: "rechecks every bunch entry against Dijkstra" },
    ],
    caveats: [
      "The returned distance is an estimate with stretch 2k − 1, not an exact distance; d ≤ estimate ≤ (2k − 1)·d holds for every pair.",
      "Bounds are expected over the random sampling; the seed makes a run reproducible but a particular sample can be unlucky in practice.",
      "The graph must be undirected with finite non-negative weights; k must be a positive integer, and k = 1 stores all-pairs distances exactly at quadratic cost.",
      "Space is O(n^{1+1/k}) asymptotically but the constant includes bunch sizes; on small graphs the preprocessing can cost more than a few landmark rows.",
    ],
    tags: ["distance-oracle", "stretch", "sampling", "spanner", "approximate"],
  },
  factory: {
    create(ctx) {
      return new ThorupZwickOracle(seedGraph().graph, { k: 3, rng: ctx.seed });
    },
    initialState: "Seeded 9-vertex graph, k = 3 (stretch bound 5), sampled layers A0, A1, A2.",
  },
  methods: [
    {
      name: "distance",
      signature: "distance(u, v): number",
      doc: "Approximate distance with stretch at most 2k − 1, in O(k).",
      params: [uParam, vParam],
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
      doc: "Walk through the chosen bunch anchor whose weight equals the estimate.",
      params: [uParam, vParam],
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
      doc: "Stored (vertex, center) pairs across all bunches.",
      invoke: (oracle) => oracle.spaceEstimate,
      resultKind: "number",
    },
    {
      name: "stretch",
      signature: "stretch: number",
      doc: "The multiplicative stretch bound 2k − 1.",
      invoke: (oracle) => oracle.stretch,
      resultKind: "number",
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
      doc: "Recompute bunch entries and check the sampling invariants.",
      invoke: (oracle) => oracle.validate(),
      resultKind: "boolean",
    },
  ],
  statics: [buildSpannerStatic],
  visualizer,
  deriveState(oracle) {
    const view = viewOf(oracle);
    const { u, v } = queryOf(oracle, view);
    const names = view._graph.vertices.map(String);
    const exact = exactDistance(view, u, v);
    const estimate = oracle.distance(names[u] as string, names[v] as string);
    return [
      { label: "order", value: String(oracle.order) },
      { label: "k", value: String(view._k) },
      { label: "stretch bound", value: `${oracle.stretch}× (2k − 1)` },
      { label: "space", value: `${oracle.spaceEstimate} stored pairs` },
      { label: "layer sizes", value: view._levels.map((level) => level.length).join(" → ") },
      { label: "query", value: `(${names[u]}, ${names[v]}) estimate ${estimate} vs exact ${exact} → ${exact > 0 ? (estimate / exact).toFixed(2) : "–"}×` },
    ];
  },
});
