/**
 * SVG graph renderer with three layouts (forced, layered, circular), directed
 * arrowheads, edge weights and highlight sets for algorithm results.
 */
import {
  animateLayout,
  disposeLayout,
  lerpPoint,
  previousPositions,
  rememberPositions,
} from "./animate.ts";
import {
  arrowMarker,
  clearHost,
  hostWidth,
  renderEmpty,
  round,
  setCaption,
  svgEl,
  svgRoot,
  truncate,
} from "./svg.ts";
import { theme, toneColors } from "./theme.ts";

export interface GraphNodeSpec {
  id: string;
  label?: string;
  highlight?: boolean;
  tone?: "normal" | "hot" | "good" | "dim" | "bad";
}

export interface GraphEdgeSpec {
  from: string;
  to: string;
  /** Edge label. Falls back to `weight` when present. */
  label?: string;
  weight?: number;
  highlight?: boolean;
  dashed?: boolean;
  directed?: boolean;
}

export interface GraphRenderOptions {
  directed?: boolean;
  layout?: "force" | "layered" | "circle";
  /** Deterministic force layout seed. */
  seed?: number;
  width?: number;
  height?: number;
  caption?: string;
  nodeRadius?: number;
  maxNodes?: number;
}

type Tone = "normal" | "hot" | "good" | "dim" | "bad";
type Positioned = GraphNodeSpec & { x: number; y: number; tone: Tone };

const positionCache = new WeakMap<HTMLElement, Map<string, { x: number; y: number }>>();

function mulberry32(seed: number): () => number {
  let state = seed >>> 0 || 1;
  return () => {
    state = (state + 0x6d2b79f5) >>> 0;
    let t = state;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function forceLayout(
  nodes: GraphNodeSpec[],
  edges: GraphEdgeSpec[],
  width: number,
  height: number,
  seed: number,
  cache: ReadonlyMap<string, { x: number; y: number }>,
): Map<string, { x: number; y: number }> {
  const rand = mulberry32(seed);
  const points = new Map<string, { x: number; y: number }>();
  const radius = Math.min(width, height) * 0.32;
  nodes.forEach((node, index) => {
    const cached = cache.get(node.id);
    if (cached) {
      points.set(node.id, { ...cached });
    } else {
      const angle = (index / Math.max(1, nodes.length)) * Math.PI * 2 + rand() * 0.4;
      points.set(node.id, {
        x: width / 2 + Math.cos(angle) * radius,
        y: height / 2 + Math.sin(angle) * radius,
      });
    }
  });

  const count = nodes.length;
  const k = Math.sqrt((width * height) / Math.max(1, count)) * 0.72;
  let temperature = Math.min(width, height) * 0.12;

  for (let iteration = 0; iteration < 220; iteration += 1) {
    const disp = new Map(nodes.map((node) => [node.id, { x: 0, y: 0 }]));
    for (let i = 0; i < count; i += 1) {
      const a = nodes[i];
      const pa = points.get(a.id)!;
      for (let j = i + 1; j < count; j += 1) {
        const b = nodes[j];
        const pb = points.get(b.id)!;
        let dx = pa.x - pb.x;
        let dy = pa.y - pb.y;
        let distance = Math.hypot(dx, dy);
        if (distance < 1) {
          dx = (rand() - 0.5) * 2;
          dy = (rand() - 0.5) * 2;
          distance = 1;
        }
        const force = (k * k) / distance;
        const ux = (dx / distance) * force;
        const uy = (dy / distance) * force;
        const da = disp.get(a.id)!;
        const db = disp.get(b.id)!;
        da.x += ux;
        da.y += uy;
        db.x -= ux;
        db.y -= uy;
      }
    }
    for (const edge of edges) {
      if (edge.from === edge.to) continue;
      const pa = points.get(edge.from);
      const pb = points.get(edge.to);
      if (!pa || !pb) continue;
      const dx = pa.x - pb.x;
      const dy = pa.y - pb.y;
      const distance = Math.max(1, Math.hypot(dx, dy));
      const force = (distance * distance) / k;
      const ux = (dx / distance) * force;
      const uy = (dy / distance) * force;
      const da = disp.get(edge.from);
      const db = disp.get(edge.to);
      if (da) {
        da.x -= ux;
        da.y -= uy;
      }
      if (db) {
        db.x += ux;
        db.y += uy;
      }
    }
    for (const node of nodes) {
      const point = points.get(node.id)!;
      const d = disp.get(node.id)!;
      const length = Math.max(1, Math.hypot(d.x, d.y));
      point.x += (d.x / length) * Math.min(length, temperature);
      point.y += (d.y / length) * Math.min(length, temperature);
      point.x += (width / 2 - point.x) * 0.012;
      point.y += (height / 2 - point.y) * 0.012;
      point.x = Math.max(30, Math.min(width - 30, point.x));
      point.y = Math.max(30, Math.min(height - 30, point.y));
    }
    temperature *= 0.985;
  }
  return points;
}

function layeredLayout(
  nodes: GraphNodeSpec[],
  edges: GraphEdgeSpec[],
  width: number,
  height: number,
): Map<string, { x: number; y: number }> {
  const ids = new Set(nodes.map((node) => node.id));
  const indegree = new Map(nodes.map((node) => [node.id, 0]));
  const outgoing = new Map<string, string[]>();
  for (const edge of edges) {
    if (!ids.has(edge.from) || !ids.has(edge.to) || edge.from === edge.to) continue;
    indegree.set(edge.to, (indegree.get(edge.to) ?? 0) + 1);
    const list = outgoing.get(edge.from) ?? [];
    list.push(edge.to);
    outgoing.set(edge.from, list);
  }
  const layerOf = new Map<string, number>();
  const queue = nodes.filter((node) => (indegree.get(node.id) ?? 0) === 0).map((node) => node.id);
  for (const id of queue) layerOf.set(id, 0);
  let head = 0;
  while (head < queue.length) {
    const id = queue[head];
    head += 1;
    for (const next of outgoing.get(id) ?? []) {
      const candidate = (layerOf.get(id) ?? 0) + 1;
      if (candidate > (layerOf.get(next) ?? -1)) layerOf.set(next, candidate);
      indegree.set(next, (indegree.get(next) ?? 1) - 1);
      if ((indegree.get(next) ?? 0) === 0) queue.push(next);
    }
  }
  // Cycles: place remaining nodes in a final layer rather than dropping them.
  const fallback = Math.max(0, ...layerOf.values()) + 1;
  for (const node of nodes) {
    if (!layerOf.has(node.id)) layerOf.set(node.id, fallback);
  }
  const layers = new Map<number, string[]>();
  for (const node of nodes) {
    const layer = layerOf.get(node.id) ?? 0;
    const list = layers.get(layer) ?? [];
    list.push(node.id);
    layers.set(layer, list);
  }
  const maxLayer = Math.max(...layers.keys());
  const columnGap = maxLayer > 0 ? (width - 90) / maxLayer : 0;
  const points = new Map<string, { x: number; y: number }>();
  for (const [layer, idsInLayer] of [...layers.entries()].sort((a, b) => a[0] - b[0])) {
    const rowGap = height / (idsInLayer.length + 1);
    idsInLayer.forEach((id, index) => {
      points.set(id, {
        x: maxLayer === 0 ? width / 2 : 45 + layer * columnGap,
        y: rowGap * (index + 1),
      });
    });
  }
  return points;
}

function circleLayout(
  nodes: GraphNodeSpec[],
  width: number,
  height: number,
): Map<string, { x: number; y: number }> {
  const points = new Map<string, { x: number; y: number }>();
  const radius = Math.min(width, height) / 2 - 46;
  nodes.forEach((node, index) => {
    const angle = (index / Math.max(1, nodes.length)) * Math.PI * 2 - Math.PI / 2;
    points.set(node.id, {
      x: width / 2 + Math.cos(angle) * radius,
      y: height / 2 + Math.sin(angle) * radius,
    });
  });
  return points;
}

function fitToBox(
  points: Map<string, { x: number; y: number }>,
  width: number,
  height: number,
): void {
  if (points.size === 0) return;
  const xs = [...points.values()].map((point) => point.x);
  const ys = [...points.values()].map((point) => point.y);
  const minX = Math.min(...xs);
  const maxX = Math.max(...xs);
  const minY = Math.min(...ys);
  const maxY = Math.max(...ys);
  const scale = Math.min(
    1,
    (width - 80) / Math.max(1e-6, maxX - minX),
    (height - 70) / Math.max(1e-6, maxY - minY),
  );
  for (const [id, point] of points) {
    points.set(id, {
      x: 40 + (point.x - minX) * scale + ((width - 80) - (maxX - minX) * scale) / 2,
      y: 34 + (point.y - minY) * scale + ((height - 68) - (maxY - minY) * scale) / 2,
    });
  }
}

/** Draw a graph. Nodes animate from their previous positions when the graph changes. */
export function renderGraph(
  host: HTMLElement,
  nodes: readonly GraphNodeSpec[],
  edges: readonly GraphEdgeSpec[],
  options: GraphRenderOptions = {},
): void {
  if (nodes.length === 0) {
    disposeLayout(host);
    renderEmpty(host, "empty graph");
    return;
  }
  const width = options.width ?? hostWidth(host);
  const height = options.height ?? 420;
  const radius = options.nodeRadius ?? 17;
  const directed = options.directed ?? false;
  const cache = positionCache.get(host) ?? new Map();

  let points: Map<string, { x: number; y: number }>;
  switch (options.layout ?? "force") {
    case "layered":
      points = layeredLayout([...nodes], [...edges], width, height);
      break;
    case "circle":
      points = circleLayout([...nodes], width, height);
      break;
    default:
      points = forceLayout([...nodes], [...edges], width, height, options.seed ?? 1, cache);
      break;
  }
  if ((options.layout ?? "force") !== "layered") fitToBox(points, width, height);
  positionCache.set(host, new Map(points));

  const svg = svgRoot(host, width, height);
  setCaption(host, options.caption);
  const arrowId = directed ? arrowMarker(svg, theme.edge) : "";
  const hotArrowId = directed ? arrowMarker(svg, theme.hot) : "";
  const prev = previousPositions(host);

  const positioned: Positioned[] = nodes.map((node) => {
    const point = points.get(node.id) ?? { x: width / 2, y: height / 2 };
    return {
      ...node,
      x: point.x,
      y: point.y,
      tone: node.tone ?? (node.highlight ? "hot" : "normal"),
    };
  });
  const edgeEls = edges.map((edge) => {
    const group = svgEl("g", { class: "viz-edge" });
    const path = svgEl("path", {
      fill: "none",
      stroke: edge.highlight ? theme.edgeHot : theme.edge,
      "stroke-width": edge.highlight ? 2.6 : 1.5,
      "stroke-linecap": "round",
      "stroke-dasharray": edge.dashed ? "5 4" : undefined,
      "marker-end": directed ? `url(#${edge.highlight ? hotArrowId : arrowId})` : undefined,
      opacity: edge.highlight ? 1 : 0.9,
    });
    group.append(path);
    let label: SVGTextElement | null = null;
    const text = edge.label ?? (edge.weight !== undefined ? String(edge.weight) : undefined);
    if (text !== undefined) {
      label = svgEl(
        "text",
        {
          "text-anchor": "middle",
          "dominant-baseline": "middle",
          "font-family": theme.mono,
          "font-size": 10,
          "font-weight": 600,
          fill: edge.highlight ? theme.hot : theme.muted,
          "paint-order": "stroke",
          stroke: theme.panel,
          "stroke-width": 4,
          "stroke-linejoin": "round",
        },
        [truncate(text, 10)],
      );
      group.append(label);
    }
    svg.append(group);
    return { edge, path, label };
  });

  const nodeEls = positioned.map((node) => {
    const colors = toneColors(node.tone);
    const group = svgEl("g", { class: "viz-node" });
    group.append(
      svgEl("circle", {
        r: radius,
        fill: colors.fill,
        stroke: colors.stroke,
        "stroke-width": node.highlight || node.tone !== "normal" ? 2 : 1.4,
      }),
      svgEl(
        "text",
        {
          x: 0,
          y: 1,
          "text-anchor": "middle",
          "dominant-baseline": "middle",
          fill: colors.text,
          "font-family": theme.mono,
          "font-size": 11,
          "font-weight": 600,
        },
        [truncate(node.label ?? node.id, 7)],
      ),
    );
    svg.append(group);
    return { node, group };
  });

  const trim = (
    from: { x: number; y: number },
    to: { x: number; y: number },
  ): { x1: number; y1: number; x2: number; y2: number } => {
    const dx = to.x - from.x;
    const dy = to.y - from.y;
    const distance = Math.hypot(dx, dy) || 1;
    const ux = dx / distance;
    const uy = dy / distance;
    const start = radius + 3;
    const end = radius + (directed ? 9 : 3);
    return {
      x1: from.x + ux * start,
      y1: from.y + uy * start,
      x2: to.x - ux * end,
      y2: to.y - uy * end,
    };
  };

  const paint = (t: number): void => {
    const now = new Map<string, { x: number; y: number }>();
    for (const { node, group } of nodeEls) {
      const point = lerpPoint(prev.get(node.id), { x: node.x, y: node.y }, t);
      now.set(node.id, point);
      group.setAttribute(
        "transform",
        `translate(${round(point.x)} ${round(point.y)})`,
      );
      group.setAttribute("opacity", String(prev.has(node.id) ? 1 : t));
    }
    for (const { edge, path, label } of edgeEls) {
      const from = now.get(edge.from);
      const to = now.get(edge.to);
      if (!from || !to) continue;
      if (edge.from === edge.to) {
        const loop = `M ${from.x + radius * 0.6} ${from.y - radius * 0.8} C ${from.x + radius * 2.4} ${from.y - radius * 2.2}, ${from.x - radius * 2.4} ${from.y - radius * 2.2}, ${from.x - radius * 0.6} ${from.y - radius * 0.8}`;
        path.setAttribute("d", loop);
        if (label) {
          label.setAttribute("x", String(from.x));
          label.setAttribute("y", String(from.y - radius * 2.1));
        }
      } else {
        const box = trim(from, to);
        path.setAttribute("d", `M ${round(box.x1)} ${round(box.y1)} L ${round(box.x2)} ${round(box.y2)}`);
        if (label) {
          const midX = (from.x + to.x) / 2;
          const midY = (from.y + to.y) / 2;
          const dx = to.x - from.x;
          const dy = to.y - from.y;
          const distance = Math.hypot(dx, dy) || 1;
          label.setAttribute("x", String(round(midX + (-dy / distance) * 11)));
          label.setAttribute("y", String(round(midY + (dx / distance) * 11)));
        }
      }
      path.setAttribute("opacity", String(prev.has(edge.from) && prev.has(edge.to) ? 1 : t));
    }
  };

  paint(0);
  animateLayout(host, paint);
  rememberPositions(host, points);
}

/* -------------------------------------------------------------------------- */
/* Extractors                                                                  */
/* -------------------------------------------------------------------------- */

export interface GraphLikeLike {
  readonly directed: boolean;
  vertices(): Iterable<string | number>;
  edges(): Iterable<{ from: string | number; to: string | number; weight?: number }>;
}

export interface GraphExtractResult {
  nodes: GraphNodeSpec[];
  edges: GraphEdgeSpec[];
  directed: boolean;
  truncated: boolean;
}

/**
 * Extract a render spec from any of the library's graph representations
 * (AdjacencyList / AdjacencyMatrix / EdgeList / CSR) through the shared Graph
 * contract. `highlightNodes` / `highlightEdges` come from algorithm results.
 */
export function graphFromGraphLike(
  graph: GraphLikeLike,
  options: {
    maxNodes?: number;
    highlightNodes?: Iterable<string | number>;
    highlightEdges?: Iterable<{ from: string | number; to: string | number }>;
    label?: (vertex: string | number) => string;
  } = {},
): GraphExtractResult {
  const maxNodes = options.maxNodes ?? 200;
  const nodes: GraphNodeSpec[] = [];
  const ids: string[] = [];
  const highlighted = new Set([...((options.highlightNodes ?? []) as Iterable<string | number>)].map(String));
  let truncated = false;
  for (const vertex of graph.vertices()) {
    if (nodes.length >= maxNodes) {
      truncated = true;
      break;
    }
    const id = String(vertex);
    ids.push(id);
    nodes.push({
      id,
      label: options.label ? options.label(vertex) : id,
      highlight: highlighted.has(id),
    });
  }
  const allowed = new Set(ids);
  const hotEdges = new Set(
    [...(options.highlightEdges ?? [])].map((edge) => `${String(edge.from)}->${String(edge.to)}`),
  );
  const edges: GraphEdgeSpec[] = [];
  for (const edge of graph.edges()) {
    const from = String(edge.from);
    const to = String(edge.to);
    if (!allowed.has(from) || !allowed.has(to)) continue;
    edges.push({
      from,
      to,
      weight: edge.weight,
      label: edge.weight !== undefined && edge.weight !== 1 ? String(edge.weight) : undefined,
      highlight: hotEdges.has(`${from}->${to}`) || hotEdges.has(`${to}->${from}`),
    });
  }
  return { nodes, edges, directed: graph.directed, truncated };
}

/** Clean up a graph host (called by the shell on navigation). */
export function disposeGraph(host: HTMLElement): void {
  disposeLayout(host);
  clearHost(host);
  positionCache.delete(host);
}
