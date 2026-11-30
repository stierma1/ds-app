/**
 * Threaded-tree view: the real binary layout plus the in-order THREADS drawn as dashed
 * arcs. `renderTree` has no way to express arcs, so this composes the shared SVG
 * primitives (svgRoot/svgEl/theme/animate) and reads `leftThread`/`rightThread` straight
 * off the live `ThreadedNode`s. Nothing is reconstructed.
 */
import type { ThreadedNode } from "@ds/trees/index.ts";
import {
  animateLayout,
  captionEl,
  disposeLayout,
  hostWidth,
  htmlEl,
  labelOf,
  lerpPoint,
  previousPositions,
  rememberPositions,
  renderEmpty,
  renderLegend,
  svgEl,
  svgRoot,
  theme,
  uid,
  toneColors,
  truncate,
} from "../../viz/index.ts";
import type { Point } from "../../viz/index.ts";

type Tone = "normal" | "hot" | "good" | "dim" | "bad";
type ThreadedAny = ThreadedNode<unknown, unknown>;

export interface ThreadedRenderOptions {
  caption?: string;
  /** Key of the node the last successorNode()/predecessorNode() call was made on. */
  focusKey?: unknown;
  focusDirection?: "successor" | "predecessor";
  nodeRadius?: number;
  levelGap?: number;
  siblingGap?: number;
  maxNodes?: number;
}

export interface ThreadedRenderInfo {
  /** Nodes actually drawn. */
  count: number;
  /** True when maxNodes cut the tree short. */
  truncated: boolean;
  /** Dashed successor arcs drawn (one per drawn node that has a threaded successor in view). */
  threads: number;
  /** Nodes whose thread target fell outside the drawn subset. */
  hidden: number;
}

interface Placed {
  key: string;
  label: string;
  badge?: string;
  x: number;
  y: number;
  depth: number;
  node: ThreadedAny;
  highlight: boolean;
  tone: Tone;
}

interface Arc {
  from: string;
  to: string;
  kind: "successor" | "predecessor";
}

const MAX_DEPTH = 40;

function same(a: unknown, b: unknown): boolean {
  return Object.is(a, b) || (a !== null && b !== null && String(a) === String(b));
}

/**
 * Draw the current threaded tree. Positions animate from the previous render of `host`,
 * so call it after every operation (the shell does).
 */
export function renderThreadedTree(
  host: HTMLElement,
  root: ThreadedAny | null,
  options: ThreadedRenderOptions = {},
): ThreadedRenderInfo {
  if (root === null) {
    disposeLayout(host);
    renderEmpty(host, "empty threaded tree");
    return { count: 0, truncated: false, threads: 0, hidden: 0 };
  }

  const width = hostWidth(host);
  const radius = options.nodeRadius ?? 19;
  const levelGap = options.levelGap ?? 82;
  const siblingGap = options.siblingGap ?? 58;
  const maxNodes = options.maxNodes ?? 80;

  /* In-order ranks: the thread chain visits nodes in exactly this order. */
  const ranks = new Map<ThreadedAny, number>();
  {
    const stack: ThreadedAny[] = [];
    let node: ThreadedAny | null = root;
    let rank = 0;
    while (node !== null || stack.length > 0) {
      while (node !== null) {
        stack.push(node);
        node = node.left as ThreadedAny | null;
      }
      node = stack.pop()!;
      ranks.set(node, rank);
      rank += 1;
      node = node.right as ThreadedAny | null;
    }
  }

  /* Layered layout: one leaf slot per leaf, parents centered over their children. */
  const placed: Placed[] = [];
  const edges: Array<{ from: string; to: string }> = [];
  const byNode = new Map<ThreadedAny, Placed>();
  let leaf = 0;
  let maxDepth = 0;
  let truncated = false;

  const walk = (
    node: ThreadedAny | null,
    depth: number,
    key: string,
    parentKey: string | null,
  ): number => {
    if (node === null) return leaf * siblingGap;
    if (depth > MAX_DEPTH) {
      truncated = true;
      return leaf * siblingGap;
    }
    if (placed.length >= maxNodes) {
      truncated = true;
      return leaf * siblingGap;
    }
    maxDepth = Math.max(maxDepth, depth);
    let x: number;
    const left = node.left as ThreadedAny | null;
    const right = node.right as ThreadedAny | null;
    if (left === null && right === null) {
      x = leaf * siblingGap;
      leaf += 1;
    } else {
      const xs: number[] = [];
      xs.push(walk(left, depth + 1, `${key}.L`, key));
      if (right !== null) xs.push(walk(right, depth + 1, `${key}.R`, key));
      x = (xs[0] + xs[xs.length - 1]) / 2;
    }
    const keyText = labelOf(node.key);
    const focused = options.focusKey !== undefined && same(node.key, options.focusKey);
    const entry: Placed = {
      key,
      label: keyText,
      badge: ranks.has(node) ? `#${ranks.get(node)}` : undefined,
      x,
      y: depth * levelGap,
      depth,
      node,
      highlight: focused,
      tone: focused ? "hot" : "normal",
    };
    placed.push(entry);
    byNode.set(node, entry);
    if (parentKey !== null) edges.push({ from: parentKey, to: key });
    return x;
  };
  walk(root, 0, "root", null);

  const minX = placed.length === 0 ? 0 : Math.min(...placed.map((node) => node.x));
  const maxX = placed.length === 0 ? 0 : Math.max(...placed.map((node) => node.x));
  const pad = 26;
  const contentWidth = maxX - minX + 2 * (pad + radius);
  const shiftX = (width - contentWidth) / 2 + pad + radius - minX;
  const topPad = pad + radius;
  for (const node of placed) {
    node.x += shiftX;
    node.y += topPad;
  }
  const height = maxDepth * levelGap + 2 * (pad + radius);
  const layoutWidth = Math.max(width, contentWidth);

  const svg = svgRoot(host, layoutWidth, height, {
    minWidth: contentWidth > width ? contentWidth : undefined,
  });
  if (options.caption !== undefined) host.prepend(captionEl(options.caption));

  const successorColor = theme.good;
  const predecessorColor = theme.accent;
  const successorArrow = arrowFor(svg, successorColor);
  const predecessorArrow = arrowFor(svg, predecessorColor);

  const edgeEls = edges.map((edge) => {
    const line = svgEl("line", {
      stroke: theme.edge,
      "stroke-width": 1.5,
      "stroke-linecap": "round",
    });
    svg.append(line);
    return { ...edge, line };
  });

  /* Dashed threads: every drawn node's rightThread (successor), plus the focused
     node's leftThread (predecessor) so both directions can be inspected. */
  const arcs: Arc[] = [];
  let hiddenThreads = 0;
  for (const node of placed) {
    const target = node.node.rightThread as ThreadedAny | null;
    if (target !== null) {
      const targetPlaced = byNode.get(target);
      if (targetPlaced === undefined) hiddenThreads += 1;
      else arcs.push({ from: node.key, to: targetPlaced.key, kind: "successor" });
    }
    if (node.highlight) {
      const previous = node.node.leftThread as ThreadedAny | null;
      if (previous !== null) {
        const targetPlaced = byNode.get(previous);
        if (targetPlaced === undefined) hiddenThreads += 1;
        else arcs.push({ from: node.key, to: targetPlaced.key, kind: "predecessor" });
      }
    }
  }

  const arcEls = arcs.map((arc) => {
    const path = svgEl("path", {
      fill: "none",
      stroke: arc.kind === "successor" ? successorColor : predecessorColor,
      "stroke-width": 1.4,
      "stroke-dasharray": arc.kind === "successor" ? "5 4" : "2 3",
      "stroke-linecap": "round",
      opacity: arc.kind === "successor" ? 0.85 : 0.75,
      "marker-end": `url(#${arc.kind === "successor" ? successorArrow : predecessorArrow})`,
    });
    svg.append(path);
    return { arc, path };
  });

  const nodeEls = placed.map((node) => {
    const colors = toneColors(node.highlight ? "hot" : node.tone);
    const group = svgEl("g", { class: "viz-node" });
    if (node.highlight) {
      group.append(
        svgEl("circle", {
          r: radius + 5,
          fill: "none",
          stroke: colors.stroke,
          "stroke-width": 1,
          opacity: 0.5,
        }),
      );
    }
    group.append(
      svgEl("circle", {
        r: radius,
        fill: colors.fill,
        stroke: colors.stroke,
        "stroke-width": node.highlight ? 2 : 1.4,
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
          "font-size": node.label.length > 5 ? 10 : 12,
          "font-weight": 600,
        },
        [truncate(node.label, 8)],
      ),
    );
    if (node.badge !== undefined) {
      group.append(
        svgEl(
          "text",
          {
            x: radius - 2,
            y: -radius + 1,
            "text-anchor": "start",
            "dominant-baseline": "middle",
            fill: theme.muted,
            "font-family": theme.mono,
            "font-size": 9,
          },
          [node.badge],
        ),
      );
    }
    svg.append(group);
    return { node, group };
  });

  const prev = previousPositions(host);
  const finalPositions = new Map(placed.map((node) => [node.key, { x: node.x, y: node.y }]));

  const paint = (t: number): void => {
    const positions = new Map<string, Point>();
    for (const { node, group } of nodeEls) {
      const point = lerpPoint(prev.get(node.key), { x: node.x, y: node.y }, t);
      positions.set(node.key, point);
      group.setAttribute(
        "transform",
        `translate(${Math.round(point.x * 100) / 100} ${Math.round(point.y * 100) / 100})`,
      );
      group.setAttribute("opacity", String(prev.has(node.key) ? 1 : t));
    }
    for (const edge of edgeEls) {
      const from = positions.get(edge.from);
      const to = positions.get(edge.to);
      if (from === undefined || to === undefined) continue;
      edge.line.setAttribute("x1", String(from.x));
      edge.line.setAttribute("y1", String(from.y));
      edge.line.setAttribute("x2", String(to.x));
      edge.line.setAttribute("y2", String(to.y));
      edge.line.setAttribute("opacity", String(prev.has(edge.from) && prev.has(edge.to) ? 1 : t));
    }
    for (const { arc, path } of arcEls) {
      const from = positions.get(arc.from);
      const to = positions.get(arc.to);
      if (from === undefined || to === undefined) continue;
      path.setAttribute("d", arcPath(from, to, radius));
      path.setAttribute("opacity", arc.kind === "successor" ? "0.85" : "0.75");
    }
  };

  paint(0);
  animateLayout(host, paint);
  rememberPositions(host, finalPositions);

  const legendHost = htmlEl("div", { className: "viz-legend-host" });
  host.append(legendHost);
  renderLegend(legendHost, [
    { label: "tree edge", color: theme.edge, shape: "line" },
    { label: "rightThread → in-order successor", color: successorColor, shape: "dashed" },
    { label: "leftThread → predecessor (focused node)", color: predecessorColor, shape: "dashed" },
  ]);

  return {
    count: placed.length,
    truncated,
    threads: arcs.filter((arc) => arc.kind === "successor").length,
    hidden: hiddenThreads,
  };
}

function arrowFor(svg: SVGSVGElement, color: string): string {
  const id = uid("thread-arrow");
  const defs = svgEl("defs");
  defs.append(
    svgEl(
      "marker",
      {
        id,
        markerWidth: 8,
        markerHeight: 8,
        refX: 7,
        refY: 4,
        orient: "auto",
        markerUnits: "userSpaceOnUse",
      },
      [svgEl("path", { d: "M0,0 L8,4 L0,8 z", fill: color })],
    ),
  );
  svg.prepend(defs);
  return id;
}

function trim(from: Point, toward: Point, distance: number): Point {
  const dx = toward.x - from.x;
  const dy = toward.y - from.y;
  const length = Math.hypot(dx, dy) || 1;
  return { x: from.x + (dx / length) * distance, y: from.y + (dy / length) * distance };
}

/** Dashed quadratic arc between two node centers, bowed downward, trimmed to the rims. */
function arcPath(from: Point, to: Point, radius: number): string {
  const dx = to.x - from.x;
  const dy = to.y - from.y;
  const length = Math.hypot(dx, dy) || 1;
  let nx = -dy / length;
  let ny = dx / length;
  if (ny < 0) {
    nx = -nx;
    ny = -ny;
  }
  const bow = Math.min(56, Math.max(22, length * 0.22));
  const control = {
    x: (from.x + to.x) / 2 + nx * bow,
    y: (from.y + to.y) / 2 + ny * bow,
  };
  const start = trim(from, control, radius + 3);
  const end = trim(to, control, radius + 9);
  return `M ${round(start.x)} ${round(start.y)} Q ${round(control.x)} ${round(control.y)} ${round(end.x)} ${round(end.y)}`;
}

function round(value: number): number {
  return Math.round(value * 100) / 100;
}
