/**
 * Red-black tree view: the REAL node graph with its colours.
 *
 * `RedBlackTree` exposes no node accessors, but TypeScript `private` is erased and the
 * bundler does not mangle property names, so the live graph is reachable as `_root`.
 * This module reads it defensively (`probeRedBlack`): every field is type-checked, the
 * graph is walked with a seen-set to reject cycles, and anything unexpected yields
 * `unavailable` so the adapter can fall back to the honest reconstructed layout.
 *
 * Colours are stored as `color: boolean` on each node — `true` is RED, `false` is BLACK,
 * and a `null` child is implicitly black (there is no NIL sentinel). The renderer does
 * not trust a colour that is not a boolean: a missing field means "colours unavailable",
 * never "all black".
 */
import {
  captionEl,
  htmlEl,
  hostWidth,
  labelOf,
  renderEmpty,
  renderLegend,
  svgEl,
  svgRoot,
  theme,
  truncate,
} from "../../viz/index.ts";
import { isConsumed, renderLogicalTree } from "./shared.ts";

/* -------------------------------------------------------------------------- */
/* Defensive probe                                                             */
/* -------------------------------------------------------------------------- */

/** The parts of the private node that this view relies on. */
export interface RbNode {
  key: unknown;
  color: boolean;
  left: RbNode | null;
  right: RbNode | null;
  height?: number;
  size?: number;
  blackHeight?: number;
  parent?: RbNode | null;
}

export interface RbInvariants {
  kind: "ok";
  root: RbNode;
  /** True only when EVERY node carries a boolean `color`. */
  colour: boolean;
  colourNote?: string;
  nodes: number;
  red: number;
  black: number;
  /** Longest root→node path in edges (empty tree would be -1). */
  height: number;
  rootBlack: boolean;
  /** Parent/child pairs where both ends are red. */
  redRed: number;
  /** Every root→null path must see the same number of black nodes. */
  blackHeights: readonly number[];
  blackHeight: number | null;
  /** Cached `height` / `blackHeight` off the root, when present. */
  cachedHeight: number | null;
  cachedBlackHeight: number | null;
}

export type RbProbe =
  | RbInvariants
  | { kind: "empty" }
  | { kind: "unavailable"; reason: string };

const MAX_NODES = 4096;

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null;
}

function hasKey(value: unknown): value is RbNode {
  return isRecord(value) && "key" in value && (value as { key?: unknown }).key !== undefined;
}

function probeSize(tree: unknown): number | null {
  if (!isRecord(tree)) return null;
  try {
    const size = (tree as { size?: unknown }).size;
    return typeof size === "number" ? size : null;
  } catch {
    return null;
  }
}

/**
 * Read the live tree without mutating it. Returns `empty` for a legitimately empty tree,
 * `unavailable` when `_root` is absent/misshapen, and `ok` with computed invariants.
 */
export function probeRedBlack(tree: unknown): RbProbe {
  if (!isRecord(tree)) return { kind: "unavailable", reason: "instance is not an object" };
  const root = (tree as { _root?: unknown })._root;
  const size = probeSize(tree);
  if (root === null && size === 0) return { kind: "empty" };
  if (!hasKey(root)) {
    return {
      kind: "unavailable",
      reason: root === null || root === undefined
        ? "the private `_root` field is missing or null"
        : "the private `_root` field is not tree-shaped",
    };
  }

  const seen = new Set<unknown>();
  const stack: Array<{
    node: RbNode;
    depth: number;
    black: number;
    parentRed: boolean;
  }> = [{ node: root, depth: 0, black: 0, parentRed: false }];

  let nodes = 0;
  let red = 0;
  let black = 0;
  let colours = 0;
  let height = 0;
  let rootBlack = false;
  let redRed = 0;
  const blackHeights: number[] = [];

  while (stack.length > 0) {
    const frame = stack.pop()!;
    const node = frame.node;
    if (seen.has(node)) {
      return { kind: "unavailable", reason: "the private node graph contains a cycle" };
    }
    seen.add(node);
    nodes += 1;
    if (nodes > MAX_NODES) {
      return { kind: "unavailable", reason: `the private node graph exceeds ${MAX_NODES} nodes` };
    }
    if (!hasKey(node)) {
      return { kind: "unavailable", reason: "a private node is missing its `key` field" };
    }

    height = Math.max(height, frame.depth);
    const colour = (node as { color?: unknown }).color;
    const isRed = colour === true;
    if (typeof colour === "boolean") colours += 1;
    if (isRed) red += 1;
    else black += 1;

    if (frame.depth === 0) rootBlack = colour === false;
    if (frame.parentRed && isRed) redRed += 1;

    const blackHere = frame.black + (colour === false ? 1 : 0);

    for (const side of ["left", "right"] as const) {
      const child = node[side];
      if (child === null || child === undefined) {
        // `null` leaves are black and contribute nothing, exactly like the implementation.
        blackHeights.push(blackHere);
      } else if (!isRecord(child) || !("key" in child)) {
        return { kind: "unavailable", reason: `a private node has a malformed \`${side}\` child` };
      } else {
        stack.push({ node: child as RbNode, depth: frame.depth + 1, black: blackHere, parentRed: isRed });
      }
    }
  }

  const distinct = Array.from(new Set(blackHeights)).sort((a, b) => a - b);
  const colour = colours === nodes;
  const cachedHeight = typeof root.height === "number" ? root.height : null;
  const cachedBlackHeight = typeof root.blackHeight === "number" ? root.blackHeight : null;

  return {
    kind: "ok",
    root,
    colour,
    colourNote: colour
      ? undefined
      : colours === 0
        ? "nodes carry no boolean `color` field"
        : `only ${colours}/${nodes} nodes carry a boolean \`color\` field`,
    nodes,
    red,
    black,
    height,
    rootBlack,
    redRed,
    blackHeights: distinct,
    blackHeight: distinct.length === 1 ? distinct[0] : null,
    cachedHeight,
    cachedBlackHeight,
  };
}

/* -------------------------------------------------------------------------- */
/* Renderer                                                                    */
/* -------------------------------------------------------------------------- */

interface Placed {
  key: string;
  node: RbNode;
  x: number;
  y: number;
  depth: number;
}

const RADIUS = 20;
const LEVEL_GAP = 82;
const SIBLING_GAP = 62;
const MAX_DRAWN = 120;

const RED_FILL = "#3b1b20";
const RED_STROKE = "#ff8f8f";
const RED_TEXT = "#ffe4e4";
const BLACK_FILL = "#101823";
const BLACK_STROKE = "#c3cfdb";

function removeOldChrome(host: HTMLElement): void {
  for (const node of Array.from(host.querySelectorAll(".viz-legend-host"))) node.remove();
}

/**
 * Draw the real tree. Falls back to `renderLogicalTree` (and says so) when the private
 * graph cannot be read, or draws the real shape without colours when only `color` is
 * missing. Never invents a colour.
 */
export function renderRedBlackTree(host: HTMLElement, tree: unknown): void {
  removeOldChrome(host);
  if (isConsumed(tree)) {
    renderEmpty(host, "tree consumed by join/split — press Reset state");
    return;
  }

  const probe = probeRedBlack(tree);
  if (probe.kind === "empty") {
    renderEmpty(host, "empty red-black tree");
    return;
  }
  if (probe.kind === "unavailable") {
    renderLogicalTree(
      host,
      tree,
      `fallback: ${probe.reason}, so this is the logical layout reconstructed from the ordered keys — colours are not drawn`,
    );
    return;
  }

  const width = hostWidth(host);
  const placed: Placed[] = [];
  const edges: Array<{ from: string; to: string }> = [];
  let leaf = 0;
  let maxDepth = 0;
  let truncated = false;

  const walk = (node: RbNode | null, depth: number, key: string, parentKey: string | null): number => {
    if (node === null) return leaf * SIBLING_GAP;
    if (placed.length >= MAX_DRAWN || depth > 40) {
      truncated = true;
      return leaf * SIBLING_GAP;
    }
    maxDepth = Math.max(maxDepth, depth);
    let x: number;
    if (node.left === null && node.right === null) {
      x = leaf * SIBLING_GAP;
      leaf += 1;
    } else {
      const xs: number[] = [];
      xs.push(walk(node.left, depth + 1, `${key}.L`, key));
      if (node.right !== null) xs.push(walk(node.right, depth + 1, `${key}.R`, key));
      x = (xs[0] + xs[xs.length - 1]) / 2;
    }
    placed.push({ key, node, x, y: depth * LEVEL_GAP, depth });
    if (parentKey !== null) edges.push({ from: parentKey, to: key });
    return x;
  };
  walk(probe.root, 0, "root", null);

  const minX = placed.length === 0 ? 0 : Math.min(...placed.map((node) => node.x));
  const maxX = placed.length === 0 ? 0 : Math.max(...placed.map((node) => node.x));
  const pad = 26;
  const contentWidth = maxX - minX + 2 * (pad + RADIUS);
  const shiftX = Math.max(0, width - contentWidth) / 2 + pad + RADIUS - minX;
  const topPad = pad + RADIUS;
  for (const node of placed) {
    node.x += shiftX;
    node.y += topPad;
  }

  const height = maxDepth * LEVEL_GAP + 2 * (pad + RADIUS);
  const layoutWidth = Math.max(width, contentWidth);
  const svg = svgRoot(host, layoutWidth, height, {
    minWidth: contentWidth > width ? contentWidth : undefined,
  });

  const byKey = new Map(placed.map((node) => [node.key, node]));

  for (const edge of edges) {
    const from = byKey.get(edge.from);
    const to = byKey.get(edge.to);
    if (from === undefined || to === undefined) continue;
    svg.append(
      svgEl("line", {
        x1: from.x,
        y1: from.y,
        x2: to.x,
        y2: to.y,
        stroke: theme.edge,
        "stroke-width": 1.5,
        "stroke-linecap": "round",
      }),
    );
  }

  for (const placedNode of placed) {
    const { node } = placedNode;
    const red = probe.colour && node.color === true;
    const group = svgEl("g", { class: "viz-node" });
    group.setAttribute("transform", `translate(${placedNode.x} ${placedNode.y})`);

    if (placedNode.depth === 0) {
      group.append(
        svgEl("circle", {
          r: RADIUS + 5,
          fill: "none",
          stroke: theme.accent,
          "stroke-width": 1.2,
          opacity: 0.85,
        }),
      );
    }

    group.append(
      svgEl("circle", {
        r: RADIUS,
        fill: probe.colour ? (red ? RED_FILL : BLACK_FILL) : theme.node,
        stroke: probe.colour ? (red ? RED_STROKE : BLACK_STROKE) : theme.nodeStroke,
        "stroke-width": probe.colour ? (red ? 2.2 : 1.6) : 1.4,
      }),
      svgEl(
        "text",
        {
          x: 0,
          y: 1,
          "text-anchor": "middle",
          "dominant-baseline": "middle",
          fill: probe.colour ? (red ? RED_TEXT : theme.text) : theme.text,
          "font-family": theme.mono,
          "font-size": labelOf(node.key).length > 5 ? 10 : 12,
          "font-weight": 600,
        },
        [truncate(labelOf(node.key), 8)],
      ),
    );

    if (probe.colour) {
      // Letters, not hue alone: an R/B badge survives any colour-vision deficiency.
      group.append(
        svgEl(
          "text",
          {
            x: RADIUS - 3,
            y: -RADIUS + 2,
            "text-anchor": "middle",
            "dominant-baseline": "middle",
            fill: red ? RED_STROKE : BLACK_STROKE,
            "font-family": theme.mono,
            "font-size": 9,
            "font-weight": 700,
          },
          [red ? "R" : "B"],
        ),
      );
    }

    svg.append(group);
  }

  const check = (ok: boolean): string => (ok ? "✓" : "✗");
  const caption = probe.colour
    ? `real tree from private \`_root\` · root ${probe.rootBlack ? "black" : "RED"} ${check(probe.rootBlack)} · ` +
      `red-red ${probe.redRed} ${check(probe.redRed === 0)} · black-height ` +
      `${probe.blackHeight ?? probe.blackHeights.join("/")} ${check(probe.blackHeight !== null)} · ` +
      `red ${probe.red} / black ${probe.black} · height ${probe.height}` +
      (truncated ? " (capped)" : "")
    : `real shape from private \`_root\` · colours unavailable (${probe.colourNote ?? "no colour field"}) — shape only, no colours inferred`;
  host.prepend(captionEl(caption));

  const legendHost = htmlEl("div", { className: "viz-legend-host" });
  host.append(legendHost);
  if (probe.colour) {
    renderLegend(legendHost, [
      { label: "Red node (R)", color: RED_STROKE, shape: "square" },
      { label: "Black node (B)", color: BLACK_STROKE, shape: "square" },
      { label: "outer ring = root", color: theme.accent, shape: "dot" },
    ]);
  } else {
    renderLegend(legendHost, [
      { label: "colour field unavailable — no colours inferred", color: theme.nodeStroke, shape: "square" },
    ]);
  }
}
