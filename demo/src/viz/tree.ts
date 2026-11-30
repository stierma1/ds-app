/**
 * SVG tree renderer: layered layout, animated node movement, highlighted nodes.
 *
 * Works for real node graphs (BinaryTree/BST/GeneralTree roots) and for "logical"
 * trees reconstructed from ordered entries, for structures that expose no nodes.
 */
import {
  animateLayout,
  disposeLayout,
  lerpPoint,
  previousPositions,
  rememberPositions,
} from "./animate.ts";
import { clearHost, hostWidth, labelOf, renderEmpty, setCaption, svgEl, svgRoot, truncate } from "./svg.ts";
import { theme, toneColors } from "./theme.ts";

export interface TreeNodeSpec {
  /** Stable identity across renders; required for smooth movement. Defaults to the path. */
  key?: string;
  label: string;
  children?: readonly TreeNodeSpec[];
  highlight?: boolean;
  tone?: "normal" | "hot" | "good" | "dim" | "bad";
  /** Small annotation above the node, e.g. "h=2" or "B+". */
  badge?: string;
}

export interface TreeRenderOptions {
  width?: number;
  nodeRadius?: number;
  levelGap?: number;
  siblingGap?: number;
  maxNodes?: number;
  caption?: string;
}

interface PlacedNode {
  key: string;
  label: string;
  badge?: string;
  tone: "normal" | "hot" | "good" | "dim" | "bad";
  highlight: boolean;
  x: number;
  y: number;
  depth: number;
}

interface Layout {
  nodes: PlacedNode[];
  edges: Array<{ from: string; to: string }>;
  width: number;
  height: number;
  contentWidth: number;
  count: number;
  truncated: boolean;
}

function layoutTree(
  spec: TreeNodeSpec,
  options: Required<Omit<TreeRenderOptions, "caption" | "width">> & { width: number },
): Layout {
  const { nodeRadius, levelGap, siblingGap, maxNodes, width } = options;
  const placed: PlacedNode[] = [];
  const edges: Array<{ from: string; to: string }> = [];
  let leaf = 0;
  let maxDepth = 0;
  let truncated = false;

  const walk = (node: TreeNodeSpec, depth: number, path: string, parentKey?: string): number => {
    if (placed.length >= maxNodes) {
      truncated = true;
      return leaf * siblingGap;
    }
    const key = node.key ?? path;
    maxDepth = Math.max(maxDepth, depth);
    const kids = node.children ?? [];
    let x: number;
    if (kids.length === 0) {
      x = leaf * siblingGap;
      leaf += 1;
    } else {
      const xs = kids.map((child, index) => walk(child, depth + 1, `${path}.${index}`, key));
      x = (xs[0] + xs[xs.length - 1]) / 2;
    }
    placed.push({
      key,
      label: node.label,
      badge: node.badge,
      tone: node.tone ?? (node.highlight ? "hot" : "normal"),
      highlight: node.highlight ?? false,
      x,
      y: depth * levelGap,
      depth,
    });
    if (parentKey !== undefined) edges.push({ from: parentKey, to: key });
    return x;
  };

  walk(spec, 0, "root");

  const minX = placed.length === 0 ? 0 : Math.min(...placed.map((node) => node.x));
  const maxX = placed.length === 0 ? 0 : Math.max(...placed.map((node) => node.x));
  const pad = 26;
  const contentWidth = maxX - minX + 2 * (pad + nodeRadius);
  // Center the tree when it fits. When the content is wider than the container, start it at the
  // left padding instead of shifting nodes to negative x: the viewBox is then exactly the content
  // width and the host scrolls horizontally (see the minWidth argument in renderTree).
  const slack = Math.max(0, width - contentWidth);
  const shiftX = slack / 2 + pad + nodeRadius - minX;
  const topPad = pad + nodeRadius;
  for (const node of placed) {
    node.x += shiftX;
    node.y += topPad;
  }
  const height = maxDepth * levelGap + 2 * (pad + nodeRadius);

  return {
    nodes: placed,
    edges,
    width: Math.max(width, contentWidth),
    height,
    contentWidth,
    count: placed.length,
    truncated,
  };
}

/**
 * Draw a tree. Call after every operation; positions animate from the previous render.
 * An empty/absent spec renders an empty-state placeholder.
 */
export function renderTree(
  host: HTMLElement,
  spec: TreeNodeSpec | null,
  options: TreeRenderOptions = {},
): void {
  if (!spec) {
    disposeLayout(host);
    renderEmpty(host, "empty tree");
    return;
  }
  // `width` is the CONTAINER width used for centering; `layout.width` is the drawing's natural
  // width. The minWidth test must compare content against the container (not the viewBox, which
  // already equals the content for a wide tree), otherwise a wide tree is scaled down to fit
  // instead of scrolling at 1:1 inside `.viz-host-scroll`.
  const width = options.width ?? hostWidth(host);
  const settings = {
    nodeRadius: options.nodeRadius ?? 19,
    levelGap: options.levelGap ?? 78,
    siblingGap: options.siblingGap ?? 52,
    maxNodes: options.maxNodes ?? 160,
    width,
  };
  const layout = layoutTree(spec, settings);
  const svg = svgRoot(host, layout.width, layout.height, {
    minWidth: layout.contentWidth > width ? layout.contentWidth : undefined,
  });
  setCaption(host, options.caption);

  const radius = settings.nodeRadius;
  const prev = previousPositions(host);
  const finalPositions = new Map(layout.nodes.map((node) => [node.key, { x: node.x, y: node.y }]));

  const edgeEls = layout.edges.map((edge) => {
    const line = svgEl("line", {
      stroke: theme.edge,
      "stroke-width": 1.5,
      "stroke-linecap": "round",
    });
    svg.append(line);
    return { ...edge, line };
  });

  const nodeEls = layout.nodes.map((node) => {
    const colors = toneColors(node.highlight ? "hot" : node.tone);
    const group = svgEl("g", { class: "viz-node" });
    const halo =
      node.highlight || node.tone !== "normal"
        ? svgEl("circle", {
            r: radius + 5,
            fill: "none",
            stroke: colors.stroke,
            "stroke-width": 1,
            opacity: 0.45,
          })
        : null;
    if (halo) group.append(halo);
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
    if (node.badge) {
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

  const paint = (t: number): void => {
    const positions = new Map<string, { x: number; y: number }>();
    for (const { node, group } of nodeEls) {
      const point = lerpPoint(prev.get(node.key), { x: node.x, y: node.y }, t);
      positions.set(node.key, point);
      group.setAttribute("transform", `translate(${Math.round(point.x * 100) / 100} ${Math.round(point.y * 100) / 100})`);
      group.setAttribute("opacity", String(prev.has(node.key) ? 1 : t));
    }
    for (const edge of edgeEls) {
      const from = positions.get(edge.from);
      const to = positions.get(edge.to);
      if (!from || !to) continue;
      edge.line.setAttribute("x1", String(from.x));
      edge.line.setAttribute("y1", String(from.y));
      edge.line.setAttribute("x2", String(to.x));
      edge.line.setAttribute("y2", String(to.y));
      edge.line.setAttribute("opacity", String(prev.has(edge.from) && prev.has(edge.to) ? 1 : t));
    }
  };

  paint(0);
  animateLayout(host, paint);
  rememberPositions(host, finalPositions);
}

/* -------------------------------------------------------------------------- */
/* Extractors: real roots and honest "logical" trees                           */
/* -------------------------------------------------------------------------- */

export interface TreeNodeLike<T> {
  value: T;
  left?: TreeNodeLike<T> | null;
  right?: TreeNodeLike<T> | null;
}

export interface TreeExtractResult {
  spec: TreeNodeSpec | null;
  /** Number of nodes included in `spec`. */
  count: number;
  /** True when `maxNodes` cut the tree short. */
  truncated: boolean;
}

export interface ExtractOptions<T> {
  label?: (value: T, path: string) => string;
  highlight?: (value: T, path: string) => boolean;
  badge?: (value: T, path: string) => string | undefined;
  maxNodes?: number;
}

/** Depth cap so a corrupt/cyclic parent pointer can never hang the UI. */
const MAX_DEPTH = 64;

/**
 * Convert a binary node graph (`{ value, left, right }`) into a render spec.
 * Keys are structural paths, so equal values stay distinct and movement is stable.
 */
export function treeFromBinaryRoot<T>(
  root: TreeNodeLike<T> | null | undefined,
  options: ExtractOptions<T> = {},
): TreeExtractResult {
  const maxNodes = options.maxNodes ?? 160;
  let count = 0;
  let truncated = false;

  const convert = (node: TreeNodeLike<T> | null | undefined, path: string, depth: number): TreeNodeSpec | null => {
    if (!node || count >= maxNodes || depth > MAX_DEPTH) {
      if (node && (count >= maxNodes || depth > MAX_DEPTH)) truncated = true;
      return null;
    }
    count += 1;
    const children: TreeNodeSpec[] = [];
    const left = convert(node.left ?? null, `${path}.L`, depth + 1);
    const right = convert(node.right ?? null, `${path}.R`, depth + 1);
    if (left) children.push(left);
    if (right) children.push(right);
    const label = options.label ? options.label(node.value, path) : labelOf(node.value);
    return {
      key: path,
      label,
      children,
      highlight: options.highlight?.(node.value, path) ?? false,
      badge: options.badge?.(node.value, path),
    };
  };

  const spec = convert(root ?? null, "root", 0);
  return { spec, count, truncated };
}

export interface GeneralNodeLike<T> {
  value: T;
}

/**
 * Convert a general tree given a children accessor (GeneralTree exposes
 * `children(node)`, the root is a `GeneralNode`).
 */
export function treeFromGeneralRoot<T>(
  root: GeneralNodeLike<T> | null | undefined,
  getChildren: (node: GeneralNodeLike<T>) => Iterable<GeneralNodeLike<T>>,
  options: ExtractOptions<T> = {},
): TreeExtractResult {
  const maxNodes = options.maxNodes ?? 160;
  let count = 0;
  let truncated = false;

  const convert = (node: GeneralNodeLike<T> | null | undefined, path: string, depth: number): TreeNodeSpec | null => {
    if (!node || count >= maxNodes || depth > MAX_DEPTH) {
      if (node && (count >= maxNodes || depth > MAX_DEPTH)) truncated = true;
      return null;
    }
    count += 1;
    const children: TreeNodeSpec[] = [];
    let index = 0;
    for (const child of getChildren(node)) {
      const converted = convert(child, `${path}.${index}`, depth + 1);
      if (converted) children.push(converted);
      index += 1;
    }
    return {
      key: path,
      label: options.label ? options.label(node.value, path) : labelOf(node.value),
      children,
      highlight: options.highlight?.(node.value, path) ?? false,
      badge: options.badge?.(node.value, path),
    };
  };

  const spec = convert(root ?? null, "root", 0);
  return { spec, count, truncated };
}

/**
 * HONEST LOGICAL VIEW for ordered maps/sets that expose no nodes: build a
 * balanced binary layout from the already-sorted entries. The shape is a valid
 * balanced BST over the content; it is not necessarily the structure's real shape.
 */
export function treeFromOrdered(
  values: readonly unknown[],
  options: ExtractOptions<unknown> & { labels?: readonly string[] } = {},
): TreeExtractResult {
  const maxNodes = options.maxNodes ?? 160;
  if (values.length === 0) return { spec: null, count: 0, truncated: false };
  let count = 0;
  let truncated = false;
  const build = (lo: number, hi: number, path: string): TreeNodeSpec | null => {
    if (lo > hi) return null;
    if (count >= maxNodes) {
      truncated = true;
      return null;
    }
    const mid = (lo + hi) >> 1;
    const value = values[mid];
    const label = options.labels?.[mid] ?? (options.label ? options.label(value, path) : labelOf(value));
    count += 1;
    return {
      key: `i${mid}`,
      label,
      children: [build(lo, mid - 1, `${path}.L`), build(mid + 1, hi, `${path}.R`)].filter(
        (child): child is TreeNodeSpec => child !== null,
      ),
      highlight: options.highlight?.(value, path) ?? false,
      badge: options.badge?.(value, path),
    };
  };
  const spec = build(0, values.length - 1, "root");
  return { spec, count, truncated };
}

/**
 * HONEST HEAP VIEW: a binary heap's `toArray()` is level order, so index arithmetic
 * reconstructs the real tree shape exactly. No node access needed.
 */
export function treeFromHeapArray(
  values: readonly unknown[],
  options: ExtractOptions<unknown> = {},
): TreeExtractResult {
  if (values.length === 0) return { spec: null, count: 0, truncated: false };
  const maxNodes = options.maxNodes ?? 160;
  let count = 0;
  let truncated = false;
  const nodeAt = (index: number, depth: number): TreeNodeSpec | null => {
    if (index >= values.length || count >= maxNodes || depth > MAX_DEPTH) {
      if (index < values.length) truncated = true;
      return null;
    }
    count += 1;
    const value = values[index];
    return {
      key: `h${index}`,
      label: options.label ? options.label(value, `h${index}`) : labelOf(value),
      children: [nodeAt(index * 2 + 1, depth + 1), nodeAt(index * 2 + 2, depth + 1)].filter(
        (child): child is TreeNodeSpec => child !== null,
      ),
      highlight: options.highlight?.(value, `h${index}`) ?? false,
      badge: options.badge?.(value, `h${index}`),
    };
  };
  const spec = nodeAt(0, 0);
  return { spec, count, truncated };
}

/** Clean up a tree host (called by the shell on navigation). */
export function disposeTree(host: HTMLElement): void {
  disposeLayout(host);
  clearHost(host);
}
