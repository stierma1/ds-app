/**
 * PHASE 7 — shared plumbing for the PQ/PC-tree adapters.
 *
 * The library stores the tree as plain objects in private `_root` fields (PQTree) and one PQTree
 * per circular cut in `_trees` (PCTree); both are reachable at runtime. The renderer below draws
 * those real nodes: P-nodes as circles (children unordered), Q-nodes as rounded rectangles
 * (children ordered), leaves as numbered discs. A reduction mutates the tree, so the highlight is
 * recomputed on the post-reduction tree: every leaf of the last requested subset is hot, and the
 * nodes whose subtree contains subset elements are tinted by containment.
 */
import { AdjacencyList } from "@ds/graphs/index.ts";
import type { Graph } from "@ds/graphs/index.ts";
import type { ParamDescriptor } from "../../registry/types.ts";
import {
  captionEl,
  haloText,
  hostWidth,
  renderEmpty,
  svgEl,
  svgRoot,
  theme,
} from "../../viz/index.ts";

export interface PQLeafView {
  kind: "leaf";
  element: number;
}

export interface PQBranchView {
  kind: "P" | "Q";
  children: PQNodeView[];
}

export type PQNodeView = PQLeafView | PQBranchView;

function isNode(value: unknown): value is PQNodeView {
  if (value === null || typeof value !== "object") return false;
  const node = value as { kind?: unknown };
  return node.kind === "leaf" || node.kind === "P" || node.kind === "Q";
}

/** Real PQ-tree root (`_root`). */
export function pqRootOf(tree: object): PQNodeView | null {
  const root = (tree as unknown as { _root?: unknown })._root;
  return isNode(root) ? root : null;
}

/** Real per-cut PQ trees of a PC-tree (`_trees`). */
export function pcRootsOf(tree: object): PQNodeView[] {
  const trees = (tree as unknown as { _trees?: unknown })._trees;
  if (!Array.isArray(trees)) return [];
  const out: PQNodeView[] = [];
  for (const entry of trees) {
    if (entry === null || typeof entry !== "object") continue;
    const root = (entry as { _root?: unknown })._root;
    if (isNode(root)) out.push(root);
  }
  return out;
}

/** Constraints applied so far, in order (`_constraints`). */
export function constraintsOf(tree: object): number[][] {
  const constraints = (tree as unknown as { _constraints?: unknown })._constraints;
  if (!Array.isArray(constraints)) return [];
  return constraints.map((constraint) => (Array.isArray(constraint) ? constraint.slice() : []));
}

const subsets = new WeakMap<object, number[]>();

export function rememberSubset(tree: object, subset: readonly number[]): void {
  subsets.set(tree, [...subset]);
}

export function recallSubset(tree: object): number[] | undefined {
  return subsets.get(tree);
}

/* -------------------------------------------------------------------------- */
/* Tree statistics                                                             */
/* -------------------------------------------------------------------------- */

export interface PQStats {
  nodes: number;
  internal: number;
  leaves: number;
  pNodes: number;
  qNodes: number;
  height: number;
}

export function pqStats(root: PQNodeView | null): PQStats {
  const stats: PQStats = { nodes: 0, internal: 0, leaves: 0, pNodes: 0, qNodes: 0, height: 0 };
  if (root === null) return stats;
  const stack: Array<{ node: PQNodeView; depth: number }> = [{ node: root, depth: 1 }];
  while (stack.length > 0 && stats.nodes < 2000) {
    const item = stack.pop() as { node: PQNodeView; depth: number };
    stats.nodes += 1;
    stats.height = Math.max(stats.height, item.depth);
    if (item.node.kind === "leaf") {
      stats.leaves += 1;
    } else {
      stats.internal += 1;
      if (item.node.kind === "P") stats.pNodes += 1;
      else stats.qNodes += 1;
      for (const child of item.node.children) stack.push({ node: child, depth: item.depth + 1 });
    }
  }
  return stats;
}

/** Frontier of the real tree: leaf order in child order. */
export function frontierOf(root: PQNodeView | null, limit = 2000): number[] {
  const out: number[] = [];
  if (root === null) return out;
  const stack: PQNodeView[] = [root];
  while (stack.length > 0 && out.length < limit) {
    const node = stack.pop() as PQNodeView;
    if (node.kind === "leaf") {
      out.push(node.element);
    } else {
      for (let index = node.children.length - 1; index >= 0; index--) {
        stack.push(node.children[index] as PQNodeView);
      }
    }
  }
  return out;
}

/* -------------------------------------------------------------------------- */
/* Rendering                                                                   */
/* -------------------------------------------------------------------------- */

interface Placed {
  node: PQNodeView;
  x: number;
  y: number;
  depth: number;
  inSubset: number;
  size: number;
}

const LEAF_GAP = 46;
const LEVEL_GAP = 62;

/** Draw a real PQ tree: P = circle (unordered), Q = rectangle (ordered), leaves = discs. */
export function renderPQTree(
  host: HTMLElement,
  root: PQNodeView | null,
  options: {
    subset?: readonly number[] | undefined;
    nullTree: boolean;
    caption: string;
    frontier?: readonly number[];
    maxNodes?: number;
  },
): void {
  if (root === null) {
    renderEmpty(
      host,
      options.nullTree
        ? "tree is NULL — the last reduction left no admissible permutation"
        : "empty PQ-tree",
    );
    return;
  }
  const subset = new Set(options.subset ?? []);
  const width = Math.max(hostWidth(host, 720), 460);
  const placed: Placed[] = [];
  const maxNodes = options.maxNodes ?? 260;
  let leaves = 0;
  let maxDepth = 0;
  let truncated = false;

  const walk = (node: PQNodeView, depth: number): Placed => {
    if (placed.length >= maxNodes) {
      truncated = true;
      const stub: Placed = { node, x: leaves * LEAF_GAP, y: depth * LEVEL_GAP, depth, inSubset: 0, size: 1 };
      if (node.kind === "leaf") leaves += 1;
      return stub;
    }
    maxDepth = Math.max(maxDepth, depth);
    if (node.kind === "leaf") {
      const record: Placed = {
        node,
        x: leaves * LEAF_GAP,
        y: depth * LEVEL_GAP,
        depth,
        inSubset: subset.has(node.element) ? 1 : 0,
        size: 1,
      };
      leaves += 1;
      placed.push(record);
      return record;
    }
    const children = node.children.map((child) => walk(child, depth + 1));
    const x = children.length === 0 ? leaves * LEAF_GAP : (children[0] as Placed).x + ((children[children.length - 1] as Placed).x - (children[0] as Placed).x) / 2;
    const record: Placed = {
      node,
      x,
      y: depth * LEVEL_GAP,
      depth,
      inSubset: children.reduce((total, child) => total + child.inSubset, 0),
      size: children.reduce((total, child) => total + child.size, 0),
    };
    placed.push(record);
    return record;
  };

  walk(root, 0);
  const contentWidth = Math.max(width, leaves * LEAF_GAP + 60);
  shift(placed, contentWidth, 28);
  const height = maxDepth * LEVEL_GAP + 96;
  const svg = svgRoot(host, contentWidth, height, { minWidth: contentWidth });
  host.prepend(captionEl(options.caption));

  const byNode = new Map<PQNodeView, Placed>();
  for (const item of placed) byNode.set(item.node, item);

  // Edges first, under the nodes.
  for (const item of placed) {
    if (item.node.kind === "leaf") continue;
    const parent = byNode.get(item.node);
    if (parent === undefined) continue;
    for (const child of item.node.children) {
      const childPlaced = byNode.get(child);
      if (childPlaced === undefined) continue;
      svg.append(
        svgEl("line", {
          x1: parent.x,
          y1: parent.y + 14,
          x2: childPlaced.x,
          y2: childPlaced.y - 14,
          stroke: theme.edge,
          "stroke-width": 1,
        }),
      );
    }
  }

  for (const item of placed) {
    const partial = item.inSubset > 0 && item.inSubset < item.size;
    const full = item.inSubset > 0 && item.inSubset === item.size;
    if (item.node.kind === "leaf") {
      const hot = subset.has(item.node.element);
      svg.append(
        svgEl("circle", {
          cx: item.x,
          cy: item.y,
          r: 12,
          fill: hot ? theme.hotSoft : theme.node,
          stroke: hot ? theme.hot : theme.nodeStroke,
          "stroke-width": hot ? 2 : 1,
        }),
      );
      svg.append(
        haloText(item.x, item.y + 1, String(item.node.element), {
          size: 10,
          fill: hot ? theme.hot : theme.nodeText,
          mono: true,
          weight: 600,
        }),
      );
      continue;
    }
    const isP = item.node.kind === "P";
    const tint = full ? theme.good : partial ? theme.hot : theme.accent;
    const fill = full ? theme.goodSoft : partial ? theme.hotSoft : theme.node;
    if (isP) {
      svg.append(
        svgEl("circle", {
          cx: item.x,
          cy: item.y,
          r: 14,
          fill,
          stroke: tint,
          "stroke-width": item.inSubset > 0 ? 2 : 1.4,
        }),
      );
      svg.append(
        haloText(item.x, item.y + 1, "P", {
          size: 10,
          fill: tint,
          mono: true,
          weight: 700,
        }),
      );
    } else {
      svg.append(
        svgEl("rect", {
          x: item.x - 16,
          y: item.y - 11,
          width: 32,
          height: 22,
          rx: 5,
          fill,
          stroke: tint,
          "stroke-width": item.inSubset > 0 ? 2 : 1.4,
        }),
      );
      svg.append(
        haloText(item.x, item.y + 1, "Q", {
          size: 10,
          fill: tint,
          mono: true,
          weight: 700,
        }),
      );
    }
    if (item.node.kind === "P" || item.node.kind === "Q") {
      svg.append(
        haloText(item.x + 19, item.y - 12, `${item.inSubset}/${item.size}`, {
          size: 8,
          fill: partial ? theme.hot : theme.faint,
          mono: true,
          anchor: "start",
        }),
      );
    }
  }

  const frontier = options.frontier ?? frontierOf(root);
  svg.append(
    haloText(16, height - 26, `frontier: ${frontier.join(" ")}`, {
      size: 10,
      fill: theme.muted,
      mono: true,
      anchor: "start",
    }),
  );
  if (truncated) {
    svg.append(
      haloText(16, height - 12, `drawing capped at ${maxNodes} nodes`, {
        size: 9,
        fill: theme.faint,
        mono: true,
        anchor: "start",
      }),
    );
  }
}

function shift(placed: Placed[], width: number, pad: number): void {
  const minX = placed.length === 0 ? 0 : Math.min(...placed.map((item) => item.x));
  const maxX = placed.length === 0 ? 0 : Math.max(...placed.map((item) => item.x));
  const offset = pad + (width - pad * 2 - (maxX - minX)) / 2 - minX;
  for (const item of placed) item.x += offset;
}

/** Circular order of a PC-tree: consecutive frontier elements are joined around a ring. */
export function renderPCCircle(
  host: HTMLElement,
  order: readonly number[],
  subset: readonly number[],
  caption: string,
): void {
  if (order.length === 0) {
    renderEmpty(host, "PC-tree is NULL — no circular order remains");
    return;
  }
  const width = Math.max(hostWidth(host, 720), 420);
  const height = 300;
  const svg = svgRoot(host, width, height, { minWidth: 420 });
  host.prepend(captionEl(caption));
  const cx = width / 2;
  const cy = height / 2;
  const radius = Math.min(width, height) / 2 - 46;
  const count = order.length;
  const pointAt = (index: number) => {
    const angle = -Math.PI / 2 + (index / count) * Math.PI * 2;
    return { x: cx + Math.cos(angle) * radius, y: cy + Math.sin(angle) * radius };
  };
  const hot = new Set(subset);
  for (let index = 0; index < count; index++) {
    const from = pointAt(index);
    const to = pointAt((index + 1) % count);
    const both = hot.has(order[index] as number) && hot.has(order[(index + 1) % count] as number);
    svg.append(
      svgEl("line", {
        x1: from.x,
        y1: from.y,
        x2: to.x,
        y2: to.y,
        stroke: both ? theme.hot : theme.edge,
        "stroke-width": both ? 3 : 1.2,
        "stroke-opacity": both ? 0.9 : 0.55,
      }),
    );
  }
  for (let index = 0; index < count; index++) {
    const point = pointAt(index);
    const element = order[index] as number;
    const isHot = hot.has(element);
    svg.append(
      svgEl("circle", {
        cx: point.x,
        cy: point.y,
        r: 13,
        fill: isHot ? theme.hotSoft : theme.node,
        stroke: isHot ? theme.hot : theme.nodeStroke,
        "stroke-width": isHot ? 2 : 1,
      }),
    );
    svg.append(
      haloText(point.x, point.y + 1, String(element), {
        size: 10,
        fill: isHot ? theme.hot : theme.nodeText,
        mono: true,
        weight: 600,
      }),
    );
  }
  svg.append(
    haloText(14, height - 14, "circular order: cut before element 0", {
      size: 9,
      fill: theme.faint,
      mono: true,
      anchor: "start",
    }),
  );
}

/* -------------------------------------------------------------------------- */
/* Parameters and graph building                                               */
/* -------------------------------------------------------------------------- */

export const subsetParam: ParamDescriptor = {
  name: "subset",
  type: "number[]",
  required: true,
  kind: "json",
  default: "[2, 3, 4]",
  placeholder: "[2, 3, 4]",
  description: "Element indices that must become consecutive; duplicates are ignored, empty and universal subsets are trivially consecutive.",
};

export function readSubset(raw: unknown, universe: number): number[] {
  if (!Array.isArray(raw)) throw new TypeError("subset must be an array of element indices");
  const seen = new Set<number>();
  for (const element of raw) {
    if (typeof element !== "number" || !Number.isInteger(element)) {
      throw new TypeError("subset elements must be integers");
    }
    if (element < 0 || element >= universe) {
      throw new RangeError(`subset element ${element} is out of range 0..${universe - 1}`);
    }
    seen.add(element);
  }
  return [...seen];
}

export const universeParam: ParamDescriptor = {
  name: "universe",
  type: "number",
  required: true,
  kind: "integer",
  default: "9",
  placeholder: "9",
  description: "Number of elements the tree orders.",
};

export const rowsParam: ParamDescriptor = {
  name: "rows",
  type: "number[][]",
  required: true,
  kind: "json",
  default: "[[0,1,2],[2,3],[5,6,7],[1,4]]",
  placeholder: "[[0,1,2],[2,3]]",
  description: "Rows of a 0/1 matrix, each given as the column indices that contain a one.",
};

export const columnsParam: ParamDescriptor = {
  name: "columns",
  type: "number",
  required: true,
  kind: "integer",
  default: "8",
  placeholder: "8",
  description: "Number of columns in the matrix.",
};

export const verticesParam: ParamDescriptor = {
  name: "vertices",
  type: "number",
  required: true,
  kind: "integer",
  default: "5",
  placeholder: "5",
  description: "Vertex count; vertices are labelled 0..n−1.",
};

export const edgesParam: ParamDescriptor = {
  name: "edges",
  type: "number[][]",
  required: true,
  kind: "json",
  default: "[[0,1],[1,2],[2,3],[3,4],[4,0]]",
  placeholder: "[[0,1],[1,2]]",
  description: "Undirected edges as [u, v] pairs.",
};

/** Build a real `AdjacencyList` from a vertex count and an edge list. */
export function buildGraph(vertices: unknown, edges: unknown): Graph {
  if (typeof vertices !== "number" || !Number.isInteger(vertices) || vertices < 0) {
    throw new RangeError("vertices must be a non-negative integer");
  }
  if (!Array.isArray(edges)) throw new TypeError("edges must be an array of [u, v] pairs");
  const graph = new AdjacencyList();
  for (let vertex = 0; vertex < vertices; vertex++) graph.addVertex(vertex);
  for (let index = 0; index < edges.length; index++) {
    const edge = edges[index] as unknown;
    if (!Array.isArray(edge) || edge.length !== 2) throw new TypeError(`edges[${index}] must be [u, v]`);
    const [u, v] = edge as [unknown, unknown];
    if (typeof u !== "number" || typeof v !== "number" || !Number.isInteger(u) || !Number.isInteger(v)) {
      throw new TypeError(`edges[${index}] must contain integer vertex ids`);
    }
    if (u < 0 || u >= vertices || v < 0 || v >= vertices) {
      throw new RangeError(`edges[${index}] is out of range`);
    }
    graph.addEdge(u, v);
  }
  return graph;
}
