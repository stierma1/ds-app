/**
 * PHASE 6 — shared plumbing for the quadtree/octree adapters.
 *
 * The library stores 2-D quadtrees in `PointQuadtree.root` (protected) and the bucket variants
 * (`PRQuadtree`, `Octree`) in `BucketQuadtreeBase.root` (protected), and the
 * linear quadtree in a private `cells: Map<bigint, LinearCell>`. TypeScript `private`/`protected`
 * are erased at runtime, so the adapters read those fields and validate their shape before use.
 * Nothing here invents nodes: when a field is missing the page shows an explicit empty state.
 */
import type { Bounds } from "@ds/core/index.ts";
import { childIndex } from "@ds/quadtrees/index.ts";
import type { ParamDescriptor } from "../../registry/types.ts";
import { parsePoint } from "../spatial/shared.ts";
import type { Domain, Pt, RectSpec, SplitSpec } from "../spatial/spatial-viz.ts";

/** Cells deeper than this are counted but not drawn; every page states the hidden count. */
export const DRAW_DEPTH_CAP = 5;

/* -------------------------------------------------------------------------- */
/* Live-node shapes (structural, validated before use)                         */
/* -------------------------------------------------------------------------- */

export interface EntryView {
  point: number[];
  value: unknown;
  active?: boolean;
  seq?: number;
}

export interface PointNodeView {
  bounds: Bounds;
  depth: number;
  entry: EntryView;
  duplicates?: EntryView[];
  overflow?: EntryView[];
  children: Array<PointNodeView | null> | null;
}

export interface BucketNodeView {
  bounds: Bounds;
  depth: number;
  entries: EntryView[];
  children: BucketNodeView[] | null;
}

export interface LinearCellView {
  code: bigint;
  bounds: Bounds;
  entries: EntryView[];
}

function isBounds(value: unknown): value is Bounds {
  if (typeof value !== "object" || value === null) return false;
  const bounds = value as Bounds;
  return Array.isArray(bounds.min) && Array.isArray(bounds.max) && bounds.min.length >= 2;
}

/** Read `PointQuadtree.root` without pretending it is public. */
export function pointRootOf(instance: object): PointNodeView | null {
  const root = (instance as { root?: unknown }).root;
  if (root === null || root === undefined) return null;
  if (typeof root !== "object") return null;
  const node = root as PointNodeView;
  if (!isBounds(node.bounds) || !("entry" in node)) return null;
  return node;
}

/** Read `BucketQuadtreeBase.root` (PR quadtree / octree) without pretending it is public. */
export function bucketRootOf(instance: object): BucketNodeView | null {
  const root = (instance as { root?: unknown }).root;
  if (root === null || root === undefined) return null;
  if (typeof root !== "object") return null;
  const node = root as BucketNodeView;
  if (!isBounds(node.bounds) || !Array.isArray(node.entries)) return null;
  return node;
}

/** Read `LinearQuadtree.cells` (a private Map) and return its occupied cells. */
export function linearCellsOf(instance: object): LinearCellView[] | null {
  const cells = (instance as { cells?: unknown }).cells;
  if (!(cells instanceof Map)) return null;
  const out: LinearCellView[] = [];
  for (const cell of cells.values()) {
    const candidate = cell as LinearCellView;
    if (isBounds(candidate.bounds) && typeof candidate.code === "bigint") out.push(candidate);
  }
  return out;
}

/* -------------------------------------------------------------------------- */
/* Traversal                                                                   */
/* -------------------------------------------------------------------------- */

export function walkPointNodes(
  root: PointNodeView | null,
  visit: (node: PointNodeView) => void,
): void {
  if (root === null) return;
  const stack: PointNodeView[] = [root];
  while (stack.length > 0) {
    const node = stack.pop() as PointNodeView;
    visit(node);
    if (node.children !== null) {
      for (const child of node.children) {
        if (child !== null) stack.push(child);
      }
    }
  }
}

export function walkBucketNodes(
  root: BucketNodeView | null,
  visit: (node: BucketNodeView) => void,
): void {
  if (root === null) return;
  const stack: BucketNodeView[] = [root];
  while (stack.length > 0) {
    const node = stack.pop() as BucketNodeView;
    visit(node);
    if (node.children !== null) for (const child of node.children) stack.push(child);
  }
}

/** Children considered "present" for a point node (ghost pivots still route their subtrees). */
function pointChildren(node: PointNodeView): PointNodeView[] {
  if (node.children === null) return [];
  return node.children.filter((child): child is PointNodeView => child !== null);
}

function bucketChildren(node: BucketNodeView): BucketNodeView[] {
  return node.children ?? [];
}

/* -------------------------------------------------------------------------- */
/* Statistics                                                                  */
/* -------------------------------------------------------------------------- */

export interface PointStats {
  nodes: number;
  leaves: number;
  maxDepth: number;
  duplicates: number;
  overflow: number;
  ghosts: number;
}

export function pointStats(root: PointNodeView | null): PointStats {
  const stats: PointStats = { nodes: 0, leaves: 0, maxDepth: 0, duplicates: 0, overflow: 0, ghosts: 0 };
  walkPointNodes(root, (node) => {
    stats.nodes += 1;
    stats.maxDepth = Math.max(stats.maxDepth, node.depth);
    if (pointChildren(node).length === 0) stats.leaves += 1;
    stats.duplicates += node.duplicates?.length ?? 0;
    stats.overflow += node.overflow?.length ?? 0;
    if (node.entry.active === false) stats.ghosts += 1;
  });
  return stats;
}

export interface BucketStats {
  nodes: number;
  leaves: number;
  maxDepth: number;
  occupiedLeaves: number;
  entries: number;
  /** Entries per leaf level, deepest first, e.g. "d3:4 d4:12". */
  levels: string;
}

export function bucketStats(root: BucketNodeView | null): BucketStats {
  const stats: BucketStats = { nodes: 0, leaves: 0, maxDepth: 0, occupiedLeaves: 0, entries: 0, levels: "" };
  const byDepth = new Map<number, number>();
  walkBucketNodes(root, (node) => {
    stats.nodes += 1;
    stats.maxDepth = Math.max(stats.maxDepth, node.depth);
    const children = bucketChildren(node);
    if (children.length === 0) {
      stats.leaves += 1;
      if (node.entries.length > 0) {
        stats.occupiedLeaves += 1;
        byDepth.set(node.depth, (byDepth.get(node.depth) ?? 0) + node.entries.length);
      }
    }
    stats.entries += node.entries.length;
  });
  stats.levels = [...byDepth.entries()]
    .sort((a, b) => a[0] - b[0])
    .map(([depth, count]) => `d${depth}:${count}`)
    .join(" ");
  return stats;
}

/* -------------------------------------------------------------------------- */
/* Visible cells and query walks                                               */
/* -------------------------------------------------------------------------- */

export interface CellView {
  bounds: Bounds;
  depth: number;
  count: number;
  entries: EntryView[];
}

/** Point nodes up to `cap`; `hidden` counts the nodes that were pruned from the drawing. */
export function visiblePointNodes(
  root: PointNodeView | null,
  cap = DRAW_DEPTH_CAP,
): { nodes: PointNodeView[]; hidden: number } {
  const nodes: PointNodeView[] = [];
  let hidden = 0;
  walkPointNodes(root, (node) => {
    if (node.depth <= cap) nodes.push(node);
    else hidden += 1;
  });
  return { nodes, hidden };
}

export function visibleBucketCells(
  root: BucketNodeView | null,
  cap = DRAW_DEPTH_CAP,
): { cells: BucketNodeView[]; hidden: number } {
  const cells: BucketNodeView[] = [];
  let hidden = 0;
  walkBucketNodes(root, (node) => {
    if (node.depth <= cap) cells.push(node);
    else hidden += 1;
  });
  return { cells, hidden };
}

/** Leaf buckets (they hold the points), depth-capped. */
export function leafCells(root: BucketNodeView | null, cap = DRAW_DEPTH_CAP): CellView[] {
  const out: CellView[] = [];
  walkBucketNodes(root, (node) => {
    if (bucketChildren(node).length === 0 && node.depth <= cap) {
      out.push({ bounds: node.bounds, depth: node.depth, count: node.entries.length, entries: node.entries });
    }
  });
  return out;
}

/** Every leaf, uncapped, with its entries — used for stats, not drawing. */
export function allLeafCells(root: BucketNodeView | null): CellView[] {
  const out: CellView[] = [];
  walkBucketNodes(root, (node) => {
    if (bucketChildren(node).length === 0) {
      out.push({ bounds: node.bounds, depth: node.depth, count: node.entries.length, entries: node.entries });
    }
  });
  return out;
}

/**
 * Leaves whose cell overlaps a query shape, mirroring the library's descent: a cell is visited
 * when its box intersects the query box (or lies within the radius). This is the candidate set,
 * not an instrumented counter.
 */
export function visitedLeaves(
  root: BucketNodeView | null,
  accept: (bounds: Bounds) => boolean,
  cap = DRAW_DEPTH_CAP,
): CellView[] {
  const out: CellView[] = [];
  const walk = (node: BucketNodeView): void => {
    if (!accept(node.bounds) || node.depth > cap) return;
    const children = bucketChildren(node);
    if (children.length === 0) {
      out.push({ bounds: node.bounds, depth: node.depth, count: node.entries.length, entries: node.entries });
      return;
    }
    for (const child of children) walk(child);
  };
  if (root !== null) walk(root);
  return out;
}

/** Descent path for a point through a point quadtree (routing rule of `childIndex`). */
export function pointPath(root: PointNodeView | null, point: readonly number[]): PointNodeView[] {
  const path: PointNodeView[] = [];
  let node = root;
  while (node !== null) {
    path.push(node);
    const children = node.children;
    if (children === null) break;
    const next = children[childIndex(point, node.entry.point, 2)] ?? null;
    if (next === null) break;
    node = next;
  }
  return path;
}

/** Split lines created by a point node's own pivot (only when it has quadrant children). */
export function pointSplitLines(node: PointNodeView, dimensions = 2): SplitSpec[] {
  if (pointChildren(node).length === 0) return [];
  const bounds = node.bounds;
  const lines: SplitSpec[] = [
    {
      axis: "x",
      at: node.entry.point[0] as number,
      from: bounds.min[1] as number,
      to: bounds.max[1] as number,
      depth: node.depth,
    },
  ];
  if (dimensions >= 2) {
    lines.push({
      axis: "y",
      at: node.entry.point[1] as number,
      from: bounds.min[0] as number,
      to: bounds.max[0] as number,
      depth: node.depth,
    });
  }
  return lines;
}

/* -------------------------------------------------------------------------- */
/* Geometry / chart glue                                                       */
/* -------------------------------------------------------------------------- */

export function rectOf(bounds: Bounds, extra: Partial<RectSpec> = {}): RectSpec {
  return {
    minX: bounds.min[0] as number,
    minY: bounds.min[1] as number,
    maxX: bounds.max[0] as number,
    maxY: bounds.max[1] as number,
    ...extra,
  };
}

export function domainOf(bounds: Bounds): Domain {
  return {
    minX: bounds.min[0] as number,
    minY: bounds.min[1] as number,
    maxX: bounds.max[0] as number,
    maxY: bounds.max[1] as number,
  };
}

/** Point at the centre of a cell, for drawing the query path through leaves. */
export function cellCenter(bounds: Bounds): Pt {
  return {
    x: ((bounds.min[0] as number) + (bounds.max[0] as number)) / 2,
    y: ((bounds.min[1] as number) + (bounds.max[1] as number)) / 2,
  };
}

/** 3-D point parameter for the octree; the shared 2-D `pointParam` cannot express this. */
export function point3Param(name: string, description: string): ParamDescriptor {
  return {
    name,
    type: "Point (x, y, z)",
    required: true,
    kind: "string",
    placeholder: "[4.5, 6.1, 3.2]",
    description,
    parse: (raw) => parsePoint(raw, 3, name),
  };
}

/* -------------------------------------------------------------------------- */
/* Morton-code helpers                                                         */
/* -------------------------------------------------------------------------- */

/** Quadrant digit at each level, LSB (deepest) first: e.g. [3, 1, 0]. */
export function mortonDigits(code: bigint, resolution: number): number[] {
  const digits: number[] = [];
  for (let bit = 0; bit < resolution; bit++) {
    digits.push(Number((code >> BigInt(2 * bit)) & 3n));
  }
  return digits;
}

/** Interleaved binary text, most-significant bit first, grouped by level "xx yy". */
export function mortonBinary(code: bigint, resolution: number): string {
  const digits = mortonDigits(code, resolution);
  const groups: string[] = [];
  for (let level = resolution - 1; level >= 0; level--) {
    const digit = digits[level] as number;
    groups.push(`${digit & 1}${(digit >> 1) & 1}`);
  }
  return groups.join(" ");
}

/** `0x1f` — compact label for a cell. */
export function mortonHex(code: bigint): string {
  return `0x${code.toString(16).toUpperCase()}`;
}

/**
 * Decompose a code into the quantized x/y cell coordinates: even bits are x, odd bits are y.
 * This is the code→cell mapping the linear page teaches.
 */
export function mortonCellIndex(
  code: bigint,
  resolution: number,
): { x: number; y: number } {
  let x = 0;
  let y = 0;
  for (let bit = 0; bit < resolution; bit++) {
    const weight = 2 ** bit;
    if (((code >> BigInt(2 * bit)) & 1n) === 1n) x += weight;
    if (((code >> BigInt(2 * bit + 1)) & 1n) === 1n) y += weight;
  }
  return { x, y };
}

/** Read a code from a UI string (`0x1f`, `31`, or `0b11111`). */
export function parseCode(raw: unknown): bigint {
  if (typeof raw === "bigint") return raw;
  if (typeof raw === "number" && Number.isInteger(raw) && raw >= 0) return BigInt(raw);
  const text = String(raw).trim().toLowerCase();
  try {
    if (text.startsWith("0x")) return BigInt(text);
    if (text.startsWith("0b")) return BigInt(text);
    return BigInt(text);
  } catch {
    throw new TypeError("code must be an integer such as 31, 0x1f or 0b11111");
  }
}
