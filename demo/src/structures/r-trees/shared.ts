/**
 * PHASE 6 — shared plumbing for the R-tree / bounding-volume adapters.
 *
 * The six library classes expose the same protected `root` field (`protected`, not `#private`),
 * so every drawing here is the REAL node hierarchy. Node shapes differ only in how children are
 * linked (`children[]` for the R-trees, `left`/`right` for the BVH), which `childNodes()` hides.
 *
 * Nothing in this file invents a tree: if `root` is missing the adapters render an explicit
 * empty state with the reason.
 */
import {
  boundsArea,
  boundsCenter,
  boundsContains,
  boundsEnlargement,
  boundsEqual,
  boundsIntersect,
  boundsIntersectionArea,
  boundsMargin,
  unionBounds,
} from "@ds/r-trees/index.ts";
import type { Bounds } from "@ds/r-trees/index.ts";
import {
  arg,
} from "../../registry/types.ts";
import type { ParamDescriptor, StaticMethodDescriptor } from "../../registry/types.ts";
import {
  computeDomain,
  depthColor,
  drawPartition,
  drawPolyline,
  drawScatter,
  mulberry32,
  valueLabel,
} from "../spatial/spatial-viz.ts";
import type {
  Domain,
  Pt,
  RectSpec,
  SpatialChart,
  SpatialTone,
} from "../spatial/spatial-viz.ts";
import { formatPoint, trimNumber } from "../spatial/shared.ts";

export const DIMENSIONS = 2;
export const MAX_DRAW_DEPTH = 5;
export const MAX_DRAW_NODES = 220;

/* -------------------------------------------------------------------------- */
/* Real-node access                                                            */
/* -------------------------------------------------------------------------- */

export interface EntryView<T> {
  bounds: Bounds;
  value: T;
  hilbert?: bigint;
  region?: Bounds;
}

export interface NodeView<T = unknown> {
  bounds: Bounds;
  leaf: boolean;
  entries?: ReadonlyArray<EntryView<T>>;
  children?: ReadonlyArray<NodeView<T>>;
  left?: NodeView<T> | null;
  right?: NodeView<T> | null;
  level?: number;
  region?: Bounds;
}

/** Read the live root and verify its shape before trusting it. */
export function rootOf<T>(tree: object): NodeView<T> | null {
  const root = (tree as unknown as { root?: NodeView<T> | null }).root;
  if (root === null || root === undefined) return null;
  if (typeof root !== "object" || !("bounds" in root) || !("leaf" in root)) return null;
  return root;
}

/** Children in draw order, for both the R-tree (`children`) and BVH (`left`/`right`) shapes. */
export function childNodes<T>(node: NodeView<T>): NodeView<T>[] {
  if (Array.isArray(node.children)) return node.children as NodeView<T>[];
  const out: NodeView<T>[] = [];
  if (node.left) out.push(node.left);
  if (node.right) out.push(node.right);
  return out;
}

export function leafEntries<T>(node: NodeView<T>): EntryView<T>[] {
  return (node.entries ?? []) as EntryView<T>[];
}

export function isLeaf<T>(node: NodeView<T>): boolean {
  return node.leaf || childNodes(node).length === 0;
}

/** Stable identity for a node across renders: enough for highlight sets, not a hash. */
export function nodeKey(node: NodeView<unknown>, depth = -1): string {
  return `${depth}:${boundsKey(node.bounds)}`;
}

export function boundsKey(bounds: Bounds): string {
  return `${trimNumber(bounds.min[0] as number)},${trimNumber(bounds.min[1] as number)}|${trimNumber(
    bounds.max[0] as number,
  )},${trimNumber(bounds.max[1] as number)}`;
}

export interface WalkNode<T> {
  node: NodeView<T>;
  depth: number;
  parent: NodeView<T> | null;
}

/** Pre-order walk with the real depth; capped so a pathological tree cannot hang the UI. */
export function walkNodes<T>(root: NodeView<T> | null, limit = MAX_DRAW_NODES): WalkNode<T>[] {
  const out: WalkNode<T>[] = [];
  if (root === null) return out;
  const stack: WalkNode<T>[] = [{ node: root, depth: 0, parent: null }];
  while (stack.length > 0 && out.length < limit) {
    const item = stack.pop() as WalkNode<T>;
    out.push(item);
    const kids = childNodes(item.node);
    for (let index = kids.length - 1; index >= 0; index--) {
      stack.push({ node: kids[index] as NodeView<T>, depth: item.depth + 1, parent: item.node });
    }
  }
  return out;
}

/** Height measured on the live tree (not the stored `height` getter, which assumes balance). */
export function measuredHeight<T>(root: NodeView<T> | null): number {
  if (root === null) return 0;
  let best = 0;
  for (const { depth, node } of walkNodes(root, 4096)) {
    if (isLeaf(node)) best = Math.max(best, depth + 1);
  }
  return best;
}

/** Logical entries with their physical leaf copies removed (R+ stores a box in every matching leaf). */
export function logicalEntries<T>(root: NodeView<T> | null): EntryView<T>[] {
  const seen = new Set<string>();
  const out: EntryView<T>[] = [];
  for (const { node } of walkNodes(root, 4096)) {
    if (!isLeaf(node)) continue;
    for (const entry of leafEntries(node)) {
      const key = `${valueLabel(entry.value)}|${boundsKey(entry.bounds)}`;
      if (seen.has(key)) continue;
      seen.add(key);
      out.push(entry);
    }
  }
  return out;
}

/** Number of entry copies stored in leaves; exceeds `size` exactly when R+ duplicates. */
export function physicalEntryCount<T>(root: NodeView<T> | null): number {
  let count = 0;
  for (const { node } of walkNodes(root, 4096)) {
    if (isLeaf(node)) count += leafEntries(node).length;
  }
  return count;
}

export function internalNodes<T>(root: NodeView<T> | null): WalkNode<T>[] {
  return walkNodes(root, 4096).filter(({ node }) => !isLeaf(node));
}

export function leafNodes<T>(root: NodeView<T> | null): WalkNode<T>[] {
  return walkNodes(root, 4096).filter(({ node }) => isLeaf(node));
}

/* -------------------------------------------------------------------------- */
/* Geometry                                                                    */
/* -------------------------------------------------------------------------- */

export function rectOf(bounds: Bounds): RectSpec {
  return {
    minX: bounds.min[0] as number,
    minY: bounds.min[1] as number,
    maxX: bounds.max[0] as number,
    maxY: bounds.max[1] as number,
  };
}

export function boxCorners(bounds: Bounds): Pt[] {
  const { minX, minY, maxX, maxY } = rectOf(bounds);
  return [
    { x: minX, y: minY },
    { x: minX, y: maxY },
    { x: maxX, y: minY },
    { x: maxX, y: maxY },
  ];
}

export function domainOf(
  root: NodeView<unknown> | null,
  boxes: readonly Bounds[],
  extra: readonly Pt[] = [],
): Domain {
  const points: Pt[] = [...extra];
  for (const box of boxes) points.push(...boxCorners(box));
  if (root !== null) points.push(...boxCorners(root.bounds));
  return computeDomain(points);
}

export function unionOf(boxes: readonly Bounds[]): Bounds | null {
  if (boxes.length === 0) return null;
  let result = boxes[0] as Bounds;
  for (let index = 1; index < boxes.length; index++) result = unionBounds(result, boxes[index] as Bounds);
  return result;
}

/** Distance from `point` to the nearest point of `bounds` (zero inside). */
export function boxDistance(point: readonly number[], bounds: Bounds): number {
  let sum = 0;
  for (let axis = 0; axis < 2; axis++) {
    const value = point[axis] as number;
    const lo = bounds.min[axis] as number;
    const hi = bounds.max[axis] as number;
    const delta = value < lo ? lo - value : value > hi ? value - hi : 0;
    sum += delta * delta;
  }
  return Math.sqrt(sum);
}

/** Slab test; returns the parameter interval where the ray is inside the box, or null. */
export function rayBoxRange(
  origin: readonly number[],
  direction: readonly number[],
  bounds: Bounds,
  maxDistance = Number.POSITIVE_INFINITY,
): [number, number] | null {
  let tMin = 0;
  let tMax = Number.isFinite(maxDistance) ? maxDistance : Number.POSITIVE_INFINITY;
  for (let axis = 0; axis < 2; axis++) {
    const o = origin[axis] as number;
    const d = direction[axis] as number;
    const lo = bounds.min[axis] as number;
    const hi = bounds.max[axis] as number;
    if (Math.abs(d) < 1e-12) {
      if (o < lo || o > hi) return null;
      continue;
    }
    let t1 = (lo - o) / d;
    let t2 = (hi - o) / d;
    if (t1 > t2) [t1, t2] = [t2, t1];
    tMin = Math.max(tMin, t1);
    tMax = Math.min(tMax, t2);
    if (tMin > tMax) return null;
  }
  return [tMin, tMax];
}

/* -------------------------------------------------------------------------- */
/* Query memory                                                                */
/* -------------------------------------------------------------------------- */

export interface BoxHit {
  value: unknown;
  distance: number;
}

export type RQuery =
  | { kind: "box"; bounds: Bounds; hits: unknown[]; visited: string[] }
  | { kind: "nearest"; point: number[]; k: number; hits: BoxHit[]; visited: string[] }
  | {
      kind: "ray";
      origin: number[];
      direction: number[];
      maxDistance: number;
      hits: Array<{ value: unknown; tMin: number; tMax: number }>;
      visited: string[];
    };

const queries = new WeakMap<object, RQuery>();

export function rememberQuery(tree: object, query: RQuery | undefined): void {
  if (query === undefined) queries.delete(tree);
  else queries.set(tree, query);
}

export function recallQuery(tree: object): RQuery | undefined {
  return queries.get(tree);
}

export function describeQuery(query: RQuery | undefined): string {
  if (query === undefined) return "no query yet";
  switch (query.kind) {
    case "box":
      return `search(${formatBox(query.bounds)}) → ${query.hits.length} hit${query.hits.length === 1 ? "" : "s"}`;
    case "nearest":
      return `nearest(${formatPoint(query.point)}, k=${query.k}) → ${query.hits.length} hit${query.hits.length === 1 ? "" : "s"}`;
    case "ray":
      return `raycast(${formatPoint(query.origin)}, ${formatPoint(query.direction)}) → ${query.hits.length} hit${query.hits.length === 1 ? "" : "s"}`;
  }
}

/** Node keys whose MBR intersects the query, in the same prune order the library uses. */
export function replayBoxQuery<T>(root: NodeView<T> | null, query: Bounds): string[] {
  const visited: string[] = [];
  const walk = (node: NodeView<T>, depth: number): void => {
    visited.push(nodeKey(node, depth));
    if (!boundsIntersect(node.bounds, query)) return;
    if (isLeaf(node)) return;
    for (const child of childNodes(node)) walk(child, depth + 1);
  };
  if (root !== null) walk(root, 0);
  return visited;
}

/** Branch-and-bound replay of nearest(): children ordered by box distance, pruned by the k-th. */
export function replayNearest<T>(root: NodeView<T> | null, point: readonly number[], k: number): string[] {
  const visited: string[] = [];
  const best: number[] = [];
  const visit = (node: NodeView<T>, depth: number): void => {
    visited.push(nodeKey(node, depth));
    if (isLeaf(node)) {
      for (const entry of leafEntries(node)) {
        best.push(boxDistance(point, entry.bounds));
        best.sort((a, b) => a - b);
        if (best.length > k) best.pop();
      }
      return;
    }
    const kids = childNodes(node)
      .map((child) => ({ child, distance: boxDistance(point, child.bounds) }))
      .sort((a, b) => a.distance - b.distance);
    for (const kid of kids) {
      const threshold = best.length >= k ? (best[best.length - 1] as number) : Number.POSITIVE_INFINITY;
      if (kid.distance > threshold) continue;
      visit(kid.child, depth + 1);
    }
  };
  if (root !== null) visit(root, 0);
  return visited;
}

/** Replay of a radius query: visit nodes whose MBR is within `radius` of the point. */
export function replayRange<T>(root: NodeView<T> | null, point: readonly number[], radius: number): string[] {
  const visited: string[] = [];
  const walk = (node: NodeView<T>, depth: number): void => {
    visited.push(nodeKey(node, depth));
    if (boxDistance(point, node.bounds) > radius) return;
    if (isLeaf(node)) return;
    for (const child of childNodes(node)) walk(child, depth + 1);
  };
  if (root !== null) walk(root, 0);
  return visited;
}

/** Replay of the BVH ray traversal; a node is visited exactly when the slab test hits its AABB. */
export function replayRay<T>(
  root: NodeView<T> | null,
  origin: readonly number[],
  direction: readonly number[],
  maxDistance: number,
): string[] {
  const visited: string[] = [];
  const walk = (node: NodeView<T>, depth: number): void => {
    visited.push(nodeKey(node, depth));
    if (rayBoxRange(origin, direction, node.bounds, maxDistance) === null) return;
    if (isLeaf(node)) return;
    for (const child of childNodes(node)) walk(child, depth + 1);
  };
  if (root !== null) walk(root, 0);
  return visited;
}

/* -------------------------------------------------------------------------- */
/* Stats                                                                       */
/* -------------------------------------------------------------------------- */

export interface TreeStats {
  nodes: number;
  internal: number;
  leaves: number;
  height: number;
  entries: number;
  copies: number;
  fill: number;
  capacity: number;
}

export function treeStats(
  root: NodeView<unknown> | null,
  capacity: number,
  size: number,
  leafCapacity = capacity,
): TreeStats {
  let nodes = 0;
  let internal = 0;
  let leaves = 0;
  let used = 0;
  let copies = 0;
  let height = 0;
  for (const { node, depth } of walkNodes(root, 4096)) {
    nodes++;
    height = Math.max(height, depth + 1);
    if (isLeaf(node)) {
      leaves++;
      const count = leafEntries(node).length;
      copies += count;
      used += count;
    } else {
      internal++;
      used += childNodes(node).length;
    }
  }
  const slots = internal * Math.max(capacity, 1) + leaves * Math.max(leafCapacity, 1);
  return {
    nodes,
    internal,
    leaves,
    height,
    entries: size,
    copies,
    fill: slots === 0 ? 0 : used / slots,
    capacity,
  };
}

export interface OverlapReport {
  /** Sum of pairwise intersection areas between siblings, over every internal node. */
  area: number;
  /** Number of sibling pairs with positive-area overlap (shared edges do not count). */
  pairs: number;
  /** Node keys of every child that overlaps a sibling. */
  offenders: Set<string>;
}

/** Measured sibling MBR overlap — the R+ property, and the R-tree/R* weakness. */
export function siblingOverlap(root: NodeView<unknown> | null): OverlapReport {
  const report: OverlapReport = { area: 0, pairs: 0, offenders: new Set() };
  for (const { node, depth } of internalNodes(root)) {
    const kids = childNodes(node);
    for (let i = 0; i < kids.length; i++) {
      for (let j = i + 1; j < kids.length; j++) {
        const area = boundsIntersectionArea((kids[i] as NodeView<unknown>).bounds, (kids[j] as NodeView<unknown>).bounds);
        if (area > 0) {
          report.area += area;
          report.pairs++;
          report.offenders.add(nodeKey(kids[i] as NodeView<unknown>, depth + 1));
          report.offenders.add(nodeKey(kids[j] as NodeView<unknown>, depth + 1));
        }
      }
    }
  }
  return report;
}

/* -------------------------------------------------------------------------- */
/* Ops memory: which node was split (R*)                                       */
/* -------------------------------------------------------------------------- */

const splitMarks = new WeakMap<object, Set<string>>();
const splitCounts = new WeakMap<object, number>();

/** Compare this render's internal nodes with the previous render and record the new ones. */
export function markNewNodes(tree: object, root: NodeView<unknown> | null): Set<string> {
  const current = new Set<string>();
  for (const { node, depth } of walkNodes(root, 4096)) {
    if (!isLeaf(node)) current.add(nodeKey(node, depth));
  }
  const previous = splitMarks.get(tree);
  splitMarks.set(tree, current);
  if (previous === undefined) {
    splitCounts.set(tree, 0);
    return new Set();
  }
  const fresh = new Set<string>();
  for (const key of current) if (!previous.has(key)) fresh.add(key);
  splitCounts.set(tree, fresh.size);
  return fresh;
}

export function lastSplitCount(tree: object): number {
  return splitCounts.get(tree) ?? 0;
}

/* -------------------------------------------------------------------------- */
/* Box parsing + formatting                                                    */
/* -------------------------------------------------------------------------- */

const BOX_HINT =
  'a box such as [2, 2, 6, 6] (minX, minY, maxX, maxY) or {"x": 2, "y": 2, "w": 4, "h": 4}';

function boxFromRaw(raw: unknown): number[] | null {
  if (Array.isArray(raw)) {
    if (raw.length === 4 && raw.every((item) => typeof item === "number")) return raw as number[];
    if (raw.length === 2 && Array.isArray(raw[0]) && Array.isArray(raw[1])) {
      const a = raw[0] as number[];
      const b = raw[1] as number[];
      if (a.length === 2 && b.length === 2) return [a[0] as number, a[1] as number, b[0] as number, b[1] as number];
    }
    return null;
  }
  if (typeof raw === "object" && raw !== null) {
    const record = raw as {
      x?: unknown; y?: unknown; w?: unknown; h?: unknown; width?: unknown; height?: unknown;
      min?: unknown; max?: unknown;
    };
    if (
      typeof record.x === "number" && typeof record.y === "number" &&
      typeof (record.w ?? record.width) === "number" && typeof (record.h ?? record.height) === "number"
    ) {
      const w = (record.w ?? record.width) as number;
      const h = (record.h ?? record.height) as number;
      return [record.x, record.y, record.x + w, record.y + h];
    }
    if (Array.isArray(record.min) && Array.isArray(record.max)) {
      const min = record.min as number[];
      const max = record.max as number[];
      if (min.length === 2 && max.length === 2) return [min[0] as number, min[1] as number, max[0] as number, max[1] as number];
    }
  }
  return null;
}

/** Parse every accepted box form into a `Bounds`, rejecting inverted or non-finite boxes. */
export function parseBox(raw: unknown, name = "bounds"): Bounds {
  let values: number[] | null = null;
  if (typeof raw === "string") {
    const text = raw.trim();
    if (text.startsWith("[") || text.startsWith("{")) {
      try {
        values = boxFromRaw(JSON.parse(text) as unknown);
      } catch {
        values = null;
      }
    }
    if (values === null) {
      const parts = text.split(/[,\s]+/).filter((part) => part.length > 0).map(Number);
      if (parts.length === 4 && parts.every((value) => Number.isFinite(value))) values = parts;
    }
  } else {
    values = boxFromRaw(raw);
  }
  if (values === null) throw new TypeError(`${name} must be ${BOX_HINT}`);
  if (!values.every((value) => Number.isFinite(value))) {
    throw new TypeError(`${name} coordinates must be finite numbers`);
  }
  const [minX, minY, maxX, maxY] = values as [number, number, number, number];
  if (minX > maxX || minY > maxY) {
    throw new RangeError(`${name} must have minX ≤ maxX and minY ≤ maxY: ${BOX_HINT}`);
  }
  return { min: [minX, minY], max: [maxX, maxY] };
}

/** Free-form JSON parameter, used by deserialize() statics. */
export function jsonParam(name: string, placeholder: string, description: string): ParamDescriptor {
  return { name, type: "string | object", required: true, kind: "json", placeholder, description };
}

/** Required text parameter; `invoke` parses it with `parseBox` so both accepted forms work. */
export function boxParam(name: string, description: string): ParamDescriptor {
  return {
    name,
    type: "Bounds (x0, y0, x1, y1)",
    required: true,
    kind: "string",
    placeholder: "[2, 2, 6, 6]",
    description: `${description} Also accepts {"x": 2, "y": 2, "w": 4, "h": 4}.`,
  };
}

export function formatBox(bounds: Bounds): string {
  return `[${(bounds.min[0] as number).toFixed(2).replace(/\.?0+$/, "")}, ${(bounds.min[1] as number)
    .toFixed(2)
    .replace(/\.?0+$/, "")}, ${(bounds.max[0] as number).toFixed(2).replace(/\.?0+$/, "")}, ${(bounds.max[1] as number)
    .toFixed(2)
    .replace(/\.?0+$/, "")}]`;
}

export function boundsText(bounds: Bounds): string {
  return `${formatBox(bounds)} · ${boundsArea(bounds).toFixed(2)} area`;
}

export interface BoxEntryParamOptions {
  name?: string;
}

/** Parse `[[bounds, value], ...]`, bare `[bounds, ...]`, or `{x, y, w, h, value}` objects. */
export function parseBoxEntries(raw: unknown): Array<[Bounds, unknown]> {
  if (!Array.isArray(raw)) {
    throw new TypeError(
      'entries must be a JSON array like [[[1, 1, 3, 3], "A"], [[4, 4, 6, 6], "B"]]',
    );
  }
  return raw.map((item, index) => {
    if (Array.isArray(item) && item.length === 2) {
      const candidate = item[0] as unknown;
      if (Array.isArray(candidate) || (typeof candidate === "object" && candidate !== null)) {
        return [parseBox(candidate, `entries[${index}][0]`), item[1]];
      }
    }
    if (Array.isArray(item) && item.length === 4 && item.every((value) => typeof value === "number")) {
      return [parseBox(item, `entries[${index}]`), `B${index + 1}`];
    }
    if (typeof item === "object" && item !== null) {
      const record = item as { value?: unknown };
      return [parseBox(item, `entries[${index}]`), record.value ?? `B${index + 1}`];
    }
    throw new TypeError(`entries[${index}] is not a box: ${BOX_HINT}`);
  });
}

/** JSON parameter for build()/bulkLoad(). */
export function entriesParam(name: string, description: string): ParamDescriptor {
  return {
    name,
    type: "Iterable<[Bounds, T]>",
    required: true,
    kind: "json",
    placeholder: '[[[1, 1, 3, 3], "A"], [[4, 4, 6, 6], "B"]]',
    description: `${description} Bare boxes get the labels B1, B2, …`,
  };
}

/* -------------------------------------------------------------------------- */
/* Deterministic box set                                                       */
/* -------------------------------------------------------------------------- */

export interface SeedBox {
  bounds: Bounds;
  label: string;
}

export interface BoxSetOptions {
  min?: number;
  max?: number;
  /** Box width/height range as a fraction of one grid cell. */
  minSize?: number;
  maxSize?: number;
}

/**
 * Deterministic small rectangles on a jittered grid. They overlap a little, so MBRs actually
 * nest and the split heuristics have something to work with.
 */
export function makeBoxSet(seed: number, count: number, options: BoxSetOptions = {}): SeedBox[] {
  const min = options.min ?? 0;
  const max = options.max ?? 10;
  const minSize = options.minSize ?? 0.22;
  const maxSize = options.maxSize ?? 0.42;
  const random = mulberry32(seed ^ 0x9e3779b9);
  const columns = Math.ceil(Math.sqrt(count));
  const cell = (max - min) / columns;
  const out: SeedBox[] = [];
  for (let index = 0; index < count; index++) {
    const col = index % columns;
    const row = Math.floor(index / columns);
    const jitterX = (random() - 0.5) * cell * 0.28;
    const jitterY = (random() - 0.5) * cell * 0.28;
    const width = cell * (minSize + random() * (maxSize - minSize));
    const height = cell * (minSize + random() * (maxSize - minSize));
    const centerX = min + (col + 0.5) * cell + jitterX;
    const centerY = min + (row + 0.5) * cell + jitterY;
    const halfW = Math.min(width / 2, cell * 0.48);
    const halfH = Math.min(height / 2, cell * 0.48);
    const minX = Math.max(min, centerX - halfW);
    const minY = Math.max(min, centerY - halfH);
    const maxX = Math.min(max, centerX + halfW);
    const maxY = Math.min(max, centerY + halfH);
    out.push({
      bounds: { min: [minX, minY], max: [maxX, maxY] },
      label: `B${index + 1}`,
    });
  }
  return out;
}

/* -------------------------------------------------------------------------- */
/* Drawing                                                                     */
/* -------------------------------------------------------------------------- */

export interface HierarchyOptions {
  visited?: ReadonlySet<string>;
  hitLabels?: ReadonlySet<string>;
  splitNodes?: ReadonlySet<string>;
  maxDepth?: number;
  entryLabels?: boolean;
}

export interface HierarchyResult {
  drawnNodes: number;
  hiddenNodes: number;
  drawnEntries: number;
}

/**
 * Draw the real MBR hierarchy: internal nodes tinted by depth, leaf entries as small boxes.
 * With a remembered query, visited nodes are hot and pruned nodes dim.
 */
export function drawHierarchy<T>(
  chart: SpatialChart,
  root: NodeView<T> | null,
  options: HierarchyOptions = {},
): HierarchyResult {
  const maxDepth = options.maxDepth ?? MAX_DRAW_DEPTH;
  const visited = options.visited;
  const splitNodes = options.splitNodes ?? new Set<string>();
  const rects: RectSpec[] = [];
  let drawnNodes = 0;
  let hiddenNodes = 0;
  let drawnEntries = 0;
  const seenEntries = new Set<string>();
  for (const { node, depth } of walkNodes(root, 8192)) {
    if (depth >= maxDepth && !isLeaf(node)) {
      hiddenNodes++;
      continue;
    }
    if (isLeaf(node)) {
      if (depth > maxDepth) {
        hiddenNodes++;
        continue;
      }
      for (const entry of leafEntries(node)) {
        const label = valueLabel(entry.value);
        const dedupeKey = `${label}|${boundsKey(entry.bounds)}`;
        if (seenEntries.has(dedupeKey)) continue;
        seenEntries.add(dedupeKey);
        const hit = options.hitLabels?.has(label) === true;
        const rect = rectOf(entry.bounds);
        rects.push({
          ...rect,
          depth,
          tone: hit ? "good" : visited === undefined ? "normal" : "dim",
          opacity: hit ? 0.3 : 0.18,
          label: options.entryLabels === false || rect.maxX - rect.minX < 0.02 ? undefined : label,
        });
        drawnEntries++;
      }
      continue;
    }
    drawnNodes++;
    const key = nodeKey(node, depth);
    const isVisited = visited === undefined || visited.has(key);
    const wasSplit = splitNodes.has(key);
    rects.push({
      ...rectOf(node.bounds),
      depth,
      tone: wasSplit ? "hot" : isVisited ? undefined : "dim",
      dashed: wasSplit,
      opacity: wasSplit ? 0.16 : 0.05,
      label: depth === 0 ? `root · ${childNodes(node).length} children` : undefined,
    });
  }
  drawPartition(chart, rects, { labels: true });
  return { drawnNodes, hiddenNodes, drawnEntries };
}

/** Points at the center of each logical entry, for the chart domain and for scatter dots. */
export function entryCenters(entries: readonly EntryView<unknown>[]): Pt[] {
  return entries.map((entry) => ({
    x: ((entry.bounds.min[0] as number) + (entry.bounds.max[0] as number)) / 2,
    y: ((entry.bounds.min[1] as number) + (entry.bounds.max[1] as number)) / 2,
  }));
}

/** Entries as labelled scatter dots (used by the Hilbert-order view). */
export function entryDots(entries: readonly EntryView<unknown>[]): Array<Pt & { label: string }> {
  return entries.map((entry) => {
    const x = ((entry.bounds.min[0] as number) + (entry.bounds.max[0] as number)) / 2;
    const y = ((entry.bounds.min[1] as number) + (entry.bounds.max[1] as number)) / 2;
    return { x, y, label: valueLabel(entry.value) };
  });
}

export function drawEntryCenters(
  chart: SpatialChart,
  entries: readonly EntryView<unknown>[],
  hitLabels: ReadonlySet<string>,
): void {
  const points = entryCenters(entries).map((point, index) => {
    const entry = entries[index] as EntryView<unknown>;
    const label = valueLabel(entry.value);
    return {
      ...point,
      label,
      tone: (hitLabels.has(label) ? "good" : "normal") as SpatialTone,
    };
  });
  drawScatter(chart, points);
}

/* -------------------------------------------------------------------------- */
/* Statics: the module's geometry helpers                                      */
/* -------------------------------------------------------------------------- */

const numberAxisParam: ParamDescriptor = {
  name: "axis",
  type: "0 | 1",
  required: true,
  kind: "integer",
  default: "0",
  placeholder: "0",
  description: "Axis index; 0 is x, 1 is y.",
};

function boxStatic(
  name: string,
  signature: string,
  doc: string,
  params: readonly ParamDescriptor[],
  invoke: (args: readonly unknown[]) => unknown,
  resultKind: StaticMethodDescriptor["resultKind"] = "number",
): StaticMethodDescriptor {
  return { name, signature, doc, params, invoke, resultKind };
}

/**
 * `boundsArea`, `boundsEnlargement`, ... are module-level exports of `@ds/r-trees`, not methods
 * of a tree. Exposing them as statics makes the split heuristics (least area enlargement, least
 * overlap) demonstrable instead of hand-waved.
 */
export const geometryStatics: readonly StaticMethodDescriptor[] = [
  boxStatic(
    "boundsArea",
    "boundsArea(bounds: Bounds): number",
    "Hypervolume of a box; the quantity R-tree splits try to keep small.",
    [boxParam("bounds", "Box to measure.")],
    (args) => boundsArea(parseBox(arg(args, 0, "box"), "bounds")),
  ),
  boxStatic(
    "boundsEnlargement",
    "boundsEnlargement(current: Bounds, addition: Bounds): number",
    "Extra area needed to cover `addition` — the cost of choosing a subtree during insertion.",
    [boxParam("current", "Existing MBR."), boxParam("addition", "Box that must be added.")],
    (args) => boundsEnlargement(parseBox(arg(args, 0, "box"), "current"), parseBox(arg(args, 1, "box"), "addition")),
  ),
  boxStatic(
    "boundsIntersectionArea",
    "boundsIntersectionArea(a: Bounds, b: Bounds): number",
    "Shared area of two boxes; zero when they only touch, which is what R+ sibling regions guarantee.",
    [boxParam("a", "First box."), boxParam("b", "Second box.")],
    (args) => boundsIntersectionArea(parseBox(arg(args, 0, "box"), "a"), parseBox(arg(args, 1, "box"), "b")),
  ),
  boxStatic(
    "boundsMargin",
    "boundsMargin(bounds: Bounds): number",
    "Sum of the edge lengths; R* uses it to break ties between equal-area splits.",
    [boxParam("bounds", "Box to measure.")],
    (args) => boundsMargin(parseBox(arg(args, 0, "box"), "bounds")),
  ),
  boxStatic(
    "unionBounds",
    "unionBounds(a: Bounds, b: Bounds): Bounds",
    "Smallest box containing both inputs — the MBR update applied to every ancestor of a new entry.",
    [boxParam("a", "First box."), boxParam("b", "Second box.")],
    (args) => formatBox(unionBounds(parseBox(arg(args, 0, "box"), "a"), parseBox(arg(args, 1, "box"), "b"))),
    "string",
  ),
  boxStatic(
    "boundsContains",
    "boundsContains(outer: Bounds, inner: Bounds): boolean",
    "True when `inner` lies entirely inside `outer` (the subtree-containment invariant validate() checks).",
    [boxParam("outer", "Candidate container."), boxParam("inner", "Candidate contained box.")],
    (args) => boundsContains(parseBox(arg(args, 0, "box"), "outer"), parseBox(arg(args, 1, "box"), "inner")),
    "boolean",
  ),
  boxStatic(
    "boundsIntersect",
    "boundsIntersect(a: Bounds, b: Bounds): boolean",
    "True when two closed boxes share any point, including a boundary — the query prune test.",
    [boxParam("a", "First box."), boxParam("b", "Second box.")],
    (args) => boundsIntersect(parseBox(arg(args, 0, "box"), "a"), parseBox(arg(args, 1, "box"), "b")),
    "boolean",
  ),
  boxStatic(
    "boundsCenter",
    "boundsCenter(bounds: Bounds, axis: number): number",
    "Midpoint of a box on one axis; the Hilbert key is computed from these coordinates.",
    [boxParam("bounds", "Box to measure."), numberAxisParam],
    (args) => boundsCenter(parseBox(arg(args, 0, "box"), "bounds"), Number(arg(args, 1, "axis"))),
  ),
  boxStatic(
    "boundsEqual",
    "boundsEqual(a: Bounds, b: Bounds): boolean",
    "True when two boxes have identical corners; delete() matches boxes exactly.",
    [boxParam("a", "First box."), boxParam("b", "Second box.")],
    (args) => boundsEqual(parseBox(arg(args, 0, "box"), "a"), parseBox(arg(args, 1, "box"), "b")),
    "boolean",
  ),
];

/* -------------------------------------------------------------------------- */
/* Shared caption / legend bits                                                */
/* -------------------------------------------------------------------------- */

export function captionFor(
  label: string,
  parts: readonly (string | false | undefined)[],
): string {
  return [label, ...parts.filter((part): part is string => typeof part === "string" && part.length > 0)].join(" · ");
}

export function legendVisited(): { label: string; color: string; shape: "line" } {
  return { label: "visited node", color: depthColor(1), shape: "line" };
}

/** Draw the remembered query: box, nearest circle, or ray. */
export function drawQueryOverlay(
  chart: SpatialChart,
  query: RQuery | undefined,
  options: { drawBox?: (chart: SpatialChart, bounds: Bounds, label: string) => void } = {},
): void {
  if (query === undefined) return;
  if (query.kind === "box") {
    const bounds = query.bounds;
    const label = `search · ${query.hits.length} hit${query.hits.length === 1 ? "" : "s"}`;
    options.drawBox?.(chart, bounds, label);
  }
}

/** Segment of a ray clipped to the drawing domain, so the line stays on screen. */
export function raySegment(
  domain: Domain,
  origin: readonly number[],
  direction: readonly number[],
  maxDistance: number,
): Pt[] {
  const diag = Math.hypot(domain.maxX - domain.minX, domain.maxY - domain.minY);
  const limit = Number.isFinite(maxDistance) ? Math.min(maxDistance, diag * 2) : diag * 2;
  const ox = origin[0] as number;
  const oy = origin[1] as number;
  const dx = direction[0] as number;
  const dy = direction[1] as number;
  const length = Math.hypot(dx, dy) || 1;
  return [
    { x: ox, y: oy },
    { x: ox + (dx / length) * limit, y: oy + (dy / length) * limit },
  ];
}

/** Thin wrapper so adapters do not import drawPolyline just for one ray. */
export function drawRay(chart: SpatialChart, points: readonly Pt[], label: string): void {
  drawPolyline(chart, { points, tone: "hot", opacity: 0.7, dashed: false, label });
}

/** `6 of 12 entries hit` style text used in captions. */
export function hitText(hits: number, total: number): string {
  return `${hits}/${total} hit${hits === 1 ? "" : "s"}`;
}

export { boundsIntersectionArea };
