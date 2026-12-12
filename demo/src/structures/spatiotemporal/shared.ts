/**
 * PHASE 7 — shared plumbing for the four spatiotemporal adapters.
 *
 * Every class here keeps its real hierarchy reachable at runtime:
 *   - `TPRTree` / `TPRStarTree` keep `root` (protected) with `MotionNode`s whose `bounds` is a
 *     time-parameterized box measured from the tree's `_now`.
 *   - `HistoricalRTree` keeps `_root` plus the `_versions` snapshot list; every node carries its
 *     own `anchor`, so a slice at time `t` must re-express each box from that anchor.
 *   - `ThreeDRTree` is a plain 3-D `RTree` in `_tree` (space + time) over segment boxes.
 *
 * The drawings below therefore use the library's own `motionBoxAt` / `motionBoxEnvelope`
 * rather than re-deriving the motion model. View time and last query are remembered per
 * instance so a re-render after an unrelated operation keeps the slice the user chose.
 */
import type { Bounds, Point } from "@ds/spatiotemporal/index.ts";
import type { MotionBox } from "@ds/spatiotemporal/index.ts";
import type { ParamDescriptor } from "../../registry/types.ts";
import {
  computeDomain,
  depthColor,
  drawPolyline,
  drawScatter,
  valueLabel,
} from "../spatial/spatial-viz.ts";
import type { SpatialChart } from "../spatial/spatial-viz.ts";
import type { Domain } from "../spatial/spatial-viz.ts";
import { numberParam, trimNumber } from "../spatial/shared.ts";

export interface MotionEntryView {
  id: number;
  value: unknown;
  position: number[];
  velocity: number[];
  /**
   * Write time the position is expressed at. Present on historical R-tree snapshots; the
   * TPR/TPR* records store their position relative to the tree's `_now` and carry no anchor
   * field at all, so callers must supply one (see `motionEntries`).
   */
  anchor?: number;
}

/** True when `values` is a non-empty, all-finite numeric coordinate array. */
export function isFiniteCoordinates(values: readonly unknown[] | undefined): boolean {
  return (
    Array.isArray(values) &&
    values.length > 0 &&
    values.every((value) => typeof value === "number" && Number.isFinite(value))
  );
}

/** True when both corners of a box are finite, i.e. the box can be mapped to pixels. */
export function isFiniteBounds(bounds: Bounds | undefined): boolean {
  return bounds !== undefined && isFiniteCoordinates(bounds.min) && isFiniteCoordinates(bounds.max);
}

export interface MotionNodeView {
  bounds: MotionBox;
  leaf: boolean;
  anchor: number;
  entries?: readonly MotionEntryView[];
  children?: readonly MotionNodeView[];
}

/* -------------------------------------------------------------------------- */
/* Real-node access                                                            */
/* -------------------------------------------------------------------------- */

function isMotionNode(value: unknown): value is MotionNodeView {
  if (value === null || typeof value !== "object") return false;
  const node = value as { bounds?: { min?: unknown }; leaf?: unknown };
  return node.leaf !== undefined && Array.isArray(node.bounds?.min);
}

/** TPR/TPR* keep their root in a protected `root` field. */
export function tprRootOf(tree: object): MotionNodeView | null {
  const root = (tree as unknown as { root?: unknown }).root;
  return isMotionNode(root) ? root : null;
}

/** The historical R-tree keeps the current version in `_root`. */
export function historicalRootOf(tree: object): MotionNodeView | null {
  const root = (tree as unknown as { _root?: unknown })._root;
  return isMotionNode(root) ? root : null;
}

export interface VersionView {
  time: number;
  size: number;
  root: MotionNodeView | null;
}

/** Real snapshot list of the historical R-tree (`_versions`). */
export function versionsOf(tree: object): VersionView[] {
  const versions = (tree as unknown as { _versions?: unknown })._versions;
  if (!Array.isArray(versions)) return [];
  return versions.map((version) => {
    const entry = version as { time?: number; size?: number; root?: unknown };
    return {
      time: entry.time ?? 0,
      size: entry.size ?? 0,
      root: isMotionNode(entry.root) ? entry.root : null,
    };
  });
}

/** Newest version whose time is at most `time`, mirroring the library's version lookup. */
export function versionAt(tree: object, time: number): VersionView | undefined {
  const versions = versionsOf(tree);
  let found: VersionView | undefined;
  for (const version of versions) {
    if (version.time <= time) found = version;
    else break;
  }
  return found;
}

/** Reference time for a TPR tree (`_now`, protected but present). */
export function nowOf(tree: object): number {
  const now = (tree as unknown as { _now?: unknown })._now;
  return typeof now === "number" ? now : 0;
}

/** `_tree` of the 3-D R-tree is a real `RTree` over (space, time). */
export function threeDTreeOf(tree: object): { root?: unknown; size?: number } | null {
  const inner = (tree as unknown as { _tree?: unknown })._tree;
  if (inner === null || typeof inner !== "object") return null;
  return inner as { root?: unknown; size?: number };
}

/** Trajectory records from `_entries` of the 3-D R-tree. */
export interface TrajectoryView {
  id: number;
  value: unknown;
  samples: Array<{ time: number; position: number[] }>;
  boxes: Bounds[];
}

export function trajectoriesOf(tree: object): TrajectoryView[] {
  const entries = (tree as unknown as { _entries?: unknown })._entries;
  if (!(entries instanceof Map)) return [];
  const out: TrajectoryView[] = [];
  for (const value of entries.values()) {
    const entry = value as {
      id?: number;
      value?: unknown;
      samples?: Array<{ time: number; position: number[] }>;
      boxes?: Bounds[];
    };
    if (Array.isArray(entry.samples)) {
      out.push({
        id: entry.id ?? 0,
        value: entry.value,
        samples: entry.samples,
        boxes: entry.boxes ?? [],
      });
    }
  }
  return out.sort((a, b) => a.id - b.id);
}

/* -------------------------------------------------------------------------- */
/* Motion box helpers                                                          */
/* -------------------------------------------------------------------------- */

export interface MotionEntry {
  box: MotionBox;
  value: unknown;
  id: number;
  anchor: number;
}

/**
 * Every leaf entry of the real tree, in draw order.
 *
 * `fallbackAnchor` is the time the entries' positions are expressed at when the records carry
 * no anchor of their own (TPR/TPR* store positions relative to the tree's `_now`). Entries with
 * non-finite coordinates or velocity are dropped: they cannot be mapped to the drawing, and
 * keeping them would poison the domain with NaN.
 */
export function motionEntries(root: MotionNodeView | null, fallbackAnchor = 0): MotionEntry[] {
  const anchor = Number.isFinite(fallbackAnchor) ? fallbackAnchor : 0;
  const out: MotionEntry[] = [];
  const stack: Array<{ node: MotionNodeView; depth: number }> = root ? [{ node: root, depth: 0 }] : [];
  let guard = 0;
  while (stack.length > 0 && guard < 500) {
    guard += 1;
    const { node } = stack.pop() as { node: MotionNodeView };
    if (node.leaf) {
      for (const entry of node.entries ?? []) {
        if (!isFiniteCoordinates(entry.position) || !isFiniteCoordinates(entry.velocity)) continue;
        const entryAnchor =
          typeof entry.anchor === "number" && Number.isFinite(entry.anchor) ? entry.anchor : anchor;
        out.push({
          box: {
            min: [...entry.position],
            max: [...entry.position],
            minVelocity: [...entry.velocity],
            maxVelocity: [...entry.velocity],
          },
          value: entry.value,
          id: entry.id,
          anchor: entryAnchor,
        });
      }
    } else {
      for (const child of node.children ?? []) stack.push({ node: child, depth: 0 });
    }
  }
  return out;
}

/** A leaf's position at `time`, using the library's motion model. */
export function entryPositionAt(entry: { position: number[]; velocity: number[]; anchor: number }, time: number): number[] {
  return entry.position.map((value, axis) => value + (entry.velocity[axis] as number) * (time - entry.anchor));
}

export interface MotionSlice {
  node: MotionNodeView;
  depth: number;
  bounds: Bounds;
}

/** Every node's box re-expressed at `time`; `from` is the box's anchor. */
export function sliceNodes(
  root: MotionNodeView | null,
  from: number,
  time: number,
  limit = 160,
): MotionSlice[] {
  const out: MotionSlice[] = [];
  if (root === null) return out;
  const stack: Array<{ node: MotionNodeView; depth: number }> = [{ node: root, depth: 0 }];
  while (stack.length > 0 && out.length < limit) {
    const item = stack.pop() as { node: MotionNodeView; depth: number };
    const at = from;
    const box = item.node.bounds;
    const bounds: Bounds = {
      min: box.min.map((value, axis) => value + (box.minVelocity[axis] as number) * (time - at)),
      max: box.max.map((value, axis) => value + (box.maxVelocity[axis] as number) * (time - at)),
    };
    out.push({ node: item.node, depth: item.depth, bounds });
    if (!item.node.leaf) {
      for (const child of item.node.children ?? []) {
        stack.push({ node: child, depth: item.depth + 1 });
      }
    }
  }
  return out;
}

/** True when two closed 2-D boxes share area or a boundary. */
export function boxesIntersect(a: Bounds, b: Bounds): boolean {
  return (
    (a.max[0] as number) >= (b.min[0] as number) &&
    (a.min[0] as number) <= (b.max[0] as number) &&
    (a.max[1] as number) >= (b.min[1] as number) &&
    (a.min[1] as number) <= (b.max[1] as number)
  );
}

/** Envelope of a node over `[slice, slice + horizon]`, for the growth overlay. */
export function envelopeAt(box: MotionBox, anchor: number, from: number, to: number): Bounds {
  const atFrom = {
    min: box.min.map((value, axis) => value + (box.minVelocity[axis] as number) * (from - anchor)),
    max: box.max.map((value, axis) => value + (box.maxVelocity[axis] as number) * (from - anchor)),
  };
  const atTo = {
    min: box.min.map((value, axis) => value + (box.minVelocity[axis] as number) * (to - anchor)),
    max: box.max.map((value, axis) => value + (box.maxVelocity[axis] as number) * (to - anchor)),
  };
  return {
    min: [Math.min(atFrom.min[0] as number, atTo.min[0] as number), Math.min(atFrom.min[1] as number, atTo.min[1] as number)],
    max: [Math.max(atFrom.max[0] as number, atTo.max[0] as number), Math.max(atFrom.max[1] as number, atTo.max[1] as number)],
  };
}

/** Height of the real hierarchy. */
export function motionHeight(root: MotionNodeView | null): number {
  if (root === null) return 0;
  let height = 0;
  const stack: Array<{ node: MotionNodeView; depth: number }> = [{ node: root, depth: 1 }];
  while (stack.length > 0 && height < 32) {
    const item = stack.pop() as { node: MotionNodeView; depth: number };
    height = Math.max(height, item.depth);
    for (const child of item.node.children ?? []) stack.push({ node: child, depth: item.depth + 1 });
  }
  return height;
}

/* -------------------------------------------------------------------------- */
/* View memory (time slice + last query)                                       */
/* -------------------------------------------------------------------------- */

export interface MotionQuery {
  kind: "box" | "during" | "nearest";
  bounds: Bounds;
  from: number;
  to: number;
  hits: unknown[];
  point?: readonly number[];
  k?: number;
}

export interface MotionView {
  time: number;
  query?: MotionQuery;
}

const views = new WeakMap<object, MotionView>();

export function rememberView(tree: object, view: MotionView): void {
  views.set(tree, view);
}

export function recallView(tree: object, fallbackTime: number): MotionView {
  return views.get(tree) ?? { time: fallbackTime };
}

export function rememberQuery(tree: object, query: MotionQuery | undefined, time: number): void {
  const current = views.get(tree);
  views.set(tree, { time: current?.time ?? time, query });
}

export function recallQuery(tree: object): MotionQuery | undefined {
  return views.get(tree)?.query;
}

/** Stable caption fragment describing the last query. */
export function describeMotionQuery(query: MotionQuery | undefined): string {
  if (query === undefined) return "no query yet";
  if (query.kind === "nearest") {
    return `nearest k=${query.k ?? 1} · ${query.hits.length} hit${query.hits.length === 1 ? "" : "s"}`;
  }
  if (query.kind === "during") {
    return `window × [${trimNumber(query.from)}, ${trimNumber(query.to)}] · ${query.hits.length} hit${query.hits.length === 1 ? "" : "s"}`;
  }
  return `window at t=${trimNumber(query.from)} · ${query.hits.length} hit${query.hits.length === 1 ? "" : "s"}`;
}

/** Values of the hits, as labels the chart can compare against leaf values. */
export function hitLabels(query: MotionQuery | undefined): Set<string> {
  if (query === undefined) return new Set();
  return new Set(query.hits.map((hit) => valueLabel(hit)));
}

/* -------------------------------------------------------------------------- */
/* Drawing                                                                     */
/* -------------------------------------------------------------------------- */

export interface DrawMotionOptions {
  /** Box anchor: the tree's reference time. */
  anchor: number;
  /** Slice to draw. */
  time: number;
  /** Query box, highlighted when present. */
  query?: Bounds;
  /** Node-box tone for nodes that intersect the query. */
  prune?: boolean;
  /** Draw the [time, time+horizon] envelope of every node. */
  envelope?: { horizon: number } | undefined;
  maxDepth?: number;
}

/** Draw the real node boxes at one time slice (and optionally their horizon envelope). */
export function drawMotionHierarchy(
  chart: SpatialChart,
  root: MotionNodeView | null,
  options: DrawMotionOptions,
): { nodes: number; hitNodes: number; hidden: number; skipped: number } {
  const layer = chart.layer("partition");
  const slice = sliceNodes(root, options.anchor, options.time, 220);
  const maxDepth = options.maxDepth ?? 5;
  let hidden = 0;
  let hitNodes = 0;
  let skipped = 0;
  const ordered = [...slice].sort((a, b) => b.depth - a.depth);
  for (const item of ordered) {
    if (item.depth > maxDepth) {
      hidden += 1;
      continue;
    }
    if (!isFiniteBounds(item.bounds)) {
      skipped += 1;
      continue;
    }
    const intersects = options.query === undefined ? false : boxesIntersect(item.bounds, options.query);
    if (intersects) hitNodes += 1;
    if (options.envelope !== undefined) {
      const env = envelopeAt(item.node.bounds, options.anchor, options.time, options.time + options.envelope.horizon);
      // The envelope is decoration: when it is not finite, drop it but keep the real box.
      drawBoundsRect(layer, chart, env, {
        stroke: "#8aa0ff",
        opacity: 0.18,
        dash: "2 5",
        fill: "none",
      });
    }
    const boxDrawn = drawBoundsRect(layer, chart, item.bounds, {
      stroke: intersects ? "#ffb454" : depthColor(item.depth),
      fill: intersects ? "rgba(255,180,84,0.10)" : "none",
      opacity: intersects ? 0.95 : 0.55,
      dash: item.node.leaf ? undefined : "5 3",
      width: intersects ? 2 : 1,
    });
    if (!boxDrawn) skipped += 1;
  }
  return { nodes: slice.length, hitNodes, hidden, skipped };
}

/**
 * Draw one box. Returns false (and draws nothing) when the box is not finite, so a bad node
 * can never reach the DOM as `x="NaN"`.
 */
export function drawBoundsRect(
  layer: SVGGElement,
  chart: SpatialChart,
  bounds: Bounds,
  style: { stroke: string; fill: string; opacity: number; dash?: string | undefined; width?: number },
): boolean {
  if (!isFiniteBounds(bounds)) return false;
  const x = chart.toX(bounds.min[0] as number);
  const y = chart.toY(bounds.max[1] as number);
  const width = Math.max(1, chart.toX(bounds.max[0] as number) - x);
  const height = Math.max(1, chart.toY(bounds.min[1] as number) - y);
  if (![x, y, width, height].every((value) => Number.isFinite(value))) return false;
  const rect = document.createElementNS("http://www.w3.org/2000/svg", "rect");
  rect.setAttribute("x", String(Math.round(x * 100) / 100));
  rect.setAttribute("y", String(Math.round(y * 100) / 100));
  rect.setAttribute("width", String(Math.round(width * 100) / 100));
  rect.setAttribute("height", String(Math.round(height * 100) / 100));
  rect.setAttribute("fill", style.fill);
  rect.setAttribute("stroke", style.stroke);
  rect.setAttribute("stroke-opacity", String(style.opacity));
  rect.setAttribute("stroke-width", String(style.width ?? 1));
  if (style.dash !== undefined) rect.setAttribute("stroke-dasharray", style.dash);
  layer.append(rect);
  return true;
}

/** Object dots at the slice, plus their motion tails toward `time + horizon`. */
export function drawMotionEntries(
  chart: SpatialChart,
  entries: readonly MotionEntry[],
  anchor: number,
  time: number,
  options: { horizon?: number; hits?: Set<string>; labels?: boolean } = {},
): { drawn: number; skipped: number } {
  const hits = options.hits ?? new Set<string>();
  const dots: Array<{ x: number; y: number; label?: string; tone: "good" | "normal" | "dim"; radius: number }> = [];
  let skipped = 0;
  const anchorTime = Number.isFinite(anchor) ? anchor : 0;
  const sliceTime = Number.isFinite(time) ? time : anchorTime;
  if (options.horizon !== undefined && options.horizon > 0) {
    for (const entry of entries) {
      const start = entryPositionAt(
        { position: entry.box.min, velocity: entry.box.minVelocity, anchor: entry.anchor },
        sliceTime,
      );
      const at = entryPositionAt(
        { position: entry.box.min, velocity: entry.box.minVelocity, anchor: entry.anchor },
        sliceTime + options.horizon,
      );
      if (!isFiniteCoordinates(start) || !isFiniteCoordinates(at)) {
        skipped += 1;
        continue;
      }
      drawPolyline(chart, {
        points: [
          { x: start[0] as number, y: start[1] as number },
          { x: at[0] as number, y: at[1] as number },
        ],
        tone: hits.has(valueLabel(entry.value)) ? "good" : "dim",
        dashed: true,
        opacity: 0.45,
      });
    }
  }
  for (const entry of entries) {
    const at = entryPositionAt(
      { position: entry.box.min, velocity: entry.box.minVelocity, anchor: entry.anchor },
      sliceTime,
    );
    if (!isFiniteCoordinates(at)) {
      skipped += 1;
      continue;
    }
    const hit = hits.has(valueLabel(entry.value));
    dots.push({
      x: at[0] as number,
      y: at[1] as number,
      label: options.labels === false ? undefined : valueLabel(entry.value),
      tone: hit ? "good" : "normal",
      radius: hit ? 5 : 3.5,
    });
  }
  drawScatter(chart, dots);
  return { drawn: dots.length, skipped };
}

/* -------------------------------------------------------------------------- */
/* Parameters                                                                  */
/* -------------------------------------------------------------------------- */

export function timeParam(name: string, description: string, defaultValue: string): ParamDescriptor {
  return numberParam(name, "number", description, {
    integer: false,
    defaultValue,
    placeholder: defaultValue,
  });
}

export const positionParam: ParamDescriptor = {
  name: "position",
  type: "Point",
  required: true,
  kind: "json",
  default: "[3, 4]",
  placeholder: "[3, 4]",
  description: "Position at the reference time, as a JSON array of coordinates.",
};

export const velocityParam: ParamDescriptor = {
  name: "velocity",
  type: "Point",
  required: true,
  kind: "json",
  default: "[0.2, -0.1]",
  placeholder: "[0.2, -0.1]",
  description: "Constant velocity per unit time, as a JSON array of the same length.",
};

export const moveBoundsParam: ParamDescriptor = {
  name: "bounds",
  type: "Bounds",
  required: true,
  kind: "json",
  default: '{"min":[2,2],"max":[6,6]}',
  placeholder: '{"min":[2,2],"max":[6,6]}',
  description: "Axis-aligned query rectangle at the query time: {min:[x,y], max:[x,y]}.",
};

export function readPoint(value: unknown, name: string, dimensions = 2): number[] {
  if (!Array.isArray(value) || value.length !== dimensions) {
    throw new TypeError(`${name} must be an array of ${dimensions} numbers`);
  }
  return value.map((coordinate) => {
    if (typeof coordinate !== "number" || !Number.isFinite(coordinate)) {
      throw new TypeError(`${name} must contain finite numbers`);
    }
    return coordinate;
  });
}

export function readBounds(value: unknown, name = "bounds", dimensions = 2): Bounds {
  const raw = value as { min?: unknown; max?: unknown } | null;
  if (raw === null || typeof raw !== "object") {
    throw new TypeError(`${name} must be {min, max}`);
  }
  const min = readPoint(raw.min, `${name}.min`, dimensions);
  const max = readPoint(raw.max, `${name}.max`, dimensions);
  for (let axis = 0; axis < dimensions; axis++) {
    if ((min[axis] as number) > (max[axis] as number)) {
      throw new RangeError(`${name}.min[${axis}] must not exceed max[${axis}]`);
    }
  }
  return { min, max };
}

export function readMotionBox(value: unknown, name: string, dimensions = 2): MotionBox {
  const raw = value as Partial<MotionBox> | null;
  if (raw === null || typeof raw !== "object") {
    throw new TypeError(`${name} must be {min, max, minVelocity, maxVelocity}`);
  }
  return {
    min: readPoint(raw.min, `${name}.min`, dimensions),
    max: readPoint(raw.max, `${name}.max`, dimensions),
    minVelocity: readPoint(raw.minVelocity, `${name}.minVelocity`, dimensions),
    maxVelocity: readPoint(raw.maxVelocity, `${name}.maxVelocity`, dimensions),
  };
}

export function motionBoxParam(name = "box", description = "Time-parameterized box: {min, max, minVelocity, maxVelocity}."): ParamDescriptor {
  return {
    name,
    type: "MotionBox",
    required: true,
    kind: "json",
    default: '{"min":[2,2],"max":[3,3],"minVelocity":[0.5,0],"maxVelocity":[1,0.2]}',
    placeholder: '{"min":[2,2],"max":[3,3],"minVelocity":[0.5,0],"maxVelocity":[1,0.2]}',
    description,
  };
}

export const seedEntries = 12;

/** Deterministic moving objects over a small [0,10]² time horizon. */
export function makeMotionScene(
  rand: () => number,
  count = seedEntries,
): Array<{ id: number; value: string; position: number[]; velocity: number[] }> {
  const out: Array<{ id: number; value: string; position: number[]; velocity: number[] }> = [];
  for (let index = 0; index < count; index++) {
    // Spread positions on a jittered grid so boxes overlap a little but stay legible.
    const column = index % 4;
    const row = Math.floor(index / 4);
    out.push({
      id: index + 1,
      value: `m${index + 1}`,
      position: [
        Math.round((1.2 + column * 2.35 + rand() * 0.8) * 100) / 100,
        Math.round((1.4 + row * 2.6 + rand() * 0.8) * 100) / 100,
      ],
      velocity: [
        Math.round((rand() * 0.5 - 0.25) * 100) / 100,
        Math.round((rand() * 0.5 - 0.25) * 100) / 100,
      ],
    });
  }
  return out;
}

/** Deterministic points for the 3-D trajectory page. */
export function makeTrajectories(
  rand: () => number,
  count = 6,
): Array<{ id: number; value: string; samples: Array<{ time: number; position: number[] }> }> {
  const out: Array<{ id: number; value: string; samples: Array<{ time: number; position: number[] }> }> = [];
  for (let index = 0; index < count; index++) {
    const startX = 1 + (index % 3) * 2.6 + rand();
    const startY = 1.2 + Math.floor(index / 3) * 3 + rand();
    const endX = startX + 2 + rand() * 3;
    const endY = startY + (rand() - 0.5) * 3;
    out.push({
      id: index + 1,
      value: `t${index + 1}`,
      samples: [
        { time: 0, position: [Math.round(startX * 100) / 100, Math.round(startY * 100) / 100] },
        { time: 2, position: [Math.round(((startX + endX) / 2) * 100) / 100, Math.round(((startY + endY) / 2) * 100) / 100] },
        { time: 4, position: [Math.round(endX * 100) / 100, Math.round(endY * 100) / 100] },
      ],
    });
  }
  return out;
}

/** Extent of the seeded moving-object scene, used when nothing measurable is left to fit. */
const SCENE_FALLBACK: Domain = { minX: -1, maxX: 11, minY: -1, maxY: 10 };

/**
 * Domain covering all finite given points with padding, never degenerate.
 *
 * Non-finite points are ignored: a single NaN coordinate would otherwise turn every mapped
 * coordinate in the chart into NaN (`<rect x="NaN">`), which is the failure this guard exists
 * to prevent. With no finite point left we fall back to the seeded scene's extent.
 */
export function paddedDomain(
  points: readonly { x: number; y: number }[],
  fallback: Domain = SCENE_FALLBACK,
): Domain {
  const finite = points.filter((point) => Number.isFinite(point.x) && Number.isFinite(point.y));
  return computeDomain(finite, { padFraction: 0.18, fallback });
}
