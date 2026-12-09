/**
 * PHASE 6 — BSPTree adapter.
 *
 * The library's BSP is a 3-D polygon tree (`BSPTree`), so this view is a PLAN VIEW: the tree is
 * built from axis-aligned boxes, every vertical splitting plane projects to a line in the XY
 * plane, and horizontal planes (`z = const`) are listed in the State panel but cannot be drawn on
 * a plan view. The note says so explicitly.
 *
 * The drawing reads the REAL tree: `_root` nodes carry `plane`, `extent`, `entries` (polygon
 * fragments), `front` and `back`. Subtree cells are recomputed by clipping the viewport with the
 * ancestor planes — a derivation from the real planes, not a reconstruction of the data.
 */
import {
  BSPTree,
  classifyPolygon,
  normalizePlane,
  planeDistance,
  signedDistance,
  splitPolygon,
} from "@ds/bsp/index.ts";
import type { Classification, Plane, Polygon, PolygonSplit, SplitterStrategy } from "@ds/bsp/index.ts";
import { arg, defineStructure, optArg } from "../../registry/types.ts";
import type { ParamDescriptor, StaticMethodDescriptor } from "../../registry/types.ts";
import { haloText, round, svgEl, theme } from "../../viz/index.ts";
import {
  computeDomain,
  createSpatialChart,
  renderSpatialEmpty,
} from "../spatial/spatial-viz.ts";
import type { Pt, SpatialChart } from "../spatial/spatial-viz.ts";

/* -------------------------------------------------------------------------- */
/* Access to the live tree                                                     */
/* -------------------------------------------------------------------------- */

interface StoredView {
  polygon: Polygon;
  value: unknown;
  ownerId: number;
}

interface NodeView {
  plane: Plane;
  extent: number;
  entries: StoredView[];
  front: NodeView | null;
  back: NodeView | null;
  removed?: boolean;
}

function rootOf(tree: BSPTree<unknown>): NodeView | null {
  const root = (tree as unknown as { _root?: NodeView | null })._root;
  if (root === null || root === undefined) return null;
  return typeof root === "object" && "plane" in root && "entries" in root ? root : null;
}

function collectNodes(root: NodeView | null): NodeView[] {
  if (root === null) return [];
  const nodes: NodeView[] = [];
  const stack: NodeView[] = [root];
  while (stack.length > 0) {
    const node = stack.pop() as NodeView;
    nodes.push(node);
    if (node.front !== null) stack.push(node.front);
    if (node.back !== null) stack.push(node.back);
  }
  return nodes;
}

function heightOf(root: NodeView | null): number {
  if (root === null) return 0;
  let best = 0;
  const stack: Array<{ node: NodeView; depth: number }> = [{ node: root, depth: 1 }];
  while (stack.length > 0) {
    const { node, depth } = stack.pop() as { node: NodeView; depth: number };
    best = Math.max(best, depth);
    if (node.front !== null) stack.push({ node: node.front, depth: depth + 1 });
    if (node.back !== null) stack.push({ node: node.back, depth: depth + 1 });
  }
  return best;
}

/* -------------------------------------------------------------------------- */
/* Plane helpers                                                               */
/* -------------------------------------------------------------------------- */

function sign(value: number, tolerance = 1e-9): -1 | 0 | 1 {
  if (value > tolerance) return 1;
  if (value < -tolerance) return -1;
  return 0;
}

function isVertical(plane: Plane): boolean {
  return (plane.normal.length > 2 ? Math.abs(plane.normal[2] as number) : 0) <= 1e-9 &&
    Math.hypot(plane.normal[0] as number, plane.normal[1] as number) > 1e-9;
}

function side2(plane: Plane, point: [number, number]): number {
  return (plane.normal[0] as number) * point[0] + (plane.normal[1] as number) * point[1] + plane.offset;
}

type Cell = Array<[number, number]>;

/** Keep the part of a convex polygon where `side2 ⋛ 0`. Planes with a z component cannot project. */
function clipCell(cell: Cell, plane: Plane, keep: 1 | -1): Cell {
  if (!isVertical(plane)) return cell;
  const out: Cell = [];
  for (let index = 0; index < cell.length; index++) {
    const a = cell[index] as [number, number];
    const b = cell[(index + 1) % cell.length] as [number, number];
    const da = side2(plane, a);
    const db = side2(plane, b);
    const keepA = sign(da) === keep || sign(da) === 0;
    const keepB = sign(db) === keep || sign(db) === 0;
    if (keepA) out.push(a);
    if (keepA !== keepB) {
      const t = da / (da - db);
      out.push([a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t]);
    }
  }
  return out;
}

/** The segment where a vertical plane crosses a convex cell (for drawing the split line). */
function planeSegment(cell: Cell, plane: Plane): [Pt, Pt] | null {
  if (!isVertical(plane)) return null;
  const hits: Array<[number, number]> = [];
  for (let index = 0; index < cell.length; index++) {
    const a = cell[index] as [number, number];
    const b = cell[(index + 1) % cell.length] as [number, number];
    const da = side2(plane, a);
    const db = side2(plane, b);
    if (Math.abs(da) < 1e-9) hits.push(a);
    if (da * db < 0) {
      const t = da / (da - db);
      hits.push([a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t]);
    }
  }
  const distinct: Array<[number, number]> = [];
  for (const hit of hits) {
    if (!distinct.some((other) => Math.abs(other[0] - hit[0]) < 1e-9 && Math.abs(other[1] - hit[1]) < 1e-9)) {
      distinct.push(hit);
    }
  }
  if (distinct.length < 2) return null;
  const first = distinct[0] as [number, number];
  const last = distinct[distinct.length - 1] as [number, number];
  return [{ x: first[0], y: first[1] }, { x: last[0], y: last[1] }];
}

/* -------------------------------------------------------------------------- */
/* Last-operation memory                                                       */
/* -------------------------------------------------------------------------- */

interface LastOperation {
  label: string;
  point?: Pt;
  z?: number;
  side?: -1 | 0 | 1;
  path?: NodeView[];
  /** Ordered descent for traverse(). */
  order?: "front-to-back" | "back-to-front";
}

const lastOps = new WeakMap<object, LastOperation>();

function remember(tree: object, op: LastOperation | undefined): void {
  if (op === undefined) lastOps.delete(tree);
  else lastOps.set(tree, op);
}

function sideName(value: -1 | 0 | 1): string {
  return value === 0 ? "on-plane (0)" : value > 0 ? "front (1)" : "back (-1)";
}

/* -------------------------------------------------------------------------- */
/* Seeded solids                                                               */
/* -------------------------------------------------------------------------- */

/** The six outward-facing quads of an axis-aligned box. */
function box(x0: number, y0: number, z0: number, x1: number, y1: number, z1: number, tag: string): Array<[Polygon, string]> {
  const quad = (vertices: number[][], normal: number[]): Polygon => {
    const offset = -(normal[0] as number) * (vertices[0]?.[0] as number) -
      (normal[1] as number) * (vertices[0]?.[1] as number) -
      (normal[2] as number) * (vertices[0]?.[2] as number);
    return { vertices, plane: { normal, offset } };
  };
  return [
    [quad([[x0, y0, z0], [x0, y1, z0], [x0, y1, z1], [x0, y0, z1]], [-1, 0, 0]), `${tag}.x0`],
    [quad([[x1, y0, z0], [x1, y0, z1], [x1, y1, z1], [x1, y1, z0]], [1, 0, 0]), `${tag}.x1`],
    [quad([[x0, y0, z0], [x0, y0, z1], [x1, y0, z1], [x1, y0, z0]], [0, -1, 0]), `${tag}.y0`],
    [quad([[x0, y1, z0], [x1, y1, z0], [x1, y1, z1], [x0, y1, z1]], [0, 1, 0]), `${tag}.y1`],
    [quad([[x0, y0, z0], [x1, y0, z0], [x1, y1, z0], [x0, y1, z0]], [0, 0, -1]), `${tag}.z0`],
    [quad([[x0, y0, z1], [x0, y1, z1], [x1, y1, z1], [x1, y0, z1]], [0, 0, 1]), `${tag}.z1`],
  ];
}

/** Two overlapping boxes: a readable plan view plus a closed solid that CSG can operate on. */
const SEED_SOLIDS: ReadonlyArray<readonly [number, number, number, number, number, number, string]> = [
  [0, 0, 0, 4, 4, 4, "A"],
  [2, 1, 0, 7, 5, 3, "B"],
];

function seedTree(): BSPTree<string> {
  const tree = new BSPTree<string>({ splitter: "first" });
  const entries: Array<[Polygon, string]> = [];
  for (const [x0, y0, z0, x1, y1, z1, tag] of SEED_SOLIDS) {
    entries.push(...box(x0, y0, z0, x1, y1, z1, tag as string));
  }
  tree.build(entries);
  return tree;
}

/* -------------------------------------------------------------------------- */
/* Parsing                                                                     */
/* -------------------------------------------------------------------------- */

function parsePoint3(value: unknown, name: string): [number, number, number] {
  if (!Array.isArray(value) || value.length < 3) {
    throw new TypeError(`${name} must be a 3-D point [x, y, z]`);
  }
  const numbers = value.slice(0, 3).map(Number);
  if (!numbers.every((number) => Number.isFinite(number))) {
    throw new TypeError(`${name} coordinates must be finite numbers`);
  }
  return [numbers[0] as number, numbers[1] as number, numbers[2] as number];
}

function planeFromCoefficients(a: number, b: number, c: number, d: number): Plane {
  return { normal: [a, b, c], offset: d };
}

/** Normal derived from the first three vertices (right-handed), so polygons can omit `plane`. */
function derivePlane(vertices: Array<[number, number, number]>): Plane {
  const a = vertices[0] as [number, number, number];
  const b = vertices[1] as [number, number, number];
  const c = vertices[2] as [number, number, number];
  const u = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
  const v = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
  const normal: [number, number, number] = [
    (u[1] as number) * (v[2] as number) - (u[2] as number) * (v[1] as number),
    (u[2] as number) * (v[0] as number) - (u[0] as number) * (v[2] as number),
    (u[0] as number) * (v[1] as number) - (u[1] as number) * (v[0] as number),
  ];
  const length = Math.hypot(...normal);
  if (length < 1e-12) {
    throw new TypeError("polygon vertices are collinear — supply an explicit plane");
  }
  const unit: [number, number, number] = [normal[0] / length, normal[1] / length, normal[2] / length];
  return {
    normal: unit,
    offset: -(unit[0] * a[0] + unit[1] * a[1] + unit[2] * a[2]),
  };
}

/** One polygon: `{vertices, plane?}`, a bare vertex list, or a `box:x0,y0,z0,x1,y1,z1` spec. */
function parsePolygon(raw: unknown, name = "polygon"): Polygon {
  if (typeof raw === "string") {
    const text = raw.trim();
    if (text.startsWith("box:")) {
      const values = text.slice(4).split(",").map(Number);
      if (values.length !== 6 || !values.every((value) => Number.isFinite(value))) {
        throw new TypeError("box spec must be box:x0,y0,z0,x1,y1,z1");
      }
      return box(...(values as [number, number, number, number, number, number]), "box")[0][0];
    }
    try {
      raw = JSON.parse(text);
    } catch {
      throw new TypeError(`${name} must be JSON {vertices, plane} or a box:x0,y0,z0,x1,y1,z1 spec`);
    }
  }
  if (Array.isArray(raw)) raw = { vertices: raw };
  if (typeof raw !== "object" || raw === null) {
    throw new TypeError(`${name} must be a polygon object`);
  }
  const record = raw as { vertices?: unknown; plane?: unknown };
  if (!Array.isArray(record.vertices) || record.vertices.length < 3) {
    throw new TypeError(`${name}.vertices must contain at least three points`);
  }
  const vertices = record.vertices.map((vertex, index) => parsePoint3(vertex, `${name}.vertices[${index}]`));
  if (record.plane === undefined) {
    return { vertices, plane: derivePlane(vertices) };
  }
  const plane = record.plane as { normal?: unknown; offset?: unknown };
  const normal = parsePoint3(plane.normal, `${name}.plane.normal`);
  const offset = Number(plane.offset);
  if (!Number.isFinite(offset)) throw new TypeError(`${name}.plane.offset must be a finite number`);
  return { vertices, plane: { normal, offset } };
}

/** A solid: either a JSON array of polygons / [polygon, value] pairs, or a list of box specs. */
function parseSolid(raw: unknown, name: string): Array<[Polygon, string]> {
  let value = raw;
  if (typeof value === "string") {
    const text = value.trim();
    if (text.startsWith("box:")) {
      const boxes = text.split(";").map((part) => part.trim()).filter((part) => part.length > 0);
      const entries: Array<[Polygon, string]> = [];
      boxes.forEach((spec, index) => {
        entries.push(...boxFromSpec(spec, `${name}#${index}`));
      });
      return entries;
    }
    try {
      value = JSON.parse(text);
    } catch {
      throw new TypeError(`${name} must be JSON polygons or box:x0,y0,z0,x1,y1,z1 specs separated by ";"`);
    }
  }
  if (!Array.isArray(value)) {
    throw new TypeError(`${name} must be an array of polygons or [polygon, value] pairs`);
  }
  return value.map((item, index) => {
    if (Array.isArray(item) && item.length === 2 && (Array.isArray(item[0]) || typeof item[0] === "object")) {
      return [parsePolygon(item[0], `${name}[${index}][0]`), String(item[1])];
    }
    return [parsePolygon(item, `${name}[${index}]`), `${name}#${index}`];
  });
}

function boxFromSpec(spec: string, tag: string): Array<[Polygon, string]> {
  if (!spec.startsWith("box:")) {
    throw new TypeError(`"${spec}" is not a box: spec`);
  }
  const values = spec.slice(4).split(",").map(Number);
  if (values.length !== 6 || !values.every((value) => Number.isFinite(value))) {
    throw new TypeError(`"${spec}" must be box:x0,y0,z0,x1,y1,z1`);
  }
  return box(
    values[0] as number,
    values[1] as number,
    values[2] as number,
    values[3] as number,
    values[4] as number,
    values[5] as number,
    tag,
  );
}

const polygonParam: ParamDescriptor = {
  name: "polygon",
  type: "Polygon",
  required: true,
  kind: "string",
  placeholder: '{"vertices": [[1, 1, 0], [3, 1, 0], [3, 3, 0], [1, 3, 0]]}',
  description:
    "Convex polygon with 3-D vertices; a plane is derived from the first three vertices when omitted.",
  parse: (raw) => parsePolygon(raw),
};

const point3Param: ParamDescriptor = {
  name: "point",
  type: "Point (x, y, z)",
  required: true,
  kind: "string",
  placeholder: "[3, 3, 2]",
  description: "3-D query point.",
  parse: (raw) => {
    const text = String(raw).trim();
    const parts = text.replace(/[[\]]/g, "").split(/[,\s]+/).filter((part) => part.length > 0).map(Number);
    if (parts.length !== 3 || !parts.every((value) => Number.isFinite(value))) {
      throw new TypeError("point must be [x, y, z]");
    }
    return parts;
  },
};

const planeParam: ParamDescriptor = {
  name: "plane",
  type: "Plane",
  required: true,
  kind: "string",
  placeholder: '{"normal": [1, 0, 0], "offset": -2}',
  description: "Plane {normal: [a, b, c], offset: d} in dot(normal, point) + offset = 0 form.",
  parse: (raw) => {
    const text = String(raw).trim();
    try {
      const value = JSON.parse(text) as { normal?: unknown; offset?: unknown };
      return { normal: parsePoint3(value.normal, "plane.normal"), offset: Number(value.offset) };
    } catch (error) {
      throw new TypeError(
        `plane must be JSON {"normal": [a, b, c], "offset": d}: ${error instanceof Error ? error.message : ""}`,
      );
    }
  },
};

/* -------------------------------------------------------------------------- */
/* Drawing                                                                     */
/* -------------------------------------------------------------------------- */

const DEPTH_TINTS: readonly string[] = [theme.accent, theme.hot, theme.good, "#9b8cff", "#2dd4bf", theme.muted];

function depthTint(depth: number): string {
  return DEPTH_TINTS[depth % DEPTH_TINTS.length] as string;
}

function drawCell(chart: SpatialChart, cell: Cell, color: string, opacity: number): void {
  if (cell.length < 3) return;
  const d = cell
    .map(([x, y], index) => `${index === 0 ? "M" : "L"}${round(chart.toX(x))},${round(chart.toY(y))}`)
    .join(" ");
  chart.layer("grid").append(
    svgEl("path", {
      d: `${d} Z`,
      fill: color,
      "fill-opacity": opacity,
      stroke: color,
      "stroke-opacity": opacity > 0.05 ? 0.4 : 0.15,
      "stroke-width": 1,
    }),
  );
}

function projectPolygon(polygon: Polygon): Pt[] {
  return polygon.vertices.map((vertex) => ({ x: vertex[0] as number, y: vertex[1] as number }));
}

function renderBSP(host: HTMLElement, tree: BSPTree<unknown>): void {
  const root = rootOf(tree);
  if (root === null) {
    renderSpatialEmpty(host, "empty BSP tree — insert() a polygon or build() a solid");
    return;
  }
  const nodes = collectNodes(root);
  const polygons = nodes.flatMap((node) => node.entries);
  const projected = polygons.map((stored) => projectPolygon(stored.polygon));
  const points = projected.flat();
  if (points.length === 0) {
    renderSpatialEmpty(host, "this BSP tree stores no reachable polygon fragments");
    return;
  }
  const domain = computeDomain(points, { padFraction: 0.14 });
  const domainCell: Cell = [
    [domain.minX, domain.minY],
    [domain.maxX, domain.minY],
    [domain.maxX, domain.maxY],
    [domain.minX, domain.maxY],
  ];
  const last = lastOps.get(tree);
  const path = new Set(last?.path ?? []);
  const chart = createSpatialChart(host, {
    points,
    domain,
    caption:
      `plan view (XY) · ${tree.size} logical polygon${tree.size === 1 ? "" : "s"} · ` +
      `${polygons.length} fragment${polygons.length === 1 ? "" : "s"} · height ${tree.height} · ` +
      `${tree.splitCount} split${tree.splitCount === 1 ? "" : "s"} · ${last?.label ?? "no operation yet"}`,
    minWidth: 560,
  });

  // Recursive subdivision: each node's cell is the viewport clipped by its ancestor planes.
  const walk = (node: NodeView | null, cell: Cell, depth: number): void => {
    if (node === null) return;
    const highlight = path.has(node);
    const tint = highlight ? theme.hot : depthTint(depth);
    const frontCell = clipCell(cell, node.plane, 1);
    const backCell = clipCell(cell, node.plane, -1);
    if (isVertical(node.plane)) {
      // Front and back regions of this plane get different tints.
      drawCell(chart, frontCell, tint, highlight ? 0.14 : 0.055);
      drawCell(chart, backCell, theme.muted, highlight ? 0.12 : 0.035);
      const segment = planeSegment(cell, node.plane);
      if (segment !== null) {
        chart.layer("partition").append(
          svgEl("line", {
            x1: round(chart.toX(segment[0].x)),
            y1: round(chart.toY(segment[0].y)),
            x2: round(chart.toX(segment[1].x)),
            y2: round(chart.toY(segment[1].y)),
            stroke: highlight ? theme.hot : tint,
            "stroke-width": highlight ? 2.6 : 1.4,
            "stroke-dasharray": highlight ? undefined : "6 3",
          }),
        );
        const midX = (segment[0].x + segment[1].x) / 2;
        const midY = (segment[0].y + segment[1].y) / 2;
        if (depth <= 2 || highlight) {
          chart.layer("cells").append(
            haloText(chart.toX(midX) + 4, chart.toY(midY) - 6, `d${depth}·${highlight ? "path" : "plane"}`, {
              size: 9,
              fill: highlight ? theme.hot : tint,
              mono: true,
              weight: 600,
            }),
          );
        }
      }
    } else {
      drawCell(chart, cell, tint, 0.04);
    }
    walk(node.front, frontCell, depth + 1);
    walk(node.back, backCell, depth + 1);
  };
  walk(root, domainCell, 0);

  // Stored polygon fragments, projected: vertical quads become segments in the plan view.
  const labelled = new Set<number>();
  for (const stored of polygons) {
    const vertices = projectPolygon(stored.polygon);
    const first = vertices[0] as Pt;
    const lastVertex = vertices[1] as Pt;
    if (first.x === lastVertex.x && first.y === lastVertex.y) continue; // horizontal face: no plan-view extent
    chart.layer("points").append(
      svgEl("polyline", {
        points: vertices
          .map((vertex) => `${round(chart.toX(vertex.x))},${round(chart.toY(vertex.y))}`)
          .join(" "),
        fill: "none",
        stroke: theme.nodeStroke,
        "stroke-width": 1.2,
        "stroke-opacity": 0.9,
      }),
    );
    if (!labelled.has(stored.ownerId)) {
      labelled.add(stored.ownerId);
      const center = vertices.reduce(
        (accumulator, vertex) => ({ x: accumulator.x + vertex.x / vertices.length, y: accumulator.y + vertex.y / vertices.length }),
        { x: 0, y: 0 },
      );
      chart.layer("cells").append(
        haloText(chart.toX(center.x), chart.toY(center.y), String(stored.value), {
          size: 9,
          fill: theme.muted,
          mono: true,
          weight: 500,
        }),
      );
    }
  }

  // Classified / queried point.
  if (last?.point !== undefined) {
    chart.layer("query").append(
      svgEl("circle", {
        cx: round(chart.toX(last.point.x)),
        cy: round(chart.toY(last.point.y)),
        r: 5,
        fill: theme.hot,
        "fill-opacity": 0.95,
      }),
    );
    chart.layer("query").append(
      haloText(
        chart.toX(last.point.x) + 8,
        chart.toY(last.point.y) - 8,
        last.side === undefined ? "q" : sideName(last.side).split(" ")[0] as string,
        { size: 10, fill: theme.hot, weight: 700 },
      ),
    );
  }

  chart.legend([
    { label: "front region (depth tinted)", color: depthTint(0), shape: "dot" },
    { label: "back region", color: theme.muted, shape: "dot" },
    { label: "splitting plane", color: depthTint(1), shape: "dashed" },
    { label: "query path", color: theme.hot, shape: "line" },
    { label: "stored fragment (projected)", color: theme.nodeStroke, shape: "line" },
  ]);
}

/* -------------------------------------------------------------------------- */
/* Formatting                                                                  */
/* -------------------------------------------------------------------------- */

function formatClassifications(value: unknown): string {
  if (!Array.isArray(value)) return String(value);
  return value.length === 0 ? "no polygons" : `${value.length} fragment${value.length === 1 ? "" : "s"}`;
}

function formatSplit(value: unknown): string {
  const split = value as PolygonSplit;
  const parts: string[] = [`classification ${split.classification}`];
  if (split.front !== undefined) parts.push(`${split.front.vertices.length} front vertices`);
  if (split.back !== undefined) parts.push(`${split.back.vertices.length} back vertices`);
  if (split.coplanarFront !== undefined) parts.push(split.coplanarFront ? "same orientation" : "opposite orientation");
  return parts.join(" · ");
}

/* -------------------------------------------------------------------------- */
/* Path derivation for query/classify                                         */
/* -------------------------------------------------------------------------- */

/** Replay the library's rule: on-plane counts as 0, otherwise descend by the side. */
function descentPath(tree: BSPTree<unknown>, point: readonly number[]): { path: NodeView[]; side: -1 | 0 | 1 } {
  const root = rootOf(tree);
  const path: NodeView[] = [];
  if (root === null) return { path, side: 0 };
  let node: NodeView | null = root;
  while (node !== null) {
    path.push(node);
    const distance =
      (node.plane.normal[0] as number) * (point[0] as number) +
      (node.plane.normal[1] as number) * (point[1] as number) +
      (node.plane.normal[2] as number) * (point[2] as number) +
      node.plane.offset;
    const tolerance = Math.max(tree.epsilon * node.extent, 1e-12 * Math.max(1, Math.abs(distance)));
    if (Math.abs(distance) <= tolerance) return { path, side: 0 };
    if (distance > 0) {
      if (node.front === null) return { path, side: 1 };
      node = node.front;
    } else {
      if (node.back === null) return { path, side: -1 };
      node = node.back;
    }
  }
  return { path, side: 0 };
}

/* -------------------------------------------------------------------------- */
/* Statics                                                                     */
/* -------------------------------------------------------------------------- */

const statics: readonly StaticMethodDescriptor[] = [
  {
    name: "deserialize",
    signature: "static deserialize<T>(json: unknown): BSPTree<T>",
    doc: "Rebuild a BSP tree from the JSON record produced by serialize().",
    params: [
      {
        name: "json",
        type: "string | object",
        required: true,
        kind: "json",
        placeholder: '{"type":"BSPTree","version":1,...}',
        description: "Serialized BSPTree record.",
      },
    ],
    invoke: (args) => {
      const tree = BSPTree.deserialize(args[0]);
      remember(tree, { label: "deserialize()" });
      return tree;
    },
    returnsInstance: true,
  },
  {
    name: "classifyPolygon",
    signature: "classifyPolygon(polygon: Polygon, plane: Plane): Classification",
    doc: "Classify a polygon against a plane: front, back, coplanar or spanning.",
    params: [polygonParam, planeParam],
    invoke: (args) => classifyPolygon(args[0] as Polygon, args[1] as Plane, 1e-9),
    resultKind: "string",
  },
  {
    name: "splitPolygon",
    signature: "splitPolygon(polygon: Polygon, plane: Plane): PolygonSplit",
    doc: "Split a convex polygon by a plane into front, back and coplanar fragments.",
    params: [polygonParam, planeParam],
    invoke: (args) => splitPolygon(args[0] as Polygon, args[1] as Plane, 1e-9),
    formatResult: (value) => formatSplit(value),
    resultKind: "json",
  },
  {
    name: "signedDistance",
    signature: "signedDistance(plane: Plane, point: Point): number",
    doc: "Signed distance from a point to a normalized plane; positive is the front side.",
    params: [
      planeParam,
      {
        name: "point",
        type: "Point (x, y, z)",
        required: true,
        kind: "string",
        placeholder: "[3, 3, 2]",
        description: "Point to measure.",
        parse: (raw) => {
          const parts = String(raw).replace(/[[\]]/g, "").split(/[,\s]+/).filter((part) => part.length > 0).map(Number);
          if (parts.length !== 3 || !parts.every((value) => Number.isFinite(value))) {
            throw new TypeError("point must be [x, y, z]");
          }
          return parts;
        },
      },
    ],
    invoke: (args) => signedDistance(args[0] as Plane, args[1] as number[]),
    resultKind: "number",
  },
  {
    name: "planeDistance",
    signature: "planeDistance(plane: Plane, point: Point): number",
    doc: "Distance from a point to a plane measured along the normal; negative behind the plane.",
    params: [
      planeParam,
      { ...point3Param, description: "Point to measure against the plane." },
    ],
    invoke: (args) => planeDistance(args[0] as Plane, args[1] as number[]),
    resultKind: "number",
  },
  {
    name: "normalizePlane",
    signature: "normalizePlane(plane: Plane, dimensions: number): Plane",
    doc: "Return a copy of a plane with a unit-length normal.",
    params: [planeParam],
    invoke: (args) => normalizePlane(args[0], 3),
    resultKind: "json",
  },
];

/* -------------------------------------------------------------------------- */
/* Adapter                                                                     */
/* -------------------------------------------------------------------------- */

export const bspTree = defineStructure<BSPTree<unknown>>({
  meta: {
    id: "bsp-tree",
    name: "BSPTree",
    module: "bsp",
    phase: 6,
    family: "Space partition",
    summary:
      "A binary space partition over polygons: each node stores a splitting plane taken from an input polygon plus the polygons coplanar with it, and polygons that span a plane are cut into front and back fragments. Best at exact inside/outside classification, visibility ordering and CSG on polygonal solids.",
    useCases:
      "Niche today. BSP trees were the classic hidden-surface structure — a back-to-front walk yields a painter's order without a depth buffer, and Doom and Quake precomputed BSPs of their static level geometry — but hardware z-buffers made that ordering unnecessary for rendering. They remain useful where exact plane-based answers matter: constructive solid geometry on polygon meshes, exact point-in-solid tests, clipping polygons against a solid, and offline preprocessing of static level geometry. A kd-tree or BVH only bounds objects, so it is far cheaper to build and update; a BSP's planes come from the geometry itself, so it classifies exactly but can fragment polygons badly and must be rebuilt when the scene changes. Use a BVH for ray casting or collision over moving objects, and a BSP only when you need exact solid classification, ordering or CSG.",
    complexity: [
      { operation: "build (first / random / longest)", bound: "O(n log n) average, O(n²) worst", note: "random: expected bound; longest: plane of the polygon with the longest edge" },
      { operation: "build (best)", bound: "O(n log n) typical, O(n³) worst", note: "scores up to 16 sampled candidates by cuts and imbalance; O(n² log n) if every polygon were scored" },
      { operation: "insert", bound: "O(log n) average, O(n) worst", note: "excludes the fragments it creates" },
      { operation: "delete", bound: "O(log n) amortized average, O(n) worst", note: "includes lazy compaction of logical entries" },
      { operation: "classify / query", bound: "O(log n) average, O(n) worst", note: "query adds O(k log k) to sort results" },
      { operation: "traverse", bound: "O(n) fragments + nodes" },
      { operation: "clip", bound: "O(n) average, O(n + k)" },
      { operation: "union / intersect / difference", bound: "O(n log n + k) typical, O(n²) worst" },
      { operation: "space", bound: "O(n + splits)", note: "splitting can turn n polygons into far more fragments" },
    ],
    caveats: [
      "Building is expensive and can explode: each spanning polygon is cut into fragments, so splitCount and memory can grow superlinearly on badly chosen splitters.",
      "insert() and delete() keep the tree valid but never rebalance it, so height can become linear; rebuild with build() after many edits.",
      "classify() returns 0 when the point lies (within tolerance) on the infinite plane of ANY node on its path — not only on a polygon — so a point clearly inside a solid can read as 0. Otherwise it returns the side of the last plane visited (1 = front, which is outside for a closed solid).",
      "CSG operations require closed solids with outward-facing polygons pointing front; operating on open surfaces yields empty or fragmentary results.",
      "The coplanarity tolerance is epsilon (default 1e-9) times the polygon's bounding-box size plus 1e-12 × its largest coordinate magnitude, so results do not change under uniform scaling and only that tiny rounding term grows with distance from the origin. Non-planar and zero-area polygons throw TypeError.",
      "The visualizer is a plan view: vertical planes become lines, horizontal planes (z = const) cannot be drawn, and polygons are shown projected to XY.",
    ],
    tags: ["bsp", "space partition", "csg", "hidden surface", "point in solid", "polygon"],
    state: "plain",
  },
  factory: {
    create() {
      return seedTree();
    },
    initialState:
      "Two overlapping boxes A [0,4]×[0,4]×[0,4] and B [2,7]×[1,5]×[0,3] (twelve outward-facing quads) built with the `first` splitter, so B's faces are cut by A's planes.",
  },
  methods: [
    {
      name: "build",
      signature: "build(entries: Iterable<[Polygon, T]>, options?: BSPOptions): void",
      doc: "Replace the contents with the given polygon/value pairs, using the requested splitter strategy.",
      params: [
        {
          name: "entries",
          type: "Iterable<[Polygon, T]>",
          required: true,
          kind: "string",
          placeholder: "box:0,0,0,4,4,4",
          description: "Polygons as JSON [polygon, value] pairs, or one or more box:x0,y0,z0,x1,y1,z1 specs separated by \";\".",
          parse: (raw) => raw,
        },
        {
          name: "splitter",
          type: "SplitterStrategy",
          required: false,
          kind: "enum",
          choices: [
            { label: "first (default)", value: "first" },
            { label: "random", value: "random" },
            { label: "best", value: "best" },
            { label: "longest", value: "longest" },
          ],
          description: "Splitter heuristic for this build.",
        },
      ],
      invoke: (tree, args) => {
        const entries = parseSolid(arg(args, 0, "entries"), "entries");
        const splitter = optArg<string>(args, 1);
        tree.build(entries, splitter === undefined ? undefined : { splitter: splitter as SplitterStrategy });
        remember(tree, { label: `build(${entries.length} polygons${splitter === undefined ? "" : `, ${splitter}`})` });
        return undefined;
      },
      resultKind: "void",
      mutates: true,
    },
    {
      name: "insert",
      signature: "insert(polygon: Polygon, value: T): void",
      doc: "Insert one polygon, splitting it against existing node planes and creating child nodes as needed.",
      params: [
        polygonParam,
        { name: "value", type: "T", required: true, kind: "string", default: "new", placeholder: "new", description: "Value stored with the polygon." },
      ],
      invoke: (tree, args) => {
        const polygon = arg<Polygon>(args, 0, "polygon");
        const value = arg<string>(args, 1, "value");
        tree.insert(polygon, value);
        remember(tree, { label: `insert(${value})` });
        return undefined;
      },
      resultKind: "void",
      mutates: true,
    },
    {
      name: "delete",
      signature: "delete(value: T): boolean",
      doc: "Remove the first logical entry equal to value and every fragment derived from it.",
      params: [{ name: "value", type: "T", required: true, kind: "string", default: "A.x0", placeholder: "A.x0", description: "Value to delete." }],
      invoke: (tree, args) => {
        const value = arg<unknown>(args, 0, "value");
        const removed = tree.delete(value);
        remember(tree, { label: `delete(${String(value)}) → ${String(removed)}` });
        return removed;
      },
      resultKind: "boolean",
      mutates: true,
    },
    {
      name: "classify",
      signature: "classify(point: Point): -1 | 0 | 1",
      doc: "Return 0 when the point lies on a visited plane, otherwise the side of the last plane on its path.",
      params: [point3Param],
      invoke: (tree, args) => {
        const point = arg<number[]>(args, 0, "point");
        const side = tree.classify(point);
        const { path } = descentPath(tree, point);
        remember(tree, {
          label: `classify(${point.join(", ")}) → ${sideName(side as -1 | 0 | 1)}`,
          point: { x: point[0] as number, y: point[1] as number },
          z: point[2] as number,
          side: side as -1 | 0 | 1,
          path,
        });
        return side;
      },
      resultKind: "number",
      formatResult: (value) => sideName(value as -1 | 0 | 1),
    },
    {
      name: "query",
      signature: "query(point: Point): T[]",
      doc: "Report the values of the polygons whose partition cells contain the point.",
      params: [point3Param],
      invoke: (tree, args) => {
        const point = arg<number[]>(args, 0, "point");
        const values = tree.query(point);
        const { path, side } = descentPath(tree, point);
        remember(tree, {
          label: `query(${point.join(", ")}) → ${values.length} value${values.length === 1 ? "" : "s"}`,
          point: { x: point[0] as number, y: point[1] as number },
          z: point[2] as number,
          side,
          path,
        });
        return values;
      },
      resultKind: "list",
    },
    {
      name: "traverse",
      signature: "traverse(viewer: Point, order?: 'front-to-back' | 'back-to-front'): T[]",
      doc: "Emit every stored fragment in visibility order; back-to-front is painter's order.",
      params: [
        { ...point3Param, name: "viewer", description: "Viewer position for the visibility order." },
        {
          name: "order",
          type: "'front-to-back' | 'back-to-front'",
          required: false,
          kind: "enum",
          choices: [
            { label: "back-to-front (painter)", value: "back-to-front" },
            { label: "front-to-back", value: "front-to-back" },
          ],
          description: "Traversal order relative to the viewer.",
        },
      ],
      invoke: (tree, args) => {
        const viewer = arg<number[]>(args, 0, "viewer");
        const order = (optArg<string>(args, 1) ?? "back-to-front") as "front-to-back" | "back-to-front";
        const values = tree.traverse(viewer, order);
        const { path, side } = descentPath(tree, viewer);
        remember(tree, {
          label: `traverse(viewer ${viewer.join(", ")}, ${order}) → ${values.length} fragments`,
          point: { x: viewer[0] as number, y: viewer[1] as number },
          z: viewer[2] as number,
          side,
          path,
          order,
        });
        return values;
      },
      resultKind: "list",
    },
    {
      name: "clip",
      signature: "clip(polygon: Polygon): Polygon[]",
      doc: "Clip a polygon to the closed solid this tree represents.",
      params: [polygonParam],
      invoke: (tree, args) => tree.clip(arg<Polygon>(args, 0, "polygon")),
      resultKind: "list",
      formatResult: (value) => formatClassifications(value),
    },
    {
      name: "union",
      signature: "union(other: BSPTree<T>): BSPTree<T>",
      doc: "Return the union of this closed solid with another; neither operand is mutated.",
      params: [
        {
          name: "other",
          type: "Polygon[] | box spec",
          required: true,
          kind: "string",
          placeholder: "box:2,2,0,8,8,4",
          description: "Second solid as polygons or box:x0,y0,z0,x1,y1,z1 specs (separate several with \";\").",
          parse: (raw) => raw,
        },
      ],
      invoke: (tree, args) => {
        const other = buildOperand(tree, arg<string>(args, 0, "other"));
        const result = tree.union(other);
        remember(result, { label: `union → ${result.size} logical polygons` });
        return result;
      },
      returnsInstance: true,
    },
    {
      name: "intersect",
      signature: "intersect(other: BSPTree<T>): BSPTree<T>",
      doc: "Return the intersection of this closed solid with another; neither operand is mutated.",
      params: [
        {
          name: "other",
          type: "Polygon[] | box spec",
          required: true,
          kind: "string",
          placeholder: "box:2,2,0,8,8,4",
          description: "Second solid as polygons or box:x0,y0,z0,x1,y1,z1 specs.",
          parse: (raw) => raw,
        },
      ],
      invoke: (tree, args) => {
        const other = buildOperand(tree, arg<string>(args, 0, "other"));
        const result = tree.intersect(other);
        remember(result, { label: `intersect → ${result.size} logical polygons` });
        return result;
      },
      returnsInstance: true,
    },
    {
      name: "difference",
      signature: "difference(other: BSPTree<T>): BSPTree<T>",
      doc: "Return this closed solid minus another; neither operand is mutated.",
      params: [
        {
          name: "other",
          type: "Polygon[] | box spec",
          required: true,
          kind: "string",
          placeholder: "box:2,2,0,8,8,4",
          description: "Second solid as polygons or box:x0,y0,z0,x1,y1,z1 specs.",
          parse: (raw) => raw,
        },
      ],
      invoke: (tree, args) => {
        const other = buildOperand(tree, arg<string>(args, 0, "other"));
        const result = tree.difference(other);
        remember(result, { label: `difference → ${result.size} logical polygons` });
        return result;
      },
      returnsInstance: true,
    },
    {
      name: "size",
      signature: "get size(): number",
      doc: "Number of logical polygon/value entries (fragments are not counted).",
      invoke: (tree) => tree.size,
      resultKind: "number",
    },
    {
      name: "height",
      signature: "get height(): number",
      doc: "Nodes on the longest root-to-leaf path; 0 when empty.",
      invoke: (tree) => tree.height,
      resultKind: "number",
    },
    {
      name: "splitCount",
      signature: "get splitCount(): number",
      doc: "Total number of polygon fragments produced by splitting.",
      invoke: (tree) => tree.splitCount,
      resultKind: "number",
    },
    {
      name: "splitter",
      signature: "get splitter(): SplitterStrategy",
      doc: "Splitter heuristic currently in effect.",
      invoke: (tree) => tree.splitter,
      resultKind: "string",
    },
    {
      name: "epsilon",
      signature: "get epsilon(): number",
      doc: "Coplanarity tolerance, relative to polygon size.",
      invoke: (tree) => tree.epsilon,
      resultKind: "number",
    },
    {
      name: "dimensions",
      signature: "get dimensions(): number",
      doc: "Dimension fixed by the first inserted polygon (0 when empty).",
      invoke: (tree) => tree.dimensions,
      resultKind: "number",
    },
    {
      name: "isEmpty",
      signature: "isEmpty(): boolean",
      doc: "True when the tree holds no logical entries.",
      invoke: (tree) => tree.isEmpty(),
      resultKind: "boolean",
    },
    {
      name: "clear",
      signature: "clear(): void",
      doc: "Drop every polygon and reset the tree.",
      invoke: (tree) => {
        const result = tree.clear();
        remember(tree, undefined);
        return result;
      },
      resultKind: "void",
      mutates: true,
    },
    {
      name: "toArray",
      signature: "toArray(): T[]",
      doc: "Copy the logical values in insertion order (one per entry, not per fragment).",
      invoke: (tree) => tree.toArray(),
      resultKind: "list",
    },
    {
      name: "validate",
      signature: "validate(): true | string",
      doc: "Check planes, fragment classification, subtree invariants and the entry count.",
      invoke: (tree) => tree.validate(),
    },
    {
      name: "serialize",
      signature: "serialize(): string",
      doc: "Emit the versioned JSON record that static deserialize() reads back.",
      invoke: (tree) => tree.serialize(),
      resultKind: "string",
    },
    {
      name: "[Symbol.iterator]()",
      signature: "[Symbol.iterator](): IterableIterator<T>",
      doc: "Iterate a snapshot of the logical values in insertion order.",
      invoke: (tree) => tree[Symbol.iterator](),
      resultKind: "iterator",
    },
  ],
  statics,
  visualizer: {
    view: "Plan view (XY projection)",
    note: "Real tree: splitting planes, fragments and traversal path come from the live `_root`. Subtree cells are drawn by clipping the viewport with the ancestor planes (a derivation from those planes). This is a PLAN VIEW of a 3-D tree: vertical planes appear as lines, horizontal planes (z = const) are not drawable here, and stored polygons are shown projected to XY.",
    render(host, tree) {
      renderBSP(host, tree);
    },
    dispose(host) {
      host.replaceChildren();
    },
  },
  deriveState: (tree) => {
    const root = rootOf(tree);
    const nodes = collectNodes(root);
    const cells = nodes.filter((node) => isVertical(node.plane)).length;
    const last = lastOps.get(tree);
    const fragments = nodes.reduce((total, node) => total + node.entries.length, 0);
    return [
      { label: "logical polygons", value: String(tree.size) },
      { label: "fragments", value: String(fragments), hint: `${tree.splitCount} split${tree.splitCount === 1 ? "" : "s"}` },
      { label: "nodes", value: String(nodes.length), hint: `${cells} with a vertical (drawable) plane` },
      { label: "height", value: String(tree.height) },
      { label: "splitter", value: tree.splitter },
      { label: "eps", value: String(tree.epsilon) },
      { label: "last operation", value: last?.label ?? "none yet" },
    ];
  },
});

/** Build a temporary operand tree with the same options, for the CSG methods. */
function buildOperand(tree: BSPTree<unknown>, raw: string): BSPTree<unknown> {
  const entries = parseSolid(raw, "other");
  const operand = new BSPTree<unknown>({ splitter: tree.splitter, epsilon: tree.epsilon });
  operand.build(entries);
  return operand;
}
