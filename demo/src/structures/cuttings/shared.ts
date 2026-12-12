/**
 * PHASE 7 — shared plumbing for the three cutting / partition-tree adapters.
 *
 * All drawings are geometric and use the library's real objects:
 *   - `PartitionTree.root` is the real binary tree (min/max, left/right, leaf indices);
 *   - `HierarchicalCutting.root` is the real hierarchy of cells, each a polygon of supporting
 *     lines (`polygon` + the private `lines` table turns them into coordinates);
 *   - `CuttingPartitionTree.root` is the real multilevel structure of orthant faces, each with a
 *     canonical subset of point indices.
 *
 * Hyperplanes are lines in 2-D (`normal·x = offset`); they are drawn as clipped line segments,
 * never reduced to a list of coefficients.
 */
import type { Hyperplane } from "@ds/cuttings/index.ts";
import type { ParamDescriptor } from "../../registry/types.ts";
import {
  createSpatialChart,
  drawPolyline,
  drawScatter,
  mulberry32,
  renderSpatialEmpty,
} from "../spatial/spatial-viz.ts";
import type { Pt, SpatialChart } from "../spatial/spatial-viz.ts";
import { numberParam } from "../spatial/shared.ts";

export const TONE = {
  normal: "#8aa0ff",
  hot: "#ffb454",
  good: "#5ad48a",
  dim: "#5d6b7a",
  bad: "#ff7676",
  accent: "#4cc2ff",
};

/* -------------------------------------------------------------------------- */
/* Parsing                                                                     */
/* -------------------------------------------------------------------------- */

export function readHyperplanes(value: unknown, name = "hyperplanes"): Hyperplane[] {
  if (!Array.isArray(value) || value.length === 0) {
    throw new TypeError(`${name} must be a non-empty array of {normal, offset}`);
  }
  return value.map((raw, index) => {
    const plane = raw as { normal?: unknown; offset?: unknown };
    if (plane === null || typeof plane !== "object") throw new TypeError(`${name}[${index}] must be an object`);
    if (!Array.isArray(plane.normal) || plane.normal.length !== 2) {
      throw new TypeError(`${name}[${index}].normal must be [a, b]`);
    }
    const normal = plane.normal.map((coordinate) => {
      if (typeof coordinate !== "number" || !Number.isFinite(coordinate)) {
        throw new TypeError(`${name}[${index}].normal must contain finite numbers`);
      }
      return coordinate;
    });
    if (normal[0] === 0 && normal[1] === 0) {
      throw new RangeError(`${name}[${index}].normal must not be the zero vector`);
    }
    if (typeof plane.offset !== "number" || !Number.isFinite(plane.offset)) {
      throw new TypeError(`${name}[${index}].offset must be a finite number`);
    }
    return { normal, offset: plane.offset };
  });
}

export function readPoint(raw: unknown, name: string): [number, number] {
  if (!Array.isArray(raw) || raw.length !== 2) throw new TypeError(`${name} must be [x, y]`);
  const x = raw[0];
  const y = raw[1];
  if (typeof x !== "number" || typeof y !== "number" || !Number.isFinite(x) || !Number.isFinite(y)) {
    throw new TypeError(`${name} must contain finite numbers`);
  }
  return [x, y];
}

export function readPoints(value: unknown, name = "points"): Array<[number, number]> {
  if (!Array.isArray(value) || value.length === 0) throw new TypeError(`${name} must be a non-empty array of [x, y]`);
  return value.map((point, index) => readPoint(point, `${name}[${index}]`));
}

export function readSimplex(value: unknown, name = "simplex"): Array<[number, number]> {
  const points = readPoints(value, name);
  if (points.length < 3) throw new RangeError(`${name} needs at least three vertices in 2-D`);
  return points;
}

/* -------------------------------------------------------------------------- */
/* Parameters                                                                  */
/* -------------------------------------------------------------------------- */

export const hyperplanesParam: ParamDescriptor = {
  name: "hyperplanes",
  type: "Hyperplane[]",
  required: true,
  kind: "json",
  default:
    '[{"normal":[1,0],"offset":2.4},{"normal":[0,1],"offset":3.6},{"normal":[1,1],"offset":6.3},{"normal":[1,-1],"offset":1.1},{"normal":[0.6,1],"offset":4.7},{"normal":[1,-0.4],"offset":5.1}]',
  placeholder: '[{"normal":[1,0],"offset":2.4}, …]',
  description: "Lines a·x + b·y = offset. The positive side has normal·x > offset.",
};

export const simplexParam: ParamDescriptor = {
  name: "simplex",
  type: "Point[]",
  required: true,
  kind: "json",
  default: "[[1.6,1.4],[8.6,2.2],[4.6,8.8]]",
  placeholder: "[[1.6,1.4],[8.6,2.2],[4.6,8.8]]",
  description: "Query polygon (simplex) as at least three [x, y] vertices; closed and convex.",
};

export const pointsParam: ParamDescriptor = {
  name: "points",
  type: "Point[]",
  required: true,
  kind: "json",
  default:
    "[[1.1,1.2],[2.3,1.9],[1.7,3.1],[3.2,2.6],[4.1,1.3],[4.8,3.2],[3.4,4.1],[5.6,4.6],[6.2,2.4],[6.8,5.4],[2.6,5.6],[7.4,3.6]]",
  placeholder: "[[1.1,1.2], …]",
  description: "Point set to build the structure from.",
};

export function leafParam(defaultValue: string): ParamDescriptor {
  return numberParam("leafSize", "number", "Maximum points stored in a leaf.", {
    defaultValue,
    placeholder: defaultValue,
    integer: true,
  });
}

export const queryPointParam: ParamDescriptor = {
  name: "point",
  type: "Point",
  required: true,
  kind: "json",
  default: "[3.6, 3.2]",
  placeholder: "[3.6, 3.2]",
  description: "Point to locate in the arrangement.",
};

/* -------------------------------------------------------------------------- */
/* Query memory                                                                */
/* -------------------------------------------------------------------------- */

export interface CuttingQueryMemory {
  simplex?: Array<[number, number]>;
  hits: unknown[];
  label: string;
}

const memories = new WeakMap<object, CuttingQueryMemory>();

export function rememberQuery(tree: object, memory: CuttingQueryMemory): void {
  memories.set(tree, memory);
}

export function recallQuery(tree: object): CuttingQueryMemory | undefined {
  return memories.get(tree);
}

/* -------------------------------------------------------------------------- */
/* Drawing                                                                     */
/* -------------------------------------------------------------------------- */

/** Clip a line to the chart rectangle via the slab method and draw the visible segment. */
export function drawHyperplane(
  chart: SpatialChart,
  plane: Hyperplane,
  options: { tone?: "normal" | "hot" | "good" | "dim" | "bad"; label?: string; dashed?: boolean; opacity?: number } = {},
): Pt[] {
  const [a, b] = plane.normal as [number, number];
  const squared = a * a + b * b;
  const px = (a * plane.offset) / squared;
  const py = (b * plane.offset) / squared;
  const dx = -b;
  const dy = a;
  const { minX, maxX, minY, maxY } = chart.domain;
  let low = Number.NEGATIVE_INFINITY;
  let high = Number.POSITIVE_INFINITY;
  const clip = (from: number, direction: number, min: number, max: number): boolean => {
    if (Math.abs(direction) < 1e-12) return from >= min && from <= max;
    const first = (min - from) / direction;
    const second = (max - from) / direction;
    low = Math.max(low, Math.min(first, second));
    high = Math.min(high, Math.max(first, second));
    return low <= high;
  };
  if (!clip(px, dx, minX, maxX) || !clip(py, dy, minY, maxY) || !(low <= high)) return [];
  const points: Pt[] = [
    { x: px + dx * low, y: py + dy * low },
    { x: px + dx * high, y: py + dy * high },
  ];
  drawPolyline(chart, {
    points,
    tone: options.tone ?? "normal",
    dashed: options.dashed ?? false,
    opacity: options.opacity ?? 0.85,
    label: options.label,
  });
  return points;
}

/** Draw a closed polygon (cutting cell, simplex, cell face) with a real stroke. */
export function drawPolygon(
  chart: SpatialChart,
  vertices: ReadonlyArray<readonly [number, number] | Pt>,
  options: { stroke?: string; fill?: string; opacity?: number; width?: number; label?: string; dashed?: boolean } = {},
): void {
  if (vertices.length < 3) return;
  const layer = chart.layer("cells");
  const points = vertices.map((vertex) =>
    Array.isArray(vertex) ? { x: vertex[0], y: vertex[1] } : { x: (vertex as Pt).x, y: (vertex as Pt).y },
  );
  const d = points
    .map((point, index) => `${index === 0 ? "M" : "L"}${round(chart.toX(point.x))},${round(chart.toY(point.y))}`)
    .join(" ");
  const path = document.createElementNS("http://www.w3.org/2000/svg", "path");
  path.setAttribute("d", `${d} Z`);
  path.setAttribute("fill", options.fill ?? "none");
  path.setAttribute("stroke", options.stroke ?? TONE.normal);
  path.setAttribute("stroke-opacity", String(options.opacity ?? 0.8));
  path.setAttribute("stroke-width", String(options.width ?? 1.2));
  if (options.dashed) path.setAttribute("stroke-dasharray", "4 4");
  layer.append(path);
  if (options.label !== undefined) {
    const cx = points.reduce((total, point) => total + point.x, 0) / points.length;
    const cy = points.reduce((total, point) => total + point.y, 0) / points.length;
    const text = document.createElementNS("http://www.w3.org/2000/svg", "text");
    text.setAttribute("x", String(round(chart.toX(cx))));
    text.setAttribute("y", String(round(chart.toY(cy))));
    text.setAttribute("fill", options.stroke ?? TONE.normal);
    text.setAttribute("font-size", "9");
    text.setAttribute("text-anchor", "middle");
    text.textContent = options.label;
    layer.append(text);
  }
}

function round(value: number): number {
  return Math.round(value * 100) / 100;
}

/** Deterministic 2-D cloud, jittered on a grid so partitions are legible. */
export function makePointCloud(seed: number, count: number): Array<[number, number]> {
  const rand = mulberry32(seed);
  const out: Array<[number, number]> = [];
  for (let index = 0; index < count; index++) {
    const column = index % 4;
    const row = Math.floor(index / 4);
    out.push([
      Math.round((1.1 + column * 1.85 + rand() * 1.1) * 100) / 100,
      Math.round((1.2 + row * 1.95 + rand() * 1.1) * 100) / 100,
    ]);
  }
  return out;
}

export { createSpatialChart, drawPolyline, drawScatter, renderSpatialEmpty };
