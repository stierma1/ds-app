/**
 * PHASE 6 SPATIAL TOOLKIT — shared 2-D drawing primitives for every point index
 * (`KdTree`, `RangeTreeD`, `VantagePointTree`, `MetricTree`, `BallTree`, `CoverTree`,
 * `SpatialHash`).
 *
 * Everything is plain SVG on a fixed data domain. A `SpatialChart` owns one `<svg>`, maps
 * data coordinates to pixels, and stacks named layers in a fixed order so draw calls can
 * happen in any sequence:
 *
 *   grid → partition → query → circles → path → cells → points → axes
 *
 * Typical adapter use (5 lines):
 *
 *   const chart = createSpatialChart(host, { points, domain: computeDomain(points), caption });
 *   drawSplits(chart, splits);
 *   drawQueryBox(chart, { minX: 2, minY: 3, maxX: 7, maxY: 8 });
 *   drawCircles(chart, [{ x: qx, y: qy, r: radius, label: "r" }]);
 *   drawScatter(chart, points.map(p => ({ ...p, tone: hits.has(p.label) ? "good" : "normal" })));
 *
 * Conventions
 * -----------
 * - Colors come from `theme`; `depthColor(depth)` gives the alternating depth tint used by
 *   kd-trees and range trees. Do not hard-code hex values in adapters.
 * - Captions are set through `setCaption`, which replaces the caption it owns, so repeated
 *   renders never stack captions (FIX-3).
 * - `createSpatialChart` clears the host and asks `svgRoot` for a natural CSS width, letting
 *   wide charts scroll instead of shrink (FIX-6).
 * - Points are `{x, y}` in data space. The library's own points are `readonly number[]`; use
 *   `toXY` from `shared.ts` to convert.
 */
import {
  clamp,
  haloText,
  hostWidth,
  htmlEl,
  labelOf,
  renderEmpty,
  renderLegend,
  round,
  setCaption,
  svgEl,
  svgRoot,
  theme,
} from "../../viz/index.ts";
import type { LegendItem } from "../../viz/index.ts";

/* -------------------------------------------------------------------------- */
/* Types                                                                       */
/* -------------------------------------------------------------------------- */

export type SpatialTone = "normal" | "hot" | "good" | "dim" | "bad";

/** A point in data space. */
export interface Pt {
  x: number;
  y: number;
}

export interface Domain {
  minX: number;
  maxX: number;
  minY: number;
  maxY: number;
}

/** One scatter dot; `label` is drawn next to it, `title` overrides the hover tooltip. */
export interface ScatterPoint extends Pt {
  label?: string;
  title?: string;
  tone?: SpatialTone;
  radius?: number;
}

/** A filled rectangle in data space (subtree bounds, canonical range-tree nodes, cells). */
export interface RectSpec {
  minX: number;
  minY: number;
  maxX: number;
  maxY: number;
  depth?: number;
  label?: string;
  tone?: SpatialTone;
  dashed?: boolean;
  /** 0–1; defaults to a depth/size-derived value. */
  opacity?: number;
}

/** An axis-aligned split line: `x = at` when `axis` is "x", `y = at` when "y". */
export interface SplitSpec {
  axis: "x" | "y";
  at: number;
  from: number;
  to: number;
  depth?: number;
  label?: string;
  tone?: SpatialTone;
  dashed?: boolean;
}

export interface QueryBoxSpec {
  minX: number;
  minY: number;
  maxX: number;
  maxY: number;
  label?: string;
}

export interface CircleSpec extends Pt {
  r: number;
  label?: string;
  tone?: SpatialTone;
  dashed?: boolean;
  /** Draw a filled disc (balls) rather than an outline. */
  filled?: boolean;
}

export interface GridCellSpec {
  x0: number;
  y0: number;
  x1: number;
  y1: number;
  count?: number;
  label?: string;
  tone?: SpatialTone;
}

export interface PolylineSpec {
  points: readonly Pt[];
  tone?: SpatialTone;
  dashed?: boolean;
  label?: string;
  /** 0–1 stroke opacity; defaults to 0.8. */
  opacity?: number;
}

export interface ChartOptions {
  /** Dots to include when `domain` is not supplied (and for the default extent). */
  points?: readonly Pt[];
  /** Explicit data domain; omitted means "padded extent of `points`". */
  domain?: Partial<Domain>;
  width?: number;
  height?: number;
  /** Inner padding in pixels around the plot area. */
  padding?: number;
  /** Natural CSS width, so a narrow host scrolls instead of shrinking the drawing. */
  minWidth?: number;
  /** Caption shown above the drawing (replaces the one this toolkit owns). */
  caption?: string;
  /** Draw the x/y axes and gridlines. Default true. */
  axes?: boolean;
}

export interface SpatialChart {
  readonly host: HTMLElement;
  readonly svg: SVGSVGElement;
  readonly width: number;
  readonly height: number;
  readonly domain: Domain;
  /** Data x → SVG x. */
  toX(x: number): number;
  /** Data y → SVG y (y grows upward in data space). */
  toY(y: number): number;
  /** Named layer; created on first use, ordered by the layer stack. */
  layer(name: LayerName): SVGGElement;
  /** Append a legend row under the drawing. */
  legend(items: readonly LegendItem[]): void;
}

export type LayerName =
  | "grid"
  | "partition"
  | "query"
  | "circles"
  | "path"
  | "cells"
  | "points"
  | "axes";

const LAYER_ORDER: readonly LayerName[] = [
  "grid",
  "partition",
  "query",
  "circles",
  "path",
  "cells",
  "points",
  "axes",
];

/* -------------------------------------------------------------------------- */
/* Palette                                                                     */
/* -------------------------------------------------------------------------- */

const TONE_STROKE: Record<SpatialTone, string> = {
  normal: theme.nodeStroke,
  hot: theme.hot,
  good: theme.good,
  dim: theme.faint,
  bad: theme.bad,
};

const TONE_FILL: Record<SpatialTone, string> = {
  normal: theme.accent,
  hot: theme.hot,
  good: theme.good,
  dim: theme.faint,
  bad: theme.bad,
};

const DEPTH_TONES: readonly string[] = [theme.accent, theme.hot, theme.good, theme.muted];

/** Alternating split/plane color for a tree depth. Higher depths fade out. */
export function depthColor(depth: number): string {
  return DEPTH_TONES[Math.abs(depth) % DEPTH_TONES.length] as string;
}

/** Stroke opacity for a depth: shallow planes are strongest. */
export function depthOpacity(depth: number): number {
  return clamp(0.9 - depth * 0.08, 0.32, 0.9);
}

/* -------------------------------------------------------------------------- */
/* Chart                                                                       */
/* -------------------------------------------------------------------------- */

/** Padded extent of `points`, with a minimum span so a single point still renders. */
export function computeDomain(
  points: readonly Pt[],
  options: { padFraction?: number; fallback?: Domain } = {},
): Domain {
  if (points.length === 0) {
    return options.fallback ?? { minX: 0, maxX: 1, minY: 0, maxY: 1 };
  }
  let minX = Infinity;
  let maxX = -Infinity;
  let minY = Infinity;
  let maxY = -Infinity;
  for (const point of points) {
    minX = Math.min(minX, point.x);
    maxX = Math.max(maxX, point.x);
    minY = Math.min(minY, point.y);
    maxY = Math.max(maxY, point.y);
  }
  const padFraction = options.padFraction ?? 0.08;
  const spanX = Math.max(maxX - minX, 1e-9);
  const spanY = Math.max(maxY - minY, 1e-9);
  const padX = Math.max(spanX * padFraction, 0.25);
  const padY = Math.max(spanY * padFraction, 0.25);
  return {
    minX: minX - padX,
    maxX: maxX + padX,
    minY: minY - padY,
    maxY: maxY + padY,
  };
}

function resolveDomain(domain: Partial<Domain> | undefined, points: readonly Pt[]): Domain {
  const fallback = computeDomain(points);
  if (!domain) return fallback;
  return {
    minX: domain.minX ?? fallback.minX,
    maxX: domain.maxX ?? fallback.maxX,
    minY: domain.minY ?? fallback.minY,
    maxY: domain.maxY ?? fallback.maxY,
  };
}

function formatTick(value: number, span: number): string {
  if (span >= 100) return String(Math.round(value));
  if (span >= 10) return value.toFixed(1).replace(/\.0$/, "");
  if (span >= 1) return value.toFixed(2).replace(/0+$/, "").replace(/\.$/, "");
  return value.toFixed(3).replace(/0+$/, "").replace(/\.$/, "");
}

function ticks(min: number, max: number, count: number): number[] {
  const span = max - min;
  if (!Number.isFinite(span) || span <= 0) return [min];
  const rawStep = span / Math.max(1, count);
  const magnitude = 10 ** Math.floor(Math.log10(rawStep));
  const normalized = rawStep / magnitude;
  const nice = normalized >= 5 ? 5 : normalized >= 2 ? 2 : 1;
  const step = nice * magnitude;
  const start = Math.ceil(min / step) * step;
  const values: number[] = [];
  for (let value = start; value <= max + step * 1e-6; value += step) {
    values.push(round(value));
    if (values.length > 40) break;
  }
  return values;
}

/**
 * Create the chart in `host`: replaces previous content, installs the layer stack, draws axes
 * and (optionally) a caption. Returns a handle used by every other draw function.
 */
export function createSpatialChart(
  host: HTMLElement,
  options: ChartOptions = {},
): SpatialChart {
  const points = options.points ?? [];
  const domain = resolveDomain(options.domain, points);
  const padding = options.padding ?? 34;
  const minWidth = options.minWidth ?? 560;
  const width = Math.max(options.width ?? 0, hostWidth(host, 700), minWidth);
  const height = options.height ?? 340;

  host.replaceChildren();
  const svg = svgRoot(host, width, height, { minWidth });

  const plotLeft = padding;
  const plotRight = width - padding;
  const plotTop = padding * 0.6;
  const plotBottom = height - padding;
  const spanX = Math.max(domain.maxX - domain.minX, 1e-9);
  const spanY = Math.max(domain.maxY - domain.minY, 1e-9);

  const toX = (x: number): number =>
    plotLeft + ((x - domain.minX) / spanX) * (plotRight - plotLeft);
  const toY = (y: number): number =>
    plotBottom - ((y - domain.minY) / spanY) * (plotBottom - plotTop);

  const layers = new Map<LayerName, SVGGElement>();
  for (const name of LAYER_ORDER) {
    const group = svgEl("g", { "data-layer": name });
    svg.append(group);
    layers.set(name, group);
  }

  const layer = (name: LayerName): SVGGElement => {
    let group = layers.get(name);
    if (!group) {
      group = svgEl("g", { "data-layer": name });
      svg.append(group);
      layers.set(name, group);
    }
    return group;
  };

  const chart: SpatialChart = {
    host,
    svg,
    width,
    height,
    domain,
    toX,
    toY,
    layer,
    legend(items) {
      if (items.length === 0) return;
      const row = htmlEl("div");
      renderLegend(row, items);
      host.append(row);
    },
  };

  if (options.axes !== false) drawAxes(chart);
  if (options.caption !== undefined) setCaption(host, options.caption);
  else setCaption(host, undefined);
  return chart;
}

/** Draw gridlines, axes, tick labels and axis names ("x", "y"). */
export function drawAxes(
  chart: SpatialChart,
  options: { tickCount?: number; xLabel?: string; yLabel?: string } = {},
): void {
  const layer = chart.layer("axes");
  const { domain, svg } = chart;
  const left = chart.toX(domain.minX);
  const right = chart.toX(domain.maxX);
  const top = chart.toY(domain.maxY);
  const bottom = chart.toY(domain.minY);
  const count = options.tickCount ?? 5;
  const xTicks = ticks(domain.minX, domain.maxX, count);
  const yTicks = ticks(domain.minY, domain.maxY, count);

  for (const value of xTicks) {
    const x = chart.toX(value);
    layer.append(
      svgEl("line", {
        x1: x,
        y1: top,
        x2: x,
        y2: bottom,
        stroke: theme.grid,
        "stroke-width": 1,
      }),
    );
  }
  for (const value of yTicks) {
    const y = chart.toY(value);
    layer.append(
      svgEl("line", {
        x1: left,
        y1: y,
        x2: right,
        y2: y,
        stroke: theme.grid,
        "stroke-width": 1,
      }),
    );
  }

  layer.append(
    svgEl("line", { x1: left, y1: bottom, x2: right, y2: bottom, stroke: theme.line }),
    svgEl("line", { x1: left, y1: top, x2: left, y2: bottom, stroke: theme.line }),
  );

  const spanX = domain.maxX - domain.minX;
  const spanY = domain.maxY - domain.minY;
  for (const value of xTicks) {
    layer.append(
      svgEl(
        "text",
        {
          x: chart.toX(value),
          y: bottom + 14,
          fill: theme.faint,
          "font-size": 9,
          "font-family": theme.mono,
          "text-anchor": "middle",
        },
        [formatTick(value, spanX)],
      ),
    );
  }
  for (const value of yTicks) {
    layer.append(
      svgEl(
        "text",
        {
          x: left - 6,
          y: chart.toY(value),
          fill: theme.faint,
          "font-size": 9,
          "font-family": theme.mono,
          "text-anchor": "end",
          "dominant-baseline": "middle",
        },
        [formatTick(value, spanY)],
      ),
    );
  }
  layer.append(
    svgEl(
      "text",
      { x: right, y: bottom + 26, fill: theme.muted, "font-size": 10, "text-anchor": "end" },
      [options.xLabel ?? "x"],
    ),
  );
  layer.append(
    svgEl(
      "text",
      { x: left - 24, y: top - 8, fill: theme.muted, "font-size": 10 },
      [options.yLabel ?? "y"],
    ),
  );
  svg.setAttribute("aria-label", "spatial chart");
}

/** Draw labelled dots. Call after overlays so points sit on top. */
export function drawScatter(
  chart: SpatialChart,
  points: readonly ScatterPoint[],
  options: { labels?: boolean; radius?: number; labelSize?: number } = {},
): void {
  const layer = chart.layer("points");
  const showLabels = options.labels !== false;
  for (const point of points) {
    const x = chart.toX(point.x);
    const y = chart.toY(point.y);
    const tone = point.tone ?? "normal";
    const radius = point.radius ?? options.radius ?? 4.5;
    const stroke = tone === "normal" ? theme.panel : TONE_STROKE[tone];
    const dot = svgEl("circle", {
      cx: round(x),
      cy: round(y),
      r: radius,
      fill: TONE_FILL[tone],
      stroke,
      "stroke-width": tone === "dim" ? 1 : 1.5,
      opacity: tone === "dim" ? 0.55 : 1,
    });
    dot.append(
      svgEl("title", {}, [
        point.title ??
          `${point.label ? `${point.label} · ` : ""}(${round(point.x)}, ${round(point.y)})`,
      ]),
    );
    layer.append(dot);
    if (showLabels && point.label !== undefined && tone !== "dim") {
      layer.append(
        haloText(round(x), round(y - radius - 6), point.label, {
          size: options.labelSize ?? 10,
          fill: tone === "good" ? theme.good : theme.text,
          mono: true,
          weight: 600,
        }),
      );
    }
  }
}

/** Draw axis-aligned split planes with a depth-based tint (kd-tree / range-tree partitions). */
export function drawSplits(chart: SpatialChart, splits: readonly SplitSpec[]): void {
  const layer = chart.layer("partition");
  for (const split of splits) {
    const depth = split.depth ?? 0;
    const stroke = split.tone ? TONE_STROKE[split.tone] : depthColor(depth);
    const opacity = split.tone ? 0.85 : depthOpacity(depth);
    const common = {
      stroke,
      "stroke-width": 1.5,
      "stroke-opacity": opacity,
      "stroke-dasharray": split.dashed ? "5 4" : undefined,
    };
    if (split.axis === "x") {
      const x = chart.toX(split.at);
      layer.append(
        svgEl("line", {
          x1: x,
          y1: chart.toY(split.from),
          x2: x,
          y2: chart.toY(split.to),
          ...common,
        }),
      );
      if (split.label !== undefined) {
        layer.append(
          haloText(x + 4, chart.toY(split.to) + 9, split.label, {
            size: 8,
            fill: theme.faint,
            anchor: "start",
            mono: true,
            weight: 500,
          }),
        );
      }
    } else {
      const y = chart.toY(split.at);
      layer.append(
        svgEl("line", {
          x1: chart.toX(split.from),
          y1: y,
          x2: chart.toX(split.to),
          y2: y,
          ...common,
        }),
      );
      if (split.label !== undefined) {
        layer.append(
          haloText(chart.toX(split.from) + 4, y - 6, split.label, {
            size: 8,
            fill: theme.faint,
            anchor: "start",
            mono: true,
            weight: 500,
          }),
        );
      }
    }
  }
}

/** Draw subtree bounds / canonical-node rectangles with a depth tint. */
export function drawPartition(
  chart: SpatialChart,
  rects: readonly RectSpec[],
  options: { labels?: boolean; opacity?: number } = {},
): void {
  const layer = chart.layer("partition");
  for (const rect of rects) {
    const depth = rect.depth ?? 0;
    const stroke = rect.tone ? TONE_STROKE[rect.tone] : depthColor(depth);
    const x = chart.toX(rect.minX);
    const y = chart.toY(rect.maxY);
    const width = Math.max(1, chart.toX(rect.maxX) - x);
    const height = Math.max(1, chart.toY(rect.minY) - y);
    const opacity = rect.opacity ?? options.opacity ?? 0.09;
    layer.append(
      svgEl("rect", {
        x: round(x),
        y: round(y),
        width: round(width),
        height: round(height),
        rx: 2,
        fill: rect.tone ? TONE_FILL[rect.tone] : depthColor(depth),
        "fill-opacity": rect.tone === "dim" ? 0.03 : opacity,
        stroke,
        "stroke-opacity": rect.tone === "dim" ? 0.45 : depthOpacity(depth),
        "stroke-width": 1,
        "stroke-dasharray": rect.dashed ? "4 4" : undefined,
      }),
    );
    if (options.labels !== false && rect.label !== undefined) {
      layer.append(
        haloText(x + 4, y + 10, rect.label, {
          size: 9,
          fill: theme.muted,
          anchor: "start",
          mono: true,
          weight: 500,
        }),
      );
    }
  }
}

/** Draw the highlighted query box. */
export function drawQueryBox(chart: SpatialChart, box: QueryBoxSpec): void {
  const layer = chart.layer("query");
  const x = chart.toX(box.minX);
  const y = chart.toY(box.maxY);
  const width = Math.max(1, chart.toX(box.maxX) - x);
  const height = Math.max(1, chart.toY(box.minY) - y);
  layer.append(
    svgEl("rect", {
      x: round(x),
      y: round(y),
      width: round(width),
      height: round(height),
      fill: theme.accentSoft,
      stroke: theme.accent,
      "stroke-width": 1.5,
      "stroke-dasharray": "6 4",
      rx: 2,
    }),
  );
  if (box.label !== undefined) {
    layer.append(
      haloText(x + width / 2, y - 8, box.label, {
        size: 10,
        fill: theme.accent,
        weight: 600,
      }),
    );
  }
}

/** Draw query circles / balls. `filled` renders a translucent disc. */
export function drawCircles(chart: SpatialChart, circles: readonly CircleSpec[]): void {
  const layer = chart.layer("circles");
  const spanX = Math.max(chart.domain.maxX - chart.domain.minX, 1e-9);
  const scale = (chart.width - 68) / spanX;
  for (const circle of circles) {
    const tone = circle.tone ?? "hot";
    const radiusPx = Math.max(2, circle.r * scale);
    layer.append(
      svgEl("circle", {
        cx: round(chart.toX(circle.x)),
        cy: round(chart.toY(circle.y)),
        r: round(radiusPx),
        fill: circle.filled ? TONE_FILL[tone] : "none",
        "fill-opacity": circle.filled ? 0.12 : 0,
        stroke: TONE_STROKE[tone],
        "stroke-width": 1.4,
        "stroke-dasharray": circle.filled || circle.dashed === false ? undefined : "5 4",
        opacity: 0.85,
      }),
    );
    if (circle.label !== undefined) {
      layer.append(
        haloText(chart.toX(circle.x), chart.toY(circle.y) - radiusPx - 8, circle.label, {
          size: 9,
          fill: TONE_STROKE[tone],
          mono: true,
          weight: 600,
        }),
      );
    }
  }
}

/** Draw spatial-hash cells with optional per-cell counts. */
export function drawGrid(chart: SpatialChart, cells: readonly GridCellSpec[]): void {
  const layer = chart.layer("cells");
  const maxCount = cells.reduce((max, cell) => Math.max(max, cell.count ?? 1), 1);
  for (const cell of cells) {
    const tone = cell.tone ?? (cell.count !== undefined && cell.count > 0 ? "normal" : "dim");
    const x = chart.toX(cell.x0);
    const y = chart.toY(cell.y1);
    const width = Math.max(0.5, chart.toX(cell.x1) - x);
    const height = Math.max(0.5, chart.toY(cell.y0) - y);
    const intensity = cell.count === undefined ? 0 : (cell.count ?? 0) / maxCount;
    layer.append(
      svgEl("rect", {
        x: round(x),
        y: round(y),
        width: round(width),
        height: round(height),
        fill: TONE_FILL[tone],
        "fill-opacity": tone === "dim" ? 0.03 : Math.max(0.04, intensity * 0.22),
        stroke: TONE_STROKE[tone],
        "stroke-opacity": tone === "dim" ? 0.35 : 0.5,
        "stroke-width": 1,
      }),
    );
    if (cell.label !== undefined) {
      layer.append(
        haloText(x + width / 2, y + height / 2, cell.label, {
          size: 10,
          fill: theme.text,
          mono: true,
          weight: 600,
        }),
      );
    }
  }
}

/** Draw a dashed traversal polyline through node positions, with a dot at each waypoint. */
export function drawPolyline(chart: SpatialChart, spec: PolylineSpec): void {
  if (spec.points.length === 0) return;
  const layer = chart.layer("path");
  const tone = spec.tone ?? "hot";
  const color = TONE_STROKE[tone];
  const opacity = spec.opacity ?? 0.8;
  const d = spec.points
    .map((point, index) => `${index === 0 ? "M" : "L"}${round(chart.toX(point.x))},${round(chart.toY(point.y))}`)
    .join(" ");
  layer.append(
    svgEl("path", {
      d,
      fill: "none",
      stroke: color,
      "stroke-width": 1.2,
      "stroke-opacity": opacity,
      "stroke-dasharray": spec.dashed === false ? undefined : "3 4",
      "stroke-linejoin": "round",
    }),
  );
  for (const point of spec.points) {
    layer.append(
      svgEl("circle", {
        cx: round(chart.toX(point.x)),
        cy: round(chart.toY(point.y)),
        r: 2.5,
        fill: color,
        "fill-opacity": opacity,
      }),
    );
  }
  if (spec.label !== undefined) {
    const first = spec.points[0] as Pt;
    layer.append(
      haloText(chart.toX(first.x), chart.toY(first.y) - 12, spec.label, {
        size: 9,
        fill: color,
        mono: true,
        weight: 500,
      }),
    );
  }
}

/** Empty state used when the structure exposes no reachable internals. */
export function renderSpatialEmpty(host: HTMLElement, message: string): void {
  renderEmpty(host, message);
}

/* -------------------------------------------------------------------------- */
/* Deterministic sample data                                                   */
/* -------------------------------------------------------------------------- */

/** Small deterministic PRNG (mulberry32), so seeded point sets are reproducible. */
export function mulberry32(seed: number): () => number {
  let state = seed >>> 0;
  return () => {
    state = (state + 0x6d2b79f5) >>> 0;
    let t = state;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** A, B, ... Z, P27, P28 ... — stable, short dot labels. */
export function pointLabel(index: number): string {
  if (index < 26) return String.fromCharCode(65 + index);
  return `P${index + 1}`;
}

export interface GeneratedPoint {
  point: number[];
  label: string;
}

export interface PointSetOptions {
  min?: number;
  max?: number;
  /** Minimum pairwise distance; keeps dots and their labels legible. */
  separation?: number;
  decimals?: number;
}

/**
 * Deterministic, well-separated labelled point set in a square. Rejection sampling with a
 * bounded attempt budget and a grid fallback, so it always returns exactly `count` points.
 */
export function makePointSet(
  seed: number,
  count: number,
  options: PointSetOptions = {},
): GeneratedPoint[] {
  const min = options.min ?? 0;
  const max = options.max ?? 10;
  const separation = options.separation ?? 1.2;
  const decimals = options.decimals ?? 1;
  const random = mulberry32(seed);
  const roundTo = (value: number): number => {
    const factor = 10 ** decimals;
    return Math.round(value * factor) / factor;
  };
  const points: number[][] = [];
  let attempts = 0;
  while (points.length < count && attempts < count * 400) {
    attempts++;
    const candidate = [
      roundTo(min + random() * (max - min)),
      roundTo(min + random() * (max - min)),
    ];
    const clear = points.every((existing) => {
      const dx = (existing[0] as number) - (candidate[0] as number);
      const dy = (existing[1] as number) - (candidate[1] as number);
      return dx * dx + dy * dy >= separation * separation;
    });
    if (clear) points.push(candidate);
  }
  // Fallback: evenly spaced jittered grid, used only if rejection sampling stalls.
  const columns = Math.ceil(Math.sqrt(count));
  while (points.length < count) {
    const index = points.length;
    const column = index % columns;
    const row = Math.floor(index / columns);
    const step = (max - min) / (columns + 1);
    points.push([roundTo(min + step * (column + 1)), roundTo(min + step * (row + 1))]);
  }
  return points.map((point, index) => ({ point, label: pointLabel(index) }));
}

/** Readable label for any stored value (numbers stay numbers in results). */
export function valueLabel(value: unknown): string {
  return labelOf(value);
}
