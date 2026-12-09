/**
 * PHASE 6 — the 1-D drawing toolkit for the interval & range pages.
 *
 * These structures all live on a number line or in a table, so the spatial scatter toolkit does not
 * fit them. This file provides exactly three renderers, all plain SVG on the shared `theme`:
 *
 *   - `renderIntervalLine` — a number line with stacked interval bars, query markers, range
 *     brackets and (optionally) a per-bar lane label. This is the primitive for every interval page.
 *   - `renderCells` — a labelled cell grid: one row per array/level, one column per index. Used by
 *     the Fenwick tree, the sparse table and the RMQ table.
 *   - `renderTreeDiagram` — a generic node-link diagram with normalized x positions. Used by the
 *     segment tree page to draw the REAL `_tree` array as the binary tree it is.
 *
 * All captions go through `setCaption`, which owns the one caption element it prepends, so repeated
 * renders never stack captions (FIX-3). Wide content asks `svgRoot` for a natural width and the host
 * scrolls instead of shrinking (FIX-6).
 */
import {
  hostWidth,
  round,
  setCaption,
  svgEl,
  svgRoot,
  theme,
} from "../../viz/index.ts";

/** Same five tones every other renderer in the demo uses. */
export type Tone = "normal" | "hot" | "good" | "dim" | "bad";

const TONE_FILL: Record<Tone, string> = {
  normal: theme.node,
  hot: theme.hotSoft,
  good: theme.goodSoft,
  dim: "rgba(255,255,255,0.02)",
  bad: theme.badSoft,
};

const TONE_STROKE: Record<Tone, string> = {
  normal: theme.nodeStroke,
  hot: theme.hot,
  good: theme.good,
  dim: theme.faint,
  bad: theme.bad,
};

function text(
  parent: SVGElement,
  x: number,
  y: number,
  value: string,
  options: {
    anchor?: "start" | "middle" | "end";
    size?: number;
    color?: string;
    mono?: boolean;
    weight?: number;
  } = {},
): SVGTextElement {
  const node = svgEl("text", {
    x: round(x),
    y: round(y),
    "text-anchor": options.anchor ?? "middle",
    "font-size": options.size ?? 11,
    "font-family": options.mono ? theme.mono : theme.font,
    fill: options.color ?? theme.text,
    "font-weight": options.weight ?? 400,
    "dominant-baseline": "middle",
  });
  node.textContent = value;
  parent.append(node);
  return node;
}

/** Nice-ish tick positions across `[min, max]`. */
function ticksFor(min: number, max: number, count = 6): number[] {
  const span = max - min;
  if (!Number.isFinite(span) || span <= 0) return [min];
  const rawStep = span / Math.max(1, count - 1);
  const magnitude = 10 ** Math.floor(Math.log10(rawStep));
  const normalized = rawStep / magnitude;
  const step =
    (normalized <= 1 ? 1 : normalized <= 2 ? 2 : normalized <= 5 ? 5 : 10) * magnitude;
  const ticks: number[] = [];
  const start = Math.ceil(min / step) * step;
  for (let value = start; value <= max + step * 0.001; value += step) {
    ticks.push(Number(value.toFixed(6)));
  }
  return ticks.length > 0 ? ticks : [min, max];
}

function tickLabel(value: number): string {
  if (Number.isInteger(value)) return String(value);
  return Number(value.toFixed(2)).toString();
}

/**
 * A fresh child host, so a page can stack two drawings (a number line plus a table) without the
 * second `svgRoot` call erasing the first. Callers clear the outer host once per render.
 */
export function subHost(host: HTMLElement, className = "viz-subhost"): HTMLElement {
  const element = document.createElement("div");
  element.className = className;
  host.append(element);
  return element;
}

/* -------------------------------------------------------------------------- */
/* Interval line                                                               */
/* -------------------------------------------------------------------------- */

export interface LineBar {
  lo: number;
  hi: number;
  label?: string;
  tone?: Tone;
  /** Lane (0 = top). Defaults to the bar's index in `bars`. */
  row?: number;
  title?: string;
}

export interface LineMarker {
  at: number;
  label?: string;
  tone?: Tone;
  dashed?: boolean;
}

export interface LineBracket {
  lo: number;
  hi: number;
  label?: string;
  tone?: Tone;
  /** Stacking row; brackets are drawn below the bars, above the axis. */
  row?: number;
}

export interface IntervalLineOptions {
  caption?: string;
  min?: number;
  max?: number;
  bars?: readonly LineBar[];
  markers?: readonly LineMarker[];
  brackets?: readonly LineBracket[];
  /** Height override; otherwise derived from the number of lanes/brackets. */
  height?: number;
  minWidth?: number;
  emptyLabel?: string;
  /** Draw the axis tick labels (default true). */
  axis?: boolean;
}

/**
 * Draw stacked intervals on a number line. Returns the SVG so a caller can add its own annotation
 * on top (the segment-tree page uses that for canonical segments).
 */
export function renderIntervalLine(
  host: HTMLElement,
  options: IntervalLineOptions,
): SVGSVGElement {
  const bars = options.bars ?? [];
  const markers = options.markers ?? [];
  const brackets = options.brackets ?? [];
  if (bars.length === 0 && markers.length === 0) {
    const empty = svgRoot(host, 320, 80, { minWidth: 320 });
    setCaption(host, options.caption ?? options.emptyLabel ?? "empty — no intervals");
    return empty;
  }

  const values: number[] = [];
  for (const bar of bars) values.push(bar.lo, bar.hi);
  for (const bracket of brackets) values.push(bracket.lo, bracket.hi);
  for (const marker of markers) values.push(marker.at);
  let min = options.min ?? Math.min(...values);
  let max = options.max ?? Math.max(...values);
  if (min === max) {
    min -= 1;
    max += 1;
  }
  const pad = (max - min) * 0.04;
  min -= pad;
  max += pad;

  const laneCount = Math.max(1, ...bars.map((bar, index) => (bar.row ?? index) + 1));
  const bracketRows = Math.max(0, ...brackets.map((bracket, index) => (bracket.row ?? index) + 1));
  const laneHeight = 26;
  const top = 16;
  const laneTop = top + (markers.length > 0 ? 18 : 0);
  const axisY = laneTop + laneCount * laneHeight + bracketRows * 20 + 12;
  const height = options.height ?? Math.max(110, axisY + 34);
  const width = Math.max(hostWidth(host, 700), options.minWidth ?? 620);
  const left = 46;
  const right = 18;
  const span = max - min;

  const svg = svgRoot(host, width, height, { minWidth: options.minWidth ?? 620 });
  const toX = (value: number): number => left + ((value - min) / span) * (width - left - right);

  // Grid + axis.
  const axisLayer = svgEl("g");
  svg.append(axisLayer);
  for (const tick of ticksFor(min, max)) {
    const x = toX(tick);
    axisLayer.append(
      svgEl("line", {
        x1: round(x),
        y1: laneTop - 6,
        x2: round(x),
        y2: axisY,
        stroke: theme.grid,
        "stroke-width": 1,
      }),
    );
    if (options.axis !== false) {
      text(axisLayer, x, axisY + 16, tickLabel(tick), { size: 10, color: theme.muted, mono: true });
    }
  }
  axisLayer.append(
    svgEl("line", {
      x1: left,
      y1: axisY,
      x2: width - right,
      y2: axisY,
      stroke: theme.nodeStroke,
      "stroke-width": 1.5,
    }),
  );

  // Bars.
  for (let index = 0; index < bars.length; index++) {
    const bar = bars[index] as LineBar;
    const tone = bar.tone ?? "normal";
    const row = bar.row ?? index;
    const x0 = toX(bar.lo);
    const x1 = Math.max(toX(bar.hi), x0 + 2);
    const y = laneTop + row * laneHeight;
    const barHeight = laneHeight - 8;
    const group = svgEl("g");
    if (bar.title) {
      const title = svgEl("title");
      title.textContent = bar.title;
      group.append(title);
    }
    group.append(
      svgEl("rect", {
        x: round(x0),
        y: round(y),
        width: round(x1 - x0),
        height: barHeight,
        rx: 4,
        fill: TONE_FILL[tone],
        stroke: TONE_STROKE[tone],
        "stroke-width": tone === "normal" || tone === "dim" ? 1 : 1.6,
      }),
    );
    // Endpoint ticks make inclusive/exclusive semantics visible.
    for (const x of [x0, x1]) {
      group.append(
        svgEl("line", {
          x1: round(x),
          y1: round(y + barHeight - 6),
          x2: round(x),
          y2: round(y + barHeight),
          stroke: TONE_STROKE[tone],
          "stroke-width": 1.4,
        }),
      );
    }
    if (bar.label !== undefined) {
      const room = x1 - x0;
      const label = room > 34 ? bar.label : bar.label.slice(0, 2);
      const anchor = room > 34 ? "middle" : "start";
      text(group, anchor === "middle" ? (x0 + x1) / 2 : x1 + 3, y + barHeight / 2, label, {
        size: 10,
        mono: true,
        color: theme.text,
        anchor,
      });
    }
    svg.append(group);
  }

  // Markers (query point / threshold).
  for (const marker of markers) {
    const tone = marker.tone ?? "hot";
    const x = toX(marker.at);
    const layer = svgEl("g");
    layer.append(
      svgEl("line", {
        x1: round(x),
        y1: top - 4,
        x2: round(x),
        y2: axisY,
        stroke: TONE_STROKE[tone],
        "stroke-width": 1.6,
        "stroke-dasharray": marker.dashed === false ? undefined : "5 4",
        opacity: 0.9,
      }),
    );
    if (marker.label !== undefined) {
      text(layer, x, top + 4, marker.label, { size: 10, color: TONE_STROKE[tone], mono: true });
    }
    svg.append(layer);
  }

  // Query brackets below the lanes.
  for (let index = 0; index < brackets.length; index++) {
    const bracket = brackets[index] as LineBracket;
    const tone = bracket.tone ?? "hot";
    const row = bracket.row ?? index;
    const y = axisY - 6 - row * 18;
    const x0 = toX(bracket.lo);
    const x1 = Math.max(toX(bracket.hi), x0 + 1);
    const layer = svgEl("g");
    layer.append(
      svgEl("path", {
        d: `M ${round(x0)} ${round(y + 5)} L ${round(x0)} ${round(y)} L ${round(x1)} ${round(y)} L ${round(x1)} ${round(y + 5)}`,
        fill: "none",
        stroke: TONE_STROKE[tone],
        "stroke-width": 2,
      }),
    );
    if (bracket.label !== undefined) {
      text(layer, (x0 + x1) / 2, y - 7, bracket.label, {
        size: 10,
        color: TONE_STROKE[tone],
        mono: true,
      });
    }
    svg.append(layer);
  }

  if (options.caption !== undefined) setCaption(host, options.caption);
  else setCaption(host, undefined);
  return svg;
}

/* -------------------------------------------------------------------------- */
/* Cell grid                                                                   */
/* -------------------------------------------------------------------------- */

export interface CellSpec {
  text: string;
  tone?: Tone;
  title?: string;
}

export interface CellRowSpec {
  label?: string;
  cells: readonly (string | CellSpec)[];
}

export interface CellsOptions {
  caption?: string;
  rows: readonly CellRowSpec[];
  /** Header row above the cells (column indices). */
  colLabels?: readonly string[];
  minWidth?: number;
  cellWidth?: number;
  cellHeight?: number;
  emptyLabel?: string;
}

/**
 * Draw a labelled grid. Rows are the levels/arrays, columns the indices; the cell width grows with
 * the widest label so nothing is truncated and a wide table scrolls at natural size.
 */
export function renderCells(host: HTMLElement, options: CellsOptions): SVGSVGElement {
  const rows = options.rows;
  if (rows.length === 0 || rows.every((row) => row.cells.length === 0)) {
    const empty = svgRoot(host, 320, 80, { minWidth: 320 });
    setCaption(host, options.caption ?? options.emptyLabel ?? "empty");
    return empty;
  }

  const longest = Math.max(
    2,
    ...rows.flatMap((row) =>
      row.cells.map((cell) => (typeof cell === "string" ? cell : cell.text).length),
    ),
    ...(options.colLabels ?? []).map((label) => label.length),
  );
  const cellWidth = options.cellWidth ?? Math.max(34, Math.min(72, longest * 8 + 12));
  const cellHeight = options.cellHeight ?? 26;
  const columns = Math.max(0, ...rows.map((row) => row.cells.length));
  const rowLabelWidth = rows.some((row) => row.label !== undefined) ? 64 : 8;
  const headerHeight = options.colLabels ? 20 : 0;
  const width = Math.max(
    hostWidth(host, 700),
    options.minWidth ?? 0,
    rowLabelWidth + columns * cellWidth + 20,
  );
  const height = rows.length * cellHeight + headerHeight + 18;

  const svg = svgRoot(host, width, height, { minWidth: Math.max(options.minWidth ?? 0, width) });
  const grid = svgEl("g");
  svg.append(grid);

  if (options.colLabels) {
    for (let column = 0; column < columns; column++) {
      text(grid, rowLabelWidth + column * cellWidth + cellWidth / 2, 10, options.colLabels[column] ?? "", {
        size: 9,
        color: theme.muted,
        mono: true,
      });
    }
  }

  for (let rowIndex = 0; rowIndex < rows.length; rowIndex++) {
    const row = rows[rowIndex] as CellRowSpec;
    const y = headerHeight + rowIndex * cellHeight;
    if (row.label !== undefined) {
      text(grid, rowLabelWidth - 8, y + cellHeight / 2, row.label, {
        size: 10,
        color: theme.muted,
        anchor: "end",
        mono: true,
      });
    }
    for (let column = 0; column < row.cells.length; column++) {
      const raw = row.cells[column] as string | CellSpec;
      const cell: CellSpec = typeof raw === "string" ? { text: raw } : raw;
      const tone = cell.tone ?? "normal";
      const x = rowLabelWidth + column * cellWidth;
      const group = svgEl("g");
      if (cell.title !== undefined) {
        const title = svgEl("title");
        title.textContent = cell.title;
        group.append(title);
      }
      group.append(
        svgEl("rect", {
          x: round(x + 1),
          y: round(y + 1),
          width: round(cellWidth - 2),
          height: round(cellHeight - 2),
          rx: 3,
          fill: TONE_FILL[tone],
          stroke: TONE_STROKE[tone],
          "stroke-width": tone === "normal" || tone === "dim" ? 1 : 1.6,
        }),
      );
      text(group, x + cellWidth / 2, y + cellHeight / 2, cell.text, {
        size: 10,
        mono: true,
        color: tone === "dim" ? theme.muted : theme.text,
      });
      grid.append(group);
    }
  }

  if (options.caption !== undefined) setCaption(host, options.caption);
  else setCaption(host, undefined);
  return svg;
}

/* -------------------------------------------------------------------------- */
/* Binary tree diagram                                                         */
/* -------------------------------------------------------------------------- */

export interface TreeNodeSpec {
  key: string;
  /** Normalized horizontal position in [0, 1]; the adapter computes it from the node's `[l, r]`. */
  x: number;
  depth: number;
  label: string;
  sub?: string;
  tone?: Tone;
}

export interface TreeDiagramOptions {
  caption?: string;
  nodes: readonly TreeNodeSpec[];
  edges: readonly (readonly [string, string])[];
  nodeWidth?: number;
  levelHeight?: number;
  minWidth?: number;
  emptyLabel?: string;
}

/** Draw a layered node-link tree; edges are drawn first so nodes stay legible. */
export function renderTreeDiagram(host: HTMLElement, options: TreeDiagramOptions): SVGSVGElement {
  const nodes = options.nodes;
  if (nodes.length === 0) {
    const empty = svgRoot(host, 320, 80, { minWidth: 320 });
    setCaption(host, options.caption ?? options.emptyLabel ?? "empty tree");
    return empty;
  }

  const nodeWidth = options.nodeWidth ?? 62;
  const nodeHeight = 34;
  const levelHeight = options.levelHeight ?? 62;
  const maxDepth = Math.max(...nodes.map((node) => node.depth));
  const width = Math.max(hostWidth(host, 700), options.minWidth ?? 0, 420);
  const height = (maxDepth + 1) * levelHeight + 28;
  const left = 24;
  const right = width - 24;

  const svg = svgRoot(host, width, height, { minWidth: Math.max(options.minWidth ?? 0, width) });
  const positions = new Map<string, { x: number; y: number }>();
  for (const node of nodes) {
    positions.set(node.key, {
      x: left + node.x * (right - left),
      y: 16 + node.depth * levelHeight + nodeHeight / 2,
    });
  }

  const edgeLayer = svgEl("g");
  svg.append(edgeLayer);
  for (const [from, to] of options.edges) {
    const a = positions.get(from);
    const b = positions.get(to);
    if (a === undefined || b === undefined) continue;
    edgeLayer.append(
      svgEl("line", {
        x1: round(a.x),
        y1: round(a.y + nodeHeight / 2),
        x2: round(b.x),
        y2: round(b.y - nodeHeight / 2),
        stroke: theme.line,
        "stroke-width": 1.2,
      }),
    );
  }

  const nodeLayer = svgEl("g");
  svg.append(nodeLayer);
  for (const node of nodes) {
    const position = positions.get(node.key);
    if (position === undefined) continue;
    const tone = node.tone ?? "normal";
    const group = svgEl("g");
    group.append(
      svgEl("rect", {
        x: round(position.x - nodeWidth / 2),
        y: round(position.y - nodeHeight / 2),
        width: nodeWidth,
        height: nodeHeight,
        rx: 5,
        fill: TONE_FILL[tone],
        stroke: TONE_STROKE[tone],
        "stroke-width": tone === "normal" ? 1 : 1.8,
      }),
    );
    text(group, position.x, position.y - (node.sub !== undefined ? 6 : 0), node.label, {
      size: 10,
      mono: true,
    });
    if (node.sub !== undefined) {
      text(group, position.x, position.y + 7, node.sub, { size: 9, color: theme.muted, mono: true });
    }
    nodeLayer.append(group);
  }

  if (options.caption !== undefined) setCaption(host, options.caption);
  else setCaption(host, undefined);
  return svg;
}
