/**
 * PHASE 7 — shared adapter plumbing for the kinetic structures.
 *
 * Time is a first-class parameter: `advance(t)` processes every certificate failure in
 * `(now, t]` and returns how many events were applied, `nextEventTime()` reports the next
 * one, and every attribute (`order`, `max`, `hull`) is only valid at the current `now`.
 * The pages therefore draw (a) the maintained attribute at `now`, (b) the next event time,
 * and (c) a time control that calls the real `advance`. Pair times drawn on the timeline are
 * *recomputed* from the linear trajectories and labelled as such — the library does not
 * expose its whole event queue, only the earliest pending event.
 */
import type { ParamDescriptor } from "../../registry/types.ts";
import { htmlEl, round, setCaption, svgEl, svgRoot, theme } from "../../viz/index.ts";
import type { SnapshotField } from "../../registry/types.ts";

export { round, setCaption, svgEl, svgRoot, theme };

export const TIME_COLOR = theme.accent;

export interface KineticItemView<T> {
  id: number;
  value: T;
  trajectories: number[][];
}

export interface KineticView<T> {
  _items: Map<number, KineticItemView<T>>;
  _now: number;
  _processedEvents: number;
  _dimensions: number;
  _degree: number;
}

export function viewOf<T>(instance: object): KineticView<T> {
  return instance as unknown as KineticView<T>;
}

export function itemsOf<T>(instance: object): KineticItemView<T>[] {
  return [...viewOf<T>(instance)._items.values()].sort((a, b) => a.id - b.id);
}

export function labelOfValue(value: unknown): string {
  if (typeof value === "string") return value;
  if (typeof value === "number" || typeof value === "boolean") return String(value);
  return JSON.stringify(value);
}

/** Evaluate a low-degree polynomial (coefficients low first). */
export function evalPoly(polynomial: readonly number[], t: number): number {
  let total = 0;
  for (let index = polynomial.length - 1; index >= 0; index--) {
    total = total * t + (polynomial[index] as number);
  }
  return total;
}

/** Position of one item at `t`, read through the trajectory (same as `positionAt`). */
export function positionOf<T>(item: KineticItemView<T>, dimension: number, t: number): number {
  return evalPoly(item.trajectories[dimension] ?? [0], t);
}

/**
 * First time after `now` at which two linear coordinate polynomials cross, or Infinity.
 * This is a *recomputation* used for the timeline; the structure's scheduler is authoritative.
 */
export function crossingTime(a: readonly number[], b: readonly number[], now: number): number {
  const p = (a[0] ?? 0) - (b[0] ?? 0);
  const v = (a[1] ?? 0) - (b[1] ?? 0);
  if (v === 0) return Number.POSITIVE_INFINITY;
  const t = -p / v;
  return t > now + 1e-12 ? t : Number.POSITIVE_INFINITY;
}

export function formatTime(time: number): string {
  if (!Number.isFinite(time)) return "∞ (no pending event)";
  return time.toFixed(3);
}

/* -------------------------------------------------------------------------- */
/* Parameters                                                                  */
/* -------------------------------------------------------------------------- */

export function timeParam(name = "t", description = "Advance to this time; time never moves backwards."): ParamDescriptor {
  return {
    name,
    type: "time",
    required: true,
    kind: "number",
    default: "1",
    placeholder: "1.5",
    description,
  };
}

export function idParam(name = "id", description = "Object handle returned by insert.", fallback = "0"): ParamDescriptor {
  return {
    name,
    type: "integer",
    required: true,
    kind: "integer",
    default: fallback,
    placeholder: "0",
    description,
  };
}

export function valueParam(name = "value", description = "Label carried by the moving object."): ParamDescriptor {
  return {
    name,
    type: "T",
    required: true,
    kind: "value",
    placeholder: "P, 42",
    description,
  };
}

/** Trajectory: one polynomial per dimension, coefficients low degree first. */
export function trajectoryParam(name = "trajectory", dimensions = 1, description?: string): ParamDescriptor {
  return {
    name,
    type: dimensions === 2 ? "[[number, number], [number, number]]" : "[number, number]",
    required: true,
    kind: "json",
    default: JSON.stringify(Array.from({ length: dimensions }, () => [0, 1])),
    placeholder: dimensions === 2 ? "[[0,1],[5,-2]]" : "[0, 1]",
    description:
      description ??
      `Array of ${dimensions} polynomial${dimensions === 1 ? "" : "s"} (coefficients low degree first), e.g. x(t) = c0 + c1·t.`,
    parse: (raw) => {
      const parsed = JSON.parse(raw) as unknown;
      if (!Array.isArray(parsed) || parsed.length !== dimensions) {
        throw new TypeError(`trajectory must be an array of ${dimensions} polynomial${dimensions === 1 ? "" : "s"}`);
      }
      for (const polynomial of parsed) {
        if (!Array.isArray(polynomial) || polynomial.length === 0 || !polynomial.every((value) => typeof value === "number" && Number.isFinite(value))) {
          throw new TypeError("each polynomial must be a non-empty array of finite numbers");
        }
      }
      return parsed;
    },
  };
}

/* -------------------------------------------------------------------------- */
/* Drawing                                                                     */
/* -------------------------------------------------------------------------- */

export interface TextOptions {
  anchor?: "start" | "middle" | "end";
  size?: number;
  color?: string;
  mono?: boolean;
  weight?: number;
}

export function text(
  parent: SVGElement,
  x: number,
  y: number,
  value: string,
  options: TextOptions = {},
): SVGTextElement {
  const node = svgEl("text", {
    x: round(x),
    y: round(y),
    "text-anchor": options.anchor ?? "middle",
    "font-size": options.size ?? 11,
    "font-family": options.mono === false ? theme.font : theme.mono,
    fill: options.color ?? theme.text,
    "font-weight": options.weight ?? 400,
    "dominant-baseline": "middle",
  });
  node.textContent = value;
  parent.append(node);
  return node;
}

export function box(
  parent: SVGElement,
  x: number,
  y: number,
  width: number,
  height: number,
  options: { fill?: string; stroke?: string; rx?: number; dashed?: boolean } = {},
): SVGRectElement {
  const node = svgEl("rect", {
    x: round(x),
    y: round(y),
    width: round(width),
    height: round(height),
    rx: options.rx ?? 4,
    fill: options.fill ?? theme.node,
    stroke: options.stroke ?? theme.nodeStroke,
    "stroke-width": 1.2,
    "stroke-dasharray": options.dashed ? "4 3" : undefined,
  });
  parent.append(node);
  return node;
}

export function line(
  parent: SVGElement,
  x1: number,
  y1: number,
  x2: number,
  y2: number,
  options: { stroke?: string; width?: number; dashed?: boolean } = {},
): SVGLineElement {
  const node = svgEl("line", {
    x1: round(x1),
    y1: round(y1),
    x2: round(x2),
    y2: round(y2),
    stroke: options.stroke ?? theme.edge,
    "stroke-width": options.width ?? 1.2,
    "stroke-dasharray": options.dashed ? "4 3" : undefined,
  });
  parent.append(node);
  return node;
}

export function circle(
  parent: SVGElement,
  x: number,
  y: number,
  radius: number,
  options: { fill?: string; stroke?: string; width?: number } = {},
): SVGCircleElement {
  const node = svgEl("circle", {
    cx: round(x),
    cy: round(y),
    r: round(radius),
    fill: options.fill ?? theme.node,
    stroke: options.stroke ?? theme.nodeStroke,
    "stroke-width": options.width ?? 1.4,
  });
  parent.append(node);
  return node;
}

/** Horizontal time axis with a "now" marker, the next event, and recomputed pair times. */
export function drawTimeline(
  svg: SVGSVGElement,
  x: number,
  y: number,
  width: number,
  now: number,
  next: number,
  marks: ReadonlyArray<{ time: number; label: string; kind: "next" | "pair" }>,
): void {
  const horizon = Math.max(
    next + 1.5,
    now + 1,
    ...marks.filter((mark) => Number.isFinite(mark.time)).map((mark) => mark.time + 0.4),
  );
  const span = Math.max(horizon - now, 1e-9);
  const toX = (time: number): number => x + ((Math.min(time, horizon) - now) / span) * width;

  text(svg, x, y - 14, "event timeline — recomputed pair times (library exposes only the earliest)", {
    anchor: "start",
    size: 10,
    color: theme.muted,
  });
  line(svg, x, y, x + width, y, { stroke: theme.line, width: 1.6 });
  text(svg, x, y + 16, `now ${formatTime(now)}`, { anchor: "start", size: 9, color: TIME_COLOR });
  text(svg, x + width, y + 16, `horizon ${formatTime(horizon)}`, { anchor: "end", size: 9, color: theme.faint });

  // now marker
  line(svg, toX(now), y - 8, toX(now), y + 8, { stroke: TIME_COLOR, width: 2 });

  for (const mark of marks) {
    if (!Number.isFinite(mark.time) || mark.time > horizon) continue;
    const markX = toX(mark.time);
    const isNext = mark.kind === "next";
    line(svg, markX, y - 6, markX, y + 6, {
      stroke: isNext ? theme.hot : theme.faint,
      width: isNext ? 2 : 1,
    });
    if (isNext) {
      text(svg, markX, y - 18, `next ${formatTime(mark.time)}`, {
        anchor: "middle",
        size: 9,
        color: theme.hot,
        weight: 600,
      });
    } else {
      text(svg, markX, y + 16, mark.label, { size: 8, color: theme.faint });
    }
  }
}

/**
 * Repaint after a time change.
 *
 * The shell derives the State panel separately from the drawing, so repainting the viz alone
 * would leave `current time` / `next event` / `processed events` frozen at the previous slice.
 * We therefore ask the shell to run its full live refresh (drawing + state) through the additive
 * `dsh:viz-refresh` hook, and fall back to a viz-only repaint when nothing is listening (the
 * visualizer used outside the shell). The bootstrap listener calls `preventDefault()`, which is
 * how `dispatchEvent` reports that the event was handled.
 */
function requestRefresh(host: HTMLElement, rerender: () => void): void {
  const event = new CustomEvent("dsh:viz-refresh", { bubbles: true, cancelable: true });
  const handled = host.dispatchEvent(event) === false;
  if (!handled) rerender();
}

/**
 * Add a real time control under the drawing. Dragging previews a time; committing (change)
 * calls `advance` on the live instance and repaints both the drawing and the State panel.
 */
export function addTimeControls(
  host: HTMLElement,
  instance: { advance(time: number): number },
  now: number,
  next: number,
  rerender: () => void,
): void {
  for (const stale of [...host.querySelectorAll(".viz-kinetic-time")]) stale.remove();
  const row = htmlEl("div", { className: "viz-kinetic-time" });
  row.style.cssText = "display:flex;align-items:center;gap:10px;padding:8px 2px;font:12px ui-sans-serif,system-ui;color:#93a1b1";

  const label = htmlEl("span");
  label.textContent = `t = ${now.toFixed(3)}`;
  label.style.cssText = "font-family:ui-monospace,monospace;color:#4cc2ff;min-width:76px";

  const slider = document.createElement("input");
  slider.type = "range";
  const max = Number.isFinite(next) ? Math.max(next + 1, now + 1) : now + 5;
  slider.min = String(now);
  slider.max = String(max);
  slider.step = "0.01";
  slider.value = String(now);
  slider.style.cssText = "flex:1;min-width:180px;accent-color:#4cc2ff";
  slider.setAttribute("aria-label", "advance kinetic time");

  const readout = htmlEl("span");
  readout.textContent = Number.isFinite(next) ? `next event ${next.toFixed(3)}` : "no pending event";
  readout.style.cssText = "font-family:ui-monospace,monospace;color:#ffb454;min-width:160px";

  slider.addEventListener("input", () => {
    label.textContent = `t → ${Number(slider.value).toFixed(3)}`;
  });
  slider.addEventListener("change", () => {
    const target = Number(slider.value);
    instance.advance(target);
    requestRefresh(host, rerender);
  });

  const jump = document.createElement("button");
  jump.type = "button";
  jump.textContent = "step to next event";
  jump.style.cssText =
    "background:#111a26;color:#e6edf3;border:1px solid #3b4a5c;border-radius:4px;padding:3px 8px;cursor:pointer;font:11px ui-sans-serif";
  jump.disabled = !Number.isFinite(next);
  jump.addEventListener("click", () => {
    if (!Number.isFinite(next)) return;
    instance.advance(next);
    requestRefresh(host, rerender);
  });

  row.append(label, slider, readout, jump);
  host.append(row);
}

export function timeSnapshot(instance: { now: number; nextEventTime(): number; processedEvents: number; pendingEvents: number }): SnapshotField[] {
  return [
    { label: "current time", value: instance.now.toFixed(3) },
    { label: "next event", value: formatTime(instance.nextEventTime()) },
    { label: "processed events", value: String(instance.processedEvents) },
    { label: "pending certificates", value: String(instance.pendingEvents) },
  ];
}
