/**
 * Shared interactive toolkit for the Applications workbenches.
 *
 * Every app gets the same dark, responsive workbench chrome: a header, an app-owned tools slot,
 * a solver transport, an SVG stage, key/value stats, a table inspector and an operation log. The
 * toolkit owns layout and lifecycle only — scenario logic and real solver calls stay in the app.
 *
 * Lifecycle rule for builders: create everything inside `mount(host)`, register any timer or
 * observer with `workbench.addCleanup(...)`, and have `dispose()` call `workbench.dispose()`.
 */
import { errorMessage, panel } from "../ui/dom.ts";
import { renderLegend } from "../viz/legend.ts";
import type { LegendItem } from "../viz/legend.ts";
import { clamp, htmlEl, svgEl } from "../viz/svg.ts";
import { theme, toneColors } from "../viz/theme.ts";

export { clamp, errorMessage, htmlEl, renderLegend, svgEl, theme, toneColors };
export type { LegendItem };

export type Tone = "accent" | "muted" | "hot" | "good" | "bad";

/* -------------------------------------------------------------------------- */
/* Misc helpers                                                                */
/* -------------------------------------------------------------------------- */

/** A small labelled badge. Colour is always paired with its text. */
export function badge(text: string, tone: Tone = "muted"): HTMLElement {
  return htmlEl("span", { className: `wb-badge wb-tone-${tone}`, text });
}

/** Legend row for the stage. Wraps the shared renderer so the visual language stays identical. */
export function legend(host: HTMLElement, items: readonly LegendItem[]): void {
  renderLegend(host, items);
}

const HEAT_STOPS: ReadonlyArray<readonly [number, readonly [number, number, number]]> = [
  [0, [15, 27, 40]],
  [0.3, [22, 68, 99]],
  [0.55, [46, 140, 178]],
  [0.78, [255, 180, 84]],
  [1, [255, 118, 118]],
];

/** Map a 0-1 score to a dark-theme-safe fill for rank/score heat maps. */
export function heatColor(t: number): string {
  const value = clamp(Number.isFinite(t) ? t : 0, 0, 1);
  let index = 0;
  while (index < HEAT_STOPS.length - 2 && value > HEAT_STOPS[index + 1][0]) {
    index += 1;
  }
  const [t0, c0] = HEAT_STOPS[index];
  const [t1, c1] = HEAT_STOPS[index + 1];
  const ratio = t1 === t0 ? 0 : (value - t0) / (t1 - t0);
  const mixed = c0.map((channel, channelIndex) =>
    Math.round(channel + (c1[channelIndex] - channel) * ratio),
  );
  return `rgb(${mixed[0]}, ${mixed[1]}, ${mixed[2]})`;
}

/** Tiny reverse-order disposer so builders can register timers/observers as they create them. */
export class Cleanup {
  private tasks: Array<() => void> = [];

  add(task: () => void): () => void {
    this.tasks.push(task);
    return task;
  }

  dispose(): void {
    const tasks = this.tasks;
    this.tasks = [];
    for (let index = tasks.length - 1; index >= 0; index -= 1) {
      try {
        tasks[index]();
      } catch {
        // One broken cleanup must not prevent the others (especially timers) from stopping.
      }
    }
  }
}

export function createCleanup(): Cleanup {
  return new Cleanup();
}

/* -------------------------------------------------------------------------- */
/* Ticker and transport                                                        */
/* -------------------------------------------------------------------------- */

export interface Ticker {
  start(): void;
  stop(): void;
  toggle(): boolean;
  isRunning(): boolean;
  /** Interval in milliseconds. Safe to call while running. */
  setInterval(ms: number): void;
  dispose(): void;
}

/**
 * A self-rescheduling `setTimeout` ticker. Ticks are stopped on dispose, on `stop()`, after a
 * thrown tick callback, or when the callback calls `stop()` itself (via `workbench` playback).
 */
export function createTicker(run: () => void, intervalMs = 400): Ticker {
  let timer: number | undefined;
  let interval = Number.isFinite(intervalMs) && intervalMs > 0 ? Math.max(16, intervalMs) : 400;
  let running = false;

  const clearTimer = (): void => {
    if (timer !== undefined) {
      window.clearTimeout(timer);
      timer = undefined;
    }
  };
  const stop = (): void => {
    running = false;
    clearTimer();
  };
  const schedule = (): void => {
    timer = window.setTimeout(() => {
      timer = undefined;
      if (!running) return;
      try {
        run();
      } catch (error) {
        console.error("[workbench] tick callback failed", error);
        stop();
        return;
      }
      if (running) schedule();
    }, interval);
  };
  const start = (): void => {
    if (running) return;
    running = true;
    schedule();
  };

  return {
    start,
    stop,
    isRunning: () => running,
    toggle: () => {
      if (running) {
        stop();
        return false;
      }
      start();
      return true;
    },
    setInterval: (next) => {
      interval = Number.isFinite(next) && next > 0 ? Math.max(16, next) : 400;
      if (running) {
        clearTimer();
        schedule();
      }
    },
    dispose: stop,
  };
}

export interface TransportSpeed {
  label: string;
  value: number;
}

export interface TransportOptions {
  /** Name shown in the transport bar, e.g. `"Bit walk"` or `"Lookup"`. */
  label?: string;
  onPlay?: () => void;
  onPause?: () => void;
  onStep?: () => void;
  onReset?: () => void;
  /** Called with the selected speed multiplier (for example 0.5, 1, 2, 4). */
  onSpeed?: (speed: number) => void;
  speeds?: readonly TransportSpeed[];
  initialSpeed?: number;
  className?: string;
}

export interface TransportHandle {
  element: HTMLElement;
  playButton: HTMLButtonElement;
  pauseButton: HTMLButtonElement;
  stepButton: HTMLButtonElement;
  resetButton: HTMLButtonElement;
  speedSelect: HTMLSelectElement;
  /** Reflect programmatic start/stop (the transport also toggles itself on button clicks). */
  setPlaying(playing: boolean): void;
  /** Display `step n / total`; `total <= 0` displays `idle`. */
  setStepCount(step: number, total: number): void;
  setStatus(text: string, tone?: Tone): void;
  setLabel(text: string): void;
  dispose(): void;
}

const DEFAULT_SPEEDS: readonly TransportSpeed[] = [
  { label: "0.5×", value: 0.5 },
  { label: "1×", value: 1 },
  { label: "2×", value: 2 },
  { label: "4×", value: 4 },
];

export function createTransport(options: TransportOptions = {}): TransportHandle {
  const root = htmlEl("div", {
    className: `wb-transport ${options.className ?? ""}`.trim(),
    attrs: { role: "group", "aria-label": options.label ?? "Solver transport" },
  });
  let playing = false;

  const button = (label: string, title: string): HTMLButtonElement =>
    htmlEl("button", {
      className: "wb-btn wb-transport-btn",
      text: label,
      attrs: { type: "button", title },
    });
  const play = button("Play", "Advance the solver automatically");
  const pause = button("Pause", "Stop automatic advance");
  const step = button("Step", "Advance exactly one step");
  const reset = button("Reset", "Clear the current run");
  const buttons = htmlEl("div", { className: "wb-transport-buttons" });
  buttons.append(play, pause, step, reset);

  const labelEl = htmlEl("span", { className: "wb-transport-label", text: options.label ?? "Transport" });
  const stepEl = htmlEl("span", { className: "wb-step-count", text: "idle" });
  const status = htmlEl("span", { className: "wb-status wb-tone-muted", text: "Ready" });
  const meta = htmlEl("div", { className: "wb-transport-meta" });
  meta.append(labelEl, stepEl, status);

  const speeds = options.speeds ?? DEFAULT_SPEEDS;
  const speedSelect = htmlEl("select", {
    className: "wb-select wb-speed",
    attrs: { "aria-label": "Playback speed" },
  });
  for (const speed of speeds) {
    speedSelect.append(htmlEl("option", { text: speed.label, attrs: { value: String(speed.value) } }));
  }
  const initialSpeed = options.initialSpeed ?? 1;
  speedSelect.value = String(initialSpeed);
  if (speedSelect.value !== String(initialSpeed) && speeds.length > 0) {
    speedSelect.value = String(speeds[0].value);
  }
  const speedWrap = htmlEl("label", { className: "wb-transport-speed" });
  speedWrap.append(htmlEl("span", { className: "wb-field-label", text: "Speed" }), speedSelect);

  root.append(buttons, meta, speedWrap);

  const paint = (): void => {
    play.disabled = playing;
    pause.disabled = !playing;
    root.classList.toggle("is-playing", playing);
  };
  play.addEventListener("click", () => {
    if (playing) return;
    playing = true;
    paint();
    options.onPlay?.();
  });
  pause.addEventListener("click", () => {
    if (!playing) return;
    playing = false;
    paint();
    options.onPause?.();
  });
  step.addEventListener("click", () => options.onStep?.());
  reset.addEventListener("click", () => {
    playing = false;
    paint();
    options.onReset?.();
  });
  speedSelect.addEventListener("change", () => {
    const value = Number(speedSelect.value);
    if (Number.isFinite(value)) options.onSpeed?.(value);
  });
  paint();

  return {
    element: root,
    playButton: play,
    pauseButton: pause,
    stepButton: step,
    resetButton: reset,
    speedSelect,
    setPlaying(value) {
      playing = value;
      paint();
    },
    setStepCount(stepCount, total) {
      stepEl.textContent =
        total > 0
          ? stepCount >= total
            ? `step ${stepCount} / ${total} · done`
            : `step ${stepCount} / ${total}`
          : "idle";
    },
    setStatus(text, tone = "muted") {
      status.textContent = text;
      status.className = `wb-status wb-tone-${tone}`;
    },
    setLabel(text) {
      labelEl.textContent = text;
    },
    dispose() {
      root.remove();
    },
  };
}

/* -------------------------------------------------------------------------- */
/* Toolbar                                                                     */
/* -------------------------------------------------------------------------- */

export interface ToolbarTextOptions {
  value?: string;
  placeholder?: string;
  onInput: (value: string) => void;
  onEnter?: () => void;
  type?: string;
  inputMode?: string;
  width?: string;
  hint?: string;
}

export interface ToolbarRangeOptions {
  min: number;
  max: number;
  step?: number;
  value: number;
  onInput: (value: number) => void;
  format?: (value: number) => string;
}

export interface ToolbarHandle {
  element: HTMLElement;
  button(
    label: string,
    onClick: () => void,
    options?: { primary?: boolean; tone?: Tone; title?: string },
  ): HTMLButtonElement;
  select(
    label: string,
    options: readonly { label: string; value: string }[],
    value: string,
    onChange: (value: string) => void,
  ): HTMLSelectElement;
  text(label: string, options: ToolbarTextOptions): HTMLInputElement;
  range(label: string, options: ToolbarRangeOptions): HTMLInputElement;
  /** A flex container for custom field compositions. */
  group(className?: string): HTMLElement;
  clear(): void;
  dispose(): void;
}

export function createToolbar(options: { className?: string; ariaLabel?: string } = {}): ToolbarHandle {
  const bar = htmlEl("div", {
    className: `wb-toolbar ${options.className ?? ""}`.trim(),
    attrs: { role: "group", "aria-label": options.ariaLabel ?? "Workbench controls" },
  });

  const wrap = (label: string, control: HTMLElement, hint?: string): HTMLElement => {
    const field = htmlEl("label", { className: "wb-field" });
    field.append(htmlEl("span", { className: "wb-field-label", text: label }), control);
    if (hint) field.append(htmlEl("span", { className: "wb-hint", text: hint }));
    return field;
  };

  return {
    element: bar,
    button(label, onClick, buttonOptions = {}) {
      const node = htmlEl("button", {
        className: `wb-btn${buttonOptions.primary ? " wb-btn-primary" : ""}${
          buttonOptions.tone ? ` wb-tone-${buttonOptions.tone}` : ""
        }`,
        text: label,
        attrs: { type: "button", title: buttonOptions.title },
      });
      node.addEventListener("click", onClick);
      bar.append(node);
      return node;
    },
    select(label, optionList, value, onChange) {
      const select = htmlEl("select", { className: "wb-select", attrs: { "aria-label": label } });
      for (const option of optionList) {
        select.append(htmlEl("option", { text: option.label, attrs: { value: option.value } }));
      }
      select.value = value;
      select.addEventListener("change", () => onChange(select.value));
      bar.append(wrap(label, select));
      return select;
    },
    text(label, textOptions) {
      const input = htmlEl("input", {
        className: "wb-input",
        attrs: {
          type: textOptions.type ?? "text",
          placeholder: textOptions.placeholder,
          inputmode: textOptions.inputMode,
          "aria-label": label,
          autocomplete: "off",
          spellcheck: "false",
        },
      });
      input.value = textOptions.value ?? "";
      if (textOptions.width) {
        input.style.width = textOptions.width;
        input.style.maxWidth = "100%";
      }
      input.addEventListener("input", () => textOptions.onInput(input.value));
      if (textOptions.onEnter) {
        input.addEventListener("keydown", (event) => {
          if (event.key === "Enter") {
            event.preventDefault();
            textOptions.onEnter?.();
          }
        });
      }
      bar.append(wrap(label, input, textOptions.hint));
      return input;
    },
    range(label, rangeOptions) {
      const readout = htmlEl("span", {
        className: "wb-range-value",
        text: rangeOptions.format ? rangeOptions.format(rangeOptions.value) : String(rangeOptions.value),
      });
      const field = htmlEl("label", { className: "wb-field wb-field-range" });
      const labelEl = htmlEl("span", { className: "wb-field-label", text: label });
      labelEl.append(document.createTextNode(" "), readout);
      const input = htmlEl("input", {
        className: "wb-range",
        attrs: {
          type: "range",
          min: rangeOptions.min,
          max: rangeOptions.max,
          step: rangeOptions.step ?? 1,
          value: rangeOptions.value,
          "aria-label": label,
        },
      });
      input.value = String(rangeOptions.value);
      input.addEventListener("input", () => {
        const value = Number(input.value);
        readout.textContent = rangeOptions.format ? rangeOptions.format(value) : String(value);
        rangeOptions.onInput(value);
      });
      field.append(labelEl, input);
      bar.append(field);
      return input;
    },
    group(className = "") {
      const group = htmlEl("div", { className: `wb-tool-group ${className}`.trim() });
      bar.append(group);
      return group;
    },
    clear() {
      bar.replaceChildren();
    },
    dispose() {
      bar.remove();
    },
  };
}

/* -------------------------------------------------------------------------- */
/* Inspector (key/value rows + table)                                          */
/* -------------------------------------------------------------------------- */

export interface InspectorKeyValue {
  key: string;
  value: string | Node;
  tone?: Tone;
}

export interface InspectorTableRow {
  /** Stable id, used by `highlightRow(id)`. */
  id: string;
  cells: readonly (string | Node)[];
  tone?: Tone;
  highlight?: boolean;
}

export interface InspectorOptions {
  title?: string;
  aside?: string;
  empty?: string;
  className?: string;
}

export interface InspectorHandle {
  element: HTMLElement;
  body: HTMLElement;
  kvHost: HTMLElement;
  tableHost: HTMLElement;
  setRows(rows: readonly InspectorKeyValue[]): void;
  setTable(columns: readonly string[], rows: readonly InspectorTableRow[], emptyText?: string): void;
  /** Toggle the selected-row highlight without rebuilding the table. */
  highlightRow(id: string | null): void;
  setAside(text: string): void;
  dispose(): void;
}

export function createInspector(options: InspectorOptions = {}): InspectorHandle {
  const aside = htmlEl("span", { className: "panel-aside", text: options.aside ?? "" });
  aside.hidden = (options.aside ?? "").length === 0;
  const parts = panel(options.title ?? "Inspector", {
    className: `wb-panel ${options.className ?? ""}`.trim(),
    aside,
  });
  parts.body.classList.add("wb-inspector-body");
  const kvHost = htmlEl("div", { className: "wb-kv-list" });
  const tableHost = htmlEl("div", { className: "wb-table-wrap" });
  parts.body.append(kvHost, tableHost);

  const toCell = (cell: string | Node): HTMLElement => {
    const td = htmlEl("td");
    if (typeof cell === "string") td.textContent = cell;
    else td.append(cell);
    return td;
  };

  return {
    element: parts.section,
    body: parts.body,
    kvHost,
    tableHost,
    setRows(rows) {
      kvHost.replaceChildren();
      for (const row of rows) {
        const line = htmlEl("div", { className: `wb-kv wb-tone-${row.tone ?? "muted"}` });
        const value = htmlEl("span", { className: "wb-kv-value" });
        if (typeof row.value === "string") value.textContent = row.value;
        else value.append(row.value);
        line.append(htmlEl("span", { className: "wb-kv-key", text: row.key }), value);
        kvHost.append(line);
      }
    },
    setTable(columns, rows, emptyText) {
      tableHost.replaceChildren();
      const table = htmlEl("table", { className: "wb-table" });
      const head = htmlEl("thead");
      const headRow = htmlEl("tr");
      for (const column of columns) headRow.append(htmlEl("th", { text: column }));
      head.append(headRow);
      table.append(head);

      const body = htmlEl("tbody");
      if (rows.length === 0) {
        const emptyRow = htmlEl("tr");
        const emptyCell = htmlEl("td", {
          className: "wb-table-empty",
          text: emptyText ?? options.empty ?? "Nothing to show yet.",
          attrs: { colspan: String(Math.max(1, columns.length)) },
        });
        emptyRow.append(emptyCell);
        body.append(emptyRow);
      } else {
        for (const row of rows) {
          const tr = htmlEl("tr", {
            className: `wb-table-row wb-tone-${row.tone ?? "muted"}${row.highlight ? " is-selected" : ""}`,
            attrs: { "data-row-id": row.id },
          });
          for (const cell of row.cells) tr.append(toCell(cell));
          body.append(tr);
        }
      }
      table.append(body);
      tableHost.append(table);
    },
    highlightRow(id) {
      for (const row of tableHost.querySelectorAll<HTMLTableRowElement>("tr.wb-table-row")) {
        row.classList.toggle("is-selected", id !== null && row.dataset.rowId === id);
      }
    },
    setAside(text) {
      aside.textContent = text;
      aside.hidden = text.length === 0;
    },
    dispose() {
      parts.section.remove();
    },
  };
}

/* -------------------------------------------------------------------------- */
/* Operation log                                                               */
/* -------------------------------------------------------------------------- */

export interface LogOptions {
  title?: string;
  cap?: number;
  empty?: string;
  className?: string;
}

export interface LogHandle {
  element: HTMLElement;
  body: HTMLElement;
  append(message: string, tone?: Tone): void;
  clear(): void;
  count(): number;
  dispose(): void;
}

export function createLog(options: LogOptions = {}): LogHandle {
  const cap = Math.max(1, Math.floor(options.cap ?? 80));
  const aside = htmlEl("span", { className: "panel-aside", text: "0 entries" });
  const parts = panel(options.title ?? "Operation log", {
    className: `wb-panel wb-log-panel ${options.className ?? ""}`.trim(),
    aside,
  });
  const emptyEl = htmlEl("p", {
    className: "wb-log-empty",
    text: options.empty ?? "No operations yet.",
  });
  const listEl = htmlEl("ol", { className: "wb-log-list", attrs: { "aria-live": "polite" } });
  const scroller = htmlEl("div", { className: "wb-log-scroll" });
  scroller.append(emptyEl, listEl);
  parts.body.append(scroller);
  let sequence = 0;

  const paint = (): void => {
    const count = listEl.children.length;
    emptyEl.hidden = count > 0;
    aside.textContent = `${count} ${count === 1 ? "entry" : "entries"}`;
    scroller.scrollTop = scroller.scrollHeight;
  };

  return {
    element: parts.section,
    body: parts.body,
    append(message, tone = "muted") {
      sequence += 1;
      const entry = htmlEl("li", { className: `wb-log-entry wb-tone-${tone}` });
      entry.append(
        htmlEl("span", { className: "wb-log-index", text: String(sequence).padStart(3, "0") }),
        htmlEl("span", { className: "wb-log-text", text: message }),
      );
      listEl.append(entry);
      while (listEl.children.length > cap) {
        listEl.firstElementChild?.remove();
      }
      paint();
    },
    clear() {
      listEl.replaceChildren();
      sequence = 0;
      paint();
    },
    count: () => listEl.children.length,
    dispose() {
      parts.section.remove();
    },
  };
}

/* -------------------------------------------------------------------------- */
/* Stage                                                                       */
/* -------------------------------------------------------------------------- */

export interface StageWorld {
  x: number;
  y: number;
  width: number;
  height: number;
}

export interface StageOptions {
  /** SVG viewBox width in stage units. */
  width?: number;
  /** SVG viewBox height in stage units. */
  height?: number;
  /** Padding, in stage units, around the world rectangle. Defaults to 24. */
  padding?: number;
  /** Domain bounds mapped onto the padded drawing area. */
  world?: StageWorld;
  /** Background grid; `true` uses a nice automatic step. */
  grid?: boolean | { step?: number; xAxis?: boolean; yAxis?: boolean };
  /** CSS min-width in pixels. The wrapper scrolls horizontally below this width. */
  minWidth?: number;
  ariaLabel?: string;
  className?: string;
}

export interface StageHandle {
  /** Scroll wrapper containing the SVG. */
  element: HTMLElement;
  svg: SVGSVGElement;
  /** Background layer for grids/axes. `clear()` leaves it untouched. */
  background: SVGGElement;
  width: number;
  height: number;
  /** Get (or create) a named top layer. Layers are layered in creation order. */
  layer(name: string): SVGGElement;
  /** Clear one layer, or every named layer when called with no argument. */
  clear(layerName?: string): void;
  /** Domain point → stage units. */
  toPx(x: number, y: number): { x: number; y: number };
  /** Stage units → domain point. */
  fromPx(px: number, py: number): { x: number; y: number };
  sx(x: number): number;
  sy(y: number): number;
  /** Replace the domain mapping; redraws the grid if one is configured. */
  setWorld(world: StageWorld): void;
  drawGrid(spec?: { step?: number; xAxis?: boolean; yAxis?: boolean }): void;
  dispose(): void;
}

function niceStep(raw: number): number {
  if (!(raw > 0)) return 1;
  const power = 10 ** Math.floor(Math.log10(raw));
  const fraction = raw / power;
  const nice = fraction <= 1 ? 1 : fraction <= 2 ? 2 : fraction <= 5 ? 5 : 10;
  return nice * power;
}

function formatTick(value: number): string {
  return String(Math.round(value * 1000) / 1000);
}

export function createStage(host: HTMLElement, options: StageOptions = {}): StageHandle {
  const width = Math.max(120, options.width ?? 720);
  const height = Math.max(80, options.height ?? 420);
  const padding = Math.max(0, options.padding ?? 24);
  const usableWidth = Math.max(1, width - 2 * padding);
  const usableHeight = Math.max(1, height - 2 * padding);
  let world: StageWorld = options.world ?? {
    x: 0,
    y: 0,
    width: usableWidth,
    height: usableHeight,
  };
  let gridSpec: StageOptions["grid"] = options.grid;
  const gridSpecRef = { current: gridSpec };
  const layers = new Map<string, SVGGElement>();

  const wrapper = htmlEl("div", { className: `wb-stage-canvas ${options.className ?? ""}`.trim() });
  const svg = svgEl("svg", {
    class: "wb-stage-svg",
    viewBox: `0 0 ${width} ${height}`,
    role: "img",
    "aria-label": options.ariaLabel ?? "Workbench stage",
    preserveAspectRatio: "xMidYMid meet",
  });
  if (options.minWidth && options.minWidth > 0) {
    svg.style.minWidth = `${options.minWidth}px`;
    svg.style.width = "100%";
  }
  const background = svgEl("g", { class: "wb-stage-bg" });
  svg.append(background);
  wrapper.append(svg);
  host.append(wrapper);

  const sx = (value: number): number =>
    padding + ((value - world.x) / Math.max(1e-9, world.width)) * usableWidth;
  const sy = (value: number): number =>
    padding + ((value - world.y) / Math.max(1e-9, world.height)) * usableHeight;
  const toPx = (x: number, y: number): { x: number; y: number } => ({ x: sx(x), y: sy(y) });
  const fromPx = (px: number, py: number): { x: number; y: number } => ({
    x: world.x + ((px - padding) / usableWidth) * world.width,
    y: world.y + ((py - padding) / usableHeight) * world.height,
  });

  const drawGrid = (spec: { step?: number; xAxis?: boolean; yAxis?: boolean } = {}): void => {
    background.replaceChildren();
    const step = spec.step && spec.step > 0 ? spec.step : niceStep(world.width / 8);
    const startX = Math.ceil(world.x / step);
    const endX = Math.floor((world.x + world.width) / step + 1e-9);
    const startY = Math.ceil(world.y / step);
    const endY = Math.floor((world.y + world.height) / step + 1e-9);
    for (let index = startX; index <= endX; index += 1) {
      const px = sx(index * step);
      background.append(
        svgEl("line", {
          x1: px,
          y1: sy(world.y),
          x2: px,
          y2: sy(world.y + world.height),
          stroke: theme.grid,
          "stroke-width": 1,
        }),
      );
    }
    for (let index = startY; index <= endY; index += 1) {
      const py = sy(index * step);
      background.append(
        svgEl("line", {
          x1: sx(world.x),
          y1: py,
          x2: sx(world.x + world.width),
          y2: py,
          stroke: theme.grid,
          "stroke-width": 1,
        }),
      );
    }
    if (spec.xAxis) {
      const axisY = sy(world.y + world.height);
      background.append(
        svgEl("line", {
          x1: sx(world.x),
          y1: axisY,
          x2: sx(world.x + world.width),
          y2: axisY,
          stroke: theme.line,
          "stroke-width": 1.5,
        }),
      );
      if (endX - startX <= 24) {
        for (let index = startX; index <= endX; index += 1) {
          background.append(
            svgEl(
              "text",
              {
                x: sx(index * step),
                y: axisY + 14,
                "text-anchor": "middle",
                fill: theme.muted,
                "font-family": theme.mono,
                "font-size": 10,
              },
              [formatTick(index * step)],
            ),
          );
        }
      }
    }
    if (spec.yAxis) {
      const axisX = sx(world.x);
      background.append(
        svgEl("line", {
          x1: axisX,
          y1: sy(world.y),
          x2: axisX,
          y2: sy(world.y + world.height),
          stroke: theme.line,
          "stroke-width": 1.5,
        }),
      );
      if (endY - startY <= 24) {
        for (let index = startY; index <= endY; index += 1) {
          background.append(
            svgEl(
              "text",
              {
                x: axisX - 6,
                y: sy(index * step),
                "text-anchor": "end",
                "dominant-baseline": "middle",
                fill: theme.muted,
                "font-family": theme.mono,
                "font-size": 10,
              },
              [formatTick(index * step)],
            ),
          );
        }
      }
    }
  };

  const handle: StageHandle = {
    element: wrapper,
    svg,
    background,
    width,
    height,
    layer(name) {
      let group = layers.get(name);
      if (!group) {
        group = svgEl("g", { class: "wb-stage-layer", "data-layer": name });
        layers.set(name, group);
        svg.append(group);
      }
      return group;
    },
    clear(layerName) {
      if (layerName === undefined) {
        for (const group of layers.values()) group.replaceChildren();
        return;
      }
      layers.get(layerName)?.replaceChildren();
    },
    toPx,
    fromPx,
    sx,
    sy,
    setWorld(next) {
      world = next;
      if (gridSpecRef.current) {
        drawGrid(typeof gridSpecRef.current === "object" ? gridSpecRef.current : {});
      }
    },
    drawGrid,
    dispose() {
      background.replaceChildren();
      for (const group of layers.values()) group.replaceChildren();
      layers.clear();
      wrapper.remove();
    },
  };

  if (typeof gridSpec === "object" && gridSpec !== null) {
    drawGrid(gridSpec);
  } else if (gridSpec) {
    drawGrid({});
  }
  // `gridSpec` can be updated by callers through setWorld only after creation; keep the value
  // referenced so bundlers/minifiers do not treat the initial read as dead.
  void gridSpec;

  return handle;
}

/* -------------------------------------------------------------------------- */
/* Workbench                                                                   */
/* -------------------------------------------------------------------------- */

export interface WorkbenchOptions {
  code: string;
  name: string;
  tagline: string;
  summary: string;
  useCases?: string;
  solver?: string;
  stageTitle?: string;
  stageAside?: string;
  stageNote?: string;
  statsTitle?: string;
  inspectorTitle?: string;
  inspectorAside?: string;
  logTitle?: string;
  logCap?: number;
  /** Pass solver transport callbacks here, or `false` to omit the transport entirely. */
  transport?: false | Omit<TransportOptions, "className">;
  /** Initial legend content; apps may also call `legend(workbench.legendHost, ...)` later. */
  legend?: readonly LegendItem[];
}

export interface WorkbenchHandle {
  element: HTMLElement;
  header: HTMLElement;
  /** App-owned controls slot (scenario pickers, add forms, engine selects, ...). */
  tools: HTMLElement;
  stagePanel: HTMLElement;
  /** Host for the stage (and app-owned strips above it). */
  stageHost: HTMLElement;
  legendHost: HTMLElement;
  transportHost: HTMLElement;
  transport: TransportHandle | null;
  stats: InspectorHandle;
  inspector: InspectorHandle;
  log: LogHandle;
  setStageNote(text: string): void;
  setStageAside(text: string): void;
  /** Register a timer/observer/other resource to stop on dispose. */
  addCleanup(task: () => void): void;
  dispose(): void;
}

export function createWorkbench(host: HTMLElement, options: WorkbenchOptions): WorkbenchHandle {
  const cleanup = new Cleanup();

  /* Header */
  const header = htmlEl("header", { className: "wb-head" });
  const eyebrow = htmlEl("div", { className: "wb-eyebrow" });
  eyebrow.append(
    htmlEl("span", { className: "wb-code", text: options.code }),
    htmlEl("span", { text: "Application workbench" }),
  );
  const titleRow = htmlEl("div", { className: "wb-title-row" });
  titleRow.append(htmlEl("h1", { text: options.name }), badge(options.code, "accent"));
  if (options.solver) titleRow.append(badge(options.solver, "muted"));
  header.append(eyebrow, titleRow, htmlEl("p", { className: "wb-tagline", text: options.tagline }));
  header.append(htmlEl("p", { className: "summary wb-summary", text: options.summary }));
  if (options.useCases) {
    const about = htmlEl("details", { className: "wb-about" });
    about.append(htmlEl("summary", { text: "The use case" }));
    about.append(htmlEl("p", { text: options.useCases }));
    header.append(about);
  }

  /* Tools + transport */
  const tools = htmlEl("div", { className: "wb-tools", attrs: { "data-slot": "tools" } });
  const transportHost = htmlEl("div", { className: "wb-transport-host" });
  const transport = options.transport === false ? null : createTransport(options.transport ?? {});
  if (transport) {
    transportHost.append(transport.element);
    cleanup.add(() => transport.dispose());
  }

  /* Stage */
  const stageAside = htmlEl("span", {
    className: "panel-aside",
    text: options.stageAside ?? "",
  });
  stageAside.hidden = (options.stageAside ?? "").length === 0;
  const stageParts = panel(options.stageTitle ?? "Stage", {
    className: "wb-panel wb-stage-panel",
    aside: stageAside,
  });
  const legendHost = htmlEl("div", { className: "wb-legend-host" });
  if (options.legend?.length) renderLegend(legendHost, options.legend);
  const stageHost = htmlEl("div", { className: "wb-stage-host" });
  const stageNote = htmlEl("p", { className: "wb-stage-note", text: options.stageNote ?? "" });
  stageNote.hidden = (options.stageNote ?? "").length === 0;
  stageParts.body.append(legendHost, stageHost, stageNote);

  /* Side inspectors + log */
  const stats = createInspector({
    title: options.statsTitle ?? "Solver state",
    className: "wb-stats-panel",
  });
  const inspector = createInspector({
    title: options.inspectorTitle ?? "Inspector",
    aside: options.inspectorAside,
    className: "wb-inspector-panel",
  });
  cleanup.add(() => stats.dispose());
  cleanup.add(() => inspector.dispose());
  const log = createLog({
    title: options.logTitle ?? "Operation log",
    cap: options.logCap ?? 80,
  });
  cleanup.add(() => log.dispose());

  const side = htmlEl("aside", { className: "wb-side" });
  side.append(stats.element, inspector.element);
  const grid = htmlEl("div", { className: "wb-grid" });
  grid.append(stageParts.section, side);

  /* Assembly */
  const root = htmlEl("section", {
    className: "wb",
    attrs: { "data-workbench": options.code },
  });
  root.append(header, tools);
  if (transport) root.append(transportHost);
  root.append(grid, log.element);
  host.replaceChildren(root);

  return {
    element: root,
    header,
    tools,
    stagePanel: stageParts.section,
    stageHost,
    legendHost,
    transportHost,
    transport,
    stats,
    inspector,
    log,
    setStageNote(text) {
      stageNote.textContent = text;
      stageNote.hidden = text.length === 0;
    },
    setStageAside(text) {
      stageAside.textContent = text;
      stageAside.hidden = text.length === 0;
    },
    addCleanup(task) {
      cleanup.add(task);
    },
    dispose() {
      cleanup.dispose();
      root.remove();
    },
  };
}
