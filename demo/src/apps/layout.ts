/**
 * A4 — VLSI Layout workbench.
 *
 * Drives the real `VlsiLayoutSolver` (`LayoutSolver`) through its public API only: per-layer
 * inserts on a fixed chip plane, `locate`/`locateAll`, `neighbors`, `window`/`shapesInWindow`,
 * `overlaps`/`checkSpacing`, the lazy `StaticLayoutIndex` (`rebuildStaticIndex`, `staticWindow`,
 * `nearest`) and `validate`. Every highlight, row and count is a solver result.
 *
 * The corner-stitched plane's internal tiles are private, so this workbench does NOT draw the
 * stitch structure or a reconstructed locate path. Only the query rectangle, the pair connectors
 * and the point crosshair are drawn by hand around real solver answers. The transport is a
 * "DRC probe": it walks the live rectangle list one rectangle at a time and asks
 * `checkSpacing(layer, spacing)` for the pairs touching that rectangle — a probe of the real DRC
 * check, not a solver algorithm.
 */
import {
  LayoutSolver,
  type LayoutPair,
  type LayoutRectInput,
  type LayoutRectangle,
  type LayoutSide,
  type LayoutTile,
} from "@ds/applications/layout/index.ts";
import { haloText, truncate } from "../viz/svg.ts";
import {
  clamp,
  createStage,
  createTicker,
  createToolbar,
  createWorkbench,
  errorMessage,
  htmlEl,
  legend,
  svgEl,
  theme,
} from "./kit.ts";
import type {
  InspectorTableRow,
  LegendItem,
  StageHandle,
  Ticker,
  Tone,
} from "./kit.ts";
import type { AppDefinition, AppInstance } from "./types.ts";

/* -------------------------------------------------------------------------- */
/* Module data                                                                 */
/* -------------------------------------------------------------------------- */

const WORLD_W = 100;
const WORLD_H = 64;
const LAYER_NAMES: readonly string[] = ["metal1", "metal2", "diffusion", "poly"];
const PROBE_TICK_MS = 650;

interface LayerStyle {
  readonly color: string;
  readonly short: string;
  /** Secondary, non-colour encoding: a distinct stroke dash per layer. */
  readonly dash: string;
}

const LAYER_STYLES: Readonly<Record<string, LayerStyle>> = {
  metal1: { color: "#4cc2ff", short: "M1", dash: "" },
  metal2: { color: "#b18cff", short: "M2", dash: "8 4" },
  diffusion: { color: "#5ad48a", short: "D", dash: "2 3" },
  poly: { color: "#ffb454", short: "P", dash: "11 3 2 3" },
};

const STROKE_DESCRIPTIONS: Readonly<Record<string, string>> = {
  metal1: "solid stroke",
  metal2: "long-dash stroke",
  diffusion: "dotted stroke",
  poly: "dash-dot stroke",
};

function styleFor(layer: string): LayerStyle {
  return LAYER_STYLES[layer] ?? { color: theme.nodeStroke, short: layer.slice(0, 3).toUpperCase(), dash: "" };
}

function fmt(value: number): string {
  if (!Number.isFinite(value)) return "—";
  const rounded = Math.round(value * 100) / 100;
  return String(rounded);
}

interface RectSpec {
  readonly layer: string;
  readonly x: number;
  readonly y: number;
  readonly w: number;
  readonly h: number;
}

interface Preset {
  readonly id: string;
  readonly label: string;
  readonly description: string;
  /** Query rectangle pre-filled into the Window fields. */
  readonly window: { x0: number; y0: number; x1: number; y1: number };
  readonly rects: readonly RectSpec[];
}

function r(layer: string, x: number, y: number, w: number, h: number): RectSpec {
  return { layer, x, y, w, h };
}

const PRESETS: readonly Preset[] = [
  {
    id: "floorplan",
    label: "Chip floorplan",
    description:
      "17 blocks on metal1, metal2, diffusion and poly inside a fixed 100 × 64 chip. M1-1/M1-2 share an edge (gap 0), D-1/D-2 sit 2 units apart, and M1-5/M1-6 leave a 4-unit gap — try Spacing 2, then raise it. The pre-filled window cuts across the metal2 bus.",
    window: { x0: 8, y0: 4, x1: 56, y1: 36 },
    rects: [
      r("metal1", 8, 10, 20, 10),
      r("metal1", 28, 10, 14, 10),
      r("metal1", 8, 24, 16, 8),
      r("metal1", 36, 26, 18, 6),
      r("metal1", 60, 8, 24, 12),
      r("metal1", 60, 24, 10, 14),
      r("diffusion", 10, 40, 26, 12),
      r("diffusion", 38, 40, 20, 8),
      r("diffusion", 38, 50, 20, 6),
      r("diffusion", 66, 42, 18, 14),
      r("poly", 12, 8, 4, 28),
      r("poly", 44, 22, 4, 22),
      r("poly", 70, 6, 5, 20),
      r("metal2", 14, 4, 30, 4),
      r("metal2", 62, 14, 22, 5),
      r("metal2", 62, 30, 22, 4),
      r("metal2", 16, 52, 30, 6),
    ],
  },
  {
    id: "dense",
    label: "Dense datapath",
    description:
      "18 packed blocks in a row-heavy datapath. M1-1/M1-2 and M1-3/M1-4 tile edge-to-edge, M1-7/M1-8 leave a 2-unit channel, and the poly spine crosses several lower layers. A good stress test for spacing 1, 2 and 4.",
    window: { x0: 4, y0: 4, x1: 80, y1: 40 },
    rects: [
      r("metal1", 4, 6, 18, 12),
      r("metal1", 22, 6, 12, 12),
      r("metal1", 38, 6, 18, 6),
      r("metal1", 38, 12, 18, 6),
      r("metal1", 60, 6, 16, 18),
      r("metal1", 80, 6, 14, 12),
      r("metal1", 4, 24, 24, 10),
      r("metal1", 30, 24, 10, 10),
      r("metal1", 44, 24, 20, 10),
      r("metal1", 68, 28, 24, 8),
      r("metal1", 8, 48, 30, 10),
      r("metal1", 40, 50, 26, 10),
      r("metal2", 8, 8, 14, 6),
      r("metal2", 40, 14, 14, 8),
      r("metal2", 64, 30, 20, 4),
      r("diffusion", 6, 38, 30, 8),
      r("diffusion", 38, 40, 26, 8),
      r("poly", 34, 6, 4, 40),
    ],
  },
  {
    id: "stitch",
    label: "Corner-stitch torture",
    description:
      "14 blocks whose edges and corners meet in a pinwheel: M1-1…M1-5 tile with shared edges, M1-7/M1-8 touch only at the corner (68, 50), and D-1/D-2 share an edge at y = 54. Spacing 0 (Overlaps) is all about these contacts; raise Spacing to find the real separations.",
    window: { x0: 30, y0: 12, x1: 60, y1: 42 },
    rects: [
      r("metal1", 20, 18, 14, 12),
      r("metal1", 34, 18, 12, 6),
      r("metal1", 34, 24, 12, 6),
      r("metal1", 20, 30, 18, 8),
      r("metal1", 46, 24, 10, 14),
      r("metal1", 58, 40, 10, 10),
      r("metal1", 68, 50, 10, 10),
      r("metal1", 68, 32, 10, 8),
      r("metal2", 24, 20, 4, 8),
      r("metal2", 36, 22, 20, 3),
      r("diffusion", 20, 44, 20, 10),
      r("diffusion", 22, 54, 18, 8),
      r("poly", 52, 18, 4, 30),
      r("poly", 62, 18, 6, 18),
    ],
  },
  {
    id: "sparse",
    label: "Sparse pad ring",
    description:
      "Nine well-separated blocks. Nothing touches or violates spacing 2, so it is the clean baseline for locate, neighbours and window queries. The window isolates the diffusion and poly blocks in the middle.",
    window: { x0: 40, y0: 18, x1: 70, y1: 50 },
    rects: [
      r("metal1", 10, 10, 20, 14),
      r("metal1", 70, 12, 18, 12),
      r("metal1", 12, 44, 26, 10),
      r("metal2", 40, 8, 16, 8),
      r("diffusion", 44, 30, 22, 16),
      r("diffusion", 72, 42, 18, 14),
      r("poly", 44, 22, 6, 6),
      r("poly", 10, 10, 8, 4),
      r("poly", 46, 32, 4, 12),
    ],
  },
];

function buildPreset(preset: Preset): { solver: LayoutSolver; layerByRect: Map<LayoutRectangle, string> } {
  const solver = new LayoutSolver({
    layers: LAYER_NAMES,
    bounds: { x0: 0, y0: 0, x1: WORLD_W, y1: WORLD_H },
    autoExpand: false,
  });
  const layerByRect = new Map<LayoutRectangle, string>();
  for (const spec of preset.rects) {
    const rect = solver.insert({ x: spec.x, y: spec.y, w: spec.w, h: spec.h }, { layer: spec.layer });
    layerByRect.set(rect, spec.layer);
  }
  return { solver, layerByRect };
}

/* -------------------------------------------------------------------------- */
/* View state                                                                  */
/* -------------------------------------------------------------------------- */

type QueryKind = "neighbors" | "window" | "overlaps" | "spacing" | "static";

interface PairView {
  readonly layer: string;
  readonly a: string;
  readonly b: string;
  readonly distance: number;
}

interface QueryRow {
  id: string;
  cells: string[];
  tone?: Tone;
}

interface QueryView {
  readonly kind: QueryKind;
  readonly layerLabel: string;
  readonly columns: readonly string[];
  readonly rows: readonly QueryRow[];
  /** Solver rectangle labels to highlight on the stage. */
  readonly labels: readonly string[];
  readonly pairs: readonly PairView[];
  readonly window: LayoutRectInput | null;
  readonly summary: string;
  readonly tone: Tone;
}

interface HitView {
  readonly x: number;
  readonly y: number;
  readonly primary: LayoutRectangle | null;
  readonly primaryLayer: string | null;
  readonly solidLabels: readonly string[];
  readonly label: string;
  readonly text: string;
  readonly tone: Tone;
}

interface ProbeState {
  readonly order: readonly LayoutRectangle[];
  readonly scopeLabel: string;
  /** Layers the probe walks; counts are scoped to these. */
  readonly layers: readonly string[];
  index: number;
  final: boolean;
  current: LayoutRectangle | null;
  findings: readonly PairView[];
}

interface DemoState {
  preset: Preset;
  solver: LayoutSolver;
  layerByRect: Map<LayoutRectangle, string>;
  layerFilter: string;
  selected: LayoutRectangle | null;
  selectedLayer: string | null;
  hit: HitView | null;
  hover: HitView | null;
  query: QueryView | null;
  spacing: number;
  probe: ProbeState | null;
  staticInfo: { layer: string; size: number; height: number } | null;
}

function pairKey(pair: { a: string; b: string }): string {
  return pair.a < pair.b ? `${pair.a}|${pair.b}` : `${pair.b}|${pair.a}`;
}

/* -------------------------------------------------------------------------- */
/* Workbench                                                                   */
/* -------------------------------------------------------------------------- */

function mountLayout(host: HTMLElement): AppInstance {
  const initialPreset = PRESETS[0];
  const built = buildPreset(initialPreset);
  const state: DemoState = {
    preset: initialPreset,
    solver: built.solver,
    layerByRect: built.layerByRect,
    layerFilter: "all",
    selected: null,
    selectedLayer: null,
    hit: null,
    hover: null,
    query: null,
    spacing: 2,
    probe: null,
    staticInfo: null,
  };

  let ticker: Ticker | null = null;
  let stage: StageHandle;
  let messageEl: HTMLElement;
  let scenarioSelect: HTMLSelectElement;
  let layerFilterSelect: HTMLSelectElement;
  let addLayerSelect: HTMLSelectElement;
  let drawButton: HTMLButtonElement;
  let winX0Input: HTMLInputElement;
  let winY0Input: HTMLInputElement;
  let winX1Input: HTMLInputElement;
  let winY1Input: HTMLInputElement;
  let addX0Input: HTMLInputElement;
  let addY0Input: HTMLInputElement;
  let addX1Input: HTMLInputElement;
  let addY1Input: HTMLInputElement;
  let scenarioNote: HTMLElement;

  let drawMode = false;
  let drawStart: { x: number; y: number } | null = null;
  let drawPreview: { x: number; y: number } | null = null;
  let spacingLogTimer: number | undefined;

  const wb = createWorkbench(host, {
    code: "A4",
    name: "VLSI Layout",
    tagline: "Place blocks, query space, check spacing.",
    summary:
      "Insert rectangles on a chip plane, point-query and window-query the corner-stitched layout, and watch neighbors and spacing violations respond.",
    useCases:
      "A physical-design tool keeps a chip floorplan as axis-aligned rectangles on metal and diffusion layers, and it must answer point location, window queries and neighbour searches as blocks move. The corner-stitched plane and lazy static index turn those geometry questions into fast lookups, while spacing checks catch manufacturability violations before mask data is written. This workbench lets you place and remove blocks, query the live plane, and step a DRC-style spacing probe over the rectangles one at a time.",
    solver: "VlsiLayoutSolver",
    stageTitle: "Chip layout plane",
    stageNote:
      "All highlights, counts and lists come from real VlsiLayoutSolver calls. The query rectangle, pair connectors and point crosshair are drawn around those answers; corner-stitch tile internals are private and are not drawn. Labels are layer·solver id.",
    statsTitle: "Solver state",
    inspectorTitle: "Inspector",
    logTitle: "Operation log",
    logCap: 160,
    transport: {
      label: "DRC probe",
      onPlay: () => playProbe(),
      onPause: () => pauseProbe(),
      onStep: () => stepProbe(),
      onReset: () => resetProbe(),
      onSpeed: (speed) => setSpeed(speed),
    },
  });

  ticker = createTicker(onTick, PROBE_TICK_MS);
  wb.addCleanup(() => {
    ticker?.dispose();
    ticker = null;
    if (spacingLogTimer !== undefined) window.clearTimeout(spacingLogTimer);
  });

  /* ------------------------------ controls ------------------------------ */

  const viewBar = createToolbar({ ariaLabel: "Scenario and layer view" });
  wb.tools.append(viewBar.element);
  scenarioSelect = viewBar.select(
    "Scenario",
    PRESETS.map((preset) => ({ label: preset.label, value: preset.id })),
    initialPreset.id,
    (value) => loadPreset(value),
  );
  layerFilterSelect = viewBar.select(
    "Layer view",
    [
      { label: "All layers", value: "all" },
      ...LAYER_NAMES.map((name) => ({ label: name, value: name })),
    ],
    "all",
    (value) => setLayerFilter(value),
  );

  const queryBar = createToolbar({ ariaLabel: "Layout queries" });
  wb.tools.append(queryBar.element);
  queryBar.button("Neighbors", () => runNeighbors(), {
    title: "neighbors(rect, side) on all four sides of the selected rectangle",
  });
  queryBar.button("Window", () => runWindow(false), {
    title: "window() for tile count plus shapesInWindow() for solid shapes",
  });
  queryBar.button("Overlaps", () => runOverlaps(), {
    title: "overlaps(layer) = checkSpacing(layer, 0): touching/overlapping pairs",
  });
  queryBar.button("Spacing check", () => runSpacing(), {
    title: "checkSpacing(layer, spacing) with the current slider value",
  });
  queryBar.button("Static window", () => runWindow(true), {
    title: "rebuildStaticIndex() then staticWindow() and nearest()",
  });
  queryBar.range("Spacing", {
    min: 0,
    max: 12,
    step: 0.5,
    value: state.spacing,
    format: (value) => fmt(value),
    onInput: (value) => setSpacing(value),
  });

  const windowBar = createToolbar({ ariaLabel: "Window query rectangle" });
  wb.tools.append(windowBar.element);
  winX0Input = windowBar.text("Query x0", {
    value: String(initialPreset.window.x0),
    onInput: () => {},
    onEnter: () => runWindow(false),
    width: "72px",
    inputMode: "decimal",
  });
  winY0Input = windowBar.text("Query y0", {
    value: String(initialPreset.window.y0),
    onInput: () => {},
    onEnter: () => runWindow(false),
    width: "72px",
    inputMode: "decimal",
  });
  winX1Input = windowBar.text("Query x1", {
    value: String(initialPreset.window.x1),
    onInput: () => {},
    onEnter: () => runWindow(false),
    width: "72px",
    inputMode: "decimal",
  });
  winY1Input = windowBar.text("Query y1", {
    value: String(initialPreset.window.y1),
    onInput: () => {},
    onEnter: () => runWindow(false),
    width: "72px",
    inputMode: "decimal",
  });
  windowBar.button("Window query", () => runWindow(false), {
    primary: true,
    title: "Run window() and shapesInWindow() for the rectangle above",
  });
  drawButton = windowBar.button("Draw window", () => toggleDrawMode(), {
    title: "Click two corners on the stage to define the query rectangle",
  });
  drawButton.setAttribute("aria-pressed", "false");

  const editBar = createToolbar({ ariaLabel: "Rectangle editor" });
  wb.tools.append(editBar.element);
  addLayerSelect = editBar.select(
    "Insert layer",
    LAYER_NAMES.map((name) => ({ label: name, value: name })),
    "metal1",
    () => {},
  );
  addX0Input = editBar.text("New x0", { placeholder: "0", onInput: () => {}, width: "64px", inputMode: "decimal", onEnter: () => addRectangle() });
  addY0Input = editBar.text("New y0", { placeholder: "0", onInput: () => {}, width: "64px", inputMode: "decimal", onEnter: () => addRectangle() });
  addX1Input = editBar.text("New x1", { placeholder: "100", onInput: () => {}, width: "64px", inputMode: "decimal", onEnter: () => addRectangle() });
  addY1Input = editBar.text("New y1", { placeholder: "64", onInput: () => {}, width: "64px", inputMode: "decimal", onEnter: () => addRectangle() });
  editBar.button("Add rectangle", () => addRectangle(), {
    primary: true,
    title: "insert({x, y, w, h}, {layer}) after validating x1 > x0 and y1 > y0",
  });
  editBar.button("Remove selected", () => removeSelected(), {
    tone: "hot",
    title: "remove(rect) for the selected handle",
  });
  editBar.button("Clear all", () => clearAll(), {
    tone: "bad",
    title: "clear() all rectangles; layers stay",
  });

  scenarioNote = htmlEl("p", { className: "wb-hint", text: initialPreset.description });
  messageEl = htmlEl("p", {
    className: "wb-msg",
    attrs: { role: "status", "aria-live": "polite" },
  });
  messageEl.hidden = true;
  wb.tools.append(scenarioNote, messageEl);

  /* ------------------------------- stage -------------------------------- */

  stage = createStage(wb.stageHost, {
    width: 840,
    height: 559,
    padding: 30,
    world: { x: 0, y: 0, width: WORLD_W, height: WORLD_H },
    grid: { step: 8 },
    minWidth: 640,
    ariaLabel:
      "Chip layout plane with rectangles per layer, the located rectangle, query results and spacing violations highlighted",
  });
  wb.addCleanup(() => stage.dispose());
  const borderA = stage.toPx(0, 0);
  const borderB = stage.toPx(WORLD_W, WORLD_H);
  stage.background.append(
    svgEl("rect", {
      x: borderA.x,
      y: borderA.y,
      width: borderB.x - borderA.x,
      height: borderB.y - borderA.y,
      fill: "none",
      stroke: theme.line,
      "stroke-width": 1.2,
      "pointer-events": "none",
    }),
  );

  const items: LegendItem[] = LAYER_NAMES.map((name) => ({
    label: `${name} — label ${styleFor(name).short}-id (${STROKE_DESCRIPTIONS[name] ?? "dashed stroke"})`,
    color: styleFor(name).color,
    shape: "square" as const,
  }));
  items.push(
    { label: "Selected rectangle", color: theme.text, shape: "square" },
    { label: "locate / locateAll hit", color: theme.good, shape: "dot" },
    { label: "Neighbors / window / static shapes", color: theme.accent, shape: "square" },
    { label: "DRC pair (touching or within spacing)", color: theme.bad, shape: "line" },
    { label: "Probe: rectangle being checked", color: theme.hot, shape: "dot" },
  );
  legend(wb.legendHost, items);

  stage.svg.addEventListener("pointermove", onPointerMove);
  stage.svg.addEventListener("pointerleave", onPointerLeave);
  stage.svg.addEventListener("click", onStageClick);
  const onKeyDown = (event: KeyboardEvent): void => {
    if (event.key === "Escape" && drawMode) {
      setDrawMode(false);
      wb.log.append("window draw cancelled (Esc)", "muted");
    }
  };
  window.addEventListener("keydown", onKeyDown);
  wb.addCleanup(() => window.removeEventListener("keydown", onKeyDown));

  wb.log.append(
    `loaded scenario “${initialPreset.label}” · ${initialPreset.rects.length} rectangles on ${LAYER_NAMES.join(", ")} · fixed bounds 0..${WORLD_W} × 0..${WORLD_H}`,
    "accent",
  );
  wb.log.append(
    "ready · click the stage to call locate(x, y, layer); hover previews without logging; Step/Play runs the DRC probe",
    "muted",
  );
  showMessage(
    "Click inside the chip to call locate(x, y, layer). Hover previews the hit; Step/Play walks the rectangles with a real checkSpacing() DRC probe.",
    "accent",
  );
  render();

  /* ---------------------------------------------------------------------- */
  /* Labels and solver lookups                                              */
  /* ---------------------------------------------------------------------- */

  function layerOf(rect: LayoutRectangle): string | undefined {
    return state.layerByRect.get(rect);
  }

  function labelFor(rect: LayoutRectangle, layerHint?: string): string {
    const layer = layerHint ?? layerOf(rect) ?? "?";
    return `${styleFor(layer).short}-${rect.id}`;
  }

  function targetLayer(): string {
    if (state.layerFilter !== "all") return state.layerFilter;
    return state.selectedLayer ?? state.solver.layerNames()[0] ?? "metal1";
  }

  function scopeLayers(): string[] {
    return state.layerFilter === "all" ? state.solver.layerNames() : [state.layerFilter];
  }

  function scopeLabel(): string {
    return state.layerFilter === "all" ? "all layers" : state.layerFilter;
  }

  function describeTile(tile: LayoutTile, layer: string): string {
    if (tile.solid) return `solid ${labelFor(tile, layer)}`;
    return `space S#${tile.id}`;
  }

  function boundsText(x0: number, y0: number, x1: number, y1: number): string {
    return `[${fmt(x0)}, ${fmt(y0)}]–[${fmt(x1)}, ${fmt(y1)}]`;
  }

  /* ---------------------------------------------------------------------- */
  /* Messages and validation                                                */
  /* ---------------------------------------------------------------------- */

  function showMessage(text: string, tone: Tone): void {
    messageEl.textContent = text;
    messageEl.hidden = text.length === 0;
    messageEl.className = `wb-msg wb-tone-${tone}`;
  }

  function parseField(input: HTMLInputElement): number | null {
    const raw = input.value.trim();
    if (raw.length === 0) return null;
    const value = Number(raw);
    return Number.isFinite(value) ? value : null;
  }

  function readWindowInputs(): LayoutRectInput | null {
    const x0 = parseField(winX0Input);
    const y0 = parseField(winY0Input);
    const x1 = parseField(winX1Input);
    const y1 = parseField(winY1Input);
    if (x0 === null || y0 === null || x1 === null || y1 === null) {
      const text = "Window query — enter finite numbers for x0, y0, x1 and y1.";
      showMessage(text, "bad");
      wb.log.append(text, "bad");
      render();
      return null;
    }
    if (!(x1 > x0)) {
      const text = `Window query — x1 must be greater than x0 (x0=${fmt(x0)}, x1=${fmt(x1)}).`;
      showMessage(text, "bad");
      wb.log.append(text, "bad");
      render();
      return null;
    }
    if (!(y1 > y0)) {
      const text = `Window query — y1 must be greater than y0 (y0=${fmt(y0)}, y1=${fmt(y1)}).`;
      showMessage(text, "bad");
      wb.log.append(text, "bad");
      render();
      return null;
    }
    return { x: x0, y: y0, w: x1 - x0, h: y1 - y0 };
  }

  function writeWindowInputs(x0: number, y0: number, x1: number, y1: number): void {
    winX0Input.value = fmt(x0);
    winY0Input.value = fmt(y0);
    winX1Input.value = fmt(x1);
    winY1Input.value = fmt(y1);
  }

  /* ---------------------------------------------------------------------- */
  /* Playback helpers                                                       */
  /* ---------------------------------------------------------------------- */

  function stopPlayback(): void {
    ticker?.stop();
    wb.transport?.setPlaying(false);
  }

  function setSpeed(speed: number): void {
    if (!Number.isFinite(speed) || speed <= 0) return;
    ticker?.setInterval(PROBE_TICK_MS / speed);
  }

  /* ---------------------------------------------------------------------- */
  /* Locate: hover preview and committed click                              */
  /* ---------------------------------------------------------------------- */

  function locateAt(x: number, y: number): HitView {
    const filter = state.layerFilter;
    if (filter === "all") {
      let entries: Array<{ layer: string; tile: LayoutTile }> = [];
      try {
        entries = state.solver.locateAll(x, y);
      } catch (error) {
        return {
          x,
          y,
          primary: null,
          primaryLayer: null,
          solidLabels: [],
          label: "locateAll → error",
          text: `locateAll(${fmt(x)}, ${fmt(y)}) threw — ${errorMessage(error)}`,
          tone: "bad",
        };
      }
      const solids = entries.filter((entry) => entry.tile.solid);
      const top = solids[solids.length - 1];
      const detail = entries.map((entry) => `${entry.layer}: ${describeTile(entry.tile, entry.layer)}`).join(" · ");
      const primary = top ? (top.tile as LayoutRectangle) : null;
      return {
        x,
        y,
        primary,
        primaryLayer: top?.layer ?? null,
        solidLabels: solids.map((entry) => labelFor(entry.tile as LayoutRectangle, entry.layer)),
        label: primary ? `locateAll → ${labelFor(primary, top?.layer)}` : "locateAll → space",
        text: `locateAll(${fmt(x)}, ${fmt(y)}) → ${detail || "no layer covers this point"}${primary ? ` → ${labelFor(primary, top?.layer)} is the topmost solid` : " → no solid tile"}`,
        tone: primary ? "good" : "muted",
      };
    }
    let tile: LayoutTile | undefined;
    try {
      tile = state.solver.locate(x, y, filter);
    } catch (error) {
      return {
        x,
        y,
        primary: null,
        primaryLayer: null,
        solidLabels: [],
        label: "locate → error",
        text: `locate(${fmt(x)}, ${fmt(y)}, "${filter}") threw — ${errorMessage(error)}`,
        tone: "bad",
      };
    }
    if (!tile) {
      return {
        x,
        y,
        primary: null,
        primaryLayer: null,
        solidLabels: [],
        label: "locate → undefined",
        text: `locate(${fmt(x)}, ${fmt(y)}, "${filter}") → undefined (outside the plane bounds)`,
        tone: "muted",
      };
    }
    if (tile.solid) {
      const label = labelFor(tile, filter);
      return {
        x,
        y,
        primary: tile,
        primaryLayer: filter,
        solidLabels: [label],
        label: `locate → ${label}`,
        text: `locate(${fmt(x)}, ${fmt(y)}, "${filter}") → ${label} solid ${boundsText(tile.x0, tile.y0, tile.x1, tile.y1)}`,
        tone: "good",
      };
    }
    return {
      x,
      y,
      primary: null,
      primaryLayer: null,
      solidLabels: [],
      label: "locate → space",
      text: `locate(${fmt(x)}, ${fmt(y)}, "${filter}") → space tile S#${tile.id} ${boundsText(tile.x0, tile.y0, tile.x1, tile.y1)}`,
      tone: "muted",
    };
  }

  function eventToWorld(event: MouseEvent): { x: number; y: number } | null {
    const ctm = stage.svg.getScreenCTM();
    if (!ctm) return null;
    const point = stage.svg.createSVGPoint();
    point.x = event.clientX;
    point.y = event.clientY;
    const mapped = point.matrixTransform(ctm.inverse());
    return stage.fromPx(mapped.x, mapped.y);
  }

  function onPointerMove(event: PointerEvent): void {
    const world = eventToWorld(event);
    if (!world) return;
    if (drawMode) {
      drawPreview = { x: clamp(world.x, 0, WORLD_W), y: clamp(world.y, 0, WORLD_H) };
      if (drawStart) render();
      return;
    }
    state.hover = locateAt(world.x, world.y);
    render();
  }

  function onPointerLeave(): void {
    if (drawPreview !== null) drawPreview = null;
    const hadHover = state.hover !== null;
    if (hadHover) state.hover = null;
    if (hadHover || drawStart !== null) render();
  }

  function onStageClick(event: MouseEvent): void {
    const world = eventToWorld(event);
    if (!world) return;
    if (drawMode) {
      handleDrawClick(world.x, world.y);
      return;
    }
    commitLocate(world.x, world.y);
  }

  function commitLocate(x: number, y: number): void {
    const hit = locateAt(x, y);
    state.hit = hit;
    state.hover = null;
    // A locate is a new central query; drop stale query highlights but let a running probe live.
    state.query = null;
    if (hit.primary && hit.primaryLayer) {
      state.selected = hit.primary;
      state.selectedLayer = hit.primaryLayer;
    } else {
      state.selected = null;
      state.selectedLayer = null;
    }
    wb.log.append(hit.text, hit.tone === "good" ? "good" : hit.tone === "bad" ? "bad" : "muted");
    showMessage(hit.text, hit.tone);
    render();
  }

  /* ---------------------------------------------------------------------- */
  /* Window draw mode                                                       */
  /* ---------------------------------------------------------------------- */

  function toggleDrawMode(): void {
    setDrawMode(!drawMode);
  }

  function setDrawMode(on: boolean): void {
    drawMode = on;
    drawStart = null;
    drawPreview = null;
    drawButton.classList.toggle("wb-btn-primary", on);
    drawButton.setAttribute("aria-pressed", String(on));
    drawButton.textContent = on ? "Drawing — click 2 corners" : "Draw window";
    if (on) {
      showMessage("Draw window: click the first corner of the query rectangle on the stage. Esc cancels.", "accent");
      wb.log.append("window draw mode on — click two corners on the stage", "accent");
    } else {
      showMessage("", "muted");
    }
    render();
  }

  function handleDrawClick(x: number, y: number): void {
    const point = { x: clamp(x, 0, WORLD_W), y: clamp(y, 0, WORLD_H) };
    if (!drawStart) {
      drawStart = point;
      drawPreview = point;
      showMessage("Draw window: click the opposite corner on the stage. Esc cancels.", "accent");
      render();
      return;
    }
    const start = drawStart;
    drawStart = null;
    drawPreview = null;
    const x0 = Math.min(start.x, point.x);
    const x1 = Math.max(start.x, point.x);
    const y0 = Math.min(start.y, point.y);
    const y1 = Math.max(start.y, point.y);
    if (!(x1 > x0) || !(y1 > y0)) {
      const text = `Drawn window has zero width or height (${boundsText(x0, y0, x1, y1)}) — pick two different corners.`;
      showMessage(text, "bad");
      wb.log.append(text, "bad");
      render();
      return;
    }
    writeWindowInputs(x0, y0, x1, y1);
    setDrawMode(false);
    runWindow(false);
  }

  /* ---------------------------------------------------------------------- */
  /* Query runners                                                          */
  /* ---------------------------------------------------------------------- */

  function beginQuery(): void {
    stopPlayback();
    state.probe = null;
  }

  function setQuery(view: QueryView): void {
    state.query = view;
    showMessage(view.summary, view.tone);
    render();
  }

  function runNeighbors(): void {
    beginQuery();
    const rect = state.selected;
    if (!rect) {
      const text = "Neighbors needs a selected rectangle — click inside one on the stage first.";
      showMessage(text, "bad");
      wb.log.append("neighbors — rejected: no rectangle selected", "bad");
      render();
      return;
    }
    const layer = layerOf(rect);
    if (!layer) {
      showMessage("Neighbors — the selected handle is no longer live.", "bad");
      render();
      return;
    }
    const sides: ReadonlyArray<{ side: LayoutSide; label: string }> = [
      { side: "left", label: "left" },
      { side: "right", label: "right" },
      { side: "above", label: "top" },
      { side: "below", label: "bottom" },
    ];
    const rows: QueryRow[] = [];
    const labels = new Set<string>();
    const counts: string[] = [];
    for (const { side, label } of sides) {
      let tiles: LayoutTile[];
      try {
        // Real solver call: neighbors(rect, side) walks the stitches along that side.
        tiles = state.solver.neighbors(rect, side);
      } catch (error) {
        const text = `neighbors(${labelFor(rect, layer)}, "${side}") failed — ${errorMessage(error)}`;
        showMessage(text, "bad");
        wb.log.append(text, "bad");
        render();
        return;
      }
      counts.push(`${label} ${tiles.length}`);
      tiles.forEach((tile, index) => {
        let tileLabel: string;
        if (tile.solid) {
          tileLabel = labelFor(tile, layer);
          labels.add(tileLabel);
        } else {
          tileLabel = `space S#${tile.id}`;
        }
        rows.push({
          id: `${side}-${index}`,
          cells: [label, tileLabel, tile.solid ? "solid" : "space", boundsText(tile.x0, tile.y0, tile.x1, tile.y1)],
          tone: tile.solid ? "accent" : "muted",
        });
      });
    }
    const owner = labelFor(rect, layer);
    const summary = `neighbors(${owner}, side) on all four sides → ${rows.length} tile(s), ${labels.size} solid neighbor(s) · ${counts.join(" · ")}`;
    wb.log.append(`neighbors(${owner}, "left"|"right"|"above"|"below") → ${counts.join(" · ")}; ${labels.size} solid (${[...labels].join(", ") || "none"})`, "accent");
    setQuery({
      kind: "neighbors",
      layerLabel: layer,
      columns: ["Side", "Tile", "Kind", "Extent [x0,y0]–[x1,y1]"],
      rows,
      labels: [...labels],
      pairs: [],
      window: null,
      summary,
      tone: labels.size > 0 ? "accent" : "muted",
    });
  }

  function runWindow(useStatic: boolean): void {
    const input = readWindowInputs();
    if (!input) return;
    beginQuery();
    const layer = targetLayer();
    const bounds = `[${fmt(input.x)}, ${fmt(input.y)}] → [${fmt(input.x + input.w)}, ${fmt(input.y + input.h)}]`;
    let tiles: LayoutTile[] = [];
    let shapes: LayoutRectangle[] = [];
    let indexInfo: { size: number; height: number } | null = null;
    let nearestText = "";
    try {
      // Real solver calls. window() floods stitches and includes space tiles; shapesInWindow()
      // filters to solid handles; the static path rebuilds the packed STR index on demand.
      tiles = state.solver.window(input, { layer });
      if (useStatic) {
        const index = state.solver.rebuildStaticIndex(layer);
        indexInfo = { size: index.size, height: index.height };
        state.staticInfo = { layer, size: index.size, height: index.height };
        shapes = state.solver.staticWindow(input, layer);
        const nearest = index.nearest({ x: input.x + input.w / 2, y: input.y + input.h / 2 }, 3);
        nearestText = nearest.length === 0 ? "none" : nearest.map((item) => `${labelFor(item.value, layer)} (${fmt(item.distance)})`).join(", ");
      } else {
        shapes = state.solver.shapesInWindow(input, layer);
      }
    } catch (error) {
      const text = `${useStatic ? "staticWindow" : "window"} failed — ${errorMessage(error)}`;
      showMessage(text, "bad");
      wb.log.append(text, "bad");
      render();
      return;
    }
    const solidTiles = tiles.filter((tile) => tile.solid).length;
    const labels = shapes.map((shape) => labelFor(shape, layer));
    const rows: QueryRow[] = shapes.map((shape) => ({
      id: labelFor(shape, layer),
      cells: [
        labelFor(shape, layer),
        layer,
        fmt(shape.x0),
        fmt(shape.y0),
        fmt(shape.x1),
        fmt(shape.y1),
        `${fmt(shape.width)} × ${fmt(shape.height)}`,
      ],
      tone: "accent",
    }));
    const layerNote = state.layerFilter === "all" && state.selectedLayer === null
      ? " (layer view = all and nothing selected: the first layer is used)"
      : "";
    const summary = useStatic
      ? `rebuildStaticIndex("${layer}") → size ${indexInfo?.size ?? 0}, height ${indexInfo?.height ?? 0} · staticWindow(${bounds}) → ${shapes.length} shape(s) · interactive window() → ${tiles.length} tile(s), ${solidTiles} solid · nearest(centre, 3) → ${nearestText}`
      : `window(${bounds}) → layer "${layer}"${layerNote} · ${tiles.length} tile(s), ${solidTiles} solid · shapesInWindow → ${shapes.length} shape(s)`;
    wb.log.append(summary, labels.length > 0 ? "accent" : "muted");
    setQuery({
      kind: useStatic ? "static" : "window",
      layerLabel: layer,
      columns: ["Rectangle", "Layer", "x0", "y0", "x1", "y1", "Size"],
      rows,
      labels,
      pairs: [],
      window: input,
      summary,
      tone: labels.length > 0 ? "accent" : "muted",
    });
  }

  function collectPairs(layers: readonly string[], spacing: number, runner: "overlaps" | "spacing"): PairView[] {
    const views: PairView[] = [];
    for (const layer of layers) {
      let found: LayoutPair[];
      try {
        found = runner === "overlaps" ? state.solver.overlaps(layer) : state.solver.checkSpacing(layer, spacing);
      } catch (error) {
        wb.log.append(`${runner}("${layer}") failed — ${errorMessage(error)}`, "bad");
        continue;
      }
      for (const pair of found) {
        views.push({
          layer,
          a: labelFor(pair.a, layer),
          b: labelFor(pair.b, layer),
          distance: pair.distance,
        });
      }
    }
    return views;
  }

  function pairRows(pairs: readonly PairView[], mode: "overlaps" | "spacing"): QueryRow[] {
    return pairs.map((pair, index) => ({
      id: `pair-${index}`,
      cells: [
        pair.layer,
        pair.a,
        pair.b,
        fmt(pair.distance),
        pair.distance === 0 ? "gap 0 — touching" : mode === "spacing" ? `gap ≤ ${fmt(state.spacing)}` : "gap 0",
      ],
      tone: "bad",
    }));
  }

  function runOverlaps(): void {
    beginQuery();
    const layers = scopeLayers();
    const pairs = collectPairs(layers, 0, "overlaps");
    const labels = new Set<string>();
    for (const pair of pairs) {
      labels.add(pair.a);
      labels.add(pair.b);
    }
    const labelText = scopeLabel();
    const note =
      pairs.length === 0
        ? `overlaps(${labelText}) → 0 pairs; no rectangles on ${labelText} touch`
        : `overlaps(${labelText}) = checkSpacing(…, 0) → ${pairs.length} pair(s) at gap 0 · corner stitching forbids interior overlap, so these are edge/corner contacts`;
    wb.log.append(note, pairs.length > 0 ? "bad" : "good");
    setQuery({
      kind: "overlaps",
      layerLabel: labelText,
      columns: ["Layer", "A", "B", "Gap", "Finding"],
      rows: pairRows(pairs, "overlaps"),
      labels: [...labels],
      pairs,
      window: null,
      summary: note,
      tone: pairs.length > 0 ? "bad" : "good",
    });
  }

  function runSpacing(): void {
    beginQuery();
    const layers = scopeLayers();
    const pairs = collectPairs(layers, state.spacing, "spacing");
    const sorted = pairs.slice().sort((left, right) => left.distance - right.distance || pairKey(left).localeCompare(pairKey(right)));
    const labels = new Set<string>();
    for (const pair of sorted) {
      labels.add(pair.a);
      labels.add(pair.b);
    }
    const labelText = scopeLabel();
    const closest = sorted.length > 0 ? fmt(sorted[0].distance) : "—";
    const note =
      sorted.length === 0
        ? `checkSpacing(${labelText}, ${fmt(state.spacing)}) → 0 pairs; no two rectangles are within ${fmt(state.spacing)} (closed-rectangle Euclidean gap)`
        : `checkSpacing(${labelText}, ${fmt(state.spacing)}) → ${sorted.length} pair(s) within ${fmt(state.spacing)} · closest gap ${closest}`;
    wb.log.append(note, sorted.length > 0 ? "bad" : "good");
    setQuery({
      kind: "spacing",
      layerLabel: labelText,
      columns: ["Layer", "A", "B", "Gap", "Finding"],
      rows: pairRows(sorted, "spacing"),
      labels: [...labels],
      pairs: sorted,
      window: null,
      summary: note,
      tone: sorted.length > 0 ? "bad" : "good",
    });
  }

  /* ---------------------------------------------------------------------- */
  /* Spacing slider                                                         */
  /* ---------------------------------------------------------------------- */

  function setSpacing(value: number): void {
    if (!Number.isFinite(value)) return;
    state.spacing = value;
    if (state.query?.kind === "spacing") {
      // Live DRC: rerun the real checkSpacing() with the new spacing value.
      runSpacing();
      return;
    }
    if (state.probe?.current) {
      const rect = state.probe.current;
      state.probe.findings = probePairsFor(rect);
    }
    if (spacingLogTimer !== undefined) window.clearTimeout(spacingLogTimer);
    spacingLogTimer = window.setTimeout(() => {
      spacingLogTimer = undefined;
      wb.log.append(`spacing slider → ${fmt(state.spacing)} (closed-rectangle Euclidean gap)`, "muted");
    }, 220);
    render();
  }

  /* ---------------------------------------------------------------------- */
  /* Probe (transport)                                                      */
  /* ---------------------------------------------------------------------- */

  function probePairsFor(rect: LayoutRectangle): PairView[] {
    const layer = layerOf(rect);
    if (!layer) return [];
    let pairs: LayoutPair[];
    try {
      pairs = state.solver.checkSpacing(layer, state.spacing);
    } catch (error) {
      wb.log.append(`probe: checkSpacing("${layer}", ${fmt(state.spacing)}) failed — ${errorMessage(error)}`, "bad");
      return [];
    }
    return pairs
      .filter((pair) => pair.a === rect || pair.b === rect)
      .map((pair) => ({
        layer,
        a: labelFor(pair.a, layer),
        b: labelFor(pair.b, layer),
        distance: pair.distance,
      }));
  }

  function createProbe(): ProbeState | null {
    const filter = state.layerFilter;
    const layers = filter === "all" ? state.solver.layerNames() : [filter];
    const order = state.solver.toArray().filter((rect) => filter === "all" || layerOf(rect) === filter);
    if (order.length === 0) {
      const text = `DRC probe — no rectangles on ${scopeLabel()} to check; add one or switch the layer view.`;
      showMessage(text, "muted");
      wb.log.append(text, "muted");
      return null;
    }
    wb.log.append(
      `DRC probe armed · ${order.length} rectangle(s) on ${scopeLabel()} · each step calls checkSpacing(layer, ${fmt(state.spacing)}) for the current rectangle`,
      "accent",
    );
    return { order, scopeLabel: scopeLabel(), layers, index: -1, final: false, current: null, findings: [] };
  }

  function advanceProbe(logStep: boolean): boolean {
    const probe = state.probe;
    if (!probe || probe.final) return false;
    const next = probe.index + 1;
    if (next >= probe.order.length) {
      probe.final = true;
      return false;
    }
    probe.index = next;
    const rect = probe.order[next];
    probe.current = rect;
    probe.findings = probePairsFor(rect);
    probe.final = next >= probe.order.length - 1;
    if (logStep) {
      const label = labelFor(rect);
      const layer = layerOf(rect) ?? "?";
      const detail =
        probe.findings.length === 0
          ? `no pair within spacing ${fmt(state.spacing)}`
          : probe.findings
              .map((pair) => `${pair.a === label ? pair.b : pair.a} gap ${fmt(pair.distance)}${pair.distance === 0 ? " (touching)" : ""}`)
              .join(", ");
      wb.log.append(
        `DRC probe ${next + 1}/${probe.order.length} · ${label} (${layer}) · checkSpacing("${layer}", ${fmt(state.spacing)}) → ${detail}`,
        probe.findings.length > 0 ? "bad" : "muted",
      );
      if (probe.final) {
        const totals = countViolations(state.spacing, probe.layers);
        wb.log.append(
          `probe complete — ${probe.order.length} rectangle(s) checked at spacing ${fmt(state.spacing)}; ${totals.within} pair(s) within spacing on ${probe.scopeLabel}`,
          totals.within > 0 ? "bad" : "good",
        );
      }
    }
    return true;
  }

  function playProbe(): void {
    if (!state.probe || state.probe.final) {
      const created = createProbe();
      if (!created) {
        state.probe = null;
        wb.transport?.setPlaying(false);
        render();
        return;
      }
      state.probe = created;
    }
    if (!ticker) {
      wb.transport?.setPlaying(false);
      return;
    }
    wb.transport?.setPlaying(true);
    ticker.start();
    render();
  }

  function pauseProbe(): void {
    ticker?.stop();
    wb.transport?.setPlaying(false);
    wb.transport?.setStatus("Paused", "muted");
    wb.log.append("probe paused", "muted");
  }

  function stepProbe(): void {
    if (!state.probe || state.probe.final) {
      const created = createProbe();
      if (!created) {
        state.probe = null;
        render();
        return;
      }
      state.probe = created;
    }
    if (ticker?.isRunning()) stopPlayback();
    advanceProbe(true);
    render();
  }

  function resetProbe(): void {
    stopPlayback();
    const had = state.probe !== null;
    state.probe = null;
    wb.log.append(had ? "probe reset" : "probe reset (nothing was running)", "muted");
    showMessage("Probe reset — press Step or Play to walk the live rectangles again.", "muted");
    render();
  }

  function onTick(): void {
    if (!state.probe) {
      stopPlayback();
      return;
    }
    advanceProbe(true);
    if (state.probe.final) stopPlayback();
    render();
  }

  /* ---------------------------------------------------------------------- */
  /* Editing                                                                */
  /* ---------------------------------------------------------------------- */

  function onLayerFilterChange(value: string): void {
    const next = value === "all" || LAYER_NAMES.includes(value) ? value : "all";
    state.layerFilter = next;
    stopPlayback();
    state.probe = null;
    state.query = null;
    state.hit = null;
    state.hover = null;
    state.selected = null;
    state.selectedLayer = null;
    drawStart = null;
    drawPreview = null;
    layerFilterSelect.value = next;
    wb.log.append(`layer view → ${next === "all" ? "all layers" : next} (queries and selection cleared)`, "accent");
    showMessage(
      next === "all"
        ? "Layer view: all layers. Click the stage to run locateAll(x, y); the topmost solid is selected."
        : `Layer view: ${next}. Other layers are dimmed; click the stage to run locate(x, y, "${next}").`,
      "accent",
    );
    render();
  }

  function setLayerFilter(value: string): void {
    onLayerFilterChange(value);
  }

  function loadPreset(presetId: string): void {
    const preset = PRESETS.find((item) => item.id === presetId) ?? PRESETS[0];
    let next: { solver: LayoutSolver; layerByRect: Map<LayoutRectangle, string> };
    try {
      next = buildPreset(preset);
    } catch (error) {
      const text = `Could not load scenario — ${errorMessage(error)}`;
      scenarioSelect.value = state.preset.id;
      showMessage(text, "bad");
      wb.log.append(text, "bad");
      render();
      return;
    }
    stopPlayback();
    state.preset = preset;
    state.solver = next.solver;
    state.layerByRect = next.layerByRect;
    state.layerFilter = "all";
    state.selected = null;
    state.selectedLayer = null;
    state.hit = null;
    state.hover = null;
    state.query = null;
    state.probe = null;
    state.staticInfo = null;
    drawMode = false;
    drawStart = null;
    drawPreview = null;
    drawButton.classList.remove("wb-btn-primary");
    drawButton.setAttribute("aria-pressed", "false");
    drawButton.textContent = "Draw window";
    scenarioSelect.value = preset.id;
    layerFilterSelect.value = "all";
    addLayerSelect.value = LAYER_NAMES[0];
    addX0Input.value = "";
    addY0Input.value = "";
    addX1Input.value = "";
    addY1Input.value = "";
    writeWindowInputs(preset.window.x0, preset.window.y0, preset.window.x1, preset.window.y1);
    scenarioNote.textContent = preset.description;
    wb.log.append(
      `scenario “${preset.label}” → ${preset.rects.length} rectangles on ${LAYER_NAMES.join(", ")}; layer view all; query cleared`,
      "accent",
    );
    showMessage(`Loaded “${preset.label}” — ${preset.rects.length} rectangles. Click the stage to locate a point, or run a query.`, "accent");
    render();
  }

  function addRectangle(): void {
    const layer = addLayerSelect.value;
    const values = [addX0Input, addY0Input, addX1Input, addY1Input].map(parseField);
    if (values.some((value) => value === null)) {
      const text = "Add rectangle — enter finite numbers for x0, y0, x1 and y1.";
      showMessage(text, "bad");
      wb.log.append(`insert rejected: ${text}`, "bad");
      render();
      return;
    }
    const [x0, y0, x1, y1] = values as [number, number, number, number];
    if (!(x1 > x0)) {
      const text = `Add rectangle — x1 must be greater than x0 (x0=${fmt(x0)}, x1=${fmt(x1)}).`;
      showMessage(text, "bad");
      wb.log.append(`insert rejected: ${text}`, "bad");
      render();
      return;
    }
    if (!(y1 > y0)) {
      const text = `Add rectangle — y1 must be greater than y0 (y0=${fmt(y0)}, y1=${fmt(y1)}).`;
      showMessage(text, "bad");
      wb.log.append(`insert rejected: ${text}`, "bad");
      render();
      return;
    }
    if (x0 < 0 || y0 < 0 || x1 > WORLD_W || y1 > WORLD_H) {
      const text = `Add rectangle — it must stay inside the fixed chip bounds x ∈ [0, ${WORLD_W}], y ∈ [0, ${WORLD_H}] (got ${boundsText(x0, y0, x1, y1)}).`;
      showMessage(text, "bad");
      wb.log.append(`insert rejected: ${text}`, "bad");
      render();
      return;
    }
    let rect: LayoutRectangle;
    try {
      rect = state.solver.insert({ x: x0, y: y0, w: x1 - x0, h: y1 - y0 }, { layer });
    } catch (error) {
      const text = `Add rectangle — ${errorMessage(error)}`;
      showMessage(text, "bad");
      wb.log.append(
        `insert({x:${fmt(x0)}, y:${fmt(y0)}, w:${fmt(x1 - x0)}, h:${fmt(y1 - y0)}}, {layer:"${layer}"}) rejected: ${errorMessage(error)}`,
        "bad",
      );
      render();
      return;
    }
    stopPlayback();
    state.probe = null;
    state.query = null;
    state.hit = null;
    state.hover = null;
    state.staticInfo = null;
    state.layerByRect.set(rect, layer);
    state.selected = rect;
    state.selectedLayer = layer;
    // Make sure the new block is visible: switch the layer view to its layer if it was elsewhere.
    if (state.layerFilter !== "all" && state.layerFilter !== layer) {
      state.layerFilter = layer;
      layerFilterSelect.value = layer;
      wb.log.append(`layer view → ${layer} (so the new rectangle is visible)`, "muted");
    }
    addX0Input.value = "";
    addY0Input.value = "";
    addX1Input.value = "";
    addY1Input.value = "";
    const label = labelFor(rect, layer);
    wb.log.append(
      `insert({x:${fmt(x0)}, y:${fmt(y0)}, w:${fmt(x1 - x0)}, h:${fmt(y1 - y0)}}, {layer:"${layer}"}) → ${label} (solver id ${rect.id})`,
      "good",
    );
    showMessage(`Inserted ${label} on ${layer} at ${boundsText(rect.x0, rect.y0, rect.x1, rect.y1)}.`, "good");
    render();
  }

  function removeSelected(): void {
    const rect = state.selected;
    if (!rect) {
      const text = "Remove selected — select a rectangle first by clicking inside it on the stage.";
      showMessage(text, "bad");
      wb.log.append("remove — rejected: no rectangle selected", "bad");
      render();
      return;
    }
    const layer = layerOf(rect);
    const label = labelFor(rect);
    let removed = false;
    try {
      removed = state.solver.remove(rect);
    } catch (error) {
      const text = `remove(${label}) failed — ${errorMessage(error)}`;
      showMessage(text, "bad");
      wb.log.append(text, "bad");
      render();
      return;
    }
    if (!removed) {
      const text = `remove(${label}) → false: the handle is not live in the solver`;
      showMessage(text, "bad");
      wb.log.append(text, "bad");
    } else {
      stopPlayback();
      state.probe = null;
      state.query = null;
      state.hit = null;
      state.hover = null;
      state.staticInfo = null;
      state.layerByRect.delete(rect);
      state.selected = null;
      state.selectedLayer = null;
      drawStart = null;
      wb.log.append(`remove(${label}${layer ? `, layer ${layer}` : ""}) → true`, "hot");
      showMessage(`Removed ${label}.`, "good");
    }
    render();
  }

  function clearAll(): void {
    const count = state.solver.toArray().length;
    if (count === 0) {
      const text = "Layout is already empty — nothing to clear.";
      showMessage(text, "muted");
      wb.log.append("clear — no-op, layout empty", "muted");
      render();
      return;
    }
    stopPlayback();
    state.solver.clear();
    state.layerByRect.clear();
    state.selected = null;
    state.selectedLayer = null;
    state.hit = null;
    state.hover = null;
    state.query = null;
    state.probe = null;
    state.staticInfo = null;
    drawStart = null;
    drawPreview = null;
    wb.log.append(`clear() → removed ${count} rectangle(s); layers ${state.solver.layerNames().join(", ")} and bounds kept`, "hot");
    showMessage(`Cleared all ${count} rectangles; the four layers and fixed bounds remain.`, "good");
    render();
  }

  /* ---------------------------------------------------------------------- */
  /* Counts                                                                 */
  /* ---------------------------------------------------------------------- */

  function countViolations(
    spacing: number,
    layers: readonly string[] = state.solver.layerNames(),
  ): { overlaps: number; within: number } {
    let overlaps = 0;
    let within = 0;
    for (const layer of layers) {
      try {
        overlaps += state.solver.overlaps(layer).length;
        within += state.solver.checkSpacing(layer, spacing).length;
      } catch {
        // A stats refresh must never take the workbench down; query buttons report errors.
      }
    }
    return { overlaps, within };
  }

  /* ---------------------------------------------------------------------- */
  /* Rendering                                                              */
  /* ---------------------------------------------------------------------- */

  function render(): void {
    const solver = state.solver;
    const rects = solver.toArray();
    const counts = new Map<string, number>();
    for (const rect of rects) {
      const layer = layerOf(rect) ?? "?";
      counts.set(layer, (counts.get(layer) ?? 0) + 1);
    }
    const layerList = solver.layerNames();
    const layerCounts = layerList.map((name) => `${name} ${counts.get(name) ?? 0}`).join(" · ");
    const { overlaps, within } = countViolations(state.spacing);
    const query = state.query;
    const probe = state.probe;

    let validationText = "valid";
    let validationTone: Tone = "good";
    try {
      const result = solver.validate();
      validationText = result === true ? "valid" : String(result);
      validationTone = result === true ? "good" : "bad";
    } catch (error) {
      validationText = errorMessage(error);
      validationTone = "bad";
    }

    let probeRow = "idle";
    if (probe) {
      probeRow = probe.current
        ? `${labelFor(probe.current)} · ${probe.index + 1} / ${probe.order.length} (${probe.final ? "done" : probe.findings.length > 0 ? `${probe.findings.length} pair(s)` : "clean"})`
        : `armed · 0 / ${probe.order.length}`;
    }

    wb.setStageAside(
      `${state.layerFilter === "all" ? "all layers" : state.layerFilter} · ${rects.length} rectangle(s)${query ? ` · ${query.kind}` : ""}${probe ? " · DRC probe" : ""}`,
    );

    wb.stats.setRows([
      { key: "Scenario", value: state.preset.label, tone: "muted" },
      { key: "Layers", value: `${layerList.length} · ${layerCounts}`, tone: "muted" },
      { key: "Rectangles", value: String(rects.length), tone: "muted" },
      { key: "Overlaps (gap 0)", value: `${overlaps} pair(s)`, tone: overlaps > 0 ? "bad" : "good" },
      { key: "Spacing violations", value: `${within} pair(s) at spacing ${fmt(state.spacing)}`, tone: within > 0 ? "bad" : "good" },
      { key: "Spacing value", value: `${fmt(state.spacing)} (Euclidean gap, all layers)`, tone: "accent" },
      {
        key: "Static index",
        value: state.staticInfo
          ? `${state.staticInfo.layer} · ${state.staticInfo.size} rects · height ${state.staticInfo.height}`
          : "not built — run Static window",
        tone: state.staticInfo ? "accent" : "muted",
      },
      { key: "DRC probe", value: probeRow, tone: probe ? "hot" : "muted" },
      { key: "solver.validate()", value: validationText, tone: validationTone },
    ]);

    const selected = state.selected;
    const selectedLabelText = selected ? `${labelFor(selected)} · ${layerOf(selected) ?? "?"}` : "none — click the stage";
    wb.inspector.setRows([
      { key: "Selected", value: selectedLabelText, tone: selected ? "hot" : "muted" },
      {
        key: "Selected bounds",
        value: selected ? `${boundsText(selected.x0, selected.y0, selected.x1, selected.y1)} · ${fmt(selected.width)} × ${fmt(selected.height)}` : "—",
        tone: "muted",
      },
      { key: "Locate hit", value: state.hit ? state.hit.text : state.hover ? `hover preview · ${state.hover.text}` : "not run", tone: state.hit ? state.hit.tone : "muted" },
      {
        key: "Last query",
        value: query ? `${query.kind} · ${query.layerLabel} · ${query.rows.length} row(s)` : probe ? "DRC probe active (table below)" : "none",
        tone: query?.tone ?? "muted",
      },
    ]);

    let columns: readonly string[] = ["Query"];
    let tableRows: InspectorTableRow[] = [];
    let emptyText = "Run a query — Neighbors, Window, Overlaps, Spacing check or Static window.";
    let aside = "no query yet";
    if (probe) {
      columns = ["Layer", "A", "B", "Gap", "Finding"];
      tableRows = probe.findings.map((pair, index) => ({
        id: `probe-${index}`,
        cells: [
          pair.layer,
          pair.a,
          pair.b,
          fmt(pair.distance),
          pair.distance === 0 ? "gap 0 — touching" : `gap ≤ ${fmt(state.spacing)}`,
        ],
        tone: "bad",
      }));
      emptyText = probe.current
        ? `No pair within spacing ${fmt(state.spacing)} touches ${labelFor(probe.current)} — clean at this spacing.`
        : "Press Step or Play to walk the live rectangles, checking each one with checkSpacing(layer, spacing).";
      const scope = probe.scopeLabel;
      aside = probe.current
        ? `DRC probe · ${labelFor(probe.current)} · step ${probe.index + 1} / ${probe.order.length} · ${scope}`
        : `DRC probe armed · 0 / ${probe.order.length} · ${scope}`;
    } else if (query) {
      columns = query.columns;
      tableRows = query.rows.map((row) => ({ id: row.id, cells: row.cells, tone: row.tone }));
      emptyText = `The ${query.kind} query returned no rows.`;
      aside = `${query.kind} · ${query.layerLabel} · ${query.rows.length} row(s)`;
    }
    wb.inspector.setTable(columns, tableRows, emptyText);
    wb.inspector.setAside(aside);

    if (probe) {
      wb.transport?.setStepCount(probe.index + 1, probe.order.length);
      if (probe.final) {
        const probeWithin = countViolations(state.spacing, probe.layers).within;
        wb.transport?.setStatus(
          `Probe complete · ${probe.order.length} checked on ${probe.scopeLabel} · ${probeWithin} pair(s) within spacing ${fmt(state.spacing)}`,
          probeWithin > 0 ? "bad" : "good",
        );
      } else if (probe.current) {
        wb.transport?.setStatus(
          `Probing ${labelFor(probe.current)} · ${probe.findings.length} pair(s) within ${fmt(state.spacing)}`,
          probe.findings.length > 0 ? "bad" : "accent",
        );
      } else {
        wb.transport?.setStatus("Probe armed — press Step or Play", "accent");
      }
      wb.transport?.setLabel("DRC probe");
    } else {
      wb.transport?.setStepCount(0, 0);
      wb.transport?.setStatus("Idle — Step/Play audits rectangles against checkSpacing()", "muted");
      wb.transport?.setLabel("DRC probe");
    }

    drawStage();
  }

  function rectPx(rect: LayoutRectInput): { x: number; y: number; w: number; h: number } {
    const a = stage.toPx(rect.x, rect.y);
    const b = stage.toPx(rect.x + rect.w, rect.y + rect.h);
    return { x: a.x, y: a.y, w: b.x - a.x, h: b.y - a.y };
  }

  function drawStage(): void {
    const solver = state.solver;
    const filter = state.layerFilter;
    const query = state.query;
    const probe = state.probe;
    const rects = solver.toArray();

    stage.clear();
    const shapes = stage.layer("shapes");
    const groups = new Map<string, SVGGElement>();
    for (const layerName of solver.layerNames()) {
      const group = svgEl("g", { class: "wb-stage-layer", "data-layer": layerName });
      shapes.append(group);
      groups.set(layerName, group);
    }
    const overlay = stage.layer("overlay");
    const labels = stage.layer("labels");
    const markers = stage.layer("markers");
    for (const group of [overlay, labels, markers]) group.setAttribute("pointer-events", "none");

    const pairLabels = new Set<string>();
    const linePairs = new Map<string, PairView>();
    for (const pair of query?.pairs ?? []) {
      pairLabels.add(pair.a);
      pairLabels.add(pair.b);
      linePairs.set(pairKey(pair), pair);
    }
    for (const pair of probe?.findings ?? []) {
      pairLabels.add(pair.a);
      pairLabels.add(pair.b);
      linePairs.set(pairKey(pair), pair);
    }
    const queryLabels = new Set(query?.labels ?? []);
    const hitLabels = new Set<string>([
      ...(state.hit?.solidLabels ?? []),
      ...(state.hover?.solidLabels ?? []),
    ]);
    const probeRect = probe?.current ?? null;
    const probeLabel = probeRect ? labelFor(probeRect) : null;
    const selectedLabel = state.selected ? labelFor(state.selected) : null;
    const focus = query !== null || probeRect !== null || state.hit !== null;
    const byLabel = new Map<string, { rect: LayoutRectangle; layer: string }>();
    for (const rect of rects) {
      const layer = layerOf(rect) ?? "?";
      byLabel.set(labelFor(rect, layer), { rect, layer });
    }

    for (const rect of rects) {
      const layerName = layerOf(rect) ?? "?";
      const style = styleFor(layerName);
      const label = labelFor(rect, layerName);
      const box = rectPx({ x: rect.x, y: rect.y, w: rect.width, h: rect.height });
      const group = groups.get(layerName);
      if (!group) continue;
      const hiddenLayer = filter !== "all" && layerName !== filter;
      const highlighted =
        probeLabel === label ||
        hitLabels.has(label) ||
        selectedLabel === label ||
        pairLabels.has(label) ||
        queryLabels.has(label);
      const baseOpacity = hiddenLayer ? 0.14 : focus && !highlighted ? 0.36 : 1;

      const baseAttrs: Record<string, string | number> = {
        x: box.x,
        y: box.y,
        width: Math.max(1, box.w),
        height: Math.max(1, box.h),
        rx: 2,
        fill: style.color,
        "fill-opacity": hiddenLayer ? 0.05 : highlighted ? 0.32 : 0.15,
        stroke: style.color,
        "stroke-width": 1.2,
        "stroke-opacity": 0.9,
      };
      if (style.dash.length > 0) baseAttrs["stroke-dasharray"] = style.dash;
      const base = svgEl("rect", baseAttrs);
      base.setAttribute("opacity", String(baseOpacity));
      group.append(base);

      const title = svgEl("title");
      title.textContent = `${label} · layer ${layerName} · ${boundsText(rect.x0, rect.y0, rect.x1, rect.y1)} · ${fmt(rect.width)} × ${fmt(rect.height)}${rect.solid ? "" : " · space"}`;
      group.append(title);

      // Highlight overlays, in descending priority. Colour is always paired with the legend/text.
      let ringColor: string | null = null;
      let ringWidth = 2.8;
      let ringDash: string | null = null;
      if (probeLabel === label) {
        ringColor = theme.hot;
        ringWidth = 3.2;
      } else if (hitLabels.has(label) || selectedLabel === label) {
        ringColor = hitLabels.has(label) ? theme.good : theme.text;
        ringWidth = 2.8;
        ringDash = hitLabels.has(label) ? "6 3" : null;
      } else if (pairLabels.has(label)) {
        ringColor = theme.bad;
        ringWidth = 2.6;
      } else if (queryLabels.has(label)) {
        ringColor = theme.accent;
        ringWidth = 2.6;
      }
      if (ringColor) {
        const ringAttrs: Record<string, string | number> = {
          x: box.x,
          y: box.y,
          width: Math.max(1, box.w),
          height: Math.max(1, box.h),
          rx: 2,
          fill: "none",
          stroke: ringColor,
          "stroke-width": ringWidth,
        };
        if (ringDash) ringAttrs["stroke-dasharray"] = ringDash;
        overlay.append(svgEl("rect", ringAttrs));
      }

      const labelFill = hiddenLayer ? theme.faint : focus && !highlighted ? theme.faint : theme.text;
      labels.append(
        haloText(box.x + 4, box.y + 11, truncate(label, 10), {
          size: 9.5,
          anchor: "start",
          mono: true,
          weight: 600,
          fill: labelFill,
        }),
      );
    }

    /* Window query / draw preview overlays (drawn around the real query input). */
    const windowColor = theme.accent;
    if (query?.window) drawWindowOverlay(query.window, windowColor, "window");
    if (drawMode && drawStart) {
      const end = drawPreview ?? drawStart;
      drawWindowOverlay(
        {
          x: Math.min(drawStart.x, end.x),
          y: Math.min(drawStart.y, end.y),
          w: Math.abs(end.x - drawStart.x),
          h: Math.abs(end.y - drawStart.y),
        },
        theme.hot,
        "draw window",
      );
      const startPx = stage.toPx(drawStart.x, drawStart.y);
      markers.append(
        svgEl("circle", { cx: startPx.x, cy: startPx.y, r: 4.5, fill: "none", stroke: theme.hot, "stroke-width": 1.8 }),
      );
      markers.append(
        haloText(startPx.x + 8, startPx.y - 10, `corner 1 (${fmt(drawStart.x)}, ${fmt(drawStart.y)})`, {
          size: 9.5,
          fill: theme.hot,
          anchor: "start",
          mono: true,
        }),
      );
    }

    /* Probe crosshair: show the located point even before overlay labels. */
    for (const pair of linePairs.values()) {
      const left = byLabel.get(pair.a);
      const right = byLabel.get(pair.b);
      if (!left || !right) continue;
      const ca = stage.toPx(left.rect.x0 + left.rect.width / 2, left.rect.y0 + left.rect.height / 2);
      const cb = stage.toPx(right.rect.x0 + right.rect.width / 2, right.rect.y0 + right.rect.height / 2);
      overlay.append(
        svgEl("line", {
          x1: ca.x,
          y1: ca.y,
          x2: cb.x,
          y2: cb.y,
          stroke: theme.bad,
          "stroke-width": 1.4,
          "stroke-dasharray": "4 3",
          opacity: 0.9,
        }),
      );
      markers.append(
        haloText((ca.x + cb.x) / 2, (ca.y + cb.y) / 2, pair.distance === 0 ? "touch · gap 0" : `gap ${fmt(pair.distance)}`, {
          size: 9.5,
          fill: theme.bad,
          weight: 700,
          mono: true,
        }),
      );
    }

    /* Hover preview (not logged) and committed locate hit. */
    if (state.hover && !drawMode) {
      const hover = state.hover;
      const px = stage.sx(hover.x);
      const py = stage.sy(hover.y);
      markers.append(
        svgEl("circle", {
          cx: px,
          cy: py,
          r: 4,
          fill: "none",
          stroke: hover.tone === "good" ? theme.good : theme.muted,
          "stroke-width": 1.4,
          "stroke-dasharray": "2 2",
          opacity: 0.85,
        }),
      );
      markers.append(
        haloText(px + 8, py + 12, `hover (${fmt(hover.x)}, ${fmt(hover.y)})`, {
          size: 9.5,
          fill: theme.muted,
          anchor: px > stage.width - 140 ? "end" : "start",
          mono: true,
        }),
      );
    }
    if (state.hit) {
      const hit = state.hit;
      const color = hit.tone === "good" ? theme.good : hit.tone === "bad" ? theme.bad : theme.muted;
      const px = stage.sx(hit.x);
      const py = stage.sy(hit.y);
      const top = stage.sy(0);
      const bottom = stage.sy(WORLD_H);
      const leftEdge = stage.sx(0);
      const rightEdge = stage.sx(WORLD_W);
      overlay.append(
        svgEl("line", {
          x1: px,
          y1: top,
          x2: px,
          y2: bottom,
          stroke: color,
          "stroke-width": 1,
          "stroke-dasharray": "3 4",
          opacity: 0.4,
        }),
      );
      overlay.append(
        svgEl("line", {
          x1: leftEdge,
          y1: py,
          x2: rightEdge,
          y2: py,
          stroke: color,
          "stroke-width": 1,
          "stroke-dasharray": "3 4",
          opacity: 0.4,
        }),
      );
      markers.append(
        svgEl("circle", { cx: px, cy: py, r: 5.5, fill: "none", stroke: color, "stroke-width": 1.8 }),
      );
      markers.append(
        haloText(px + 10, py - 11, hit.label, {
          size: 10.5,
          fill: color,
          anchor: px > stage.width - 200 ? "end" : "start",
          mono: true,
          weight: 700,
        }),
      );
    }
  }

  function drawWindowOverlay(rect: LayoutRectInput, color: string, labelText: string): void {
    const x0 = clamp(rect.x, 0, WORLD_W);
    const y0 = clamp(rect.y, 0, WORLD_H);
    const x1 = clamp(rect.x + rect.w, 0, WORLD_W);
    const y1 = clamp(rect.y + rect.h, 0, WORLD_H);
    if (!(x1 > x0) || !(y1 > y0)) return;
    const box = rectPx({ x: x0, y: y0, w: x1 - x0, h: y1 - y0 });
    const overlay = stage.layer("overlay");
    const labels = stage.layer("labels");
    overlay.append(
      svgEl("rect", {
        x: box.x,
        y: box.y,
        width: box.w,
        height: box.h,
        fill: color,
        "fill-opacity": 0.06,
        stroke: color,
        "stroke-width": 1.5,
        "stroke-dasharray": "7 4",
      }),
    );
    labels.append(
      haloText(box.x + 6, box.y + 11, `${labelText} ${boundsText(x0, y0, x1, y1)}`, {
        size: 10,
        fill: color,
        anchor: "start",
        mono: true,
        weight: 600,
      }),
    );
  }

  return {
    dispose() {
      stopPlayback();
      wb.dispose();
    },
  };
}

/* -------------------------------------------------------------------------- */
/* App definition                                                              */
/* -------------------------------------------------------------------------- */

export const layoutApp: AppDefinition = {
  id: "layout",
  code: "A4",
  name: "VLSI Layout",
  tagline: "Place blocks, query space, check spacing.",
  summary:
    "Insert rectangles on a chip plane, click to point-locate through the corner-stitched planes, and run neighbour, window, overlap and spacing checks against the live layout.",
  useCases:
    "A physical-design tool keeps a chip floorplan as axis-aligned rectangles on metal and diffusion layers, and must answer point location, window queries and neighbour searches as blocks move. The corner-stitched plane and the lazy static index turn those geometry questions into fast lookups, while a spacing sweep catches manufacturability violations before mask data is written. This workbench lets you place and remove blocks, query the live plane, and step a DRC-style spacing probe over the rectangles one at a time.",
  solver: "VlsiLayoutSolver",
  mount(host) {
    return mountLayout(host);
  },
};
