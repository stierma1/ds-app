/**
 * A5 — VLSI floorplan workbench.
 *
 * Every number and rectangle on screen comes from the real `VlsiFloorplanSolver`:
 * `evaluate().positions` for the drawing and metrics, `move()` / `rotateModule()` for
 * the proposal walk, `anneal()` for simulated annealing, `setRepresentation()` for
 * representation switching and `serialize()` / `deserialize()` for the best-seen state.
 *
 * The solver's `move()` applies a proposal in place and returns only a boolean, so the
 * walk is deliberately presented as a *proposal walk* (no accept/reject claim). The
 * real Metropolis accept/reject loop only runs inside `anneal()`, whose aggregate
 * result is shown as returned. There is no per-iteration hook in the public API.
 */
import {
  FloorplanSolver,
  type AnnealOptions,
  type FloorplanCostOptions,
  type FloorplanEvaluation,
  type FloorplanModuleInput,
  type FloorplanNetInput,
  type FloorplanRepresentationKind,
  type SequencePairDecoder,
} from "@ds/applications/floorplan/index.ts";
import { haloText, truncate } from "../viz/svg.ts";
import {
  badge,
  createStage,
  createTicker,
  createToolbar,
  createWorkbench,
  errorMessage,
  htmlEl,
  svgEl,
  theme,
} from "./kit.ts";
import type {
  InspectorTableRow,
  LegendItem,
  StageHandle,
  StageWorld,
  Ticker,
  Tone,
} from "./kit.ts";
import type { AppDefinition, AppInstance } from "./types.ts";

/* -------------------------------------------------------------------------- */
/* Types and constants                                                         */
/* -------------------------------------------------------------------------- */

type RepKind = FloorplanRepresentationKind;
type Decoder = SequencePairDecoder;
type CategoryId = "compute" | "memory" | "io" | "analog" | "control";
type HistoryKind = "init" | "move" | "rotate" | "anneal";

interface CategoryInfo {
  readonly label: string;
  readonly fill: string;
  readonly stroke: string;
}

const CATEGORIES: Readonly<Record<CategoryId, CategoryInfo>> = {
  compute: { label: "Compute", fill: "rgba(76, 194, 255, 0.20)", stroke: theme.accent },
  memory: { label: "Memory", fill: "rgba(90, 212, 138, 0.18)", stroke: theme.good },
  io: { label: "I/O", fill: "rgba(255, 180, 84, 0.20)", stroke: theme.hot },
  analog: { label: "Analog", fill: "rgba(196, 161, 255, 0.18)", stroke: "#c4a1ff" },
  control: { label: "Control / added", fill: "rgba(122, 215, 209, 0.16)", stroke: "#7ad7d1" },
};
const CATEGORY_ORDER: readonly CategoryId[] = ["compute", "memory", "io", "analog", "control"];

const REP_LABELS: Readonly<Record<RepKind, string>> = {
  slicing: "Slicing (Polish expression)",
  "sequence-pair": "Sequence pair",
  "corner-block": "Corner block list",
};
const REP_OPTIONS: readonly { label: string; value: RepKind }[] = [
  { label: "Sequence pair", value: "sequence-pair" },
  { label: "Slicing (Polish expression)", value: "slicing" },
  { label: "Corner block list", value: "corner-block" },
];

const DECODER_LABELS: Readonly<Record<Decoder, string>> = {
  veb: "veb",
  "ordered-map": "ordered-map",
  "constraint-graph": "constraint-graph",
};
const DECODER_OPTIONS: readonly { label: string; value: Decoder }[] = [
  { label: "vEB frontier (fast)", value: "veb" },
  { label: "Red-black frontier", value: "ordered-map" },
  { label: "Constraint graph (reference)", value: "constraint-graph" },
];

const INITIAL_KIND: RepKind = "sequence-pair";
const INITIAL_DECODER: Decoder = "veb";
const SOLVER_SEED = 7;
const BASE_TICK_MS = 420;
const DEFAULT_ITERATIONS = 2000;
const MAX_HISTORY = 400;
const STAGE_WIDTH = 800;
const STAGE_HEIGHT = 440;
const STAGE_PADDING = 30;

const NAME = "VLSI Floorplan";
const TAGLINE = "Shrink the die, shorten the wires.";
const SUMMARY =
  "Place modules, pick a slicing tree, sequence pair or corner block list, and watch area, wirelength and aspect cost change as you propose moves or run simulated annealing.";
const USE_CASES =
  "Before routing, chip designers choose block positions and shapes to minimize die area and keep connected blocks close together. Simulated annealing searches topological encodings such as sequence pairs, Polish expressions and corner block lists, accepting or rejecting each move against an area-plus-wirelength cost. This workbench lets you load a small module library, inspect the live encoding, step real `move()` proposals, rotate blocks, and run the real annealer, then restore the best packing it has seen.";

const STAGE_NOTE =
  "Live packing from solver.evaluate(): rectangles are its positions, the dashed frame is its width × height, and flylines join module centres for the real netlist (HPWL uses those centres). ↻ marks a 90° rotation. Propose/Step call solver.move() and apply the proposal in place, so they are a proposal walk, not annealed accept/reject; Anneal runs the real solver.anneal() loop.";

const STYLES = `
.fp5-rep-body { display: flex; flex-direction: column; gap: 4px; min-width: 0; }
.fp5-rep-row { display: flex; align-items: flex-start; gap: 8px; min-width: 0; }
.fp5-rep-key { flex: 0 0 auto; min-width: 34px; color: var(--accent); font-family: var(--mono); font-size: 11.5px; font-weight: 700; line-height: 1.7; }
.fp5-rep-seq { min-width: 0; color: var(--text); font-family: var(--mono); font-size: 11.5px; line-height: 1.7; overflow-wrap: anywhere; }
.fp5-rep-token { display: inline-block; max-width: 100%; margin: 1px 2px 1px 0; padding: 0 4px; border: 1px solid var(--line); border-radius: 4px; background: #0f1822; white-space: normal; overflow-wrap: anywhere; vertical-align: top; }
.fp5-rep-token.is-op { color: var(--hot); border-color: rgba(255, 180, 84, 0.38); background: rgba(255, 180, 84, 0.08); }
.fp5-strip svg { display: block; width: 100%; height: 86px; }
@media (max-width: 760px) {
  .fp5-strip svg { height: 64px; }
  .fp5-rep-seq, .fp5-rep-key { font-size: 10.5px; }
  .fp5-rep-key { min-width: 26px; }
}
`;

/* -------------------------------------------------------------------------- */
/* Scenario presets                                                            */
/* -------------------------------------------------------------------------- */

interface Preset {
  readonly id: string;
  readonly label: string;
  readonly description: string;
  readonly modules: readonly FloorplanModuleInput[];
  readonly nets: readonly FloorplanNetInput[];
  readonly categories: Readonly<Record<string, CategoryId>>;
  readonly cost: FloorplanCostOptions;
  readonly softAspectRatios?: readonly number[];
  readonly rotationProbability?: number;
}

const PRESETS: readonly Preset[] = [
  {
    id: "soc",
    label: "SoC starter",
    description:
      "Eight fixed blocks and nine nets. Area weight 1 and wirelength weight 0.5; no shape penalty. Good for watching a move trade area against HPWL.",
    modules: [
      { id: "cpu", w: 40, h: 28 },
      { id: "dsp", w: 30, h: 22 },
      { id: "sram", w: 24, h: 36 },
      { id: "flash", w: 20, h: 30 },
      { id: "io", w: 18, h: 12 },
      { id: "pll", w: 8, h: 8 },
      { id: "adc", w: 10, h: 12 },
      { id: "uart", w: 12, h: 10 },
    ],
    nets: [
      { id: "n1", pins: ["cpu", "dsp"] },
      { id: "n2", pins: ["cpu", "sram"] },
      { id: "n3", pins: ["cpu", "flash"] },
      { id: "n4", pins: ["dsp", "sram"] },
      { id: "n5", pins: ["cpu", "io"] },
      { id: "n6", pins: ["io", "uart"] },
      { id: "n7", pins: ["pll", "cpu"] },
      { id: "n8", pins: ["adc", "dsp"] },
      { id: "n9", pins: ["sram", "flash"] },
    ],
    categories: {
      cpu: "compute",
      dsp: "compute",
      sram: "memory",
      flash: "memory",
      io: "io",
      uart: "io",
      pll: "analog",
      adc: "analog",
    },
    cost: { areaWeight: 1, wirelengthWeight: 0.5, aspectWeight: 0, targetAspectRatio: 1 },
  },
  {
    id: "aspect",
    label: "Soft SRAM, wide aspect target",
    description:
      "The SRAM is soft: its nominal 22 × 40 gives area 880, and it may pick any aspect ratio from the solver's shape curve. Aspect weight 180 pulls the die toward width/height = 1.4; wirelength weight 0.25 breaks ties.",
    modules: [
      { id: "cpu", w: 36, h: 26 },
      { id: "sram", w: 22, h: 40, soft: true },
      { id: "dsp", w: 28, h: 20 },
      { id: "flash", w: 18, h: 32 },
      { id: "io", w: 16, h: 12 },
      { id: "pll", w: 12, h: 12 },
      { id: "cache", w: 20, h: 20 },
    ],
    nets: [
      { id: "n1", pins: ["cpu", "dsp"] },
      { id: "n2", pins: ["cpu", "sram"] },
      { id: "n3", pins: ["dsp", "sram"], weight: 2 },
      { id: "n4", pins: ["cpu", "cache"] },
      { id: "n5", pins: ["cache", "sram"] },
      { id: "n6", pins: ["cpu", "flash"] },
      { id: "n7", pins: ["cpu", "io"] },
      { id: "n8", pins: ["dsp", "io"] },
      { id: "n9", pins: ["flash", "io"] },
    ],
    categories: {
      cpu: "compute",
      dsp: "compute",
      sram: "memory",
      flash: "memory",
      cache: "memory",
      io: "io",
      pll: "analog",
    },
    cost: { areaWeight: 1, wirelengthWeight: 0.25, aspectWeight: 180, targetAspectRatio: 1.4 },
  },
  {
    id: "datapath",
    label: "Wire-heavy datapath",
    description:
      "Nine blocks and eighteen nets with wirelength weight 6 against area weight 1. HPWL dominates, so the annealer should pack connected datapath blocks close together even at the cost of some empty die area.",
    modules: [
      { id: "alu", w: 32, h: 24 },
      { id: "mul", w: 30, h: 26 },
      { id: "acc", w: 22, h: 22 },
      { id: "rf", w: 28, h: 34 },
      { id: "rom", w: 18, h: 24 },
      { id: "shf", w: 20, h: 16 },
      { id: "din", w: 12, h: 12 },
      { id: "dout", w: 12, h: 12 },
      { id: "ctrl", w: 14, h: 18 },
    ],
    nets: [
      { id: "n1", pins: ["alu", "mul"], weight: 2 },
      { id: "n2", pins: ["alu", "acc"] },
      { id: "n3", pins: ["mul", "acc"] },
      { id: "n4", pins: ["alu", "rf"] },
      { id: "n5", pins: ["mul", "rf"] },
      { id: "n6", pins: ["acc", "rf"] },
      { id: "n7", pins: ["rf", "rom"] },
      { id: "n8", pins: ["ctrl", "alu"] },
      { id: "n9", pins: ["ctrl", "mul"] },
      { id: "n10", pins: ["ctrl", "acc"] },
      { id: "n11", pins: ["ctrl", "rf"] },
      { id: "n12", pins: ["ctrl", "shf"] },
      { id: "n13", pins: ["shf", "alu"] },
      { id: "n14", pins: ["acc", "dout"] },
      { id: "n15", pins: ["din", "mul"] },
      { id: "n16", pins: ["ctrl", "din"] },
      { id: "n17", pins: ["ctrl", "dout"] },
      { id: "n18", pins: ["rf", "shf"] },
    ],
    categories: {
      alu: "compute",
      mul: "compute",
      acc: "compute",
      rf: "memory",
      rom: "memory",
      shf: "compute",
      din: "io",
      dout: "io",
      ctrl: "control",
    },
    cost: { areaWeight: 1, wirelengthWeight: 6, aspectWeight: 0, targetAspectRatio: 1 },
  },
  {
    id: "rotatable",
    label: "Rotatable tiles",
    description:
      "Seven rotatable tiles and one fixed analog block. Area weight 1, wirelength weight 0.6, aspect weight 40 toward square, and the annealer proposes a rotation on 30% of iterations.",
    modules: [
      { id: "tile-a", w: 34, h: 16, rotatable: true },
      { id: "tile-b", w: 26, h: 18, rotatable: true },
      { id: "tile-c", w: 20, h: 20, rotatable: true },
      { id: "tile-d", w: 28, h: 14, rotatable: true },
      { id: "tile-e", w: 16, h: 16, rotatable: true },
      { id: "tile-f", w: 22, h: 12, rotatable: true },
      { id: "tile-g", w: 12, h: 12 },
      { id: "tile-h", w: 18, h: 10, rotatable: true },
    ],
    nets: [
      { id: "n1", pins: ["tile-a", "tile-b"] },
      { id: "n2", pins: ["tile-a", "tile-c"] },
      { id: "n3", pins: ["tile-b", "tile-c"] },
      { id: "n4", pins: ["tile-a", "tile-d"], weight: 2 },
      { id: "n5", pins: ["tile-c", "tile-d"] },
      { id: "n6", pins: ["tile-c", "tile-e"] },
      { id: "n7", pins: ["tile-d", "tile-f"] },
      { id: "n8", pins: ["tile-e", "tile-f"] },
      { id: "n9", pins: ["tile-g", "tile-c"] },
      { id: "n10", pins: ["tile-h", "tile-a"] },
      { id: "n11", pins: ["tile-h", "tile-f"] },
      { id: "n12", pins: ["tile-b", "tile-g"] },
    ],
    categories: {
      "tile-a": "compute",
      "tile-b": "memory",
      "tile-c": "compute",
      "tile-d": "memory",
      "tile-e": "io",
      "tile-f": "io",
      "tile-g": "analog",
      "tile-h": "control",
    },
    cost: { areaWeight: 1, wirelengthWeight: 0.6, aspectWeight: 40, targetAspectRatio: 1 },
    rotationProbability: 0.3,
  },
];

const LEGEND: readonly LegendItem[] = [
  ...CATEGORY_ORDER.map((id) => ({
    label: CATEGORIES[id].label,
    color: CATEGORIES[id].stroke,
    shape: "square" as const,
  })),
  { label: "Net flyline (pin centres)", color: theme.accentLine, shape: "line" },
  { label: "Cost per evaluated state", color: theme.accent, shape: "line" },
  { label: "Best seen (dashed)", color: theme.good, shape: "dashed" },
  { label: "↻ rotated 90°", color: theme.hot, shape: "dot" },
];

/* -------------------------------------------------------------------------- */
/* Small helpers                                                               */
/* -------------------------------------------------------------------------- */

interface HistoryPoint {
  readonly cost: number;
  readonly best: number;
  readonly kind: HistoryKind;
}

interface AnnealSummary {
  readonly representation: RepKind;
  readonly initialCost: number;
  readonly cost: number;
  readonly iterations: number;
  readonly accepted: number;
  readonly improvements: number;
  readonly finalTemperature: number;
  readonly ms: number;
  readonly rotations: readonly string[];
}

interface AppState {
  solver: FloorplanSolver;
  preset: Preset;
  current: FloorplanEvaluation;
  categories: Record<string, CategoryId>;
  selected: string | null;
  bestCost: number | null;
  bestSerialized: string | null;
  history: HistoryPoint[];
  proposals: number;
  lastAnneal: AnnealSummary | null;
  message: string;
  messageTone: Tone;
  decoder: Decoder;
  speed: number;
}

interface RepRowView {
  readonly key: string;
  readonly values: readonly string[];
  readonly operators: readonly boolean[] | null;
}

interface RepView {
  readonly title: string;
  readonly meta: string;
  readonly rows: readonly RepRowView[];
  readonly summary: string;
}

function fmt(value: number | null | undefined, digits = 1): string {
  if (value === null || value === undefined || !Number.isFinite(value)) return "—";
  const factor = 10 ** digits;
  const rounded = Math.round(value * factor) / factor;
  return (Object.is(rounded, -0) ? 0 : rounded).toLocaleString("en-US", {
    maximumFractionDigits: digits,
    minimumFractionDigits: 0,
  });
}

function deltaText(delta: number): string {
  if (Math.abs(delta) <= 1e-9) return "unchanged";
  return `${delta < 0 ? "−" : "+"}${fmt(Math.abs(delta))}`;
}

function isCutToken(token: string): boolean {
  return token === "H" || token === "V";
}

function listOfStrings(value: unknown): string[] {
  return Array.isArray(value) ? value.map((item) => String(item)) : [];
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return value !== null && typeof value === "object" && !Array.isArray(value);
}

/** Parse `id:WxH[*~]` for the real solver.addModule() call. Throws a readable Error. */
function parseModuleSpec(raw: string): FloorplanModuleInput {
  const text = raw.trim();
  const match = /^([A-Za-z0-9_.-]+)\s*:\s*([0-9]*\.?[0-9]+)\s*[xX×]\s*([0-9]*\.?[0-9]+)\s*([*~]{0,2})$/.exec(
    text,
  );
  if (!match) {
    throw new Error(
      "use id:WxH with optional * (rotatable) or ~ (soft), for example uart:12x10*",
    );
  }
  const id = match[1];
  const w = Number(match[2]);
  const h = Number(match[3]);
  const flags = match[4] ?? "";
  if (id === "H" || id === "V") {
    throw new Error(`module id ${id} is reserved for slicing cut operators`);
  }
  if (!Number.isFinite(w) || w <= 0 || !Number.isFinite(h) || h <= 0) {
    throw new Error("width and height must be positive numbers");
  }
  return { id, w, h, rotatable: flags.includes("*"), soft: flags.includes("~") };
}

function buildSolver(preset: Preset, kind: RepKind, decoder: Decoder): FloorplanSolver {
  return new FloorplanSolver({
    modules: preset.modules,
    nets: preset.nets,
    representation: kind,
    decoder,
    rng: SOLVER_SEED,
    softAspectRatios: preset.softAspectRatios,
    cost: preset.cost,
  });
}

/** Frame the packing in a world whose aspect matches the stage drawing area. */
function frameFor(width: number, height: number): StageWorld {
  const innerWidth = STAGE_WIDTH - 2 * STAGE_PADDING;
  const innerHeight = STAGE_HEIGHT - 2 * STAGE_PADDING;
  if (!(width > 0) || !(height > 0)) {
    return { x: 0, y: 0, width: innerWidth, height: innerHeight };
  }
  const aspect = innerWidth / innerHeight;
  let worldWidth = width * 1.14;
  let worldHeight = height * 1.14;
  if (worldWidth / worldHeight > aspect) worldHeight = worldWidth / aspect;
  else worldWidth = worldHeight * aspect;
  return {
    x: -(worldWidth - width) / 2,
    y: -(worldHeight - height) / 2,
    width: worldWidth,
    height: worldHeight,
  };
}

/* -------------------------------------------------------------------------- */
/* Workbench                                                                   */
/* -------------------------------------------------------------------------- */

function mountFloorplan(host: HTMLElement): AppInstance {
  const initialPreset = PRESETS[0];
  const initialSolver = buildSolver(initialPreset, INITIAL_KIND, INITIAL_DECODER);
  const state: AppState = {
    solver: initialSolver,
    preset: initialPreset,
    current: initialSolver.evaluate(),
    categories: { ...initialPreset.categories },
    selected: null,
    bestCost: null,
    bestSerialized: null,
    history: [],
    proposals: 0,
    lastAnneal: null,
    message: "",
    messageTone: "muted",
    decoder: INITIAL_DECODER,
    speed: 1,
  };

  let ticker: Ticker | null = null;
  let stage: StageHandle;
  let messageEl: HTMLElement;
  let scenarioNote: HTMLElement;
  let repHost: HTMLElement;
  let stripHost: HTMLElement;
  let scenarioSelect: HTMLSelectElement;
  let representationSelect: HTMLSelectElement;
  let decoderSelect: HTMLSelectElement;
  let iterationsInput: HTMLInputElement;
  let startTempInput: HTMLInputElement;
  let coolingInput: HTMLInputElement;
  let moduleInput: HTMLInputElement;
  let rotateSelectedButton: HTMLButtonElement;

  const wb = createWorkbench(host, {
    code: "A5",
    name: NAME,
    tagline: TAGLINE,
    summary: SUMMARY,
    useCases: USE_CASES,
    solver: "VlsiFloorplanSolver",
    stageTitle: "Decoded floorplan",
    stageAside: "—",
    stageNote: STAGE_NOTE,
    statsTitle: "Floorplan state",
    inspectorTitle: "Modules and cost",
    inspectorAside: "",
    logTitle: "Floorplan log",
    logCap: 160,
    transport: {
      label: "Proposal walk (real move + evaluate)",
      onPlay: () => playWalk(),
      onPause: () => pauseWalk(),
      onStep: () => stepWalk(),
      onReset: () => resetSession(),
      onSpeed: (speed) => setSpeed(speed),
    },
    legend: LEGEND,
  });

  const styleEl = htmlEl("style", { text: STYLES, attrs: { "data-app": "floorplan" } });
  document.head.append(styleEl);
  wb.addCleanup(() => styleEl.remove());

  ticker = createTicker(onTick, BASE_TICK_MS);
  wb.addCleanup(() => {
    ticker?.dispose();
    ticker = null;
  });

  /* ---------------------------------------------------------------------- */
  /* Controls                                                                */
  /* ---------------------------------------------------------------------- */

  const scenarioBar = createToolbar({ ariaLabel: "Scenario and representation" });
  wb.tools.append(scenarioBar.element);
  scenarioSelect = scenarioBar.select(
    "Scenario",
    PRESETS.map((preset) => ({ label: preset.label, value: preset.id })),
    initialPreset.id,
    (value) => loadPreset(value),
  );
  representationSelect = scenarioBar.select(
    "Representation",
    REP_OPTIONS,
    INITIAL_KIND,
    (value) => changeRepresentation(value as RepKind),
  );
  decoderSelect = scenarioBar.select(
    "Sequence-pair decoder",
    DECODER_OPTIONS,
    INITIAL_DECODER,
    (value) => changeDecoder(value as Decoder),
  );

  const walkBar = createToolbar({ ariaLabel: "Proposal walk and anneal" });
  wb.tools.append(walkBar.element);
  walkBar.button(
    "Propose move",
    () => {
      if (ticker?.isRunning()) stopPlayback();
      proposeMove();
    },
    {
      primary: true,
      title: "Apply one random representation move from solver.move(), then re-evaluate it",
    },
  );
  walkBar.button("Anneal", () => runAnneal(), {
    primary: true,
    title: "Run the real solver.anneal() and adopt the best packing it returns",
  });
  rotateSelectedButton = walkBar.button(
    "Rotate selected",
    () => {
      if (state.selected === null) {
        showMessage("Select a module on the stage or in its table row first.", "muted");
        return;
      }
      rotateModule(state.selected);
    },
    { title: "Rotate the selected module 90° with solver.rotateModule()" },
  );
  walkBar.button("Restore best", () => restoreBest(), {
    title: "Rebuild the solver from the best-seen serialized state",
  });
  iterationsInput = walkBar.range("Iterations", {
    min: 100,
    max: 20000,
    step: 100,
    value: DEFAULT_ITERATIONS,
    onInput: () => {},
    format: (value) => value.toLocaleString("en-US"),
  });
  startTempInput = walkBar.text("Start T", {
    placeholder: "auto",
    inputMode: "decimal",
    width: "84px",
    onInput: () => {},
    onEnter: () => runAnneal(),
  });
  coolingInput = walkBar.text("Cooling", {
    placeholder: "auto",
    inputMode: "decimal",
    width: "84px",
    onInput: () => {},
    onEnter: () => runAnneal(),
  });

  const editBar = createToolbar({ ariaLabel: "Add a module" });
  wb.tools.append(editBar.element);
  moduleInput = editBar.text("New module", {
    placeholder: "uart:12x10*  (WxH, * rotatable, ~ soft)",
    width: "270px",
    onInput: () => {},
    onEnter: () => addModule(),
  });
  editBar.button("Append", () => addModule(), {
    title: "Append one real module with solver.addModule()",
  });

  scenarioNote = htmlEl("p", { className: "wb-hint", text: initialPreset.description });
  const walkHint = htmlEl("p", {
    className: "wb-hint",
    text: "Propose move and transport Step call real solver.move() and solver.evaluate(); each proposal is applied in place, so the log reports the measured change but makes no accept/reject claim. Anneal is the only place the real Metropolis loop runs, and its aggregate result is shown exactly as returned.",
  });
  messageEl = htmlEl("p", {
    className: "wb-msg",
    attrs: { role: "status", "aria-live": "polite" },
  });
  messageEl.hidden = true;
  wb.tools.append(scenarioNote, walkHint, messageEl);

  /* ---------------------------------------------------------------------- */
  /* Stage hosts                                                             */
  /* ---------------------------------------------------------------------- */

  repHost = htmlEl("div", { className: "wb-bits" });
  stripHost = htmlEl("div", { className: "wb-bits fp5-strip" });
  wb.stageHost.append(repHost, stripHost);
  stage = createStage(wb.stageHost, {
    width: STAGE_WIDTH,
    height: STAGE_HEIGHT,
    padding: STAGE_PADDING,
    grid: false,
    minWidth: 560,
    ariaLabel: "Decoded VLSI floorplan with modules, nets and packing bounding box",
  });
  wb.addCleanup(() => stage.dispose());

  /* ---------------------------------------------------------------------- */
  /* Messages, evaluation and best-seen tracking                             */
  /* ---------------------------------------------------------------------- */

  function updateMessage(): void {
    if (state.message.length === 0) {
      messageEl.hidden = true;
      messageEl.textContent = "";
      messageEl.className = "wb-msg";
      return;
    }
    messageEl.hidden = false;
    messageEl.textContent = state.message;
    messageEl.className = `wb-msg wb-tone-${state.messageTone}`;
  }

  function showMessage(text: string, tone: Tone = "muted"): void {
    state.message = text;
    state.messageTone = tone;
    updateMessage();
  }

  function clearMessage(): void {
    state.message = "";
    state.messageTone = "muted";
    updateMessage();
  }

  function evaluateCurrent(): FloorplanEvaluation | null {
    try {
      return state.solver.evaluate();
    } catch (error) {
      showMessage(`Evaluation failed — ${errorMessage(error)}`, "bad");
      wb.log.append(`evaluate() failed: ${errorMessage(error)}`, "bad");
      return null;
    }
  }

  /** Record a real evaluation point; clone the solver only when it beats the best seen. */
  function captureState(kind: HistoryKind, cost: number): boolean {
    let newBest = false;
    if (state.bestCost === null || cost < state.bestCost - 1e-9) {
      try {
        const snapshot = state.solver.serialize();
        state.bestCost = cost;
        state.bestSerialized = snapshot;
        newBest = true;
      } catch (error) {
        showMessage(`Could not snapshot the best state — ${errorMessage(error)}`, "bad");
        wb.log.append(`serialize() failed: ${errorMessage(error)}`, "bad");
      }
    }
    state.history.push({ cost, best: state.bestCost ?? cost, kind });
    while (state.history.length > MAX_HISTORY) state.history.shift();
    return newBest;
  }

  function resetSearchTracking(): boolean {
    const ev = evaluateCurrent();
    if (ev === null) return false;
    state.current = ev;
    state.bestCost = null;
    state.bestSerialized = null;
    state.history = [];
    state.proposals = 0;
    state.lastAnneal = null;
    captureState("init", ev.cost);
    return true;
  }

  function afterMutation(kind: "move" | "rotate", label: string, beforeCost: number): void {
    const ev = evaluateCurrent();
    if (ev === null) {
      render();
      return;
    }
    state.current = ev;
    if (kind === "move") state.proposals += 1;
    const delta = ev.cost - beforeCost;
    const newBest = captureState(kind, ev.cost);
    const mechanism =
      kind === "rotate"
        ? "applied in place by rotateModule() — proposal walk, not annealed"
        : "applied in place by move() — proposal walk, not an anneal accept/reject";
    const tone: Tone = newBest ? "good" : delta < -1e-9 ? "good" : delta > 1e-9 ? "hot" : "muted";
    wb.log.append(
      `${label} → cost ${fmt(beforeCost)} → ${fmt(ev.cost)} (${deltaText(delta)}) · area ${fmt(
        ev.area,
      )} · HPWL ${fmt(ev.hpwl)}${newBest ? " · new best seen" : ""} · ${mechanism}`,
      tone,
    );
    render();
  }

  /* ---------------------------------------------------------------------- */
  /* Proposal walk                                                           */
  /* ---------------------------------------------------------------------- */

  function proposeMove(): void {
    clearMessage();
    const wasPlaying = ticker?.isRunning() ?? false;
    const beforeCost = state.current.cost;
    let moved = false;
    try {
      moved = state.solver.move();
    } catch (error) {
      stopPlayback();
      showMessage(`Move failed — ${errorMessage(error)}`, "bad");
      wb.log.append(`solver.move() failed: ${errorMessage(error)}`, "bad");
      render();
      return;
    }
    if (!moved) {
      const ev = evaluateCurrent();
      if (ev !== null) state.current = ev;
      stopPlayback();
      wb.log.append(
        "propose move → solver.move() returned false (no legal neighbour for this representation)",
        "muted",
      );
      if (!wasPlaying) showMessage("No legal move from this state.", "muted");
      render();
      return;
    }
    afterMutation("move", "propose move", beforeCost);
  }

  function onTick(): void {
    try {
      proposeMove();
    } catch (error) {
      stopPlayback();
      showMessage(`Proposal walk stopped — ${errorMessage(error)}`, "bad");
      wb.log.append(`proposal walk failed: ${errorMessage(error)}`, "bad");
      render();
    }
  }

  function stopPlayback(): void {
    ticker?.stop();
    wb.transport?.setPlaying(false);
  }

  function playWalk(): void {
    if (ticker === null) {
      wb.transport?.setPlaying(false);
      return;
    }
    clearMessage();
    wb.transport?.setPlaying(true);
    wb.log.append(
      `play · proposal walk calling solver.move() every ${Math.round(
        BASE_TICK_MS / state.speed,
      )} ms (in-place proposals, not an anneal accept/reject)`,
      "accent",
    );
    ticker.start();
  }

  function pauseWalk(): void {
    ticker?.stop();
    wb.transport?.setPlaying(false);
    wb.transport?.setStatus("Paused — proposal walk", "muted");
    wb.log.append("paused proposal walk", "muted");
  }

  function stepWalk(): void {
    if (ticker?.isRunning()) stopPlayback();
    proposeMove();
  }

  function setSpeed(speed: number): void {
    if (!Number.isFinite(speed) || speed <= 0) return;
    state.speed = speed;
    ticker?.setInterval(BASE_TICK_MS / speed);
  }

  /* ---------------------------------------------------------------------- */
  /* Rotation, anneal, restore, presets, representations                     */
  /* ---------------------------------------------------------------------- */

  function selectModule(id: string): void {
    if (!state.solver.hasModule(id)) return;
    state.selected = state.selected === id ? null : id;
    render();
  }

  function rotateModule(id: string): void {
    stopPlayback();
    clearMessage();
    if (!state.solver.hasModule(id)) {
      state.selected = null;
      showMessage(`Module ${id} is no longer in the floorplan.`, "bad");
      render();
      return;
    }
    state.selected = id;
    const beforeCost = state.current.cost;
    let rotated = false;
    try {
      rotated = state.solver.rotateModule(id);
    } catch (error) {
      showMessage(`Could not rotate ${id} — ${errorMessage(error)}`, "bad");
      wb.log.append(`rotateModule(${id}) failed: ${errorMessage(error)}`, "bad");
      render();
      return;
    }
    if (!rotated) {
      showMessage(`${id} has a fixed shape (not rotatable); no rotation was applied.`, "muted");
      wb.log.append(`rotate(${id}) → false (module is not rotatable)`, "muted");
      render();
      return;
    }
    afterMutation("rotate", `rotate(${id})`, beforeCost);
  }

  function runAnneal(): void {
    stopPlayback();
    clearMessage();
    const iterations = Math.max(1, Math.floor(Number(iterationsInput.value)));
    if (!Number.isFinite(iterations)) {
      showMessage("Iterations must be a positive integer.", "bad");
      return;
    }
    const options: AnnealOptions = { iterations };
    const startRaw = startTempInput.value.trim();
    if (startRaw.length > 0) {
      const value = Number(startRaw);
      if (!Number.isFinite(value) || value <= 0) {
        showMessage(
          "Start temperature must be a positive number; leave it blank to use the solver default.",
          "bad",
        );
        wb.log.append(`rejected anneal: invalid start temperature ${JSON.stringify(startRaw)}`, "bad");
        return;
      }
      options.initialTemperature = value;
    }
    const coolingRaw = coolingInput.value.trim();
    if (coolingRaw.length > 0) {
      const value = Number(coolingRaw);
      if (!Number.isFinite(value) || value <= 0) {
        showMessage(
          "Cooling rate must be a positive number; leave it blank to derive it from the temperature endpoints.",
          "bad",
        );
        wb.log.append(`rejected anneal: invalid cooling rate ${JSON.stringify(coolingRaw)}`, "bad");
        return;
      }
      options.coolingRate = value;
    }
    if (state.preset.rotationProbability !== undefined) {
      options.rotationProbability = state.preset.rotationProbability;
    }
    const startedAt = performance.now();
    let result: ReturnType<FloorplanSolver["anneal"]>;
    try {
      result = state.solver.anneal(options);
    } catch (error) {
      showMessage(`Anneal failed — ${errorMessage(error)}`, "bad");
      wb.log.append(`anneal rejected: ${errorMessage(error)}`, "bad");
      render();
      return;
    }
    const ms = Math.max(0, performance.now() - startedAt);
    state.current = result.evaluation;
    state.lastAnneal = {
      representation: state.solver.representationKind,
      initialCost: result.initialCost,
      cost: result.cost,
      iterations: result.iterations,
      accepted: result.accepted,
      improvements: result.improvements,
      finalTemperature: result.finalTemperature,
      ms,
      rotations: [...result.rotations],
    };
    const newBest = captureState("anneal", result.cost);
    const startNote = startRaw.length > 0 ? `, start T ${fmt(options.initialTemperature, 3)}` : "";
    const coolNote = coolingRaw.length > 0 ? `, cooling ${fmt(options.coolingRate, 6)}` : "";
    wb.log.append(
      `anneal({iterations: ${iterations}${startNote}${coolNote}}) → cost ${fmt(
        result.initialCost,
      )} → ${fmt(result.cost)}, accepted ${result.accepted}/${result.iterations}, improvements ${
        result.improvements
      }, final T ${fmt(result.finalTemperature, 6)}, ${fmt(ms, 0)} ms${
        result.rotations.length > 0 ? `, rotations [${result.rotations.join(", ")}]` : ""
      }`,
      result.improvements > 0 ? "good" : "muted",
    );
    const improves = result.cost <= result.initialCost + 1e-9;
    showMessage(
      `Anneal complete — cost ${fmt(result.initialCost)} → ${fmt(result.cost)} · accepted ${
        result.accepted
      }, improvements ${result.improvements} · final T ${fmt(result.finalTemperature, 6)}${
        newBest ? " · new best seen" : ""
      }.`,
      improves ? "good" : "bad",
    );
    render();
  }

  function restoreBest(): void {
    stopPlayback();
    clearMessage();
    if (state.bestSerialized === null) {
      showMessage("No best state recorded yet — propose a move or run an anneal first.", "muted");
      wb.log.append("restore best → nothing recorded", "muted");
      render();
      return;
    }
    let restored: FloorplanSolver;
    let ev: FloorplanEvaluation;
    try {
      restored = FloorplanSolver.deserialize(state.bestSerialized);
      ev = restored.evaluate();
    } catch (error) {
      showMessage(`Could not restore the best state — ${errorMessage(error)}`, "bad");
      wb.log.append(`restore best failed: ${errorMessage(error)}`, "bad");
      render();
      return;
    }
    state.solver = restored;
    state.current = ev;
    state.decoder = restored.sequencePairDecoder;
    decoderSelect.value = state.decoder;
    representationSelect.value = restored.representationKind;
    if (state.selected !== null && !restored.hasModule(state.selected)) state.selected = null;
    wb.log.append(
      `restore best → FloorplanSolver.deserialize(best snapshot) · ${REP_LABELS[restored.representationKind]} · cost ${fmt(
        ev.cost,
      )}`,
      "accent",
    );
    showMessage(`Restored the best-seen packing (cost ${fmt(ev.cost)}).`, "good");
    render();
  }

  /** Swap the live solver for a fresh one built from a preset's real module/net data. */
  function replacePreset(preset: Preset, kind: RepKind, decoder: Decoder): boolean {
    let solver: FloorplanSolver;
    let ev: FloorplanEvaluation;
    try {
      solver = buildSolver(preset, kind, decoder);
      ev = solver.evaluate();
    } catch (error) {
      showMessage(`Could not build scenario “${preset.label}” — ${errorMessage(error)}`, "bad");
      wb.log.append(`scenario build failed: ${errorMessage(error)}`, "bad");
      return false;
    }
    state.solver = solver;
    state.current = ev;
    state.preset = preset;
    state.categories = { ...preset.categories };
    state.selected = null;
    state.decoder = decoder;
    scenarioSelect.value = preset.id;
    representationSelect.value = kind;
    decoderSelect.value = decoder;
    scenarioNote.textContent = preset.description;
    return resetSearchTracking();
  }

  function loadPreset(presetId: string): void {
    stopPlayback();
    clearMessage();
    const preset = PRESETS.find((item) => item.id === presetId) ?? PRESETS[0];
    const kind = state.solver.representationKind;
    const decoder = state.decoder;
    if (!replacePreset(preset, kind, decoder)) {
      scenarioSelect.value = state.preset.id;
      render();
      return;
    }
    const cost = preset.cost;
    wb.log.append(
      `scenario “${preset.label}” · ${preset.modules.length} modules · ${preset.nets.length} nets · area ×${
        cost.areaWeight ?? 1
      }, wirelength ×${cost.wirelengthWeight ?? 0}${
        (cost.aspectWeight ?? 0) > 0
          ? `, aspect ×${cost.aspectWeight} → ${cost.targetAspectRatio ?? 1}`
          : ""
      }${(cost.perimeterWeight ?? 0) > 0 ? `, perimeter ×${cost.perimeterWeight}` : ""} · representation kept: ${
        REP_LABELS[kind]
      }`,
      "accent",
    );
    showMessage(`Loaded “${preset.label}”.`, "accent");
    render();
  }

  function resetSession(): void {
    stopPlayback();
    clearMessage();
    const preset = state.preset;
    const kind = state.solver.representationKind;
    const decoder = state.decoder;
    if (!replacePreset(preset, kind, decoder)) {
      render();
      return;
    }
    wb.log.append(
      `reset → rebuilt “${preset.label}” from its preset modules and nets (${REP_LABELS[kind]}, decoder ${decoder})`,
      "muted",
    );
    showMessage(`Reset “${preset.label}” — fresh representation and history.`, "accent");
    render();
  }

  function changeRepresentation(next: RepKind): void {
    stopPlayback();
    clearMessage();
    const current = state.solver.representationKind;
    if (next === current) return;
    try {
      state.solver.setRepresentation(next);
    } catch (error) {
      representationSelect.value = current;
      showMessage(`Could not switch representation — ${errorMessage(error)}`, "bad");
      wb.log.append(`setRepresentation(${next}) failed: ${errorMessage(error)}`, "bad");
      render();
      return;
    }
    if (state.selected !== null && !state.solver.hasModule(state.selected)) state.selected = null;
    if (!resetSearchTracking()) {
      render();
      return;
    }
    wb.log.append(
      `representation → ${REP_LABELS[next]} · solver.setRepresentation("${next}") rebuilt a fresh encoding from the current modules (rotations reset, history restarted)`,
      "accent",
    );
    showMessage(
      `${REP_LABELS[next]} selected — a fresh encoding was built from the current modules.`,
      "accent",
    );
    render();
  }

  function changeDecoder(next: Decoder): void {
    stopPlayback();
    clearMessage();
    const current = state.decoder;
    if (next === current) return;
    try {
      state.solver.setDecoder(next);
    } catch (error) {
      decoderSelect.value = current;
      showMessage(`Could not switch decoder — ${errorMessage(error)}`, "bad");
      wb.log.append(`setDecoder(${next}) failed: ${errorMessage(error)}`, "bad");
      render();
      return;
    }
    state.decoder = next;
    const ev = evaluateCurrent();
    if (ev !== null) state.current = ev;
    wb.log.append(
      `sequence-pair decoder → ${DECODER_LABELS[next]} · solver.setDecoder("${next}") · current cost ${fmt(
        state.current.cost,
      )}`,
      "accent",
    );
    showMessage(`Decoder switched to ${DECODER_LABELS[next]}.`, "accent");
    render();
  }

  function addModule(): void {
    stopPlayback();
    clearMessage();
    const raw = moduleInput.value.trim();
    if (raw.length === 0) {
      showMessage("Enter a module spec like uart:12x10*, or leave the field empty to do nothing.", "muted");
      return;
    }
    let input: FloorplanModuleInput;
    try {
      input = parseModuleSpec(raw);
    } catch (error) {
      showMessage(`Could not add module — ${errorMessage(error)}`, "bad");
      wb.log.append(`rejected module ${JSON.stringify(raw)}: ${errorMessage(error)}`, "bad");
      render();
      return;
    }
    const beforeCost = state.current.cost;
    try {
      state.solver.addModule(input);
    } catch (error) {
      showMessage(`Could not add module — ${errorMessage(error)}`, "bad");
      wb.log.append(`rejected module ${JSON.stringify(raw)}: ${errorMessage(error)}`, "bad");
      render();
      return;
    }
    state.categories[input.id] = "control";
    state.selected = input.id;
    moduleInput.value = "";
    if (!resetSearchTracking()) {
      render();
      return;
    }
    wb.log.append(
      `addModule(${input.id}: ${fmt(input.w)}×${fmt(input.h)}${input.rotatable ? " · rotatable" : ""}${
        input.soft ? " · soft" : ""
      }) · module set changed, so best and history restarted · cost ${fmt(beforeCost)} → ${fmt(
        state.current.cost,
      )}`,
      "accent",
    );
    showMessage(
      `Added ${input.id} with solver.addModule(). Module set changed, so best/history restarted.`,
      "good",
    );
    render();
  }

  /* ---------------------------------------------------------------------- */
  /* Representation readout                                                  */
  /* ---------------------------------------------------------------------- */

  function readRepView(): RepView {
    const kind = state.solver.representationKind;
    const moduleCount = state.solver.toArray().length;
    let raw: unknown = null;
    try {
      raw = state.solver.representationStateJSON();
    } catch {
      raw = null;
    }
    const record = isRecord(raw) ? raw : {};
    if (kind === "sequence-pair") {
      const plus = listOfStrings(record.plus);
      const minus = listOfStrings(record.minus);
      return {
        title: "Representation · sequence pair (Γ+, Γ−)",
        meta: `${moduleCount} modules · both sequences list the same module ids · decoder ${state.decoder}`,
        rows: [
          { key: "Γ+", values: plus, operators: null },
          { key: "Γ−", values: minus, operators: null },
        ],
        summary: `Sequence pair · Γ+ ${plus.length} / Γ− ${minus.length} · decoder ${state.decoder}`,
      };
    }
    if (kind === "slicing") {
      const tokens = listOfStrings(record.tokens);
      const operators = tokens.map(isCutToken);
      const cuts = operators.filter(Boolean).length;
      return {
        title: "Representation · slicing Polish expression (postfix)",
        meta: `${moduleCount} operands · ${cuts} cuts · H = stacked, V = side-by-side`,
        rows: [{ key: "π", values: tokens, operators }],
        summary: `Polish expression · ${tokens.length} tokens · ${cuts} cuts`,
      };
    }
    const sequence = listOfStrings(record.sequence);
    const orientations = listOfStrings(record.orientations);
    const junctions = Array.isArray(record.junctions)
      ? record.junctions.map((item) => String(item))
      : [];
    const sumT = junctions.reduce((sum, item) => sum + (Number(item) || 0), 0);
    return {
      title: "Representation · corner block list (S, L, T)",
      meta: `${moduleCount} blocks · L: 0 = vertical, 1 = horizontal · T = covered T-junctions`,
      rows: [
        { key: "S", values: sequence, operators: null },
        { key: "L", values: orientations, operators: null },
        { key: "T", values: junctions, operators: null },
      ],
      summary: `Corner block list · ${sequence.length} blocks · ΣT = ${fmt(sumT)}`,
    };
  }

  function drawRepresentation(view: RepView): void {
    repHost.replaceChildren();
    const head = htmlEl("div", { className: "wb-bits-head" });
    head.append(
      htmlEl("span", { className: "wb-bits-title", text: view.title }),
      htmlEl("span", { className: "wb-bits-meta", text: view.meta }),
    );
    const body = htmlEl("div", { className: "fp5-rep-body" });
    for (const row of view.rows) {
      const line = htmlEl("div", { className: "fp5-rep-row" });
      line.append(htmlEl("span", { className: "fp5-rep-key", text: row.key }));
      const seq = htmlEl("span", { className: "fp5-rep-seq" });
      if (row.values.length === 0) {
        seq.append(htmlEl("span", { className: "wb-dim", text: "(empty)" }));
      } else {
        row.values.forEach((token, index) => {
          const isOp = row.operators?.[index] === true;
          seq.append(
            htmlEl("span", {
              className: `fp5-rep-token${isOp ? " is-op" : ""}`,
              text: token,
            }),
          );
        });
      }
      line.append(seq);
      body.append(line);
    }
    repHost.append(head, body);
  }

  /* ---------------------------------------------------------------------- */
  /* Cost history strip                                                      */
  /* ---------------------------------------------------------------------- */

  function drawHistory(): void {
    stripHost.replaceChildren();
    const head = htmlEl("div", { className: "wb-bits-head" });
    const bestText = state.bestCost === null ? "—" : fmt(state.bestCost);
    head.append(
      htmlEl("span", { className: "wb-bits-title", text: "Cost history" }),
      htmlEl("span", {
        className: "wb-bits-meta",
        text: `${state.history.length} evaluated states · best seen ${bestText}`,
      }),
    );
    stripHost.append(head);
    const svg = svgEl("svg", {
      viewBox: "0 0 600 54",
      preserveAspectRatio: "none",
      role: "img",
      "aria-label": `Cost history over ${state.history.length} evaluated states; best seen ${bestText}`,
    });
    for (const y of [13.5, 27, 40.5]) {
      svg.append(
        svgEl("line", {
          x1: 0,
          y1: y,
          x2: 600,
          y2: y,
          stroke: theme.grid,
          "stroke-width": 1,
          "vector-effect": "non-scaling-stroke",
        }),
      );
    }
    const history = state.history;
    if (history.length > 0) {
      let min = Number.POSITIVE_INFINITY;
      let max = Number.NEGATIVE_INFINITY;
      for (const point of history) {
        min = Math.min(min, point.cost, point.best);
        max = Math.max(max, point.cost, point.best);
      }
      if (Number.isFinite(min) && Number.isFinite(max)) {
        const range = max - min;
        const pad = range > 1e-9 ? range * 0.14 : Math.max(1, Math.abs(max) * 0.05);
        const low = min - pad;
        const high = max + pad;
        const x = (index: number): number =>
          history.length === 1 ? 300 : 6 + (index / (history.length - 1)) * 588;
        const y = (value: number): number => 48 - ((value - low) / (high - low)) * 42;
        const costPoints = history.map((point, index) => `${x(index)},${y(point.cost)}`).join(" ");
        const bestPoints = history.map((point, index) => `${x(index)},${y(point.best)}`).join(" ");
        svg.append(
          svgEl("polyline", {
            points: costPoints,
            fill: "none",
            stroke: theme.accent,
            "stroke-width": 2,
            "stroke-linejoin": "round",
            "stroke-linecap": "round",
            "vector-effect": "non-scaling-stroke",
          }),
          svgEl("polyline", {
            points: bestPoints,
            fill: "none",
            stroke: theme.good,
            "stroke-width": 1.6,
            "stroke-dasharray": "5 4",
            "stroke-linejoin": "round",
            "vector-effect": "non-scaling-stroke",
          }),
        );
        history.forEach((point, index) => {
          if (point.kind === "anneal") {
            const px = x(index);
            const py = y(point.cost);
            svg.append(
              svgEl("path", {
                d: `M ${px} ${py - 4} L ${px + 4} ${py} L ${px} ${py + 4} L ${px - 4} ${py} Z`,
                fill: theme.hot,
              }),
            );
          } else if (point.kind === "init") {
            svg.append(
              svgEl("circle", {
                cx: x(index),
                cy: y(point.cost),
                r: 2.2,
                fill: theme.muted,
              }),
            );
          }
        });
        const lastIndex = history.length - 1;
        const last = history[lastIndex];
        svg.append(
          svgEl("circle", {
            cx: x(lastIndex),
            cy: y(last.cost),
            r: 2.8,
            fill: theme.accent,
            stroke: theme.panel,
            "stroke-width": 1,
          }),
        );
      }
    }
    stripHost.append(svg);
  }

  /* ---------------------------------------------------------------------- */
  /* Stage drawing                                                           */
  /* ---------------------------------------------------------------------- */

  function categoryOf(id: string): CategoryId {
    return state.categories[id] ?? "control";
  }

  function drawStage(ev: FloorplanEvaluation): void {
    const width = ev.width > 0 && Number.isFinite(ev.width) ? ev.width : 0;
    const height = ev.height > 0 && Number.isFinite(ev.height) ? ev.height : 0;
    const world = frameFor(width, height);
    stage.setWorld(world);
    stage.clear();
    stage.drawGrid({});
    const bboxLayer = stage.layer("bbox");
    const moduleLayer = stage.layer("modules");
    const netLayer = stage.layer("nets");
    const labelLayer = stage.layer("labels");
    bboxLayer.setAttribute("pointer-events", "none");
    labelLayer.setAttribute("pointer-events", "none");

    if (width <= 0 || height <= 0 || ev.positions.length === 0) {
      labelLayer.append(
        haloText(
          stage.sx(world.x + world.width / 2),
          stage.sy(world.y + world.height / 2),
          "No modules yet — append one above.",
          { size: 13, fill: theme.muted },
        ),
      );
      return;
    }

    const sx = stage.sx;
    const sy = stage.sy;
    const rotated = new Set(state.solver.rotatedModules());

    // Bounding box: physical [0,W]×[0,H], with physical y pointing up (flipped into stage y).
    bboxLayer.append(
      svgEl("rect", {
        x: sx(0),
        y: sy(0),
        width: sx(width) - sx(0),
        height: sy(height) - sy(0),
        fill: "none",
        stroke: theme.muted,
        "stroke-width": 1.2,
        "stroke-dasharray": "6 5",
        opacity: 0.8,
      }),
    );

    // Modules from the real decoded positions (origin bottom-left; flip y for the SVG).
    for (const placement of ev.positions) {
      const info = CATEGORIES[categoryOf(placement.id)];
      const isRotated = rotated.has(placement.id);
      const isSelected = state.selected === placement.id;
      const x = sx(placement.x);
      const y = sy(height - (placement.y + placement.h));
      const w = sx(placement.x + placement.w) - sx(placement.x);
      const h = sy(height - placement.y) - sy(height - (placement.y + placement.h));
      const group = svgEl("g", { style: "cursor: pointer" });
      const title = svgEl("title");
      title.textContent = `${placement.id} · ${info.label} · x ${fmt(placement.x)} y ${fmt(
        placement.y,
      )} · ${fmt(placement.w)} × ${fmt(placement.h)}${isRotated ? " · rotated 90°" : ""}`;
      group.append(title);
      group.append(
        svgEl("rect", {
          x,
          y,
          width: Math.max(1, w),
          height: Math.max(1, h),
          rx: 4,
          fill: info.fill,
          stroke: isSelected ? theme.text : isRotated ? theme.hot : info.stroke,
          "stroke-width": isSelected ? 2.6 : isRotated ? 2.2 : 1.4,
        }),
      );
      if (isSelected) {
        group.append(
          svgEl("rect", {
            x: x - 3,
            y: y - 3,
            width: Math.max(1, w) + 6,
            height: Math.max(1, h) + 6,
            rx: 7,
            fill: "none",
            stroke: theme.text,
            "stroke-width": 1,
            "stroke-dasharray": "3 3",
          }),
        );
      }
      group.addEventListener("click", () => selectModule(placement.id));
      moduleLayer.append(group);

      if (w < 18 || h < 12) continue;
      const fontSize = Math.max(8.5, Math.min(12.5, w / Math.max(4, placement.id.length * 0.62)));
      const maxChars = Math.max(1, Math.floor((w - 8) / (fontSize * 0.62)));
      const labelText = truncate(placement.id + (isRotated ? " ↻" : ""), maxChars);
      const showDims = h >= 26 && w >= 46;
      const centerX = x + w / 2;
      const centerY = y + h / 2;
      labelLayer.append(
        haloText(centerX, centerY - (showDims ? 6 : 0), labelText, {
          size: fontSize,
          mono: true,
          weight: 600,
        }),
      );
      if (showDims) {
        labelLayer.append(
          haloText(centerX, centerY + 7, `${fmt(placement.w)} × ${fmt(placement.h)}`, {
            size: Math.max(8, fontSize - 2),
            mono: true,
            fill: theme.muted,
            weight: 500,
          }),
        );
      }
      if (isRotated && w >= 24 && h >= 18) {
        labelLayer.append(
          haloText(x + w - 5, y + 11, "↻", {
            size: 10.5,
            fill: theme.hot,
            weight: 700,
            anchor: "end",
          }),
        );
      }
    }

    // Net flylines between real module centres (HPWL itself comes from evaluate()).
    const centers = new Map<string, { x: number; y: number }>();
    for (const placement of ev.positions) {
      centers.set(placement.id, {
        x: sx(placement.x + placement.w / 2),
        y: sy(height - (placement.y + placement.h / 2)),
      });
    }
    for (const net of state.solver.nets()) {
      const points = net.pins
        .map((pin) => centers.get(pin))
        .filter((point): point is { x: number; y: number } => point !== undefined);
      if (points.length < 2) continue;
      const group = svgEl("g", { opacity: 0.58 });
      const title = svgEl("title");
      title.textContent = `${net.id}: ${net.pins.join(" ↔ ")} · weight ${fmt(net.weight, 2)}`;
      group.append(title);
      const strokeWidth = 1 + Math.min(1.6, Math.max(0, net.weight - 1) * 0.8);
      for (let index = 1; index < points.length; index += 1) {
        group.append(
          svgEl("line", {
            x1: points[0].x,
            y1: points[0].y,
            x2: points[index].x,
            y2: points[index].y,
            stroke: theme.accentLine,
            "stroke-width": strokeWidth,
            "stroke-linecap": "round",
          }),
        );
      }
      netLayer.append(group);
    }
  }

  /* ---------------------------------------------------------------------- */
  /* Render                                                                  */
  /* ---------------------------------------------------------------------- */

  function render(): void {
    if (state.selected !== null && !state.solver.hasModule(state.selected)) {
      state.selected = null;
    }
    const ev = state.current;
    const modules = state.solver.toArray();
    const nets = state.solver.nets();
    const rotated = state.solver.rotatedModules();
    const rotatedSet = new Set(rotated);
    const kind = state.solver.representationKind;
    const costOptions = state.solver.getCostOptions();
    const areaWeight = costOptions.areaWeight ?? 1;
    const wirelengthWeight = costOptions.wirelengthWeight ?? 0;
    const aspectWeight = costOptions.aspectWeight ?? 0;
    const perimeterWeight = costOptions.perimeterWeight ?? 0;
    const targetAspectRatio = costOptions.targetAspectRatio ?? 1;
    const repView = readRepView();
    const bestCost = state.bestCost;
    const bestText = bestCost === null ? "—" : fmt(bestCost);
    const positions = new Map(ev.positions.map((placement) => [placement.id, placement]));

    wb.setStageAside(`cost ${fmt(ev.cost)} · best ${bestText}`);

    wb.stats.setRows([
      { key: "Modules", value: String(modules.length), tone: "muted" },
      { key: "Nets", value: String(nets.length), tone: "muted" },
      { key: "Representation", value: REP_LABELS[kind], tone: "accent" },
      { key: "Packing", value: `${fmt(ev.width)} × ${fmt(ev.height)}`, tone: "muted" },
      { key: "Area", value: fmt(ev.area), tone: "muted" },
      { key: "HPWL", value: fmt(ev.hpwl), tone: "muted" },
      { key: "Aspect W/H", value: fmt(ev.aspectRatio, 3), tone: "muted" },
      { key: "Cost", value: fmt(ev.cost), tone: "accent" },
      { key: "Best seen", value: bestText, tone: "good" },
      { key: "Walk moves", value: String(state.proposals), tone: "muted" },
      {
        key: "Last anneal",
        value: state.lastAnneal
          ? `${fmt(state.lastAnneal.initialCost)} → ${fmt(state.lastAnneal.cost)}`
          : "not run",
        tone: state.lastAnneal ? "accent" : "muted",
      },
    ]);

    const kvRows: { key: string; value: string; tone?: Tone }[] = [
      { key: "Scenario", value: state.preset.label, tone: "muted" },
      { key: "Representation", value: repView.summary, tone: "accent" },
      {
        key: "Decoder",
        value:
          kind === "sequence-pair"
            ? DECODER_LABELS[state.decoder]
            : `${DECODER_LABELS[state.decoder]} (unused by ${kind})`,
        tone: "muted",
      },
      { key: "Area cost", value: `${fmt(ev.area)} × ${fmt(areaWeight, 2)} = ${fmt(ev.area * areaWeight)}`, tone: "muted" },
      { key: "HPWL cost", value: `${fmt(ev.hpwl)} × ${fmt(wirelengthWeight, 2)} = ${fmt(ev.hpwl * wirelengthWeight)}`, tone: "muted" },
      {
        key: `Aspect cost (target ${fmt(targetAspectRatio, 2)})`,
        value: `|${fmt(ev.aspectRatio, 3)} − ${fmt(targetAspectRatio, 2)}| × ${fmt(
          aspectWeight,
          2,
        )} = ${fmt(ev.aspectPenalty * aspectWeight)}`,
        tone: "muted",
      },
      { key: "Perimeter cost", value: `${fmt(ev.perimeter)} × ${fmt(perimeterWeight, 2)} = ${fmt(ev.perimeter * perimeterWeight)}`, tone: "muted" },
      { key: "Total cost", value: fmt(ev.cost), tone: "accent" },
      { key: "Best seen", value: bestText, tone: "good" },
      { key: "Rotated", value: rotated.length > 0 ? rotated.join(", ") : "none", tone: rotated.length > 0 ? "hot" : "muted" },
    ];
    if (state.lastAnneal !== null) {
      const anneal = state.lastAnneal;
      kvRows.push(
        {
          key: "Last anneal",
          value: `${fmt(anneal.initialCost)} → ${fmt(anneal.cost)} · ${anneal.iterations.toLocaleString(
            "en-US",
          )} iterations · ${fmt(anneal.ms, 0)} ms`,
          tone: anneal.cost <= anneal.initialCost + 1e-9 ? "good" : "bad",
        },
        {
          key: "Anneal detail",
          value: `${anneal.accepted} accepted · ${anneal.improvements} improvements · final T ${fmt(
            anneal.finalTemperature,
            6,
          )}${anneal.rotations.length > 0 ? ` · rotated ${anneal.rotations.join(", ")}` : ""}`,
          tone: "muted",
        },
      );
    }
    wb.inspector.setRows(kvRows);

    const tableRows: InspectorTableRow[] = ev.positions.map((placement) => {
      const module = state.solver.getModule(placement.id);
      const isRotated = rotatedSet.has(placement.id);
      const nominalArea = module ? module.w * module.h : placement.w * placement.h;
      const action = htmlEl("button", {
        className: "wb-btn wb-btn-mini",
        text: isRotated ? "Unrotate" : "Rotate",
        attrs: {
          type: "button",
          title: module?.rotatable
            ? `Rotate ${placement.id} 90° with solver.rotateModule()`
            : `${placement.id} is fixed-shape`,
          "aria-label": `${isRotated ? "Unrotate" : "Rotate"} module ${placement.id}`,
        },
      });
      action.disabled = !(module?.rotatable ?? false);
      action.addEventListener("click", () => rotateModule(placement.id));
      return {
        id: placement.id,
        cells: [
          htmlEl("code", { className: "wb-code-inline", text: placement.id }),
          htmlEl("span", {
            text: fmt(placement.w * placement.h),
            attrs: { title: `nominal w × h = ${fmt(nominalArea)}` },
          }),
          `${fmt(placement.x)}, ${fmt(placement.y)}`,
          `${fmt(placement.w)} × ${fmt(placement.h)}`,
          isRotated ? badge("rotated ↻", "hot") : htmlEl("span", { className: "wb-dash", text: "—" }),
          action,
        ],
        tone: isRotated ? "hot" : state.selected === placement.id ? "accent" : "muted",
        highlight: state.selected === placement.id,
      };
    });
    wb.inspector.setTable(
      ["Module", "Area", "X, Y", "W × H", "Rotated", ""],
      tableRows,
      "No modules — append one above or reset the scenario.",
    );
    wb.inspector.setAside(`${modules.length} modules · ${nets.length} nets`);
    wb.inspector.highlightRow(state.selected);

    if (rotateSelectedButton) rotateSelectedButton.disabled = state.selected === null;
    if (decoderSelect) decoderSelect.disabled = kind !== "sequence-pair";

    drawRepresentation(repView);
    drawHistory();
    drawStage(ev);

    if (ticker?.isRunning()) {
      wb.transport?.setStatus(
        `Proposal walk · ${state.proposals} moves · cost ${fmt(ev.cost)} · best ${bestText}`,
        "accent",
      );
    } else {
      wb.transport?.setStatus(
        state.proposals > 0
          ? `Idle · ${state.proposals} proposals · cost ${fmt(ev.cost)} · best ${bestText}`
          : "Idle — press Step or Play for a proposal walk",
        "muted",
      );
    }
    updateMessage();
  }

  /* ---------------------------------------------------------------------- */
  /* Boot                                                                    */
  /* ---------------------------------------------------------------------- */

  if (!resetSearchTracking()) {
    render();
  }
  wb.log.append(
    `loaded scenario “${initialPreset.label}” · ${initialPreset.modules.length} modules · ${initialPreset.nets.length} nets · ${REP_LABELS[INITIAL_KIND]} · decoder ${INITIAL_DECODER} · rng seed ${SOLVER_SEED}`,
    "accent",
  );
  wb.log.append(
    `real solver ready: evaluate() cost ${fmt(state.current.cost)} (area ${fmt(
      state.current.area,
    )}, HPWL ${fmt(state.current.hpwl)}) · Step/Play run move(); Anneal runs anneal()`,
    "muted",
  );
  render();

  return {
    dispose() {
      ticker?.stop();
      wb.dispose();
    },
  };
}

/* -------------------------------------------------------------------------- */
/* App definition                                                              */
/* -------------------------------------------------------------------------- */

export const floorplanApp: AppDefinition = {
  id: "floorplan",
  code: "A5",
  name: NAME,
  tagline: TAGLINE,
  summary: SUMMARY,
  useCases: USE_CASES,
  solver: "VlsiFloorplanSolver",
  mount(host) {
    return mountFloorplan(host);
  },
};
